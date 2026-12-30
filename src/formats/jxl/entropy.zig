//! JPEG XL entropy decoder (ISO/IEC 18181-1, clause C.2 and Annex C).
//!
//! `Histograms` holds the distributions of a section: the clustering of
//! contexts, the hybrid integer configurations and either prefix codes or
//! rANS histograms with alias tables, plus the LZ77 parameters. A
//! `SymbolReader` carries the per-stream state (ANS state, LZ77 window) and
//! decodes integers against the histograms.
//!
//! The structure follows jxl-oxide (crates/jxl-coding); the alias table
//! layout comes from libjxl.

const std = @import("std");
const Image = @import("../../Image.zig");
const bit_reader = @import("bit_reader.zig");

const BitReader = bit_reader.BitReader;
const U32 = bit_reader.U32;

const MAX_PREFIX_BITS = 15;
const MAX_TOPLEVEL_BITS = 10;
const ANS_LOG_TABLE_SIZE = 12;
const ANS_TABLE_SIZE = 1 << ANS_LOG_TABLE_SIZE;
const ANS_INITIAL_STATE: u32 = 0x130000;
const LZ77_WINDOW_MASK = (1 << 20) - 1;

//------------------------------------------------------------------------------
// Hybrid integers

/// HybridUint configuration: how a token splits into value bits.
pub const HybridUintConfig = struct {
    split_exponent: u32,
    split: u32,
    msb_in_token: u32,
    lsb_in_token: u32,

    fn read(br: *BitReader, log_alphabet_size: u32) !HybridUintConfig {
        const split_exponent = try br.readBits(ceilLog2Plus1(log_alphabet_size));
        var msb_in_token: u32 = 0;
        var lsb_in_token: u32 = 0;
        if (split_exponent != log_alphabet_size) {
            msb_in_token = try br.readBits(ceilLog2Plus1(split_exponent));
            if (msb_in_token > split_exponent) return error.InvalidData;
            lsb_in_token = try br.readBits(ceilLog2Plus1(split_exponent - msb_in_token));
        }
        if (lsb_in_token + msb_in_token > split_exponent) return error.InvalidData;
        return .{
            .split_exponent = split_exponent,
            .split = @as(u32, 1) << @intCast(split_exponent),
            .msb_in_token = msb_in_token,
            .lsb_in_token = lsb_in_token,
        };
    }

    /// Expands a decoded token into an integer, reading the extra bits.
    inline fn readValue(self: HybridUintConfig, br: *BitReader, token: u32) !u32 {
        if (token < self.split) return token;

        const in_token = self.msb_in_token + self.lsb_in_token;
        const n = (self.split_exponent - in_token + ((token - self.split) >> @intCast(in_token))) & 31;
        const rest_bits: u64 = try br.readBits(n);

        const low_bits: u64 = token & ((@as(u32, 1) << @intCast(self.lsb_in_token)) - 1);
        var high: u64 = (token >> @intCast(self.lsb_in_token)) & ((@as(u32, 1) << @intCast(self.msb_in_token)) - 1);
        high |= @as(u64, 1) << @intCast(self.msb_in_token);
        const result = (((high << @intCast(n)) | rest_bits) << @intCast(self.lsb_in_token)) | low_bits;
        return @truncate(result);
    }
};

/// Number of bits needed to represent values 0..x, i.e. ceil(log2(x + 1)).
pub fn ceilLog2Plus1(x: u32) u32 {
    if (x >= 0x8000_0000) return 32;
    return 32 - @clz(x);
}

//------------------------------------------------------------------------------
// Prefix codes (Brotli-style)

const PrefixCode = struct {
    const Entry = struct {
        nested: bool = false,
        /// Code length for a symbol entry, index mask for a nested table.
        bits_or_mask: u8 = 0,
        /// Symbol for a symbol entry, second level offset for a nested table.
        symbol_or_offset: u16 = 0,
    };

    toplevel_bits: u32,
    toplevel_mask: u32,
    toplevel: []Entry,
    second_level: []Entry,

    fn deinit(self: *PrefixCode, allocator: std.mem.Allocator) void {
        allocator.free(self.toplevel);
        allocator.free(self.second_level);
        self.* = undefined;
    }

    fn initSingleSymbol(allocator: std.mem.Allocator, symbol: u16) !PrefixCode {
        const toplevel = try allocator.alloc(Entry, 1);
        toplevel[0] = .{ .symbol_or_offset = symbol };
        return .{ .toplevel_bits = 0, .toplevel_mask = 0, .toplevel = toplevel, .second_level = &.{} };
    }

    /// Builds the lookup tables from canonical code lengths.
    fn initCodeLengths(allocator: std.mem.Allocator, code_lengths: []const u8) !PrefixCode {
        // Symbols grouped by code length, each length in a contiguous run.
        var count_per_length: [MAX_PREFIX_BITS + 1]u32 = @splat(0);
        var max_length: usize = 0;
        for (code_lengths) |len| {
            if (len > MAX_PREFIX_BITS) return error.InvalidData;
            if (len > 0) {
                count_per_length[len] += 1;
                max_length = @max(max_length, len);
            }
        }
        var offsets: [MAX_PREFIX_BITS + 2]u32 = @splat(0);
        for (1..MAX_PREFIX_BITS + 1) |len| offsets[len + 1] = offsets[len] + count_per_length[len];
        const sorted = try allocator.alloc(u16, offsets[MAX_PREFIX_BITS + 1]);
        defer allocator.free(sorted);
        var fill = offsets;
        for (code_lengths, 0..) |len, sym| {
            if (len > 0) {
                sorted[fill[len]] = @intCast(sym);
                fill[len] += 1;
            }
        }
        const symsForLength = struct {
            fn get(s: []const u16, o: *const [MAX_PREFIX_BITS + 2]u32, len: usize) []const u16 {
                return s[o[len]..o[len + 1]];
            }
        };

        const toplevel_bits: u32 = @intCast(@min(max_length, MAX_TOPLEVEL_BITS));
        const entries = try allocator.alloc(Entry, @as(usize, 1) << @intCast(toplevel_bits));
        defer allocator.free(entries);
        @memset(entries, .{});

        var current_bits: u32 = 0;
        for (1..toplevel_bits + 1) |len| {
            const shifts: u5 = @intCast(toplevel_bits - len);
            for (symsForLength.get(sorted, &offsets, len)) |sym| {
                const entry = Entry{ .bits_or_mask = @intCast(len), .symbol_or_offset = sym };
                const count = @as(usize, 1) << shifts;
                if (current_bits + count > entries.len) return error.InvalidData;
                @memset(entries[current_bits..][0..count], entry);
                current_bits += @intCast(count);
            }
        }

        var second_level: std.ArrayList(Entry) = .empty;
        errdefer second_level.deinit(allocator);
        if (toplevel_bits < max_length) {
            var chunk: std.ArrayList(Entry) = .empty;
            defer chunk.deinit(allocator);
            var remaining: std.ArrayList(Entry) = .empty;
            defer remaining.deinit(allocator);
            var remaining_bits: usize = 0;

            for (toplevel_bits + 1..max_length + 1) |len| {
                const syms = symsForLength.get(sorted, &offsets, len);
                if (syms.len == 0) continue;

                const chunk_size_bits = len - toplevel_bits;
                const chunk_size = @as(usize, 1) << @intCast(chunk_size_bits);
                chunk.clearRetainingCapacity();
                if (remaining.items.len > 0) {
                    const mult = @as(usize, 1) << @intCast(chunk_size_bits - remaining_bits);
                    for (remaining.items) |entry| {
                        for (0..mult) |_| try chunk.append(allocator, entry);
                    }
                    remaining.clearRetainingCapacity();
                }
                for (syms) |sym| {
                    try chunk.append(allocator, .{ .bits_or_mask = @intCast(len), .symbol_or_offset = sym });
                    if (chunk.items.len == chunk_size) {
                        if (current_bits >= entries.len) return error.InvalidData;
                        entries[current_bits] = .{
                            .nested = true,
                            .bits_or_mask = @intCast(chunk_size - 1),
                            .symbol_or_offset = @intCast(second_level.items.len),
                        };
                        try appendReversed(allocator, &second_level, chunk.items);
                        current_bits += 1;
                        chunk.clearRetainingCapacity();
                    }
                }
                try remaining.appendSlice(allocator, chunk.items);
                remaining_bits = chunk_size_bits;
            }
            if (remaining.items.len > 0) return error.InvalidData;
        }

        if (current_bits != entries.len) return error.InvalidData;

        var toplevel: std.ArrayList(Entry) = .empty;
        errdefer toplevel.deinit(allocator);
        try appendReversed(allocator, &toplevel, entries);
        const second_level_entries = try second_level.toOwnedSlice(allocator);
        errdefer allocator.free(second_level_entries);
        return .{
            .toplevel_bits = toplevel_bits,
            .toplevel_mask = (@as(u32, 1) << @intCast(toplevel_bits)) - 1,
            .toplevel = try toplevel.toOwnedSlice(allocator),
            .second_level = second_level_entries,
        };
    }

    /// Appends `entries` in bit-reversed index order (codes are read LSB first).
    fn appendReversed(allocator: std.mem.Allocator, out: *std.ArrayList(Entry), entries: []const Entry) !void {
        std.debug.assert(std.math.isPowerOfTwo(entries.len));
        const bits: u6 = @intCast(@ctz(entries.len));
        try out.ensureUnusedCapacity(allocator, entries.len);
        for (0..entries.len) |idx| {
            const rev = if (bits == 0) 0 else @bitReverse(idx) >> @intCast(@bitSizeOf(usize) - @as(usize, bits));
            out.appendAssumeCapacity(entries[rev]);
        }
    }

    fn read(allocator: std.mem.Allocator, br: *BitReader, alphabet_size: u32) !PrefixCode {
        if (alphabet_size == 1) return initSingleSymbol(allocator, 0);
        if (alphabet_size > (1 << MAX_PREFIX_BITS)) return error.InvalidData;

        const hskip = try br.readBits(2);
        if (hskip == 1) return readSimple(allocator, br, alphabet_size);
        return readComplex(allocator, br, alphabet_size, hskip);
    }

    fn readSimple(allocator: std.mem.Allocator, br: *BitReader, alphabet_size: u32) !PrefixCode {
        const alphabet_bits = ceilLog2Plus1(alphabet_size - 1);
        const nsym = 1 + try br.readBits(2);
        var syms: [4]u32 = @splat(0);
        var lens: [4]u8 = @splat(0);
        switch (nsym) {
            1 => {
                const sym = try br.readBits(alphabet_bits);
                if (sym >= alphabet_size) return error.InvalidData;
                return initSingleSymbol(allocator, @intCast(sym));
            },
            2 => {
                syms[0] = try br.readBits(alphabet_bits);
                syms[1] = try br.readBits(alphabet_bits);
                lens = .{ 1, 1, 0, 0 };
            },
            3 => {
                syms[0] = try br.readBits(alphabet_bits);
                syms[1] = try br.readBits(alphabet_bits);
                syms[2] = try br.readBits(alphabet_bits);
                lens = .{ 1, 2, 2, 0 };
            },
            4 => {
                for (&syms) |*sym| sym.* = try br.readBits(alphabet_bits);
                const tree_select = try br.readBool();
                lens = if (tree_select) .{ 1, 2, 3, 3 } else .{ 2, 2, 2, 2 };
            },
            else => unreachable,
        }

        const code_lengths = try allocator.alloc(u8, alphabet_size);
        defer allocator.free(code_lengths);
        @memset(code_lengths, 0);
        for (syms[0..nsym], lens[0..nsym]) |sym, len| {
            if (sym >= alphabet_size or code_lengths[sym] != 0) return error.InvalidData;
            code_lengths[sym] = len;
        }
        return initCodeLengths(allocator, code_lengths);
    }

    fn readComplex(allocator: std.mem.Allocator, br: *BitReader, alphabet_size: u32, hskip: u32) !PrefixCode {
        const code_length_order = [18]u8{ 1, 2, 3, 4, 0, 5, 17, 6, 16, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
        var code_length_code_lengths: [18]u8 = @splat(0);
        var bit_acc: u32 = 0;
        var nonzero_count: u32 = 0;
        var nonzero_sym: u16 = 0;

        for (code_length_order[hskip..]) |idx| {
            const base = try br.readU32(.{ U32.constant(0), U32.constant(4), U32.constant(3), U32.constant(8) });
            var len: u8 = @intCast(base);
            if (base == 8) {
                if (try br.readBool()) {
                    len = if (try br.readBool()) 5 else 1;
                } else {
                    len = 2;
                }
            }
            code_length_code_lengths[idx] = len;
            if (len != 0) {
                nonzero_count += 1;
                nonzero_sym = idx;
                bit_acc += @as(u32, 32) >> @intCast(len);
                if (bit_acc == 32) break;
                if (bit_acc > 32) return error.InvalidData;
            }
        }

        var code_length_code = if (nonzero_count == 1)
            try initSingleSymbol(allocator, nonzero_sym)
        else if (bit_acc != 32)
            return error.InvalidData
        else
            try initCodeLengths(allocator, &code_length_code_lengths);
        defer code_length_code.deinit(allocator);

        const code_lengths = try allocator.alloc(u8, alphabet_size);
        defer allocator.free(code_lengths);
        @memset(code_lengths, 0);

        var total: u32 = 0;
        var prev_sym: u8 = 8;
        var last_nonzero_sym: u8 = 8;
        var last_repeat_count: u32 = 0;
        var repeat_count: u32 = 0;
        var repeat_sym: u8 = 0;
        for (code_lengths) |*len| {
            if (repeat_count > 0) {
                len.* = repeat_sym;
                repeat_count -= 1;
            } else {
                const sym: u8 = @intCast(try code_length_code.readSymbol(br));
                switch (sym) {
                    0 => {},
                    1...15 => {
                        len.* = sym;
                        last_nonzero_sym = sym;
                    },
                    16 => {
                        repeat_count = 3 + try br.readBits(2);
                        if (prev_sym == 16) {
                            repeat_count += last_repeat_count * 3 - 8;
                            last_repeat_count += repeat_count;
                        } else {
                            last_repeat_count = repeat_count;
                        }
                        repeat_sym = last_nonzero_sym;
                        len.* = repeat_sym;
                        repeat_count -= 1;
                    },
                    17 => {
                        repeat_count = 3 + try br.readBits(3);
                        if (prev_sym == 17) {
                            repeat_count += last_repeat_count * 7 - 16;
                            last_repeat_count += repeat_count;
                        } else {
                            last_repeat_count = repeat_count;
                        }
                        repeat_sym = 0;
                        len.* = 0;
                        repeat_count -= 1;
                    },
                    else => return error.InvalidData,
                }
                prev_sym = sym;
            }

            if (len.* != 0) {
                total += @as(u32, 1) << @intCast(MAX_PREFIX_BITS - @as(u32, len.*));
                if (total > (1 << MAX_PREFIX_BITS)) return error.InvalidData;
                if (total == (1 << MAX_PREFIX_BITS) and repeat_count == 0) break;
            }
        }
        if (total != (1 << MAX_PREFIX_BITS) or repeat_count > 0) return error.InvalidData;
        return initCodeLengths(allocator, code_lengths);
    }

    inline fn readSymbol(self: *const PrefixCode, br: *BitReader) !u32 {
        const peeked = br.peekBits(MAX_PREFIX_BITS);
        const top = self.toplevel[peeked & self.toplevel_mask];
        if (top.nested) {
            const chunk_offset = (peeked >> @intCast(self.toplevel_bits)) & top.bits_or_mask;
            const entry = self.second_level[top.symbol_or_offset + chunk_offset];
            try br.consumeBits(entry.bits_or_mask);
            return entry.symbol_or_offset;
        }
        try br.consumeBits(top.bits_or_mask);
        return top.symbol_or_offset;
    }

    fn singleSymbol(self: *const PrefixCode) ?u32 {
        if (self.toplevel.len == 1 and !self.toplevel[0].nested and self.toplevel[0].bits_or_mask == 0) {
            return self.toplevel[0].symbol_or_offset;
        }
        return null;
    }
};

//------------------------------------------------------------------------------
// ANS histograms

const AnsHistogram = struct {
    /// Alias table bucket. `alias_offset` already has the cutoff subtracted so
    /// that the mapped offset is `alias_offset + pos`.
    const Bucket = struct {
        alias_symbol: u8,
        alias_cutoff: u8,
        dist: u16,
        alias_offset: u16,
        alias_dist_xor: u16,
    };

    buckets: []Bucket,
    log_bucket_size: u32,
    bucket_mask: u32,
    single_symbol: ?u32,

    fn deinit(self: *AnsHistogram, allocator: std.mem.Allocator) void {
        allocator.free(self.buckets);
        self.* = undefined;
    }

    fn read(allocator: std.mem.Allocator, br: *BitReader, log_alphabet_size: u32) !AnsHistogram {
        std.debug.assert(log_alphabet_size >= 5 and log_alphabet_size <= 8);
        const table_size = @as(usize, 1) << @intCast(log_alphabet_size);
        const log_bucket_size = ANS_LOG_TABLE_SIZE - log_alphabet_size;
        const bucket_size: u16 = @as(u16, 1) << @intCast(log_bucket_size);

        const dist = try allocator.alloc(u16, table_size);
        defer allocator.free(dist);
        @memset(dist, 0);
        var alphabet_size: usize = 0;

        if (try br.readBool()) {
            if (try br.readBool()) {
                // Two symbols.
                const v0 = try readU8(br);
                const v1 = try readU8(br);
                if (v0 == v1) return error.InvalidData;
                alphabet_size = @as(usize, @max(v0, v1)) + 1;
                if (alphabet_size > table_size) return error.InvalidData;
                const prob: u16 = @intCast(try br.readBits(12));
                dist[v0] = prob;
                dist[v1] = ANS_TABLE_SIZE - prob;
            } else {
                // One symbol.
                const val = try readU8(br);
                alphabet_size = @as(usize, val) + 1;
                if (alphabet_size > table_size) return error.InvalidData;
                dist[val] = ANS_TABLE_SIZE;
            }
        } else if (try br.readBool()) {
            // Evenly distributed.
            alphabet_size = @as(usize, try readU8(br)) + 1;
            if (alphabet_size > table_size) return error.InvalidData;
            const base: u16 = @intCast(ANS_TABLE_SIZE / alphabet_size);
            const leftover = ANS_TABLE_SIZE % alphabet_size;
            @memset(dist[0..leftover], base + 1);
            @memset(dist[leftover..alphabet_size], base);
        } else {
            try readCompressedDistribution(allocator, br, dist, table_size, &alphabet_size);
        }

        const buckets = try allocator.alloc(Bucket, table_size);
        errdefer allocator.free(buckets);

        // A single symbol with the full probability: every bucket maps to it.
        for (dist, 0..) |d, i| {
            if (d == ANS_TABLE_SIZE) {
                for (buckets, 0..) |*bucket, j| {
                    bucket.* = .{
                        .alias_symbol = @intCast(i),
                        .alias_cutoff = 0,
                        .dist = dist[j],
                        .alias_offset = bucket_size * @as(u16, @intCast(j)),
                        .alias_dist_xor = dist[j] ^ ANS_TABLE_SIZE,
                    };
                }
                return .{
                    .buckets = buckets,
                    .log_bucket_size = log_bucket_size,
                    .bucket_mask = (@as(u32, 1) << @intCast(log_bucket_size)) - 1,
                    .single_symbol = @intCast(i),
                };
            }
        }

        try buildAliasTable(allocator, buckets, dist, alphabet_size, bucket_size);
        return .{
            .buckets = buckets,
            .log_bucket_size = log_bucket_size,
            .bucket_mask = (@as(u32, 1) << @intCast(log_bucket_size)) - 1,
            .single_symbol = null,
        };
    }

    fn readU8(br: *BitReader) !u8 {
        if (!try br.readBool()) return 0;
        const n = try br.readBits(3);
        return @intCast((@as(u32, 1) << @intCast(n)) + try br.readBits(n));
    }

    fn readCompressedDistribution(allocator: std.mem.Allocator, br: *BitReader, dist: []u16, table_size: usize, alphabet_size_out: *usize) !void {
        var len: u32 = 0;
        while (len < 3 and try br.readBool()) len += 1;
        const shift: i32 = @intCast(try br.readBits(len) + (@as(u32, 1) << @intCast(len)) - 1);
        if (shift > 13) return error.InvalidData;
        const alphabet_size = @as(usize, try readU8(br)) + 3;
        if (alphabet_size > table_size) return error.InvalidData;
        alphabet_size_out.* = alphabet_size;

        // Ranges of symbols that repeat the previous distribution value.
        const Range = struct { start: usize, end: usize };
        var repeat_ranges: std.ArrayList(Range) = .empty;
        defer repeat_ranges.deinit(allocator);

        var omit_log: i32 = -1;
        var omit_pos: ?usize = null;
        var idx: usize = 0;
        while (idx < alphabet_size) {
            dist[idx] = try readLogPrefix(br);
            if (dist[idx] == 13) {
                const repeat_count = @as(usize, try readU8(br)) + 4;
                if (idx + repeat_count > alphabet_size) return error.InvalidData;
                try repeat_ranges.append(allocator, .{ .start = idx, .end = idx + repeat_count });
                idx += repeat_count;
                continue;
            }
            if (@as(i32, dist[idx]) > omit_log) {
                omit_log = dist[idx];
                omit_pos = idx;
            }
            idx += 1;
        }
        const omit = omit_pos orelse return error.InvalidData;
        if (omit + 1 < dist.len and dist[omit + 1] == 13) return error.InvalidData;

        var range_idx: usize = 0;
        var acc: u32 = 0;
        var prev_dist: u16 = 0;
        for (dist, 0..) |*code, i| {
            if (range_idx < repeat_ranges.items.len and repeat_ranges.items[range_idx].start <= i) {
                if (repeat_ranges.items[range_idx].end == i) {
                    range_idx += 1;
                } else {
                    code.* = prev_dist;
                    acc += code.*;
                    if (acc > ANS_TABLE_SIZE) return error.InvalidData;
                    continue;
                }
            }
            if (code.* == 0) {
                prev_dist = 0;
                continue;
            }
            if (i == omit) {
                prev_dist = 0;
                continue;
            }
            if (code.* > 1) {
                const zeros: i32 = @as(i32, code.*) - 1;
                const bitcount: u32 = @intCast(std.math.clamp(shift - @divTrunc(12 - zeros, 2), 0, zeros));
                code.* = @intCast((@as(u32, 1) << @intCast(zeros)) + (try br.readBits(bitcount) << @intCast(zeros - @as(i32, @intCast(bitcount)))));
            }
            prev_dist = code.*;
            acc += code.*;
            if (acc > ANS_TABLE_SIZE) return error.InvalidData;
        }
        dist[omit] = @intCast(ANS_TABLE_SIZE - acc);
    }

    fn readLogPrefix(br: *BitReader) !u16 {
        return switch (try br.readBits(3)) {
            0 => 10,
            1 => blk: {
                for ([_]u16{ 4, 0, 11, 13 }) |value| {
                    if (try br.readBool()) break :blk value;
                }
                break :blk 12;
            },
            2 => 7,
            3 => if (try br.readBool()) 1 else 3,
            4 => 6,
            5 => 8,
            6 => 9,
            7 => if (try br.readBool()) 2 else 5,
            else => unreachable,
        };
    }

    fn buildAliasTable(allocator: std.mem.Allocator, buckets: []Bucket, dist: []const u16, alphabet_size: usize, bucket_size: u16) !void {
        const Working = struct { dist: u16, alias_symbol: u16, alias_offset: u16, alias_cutoff: u16 };
        const work = try allocator.alloc(Working, dist.len);
        defer allocator.free(work);
        for (work, dist, 0..) |*w, d, i| {
            w.* = .{ .dist = d, .alias_symbol = if (i < alphabet_size) @intCast(i) else 0, .alias_offset = 0, .alias_cutoff = d };
        }

        const underfull = try allocator.alloc(usize, dist.len);
        defer allocator.free(underfull);
        const overfull = try allocator.alloc(usize, dist.len);
        defer allocator.free(overfull);
        var num_under: usize = 0;
        var num_over: usize = 0;
        for (work, 0..) |w, i| {
            if (w.dist < bucket_size) {
                underfull[num_under] = i;
                num_under += 1;
            } else if (w.dist > bucket_size) {
                overfull[num_over] = i;
                num_over += 1;
            }
        }
        while (num_over > 0 and num_under > 0) {
            num_over -= 1;
            num_under -= 1;
            const o = overfull[num_over];
            const u = underfull[num_under];
            const by = bucket_size - work[u].alias_cutoff;
            work[o].alias_cutoff -= by;
            work[u].alias_symbol = @intCast(o);
            work[u].alias_offset = work[o].alias_cutoff;
            if (work[o].alias_cutoff < bucket_size) {
                underfull[num_under] = o;
                num_under += 1;
            } else if (work[o].alias_cutoff > bucket_size) {
                overfull[num_over] = o;
                num_over += 1;
            }
        }

        for (buckets, work, 0..) |*bucket, w, i| {
            if (w.alias_cutoff == bucket_size) {
                bucket.* = .{ .alias_symbol = @intCast(i), .alias_cutoff = 0, .dist = w.dist, .alias_offset = 0, .alias_dist_xor = 0 };
            } else {
                bucket.* = .{
                    .alias_symbol = @intCast(w.alias_symbol),
                    .alias_cutoff = @intCast(w.alias_cutoff),
                    .dist = w.dist,
                    .alias_offset = w.alias_offset - w.alias_cutoff,
                    .alias_dist_xor = w.dist ^ work[w.alias_symbol].dist,
                };
            }
        }
    }

    inline fn readSymbol(self: *const AnsHistogram, br: *BitReader, state: *u32) !u32 {
        const idx = state.* & (ANS_TABLE_SIZE - 1);
        const i = idx >> @intCast(self.log_bucket_size);
        const pos = idx & self.bucket_mask;
        const bucket = self.buckets[i];

        const map_to_alias = pos >= bucket.alias_cutoff;
        const symbol: u32 = if (map_to_alias) bucket.alias_symbol else i;
        const offset: u32 = if (map_to_alias) @as(u32, bucket.alias_offset) + pos else pos;
        const dist: u32 = if (map_to_alias) bucket.dist ^ bucket.alias_dist_xor else bucket.dist;

        const next_state = (state.* >> ANS_LOG_TABLE_SIZE) * dist + offset;
        if (next_state < (1 << 16)) {
            state.* = (next_state << 16) | br.peekBits(16);
            try br.consumeBits(16);
        } else {
            state.* = next_state;
        }
        return symbol;
    }
};

//------------------------------------------------------------------------------
// Histograms of a section

const Lz77Config = struct {
    min_symbol: u32,
    min_length: u32,
    length_config: HybridUintConfig,
};

pub const Histograms = struct {
    allocator: std.mem.Allocator,
    lz77: ?Lz77Config,
    /// Context to cluster map, `num_dist` entries (plus one with LZ77).
    clusters: []u8,
    /// One per cluster.
    configs: []HybridUintConfig,
    code: union(enum) {
        prefix: []PrefixCode,
        ans: []AnsHistogram,
    },

    /// Reads the histograms for `num_dist` contexts.
    pub fn read(allocator: std.mem.Allocator, br: *BitReader, num_dist: u32) !Histograms {
        const lz77_enabled = try br.readBool();
        var lz77: ?Lz77Config = null;
        if (lz77_enabled) {
            lz77 = .{
                .min_symbol = try br.readU32(.{ U32.constant(224), U32.constant(512), U32.constant(4096), U32.bitsOffset(8, 15) }),
                .min_length = try br.readU32(.{ U32.constant(3), U32.constant(4), U32.bitsOffset(5, 2), U32.bitsOffset(9, 8) }),
                .length_config = try HybridUintConfig.read(br, 8),
            };
        }
        return readInner(allocator, br, if (lz77_enabled) num_dist + 1 else num_dist, lz77);
    }

    fn readInner(allocator: std.mem.Allocator, br: *BitReader, num_dist: u32, lz77: ?Lz77Config) !Histograms {
        const clusters = try readClusters(allocator, br, num_dist);
        errdefer allocator.free(clusters);
        var num_clusters: usize = 0;
        for (clusters) |c| num_clusters = @max(num_clusters, @as(usize, c) + 1);

        const use_prefix_code = try br.readBool();
        const log_alphabet_size: u32 = if (use_prefix_code) 15 else 5 + try br.readBits(2);

        const configs = try allocator.alloc(HybridUintConfig, num_clusters);
        errdefer allocator.free(configs);
        for (configs) |*config| config.* = try HybridUintConfig.read(br, log_alphabet_size);

        var histograms = Histograms{
            .allocator = allocator,
            .lz77 = lz77,
            .clusters = clusters,
            .configs = configs,
            .code = undefined,
        };

        if (use_prefix_code) {
            const counts = try allocator.alloc(u32, num_clusters);
            defer allocator.free(counts);
            for (counts) |*count| {
                count.* = 1;
                if (try br.readBool()) {
                    const n = try br.readBits(4);
                    count.* = 1 + (@as(u32, 1) << @intCast(n)) + try br.readBits(n);
                    if (count.* > (1 << 15)) return error.InvalidData;
                }
            }
            const codes = try allocator.alloc(PrefixCode, num_clusters);
            var built: usize = 0;
            errdefer {
                for (codes[0..built]) |*code| code.deinit(allocator);
                allocator.free(codes);
            }
            for (codes, counts) |*code, count| {
                code.* = try PrefixCode.read(allocator, br, count);
                built += 1;
            }
            histograms.code = .{ .prefix = codes };
        } else {
            const dists = try allocator.alloc(AnsHistogram, num_clusters);
            var built: usize = 0;
            errdefer {
                for (dists[0..built]) |*dist| dist.deinit(allocator);
                allocator.free(dists);
            }
            for (dists) |*dist| {
                dist.* = try AnsHistogram.read(allocator, br, log_alphabet_size);
                built += 1;
            }
            histograms.code = .{ .ans = dists };
        }
        return histograms;
    }

    pub fn deinit(self: *Histograms) void {
        const allocator = self.allocator;
        switch (self.code) {
            .prefix => |codes| {
                for (codes) |*code| code.deinit(allocator);
                allocator.free(codes);
            },
            .ans => |dists| {
                for (dists) |*dist| dist.deinit(allocator);
                allocator.free(dists);
            },
        }
        allocator.free(self.configs);
        allocator.free(self.clusters);
        self.* = undefined;
    }

    pub fn usesAns(self: *const Histograms) bool {
        return self.code == .ans;
    }

    pub fn numContexts(self: *const Histograms) usize {
        return if (self.lz77 != null) self.clusters.len - 1 else self.clusters.len;
    }

    /// The single symbol a cluster always decodes to, if any.
    pub fn singleSymbol(self: *const Histograms, cluster: u8) ?u32 {
        return switch (self.code) {
            .prefix => |codes| codes[cluster].singleSymbol(),
            .ans => |dists| dists[cluster].single_symbol,
        };
    }

    /// The single token a cluster always decodes to when it needs no extra
    /// bits and LZ77 is disabled.
    pub fn singleToken(self: *const Histograms, cluster: u8) ?u32 {
        if (self.lz77 != null) return null;
        const symbol = self.singleSymbol(cluster) orelse return null;
        return if (symbol < self.configs[cluster].split) symbol else null;
    }

    fn lz77DistanceCluster(self: *const Histograms) u8 {
        return self.clusters[self.clusters.len - 1];
    }
};

/// Reads the context clustering: the cluster index of every context.
pub fn readClusters(allocator: std.mem.Allocator, br: *BitReader, num_dist: u32) Image.ReadError![]u8 {
    const clusters = try allocator.alloc(u8, num_dist);
    errdefer allocator.free(clusters);
    if (num_dist == 1) {
        clusters[0] = 0;
        return clusters;
    }

    const is_simple = try br.readBool();
    if (is_simple) {
        const nbits = try br.readBits(2);
        for (clusters) |*cluster| cluster.* = @intCast(try br.readBits(nbits));
    } else {
        const use_mtf = try br.readBool();
        var histograms = if (num_dist <= 2)
            try readHistogramsNoLz77(allocator, br, 1)
        else
            try Histograms.read(allocator, br, 1);
        defer histograms.deinit();
        var reader = SymbolReader.init(&histograms);
        defer reader.deinit(allocator);
        try reader.begin(br);
        for (clusters) |*cluster| {
            const value = try reader.read(allocator, br, 0);
            if (value > 255) return error.InvalidData;
            cluster.* = @intCast(value);
        }
        try reader.finalize();

        if (use_mtf) {
            var mtf: [256]u8 = undefined;
            for (&mtf, 0..) |*entry, i| entry.* = @intCast(i);
            for (clusters) |*cluster| {
                const idx = cluster.*;
                const value = mtf[idx];
                std.mem.copyBackwards(u8, mtf[1 .. @as(usize, idx) + 1], mtf[0..idx]);
                mtf[0] = value;
                cluster.* = value;
            }
        }
    }

    // Every cluster index up to the maximum must be used.
    var used: [256]bool = @splat(false);
    var max_cluster: usize = 0;
    for (clusters) |cluster| {
        used[cluster] = true;
        max_cluster = @max(max_cluster, cluster);
    }
    for (used[0 .. max_cluster + 1]) |u| {
        if (!u) return error.InvalidData;
    }
    return clusters;
}

fn readHistogramsNoLz77(allocator: std.mem.Allocator, br: *BitReader, num_dist: u32) !Histograms {
    if (try br.readBool()) return error.InvalidData;
    return Histograms.readInner(allocator, br, num_dist, null);
}

//------------------------------------------------------------------------------
// Symbol reader

const Lz77State = struct {
    window: std.ArrayList(u32) = .empty,
    num_to_copy: u32 = 0,
    copy_pos: u32 = 0,
    num_decoded: u32 = 0,
};

/// Decodes integers from one entropy coded stream.
pub const SymbolReader = struct {
    histograms: *const Histograms,
    ans_state: u32 = 0,
    ans_initial: bool = true,
    lz77: Lz77State = .{},

    pub fn init(histograms: *const Histograms) SymbolReader {
        return .{ .histograms = histograms };
    }

    pub fn deinit(self: *SymbolReader, allocator: std.mem.Allocator) void {
        self.lz77.window.deinit(allocator);
        self.* = undefined;
    }

    /// Reads the initial ANS state. Optional: the first read does it too.
    pub fn begin(self: *SymbolReader, br: *BitReader) !void {
        if (self.histograms.usesAns()) {
            self.ans_state = try br.readBits(32);
            self.ans_initial = false;
        }
    }

    /// Checks the final ANS state of the stream.
    pub fn finalize(self: *const SymbolReader) !void {
        if (self.histograms.usesAns() and !self.ans_initial and self.ans_state != ANS_INITIAL_STATE) {
            return error.InvalidData;
        }
    }

    pub inline fn clusterOf(self: *const SymbolReader, ctx: u32) u8 {
        return self.histograms.clusters[ctx];
    }

    inline fn readSymbol(self: *SymbolReader, br: *BitReader, cluster: u8) !u32 {
        switch (self.histograms.code) {
            .prefix => |codes| return codes[cluster].readSymbol(br),
            .ans => |dists| {
                if (self.ans_initial) {
                    self.ans_state = try br.readBits(32);
                    self.ans_initial = false;
                }
                return dists[cluster].readSymbol(br, &self.ans_state);
            },
        }
    }

    /// Reads an integer in context `ctx`.
    pub inline fn read(self: *SymbolReader, allocator: std.mem.Allocator, br: *BitReader, ctx: u32) !u32 {
        return self.readWithMultiplier(allocator, br, ctx, 0);
    }

    /// Reads an integer in context `ctx`, with the LZ77 distance multiplier
    /// used by Modular channels.
    pub inline fn readWithMultiplier(self: *SymbolReader, allocator: std.mem.Allocator, br: *BitReader, ctx: u32, dist_multiplier: u32) !u32 {
        return self.readClustered(allocator, br, self.histograms.clusters[ctx], dist_multiplier);
    }

    /// Reads an integer from cluster `cluster` directly.
    pub inline fn readClustered(self: *SymbolReader, allocator: std.mem.Allocator, br: *BitReader, cluster: u8, dist_multiplier: u32) !u32 {
        if (self.histograms.lz77 != null) {
            return self.readClusteredLz77(allocator, br, cluster, dist_multiplier);
        }
        const token = try self.readSymbol(br, cluster);
        return self.histograms.configs[cluster].readValue(br, token);
    }

    fn readClusteredLz77(self: *SymbolReader, allocator: std.mem.Allocator, br: *BitReader, cluster: u8, dist_multiplier: u32) !u32 {
        const lz77 = self.histograms.lz77.?;
        const state = &self.lz77;
        var value: u32 = undefined;

        if (state.num_to_copy > 0) {
            value = state.window.items[state.copy_pos & LZ77_WINDOW_MASK];
            state.copy_pos += 1;
            state.num_to_copy -= 1;
        } else {
            const token = try self.readSymbol(br, cluster);
            if (token >= lz77.min_symbol) {
                if (state.num_decoded == 0) return error.InvalidData;
                const dist_cluster = self.histograms.lz77DistanceCluster();

                const length = try lz77.length_config.readValue(br, token - lz77.min_symbol);
                state.num_to_copy = std.math.add(u32, length, lz77.min_length) catch return error.InvalidData;

                const dist_token = try self.readSymbol(br, dist_cluster);
                var distance = try self.histograms.configs[dist_cluster].readValue(br, dist_token);
                if (dist_multiplier != 0) {
                    if (distance < special_distances.len) {
                        const special = special_distances[distance];
                        const d = @as(i64, special[0]) + @as(i64, dist_multiplier) * special[1];
                        distance = std.math.lossyCast(u32, d - 1);
                    } else {
                        distance -= special_distances.len;
                    }
                }
                distance = @min(@as(u32, @min(distance, LZ77_WINDOW_MASK)) + 1, state.num_decoded);
                state.copy_pos = state.num_decoded - distance;

                value = state.window.items[state.copy_pos & LZ77_WINDOW_MASK];
                state.copy_pos += 1;
                state.num_to_copy -= 1;
            } else {
                value = try self.histograms.configs[cluster].readValue(br, token);
            }
        }

        const offset = state.num_decoded & LZ77_WINDOW_MASK;
        if (state.window.items.len <= offset) {
            try state.window.append(allocator, value);
        } else {
            state.window.items[offset] = value;
        }
        state.num_decoded +%= 1;
        return value;
    }

    /// RLE parameters when the stream is an LZ77 run-length stream whose
    /// distance is always 1 (libjxl's fast lossless mode).
    pub fn rleMode(self: *const SymbolReader) ?RleMode {
        const lz77 = self.histograms.lz77 orelse return null;
        const dist_cluster = self.histograms.lz77DistanceCluster();
        const symbol = self.histograms.singleSymbol(dist_cluster) orelse return null;
        if (symbol != 1 or self.histograms.configs[dist_cluster].split_exponent != 0) return null;
        return .{ .min_symbol = lz77.min_symbol, .min_length = lz77.min_length, .length_config = lz77.length_config };
    }

    /// Reads a token in RLE mode: a value, or a repeat count of the previous value.
    pub inline fn readRle(self: *SymbolReader, br: *BitReader, cluster: u8, mode: RleMode) !RleToken {
        const token = try self.readSymbol(br, cluster);
        if (token >= mode.min_symbol) {
            const length = try mode.length_config.readValue(br, token - mode.min_symbol);
            return .{ .repeat = std.math.add(u32, length, mode.min_length) catch return error.InvalidData };
        }
        return .{ .value = try self.histograms.configs[cluster].readValue(br, token) };
    }
};

pub const RleMode = struct {
    min_symbol: u32,
    min_length: u32,
    length_config: HybridUintConfig,
};

pub const RleToken = union(enum) {
    value: u32,
    repeat: u32,
};

/// Special LZ77 distances of Modular channels: (offset, row distance) pairs.
const special_distances = [120][2]i8{
    .{ 0, 1 },  .{ 1, 0 },  .{ 1, 1 },  .{ -1, 1 }, .{ 0, 2 },  .{ 2, 0 },  .{ 1, 2 },  .{ -1, 2 }, .{ 2, 1 },  .{ -2, 1 },
    .{ 2, 2 },  .{ -2, 2 }, .{ 0, 3 },  .{ 3, 0 },  .{ 1, 3 },  .{ -1, 3 }, .{ 3, 1 },  .{ -3, 1 }, .{ 2, 3 },  .{ -2, 3 },
    .{ 3, 2 },  .{ -3, 2 }, .{ 0, 4 },  .{ 4, 0 },  .{ 1, 4 },  .{ -1, 4 }, .{ 4, 1 },  .{ -4, 1 }, .{ 3, 3 },  .{ -3, 3 },
    .{ 2, 4 },  .{ -2, 4 }, .{ 4, 2 },  .{ -4, 2 }, .{ 0, 5 },  .{ 3, 4 },  .{ -3, 4 }, .{ 4, 3 },  .{ -4, 3 }, .{ 5, 0 },
    .{ 1, 5 },  .{ -1, 5 }, .{ 5, 1 },  .{ -5, 1 }, .{ 2, 5 },  .{ -2, 5 }, .{ 5, 2 },  .{ -5, 2 }, .{ 4, 4 },  .{ -4, 4 },
    .{ 3, 5 },  .{ -3, 5 }, .{ 5, 3 },  .{ -5, 3 }, .{ 0, 6 },  .{ 6, 0 },  .{ 1, 6 },  .{ -1, 6 }, .{ 6, 1 },  .{ -6, 1 },
    .{ 2, 6 },  .{ -2, 6 }, .{ 6, 2 },  .{ -6, 2 }, .{ 4, 5 },  .{ -4, 5 }, .{ 5, 4 },  .{ -5, 4 }, .{ 3, 6 },  .{ -3, 6 },
    .{ 6, 3 },  .{ -6, 3 }, .{ 0, 7 },  .{ 7, 0 },  .{ 1, 7 },  .{ -1, 7 }, .{ 5, 5 },  .{ -5, 5 }, .{ 7, 1 },  .{ -7, 1 },
    .{ 4, 6 },  .{ -4, 6 }, .{ 6, 4 },  .{ -6, 4 }, .{ 2, 7 },  .{ -2, 7 }, .{ 7, 2 },  .{ -7, 2 }, .{ 3, 7 },  .{ -3, 7 },
    .{ 7, 3 },  .{ -7, 3 }, .{ 5, 6 },  .{ -5, 6 }, .{ 6, 5 },  .{ -6, 5 }, .{ 8, 0 },  .{ 4, 7 },  .{ -4, 7 }, .{ 7, 4 },
    .{ -7, 4 }, .{ 8, 1 },  .{ 8, 2 },  .{ 6, 6 },  .{ -6, 6 }, .{ 8, 3 },  .{ 5, 7 },  .{ -5, 7 }, .{ 7, 5 },  .{ -7, 5 },
    .{ 8, 4 },  .{ 6, 7 },  .{ -6, 7 }, .{ 7, 6 },  .{ -7, 6 }, .{ 8, 5 },  .{ 7, 7 },  .{ -7, 7 }, .{ 8, 6 },  .{ 8, 7 },
};

//------------------------------------------------------------------------------
// Permutations

/// Reads a permutation of `size` elements whose first `skip` elements are
/// fixed, encoded as Lehmer code.
pub fn readPermutation(allocator: std.mem.Allocator, br: *BitReader, reader: *SymbolReader, size: u32, skip: u32) ![]u32 {
    const end = try reader.read(allocator, br, permutationContext(size));
    if (end > size - skip) return error.InvalidData;

    const lehmer = try allocator.alloc(u32, end);
    defer allocator.free(lehmer);
    var prev: u32 = 0;
    for (lehmer, 0..) |*value, idx| {
        value.* = try reader.read(allocator, br, permutationContext(prev));
        if (value.* >= size - skip - @as(u32, @intCast(idx))) return error.InvalidData;
        prev = value.*;
    }

    const permutation = try allocator.alloc(u32, size);
    errdefer allocator.free(permutation);
    for (permutation[0..skip], 0..) |*p, i| p.* = @intCast(i);

    // Remaining elements in order; each Lehmer value removes one of them.
    const temp = try allocator.alloc(u32, size - skip);
    defer allocator.free(temp);
    for (temp, 0..) |*t, i| t.* = @intCast(skip + i);
    var temp_len: usize = temp.len;
    for (lehmer, 0..) |value, i| {
        permutation[skip + i] = temp[value];
        std.mem.copyForwards(u32, temp[value .. temp_len - 1], temp[value + 1 .. temp_len]);
        temp_len -= 1;
    }
    @memcpy(permutation[skip + lehmer.len ..], temp[0..temp_len]);
    return permutation;
}

fn permutationContext(x: u32) u32 {
    return @min(ceilLog2Plus1(x), 7);
}

//------------------------------------------------------------------------------
// Tests

test "ceilLog2Plus1" {
    try std.testing.expectEqual(@as(u32, 0), ceilLog2Plus1(0));
    try std.testing.expectEqual(@as(u32, 1), ceilLog2Plus1(1));
    try std.testing.expectEqual(@as(u32, 2), ceilLog2Plus1(2));
    try std.testing.expectEqual(@as(u32, 2), ceilLog2Plus1(3));
    try std.testing.expectEqual(@as(u32, 3), ceilLog2Plus1(4));
    try std.testing.expectEqual(@as(u32, 4), ceilLog2Plus1(15));
    try std.testing.expectEqual(@as(u32, 5), ceilLog2Plus1(16));
}

test "prefix code from code lengths" {
    // Symbols 0..3 with lengths 1, 2, 3, 3: codes 0, 10, 110, 111 (MSB first),
    // read LSB first from the stream.
    var code = try PrefixCode.initCodeLengths(std.testing.allocator, &[_]u8{ 1, 2, 3, 3 });
    defer code.deinit(std.testing.allocator);
    // Stream: sym0 (0), sym1 (10), sym2 (110), sym3 (111), sym0 (0), first
    // code bit first: bits 0,1,0,1,1,0,1,1,1,0.
    const data = [_]u8{ 0b1101_1010, 0b0000_0001 };
    var br = BitReader.init(&data);
    try std.testing.expectEqual(@as(u32, 0), try code.readSymbol(&br));
    try std.testing.expectEqual(@as(u32, 1), try code.readSymbol(&br));
    try std.testing.expectEqual(@as(u32, 2), try code.readSymbol(&br));
    try std.testing.expectEqual(@as(u32, 3), try code.readSymbol(&br));
    try std.testing.expectEqual(@as(u32, 0), try code.readSymbol(&br));
    try std.testing.expectEqual(@as(usize, 10), br.bitPosition());
}

test "prefix code with a nested second level table" {
    // Lengths 1..12 plus two symbols of length 12: a Kraft-complete code with
    // codes longer than the 10-bit top level.
    const lengths = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 12 };
    var code = try PrefixCode.initCodeLengths(std.testing.allocator, &lengths);
    defer code.deinit(std.testing.allocator);
    // Symbol 12 has the all-ones code of length 12, symbol 0 the code "0".
    const data = [_]u8{ 0xff, 0x0f, 0 };
    var br = BitReader.init(&data);
    try std.testing.expectEqual(@as(u32, 12), try code.readSymbol(&br));
    try std.testing.expectEqual(@as(u32, 0), try code.readSymbol(&br));
    try std.testing.expectEqual(@as(usize, 13), br.bitPosition());
}

test "hybrid uint expansion" {
    // split_exponent 4, msb 1, lsb 1: token 16 -> n = 2 + 0 = 2 extra bits.
    const config = HybridUintConfig{ .split_exponent = 4, .split = 16, .msb_in_token = 1, .lsb_in_token = 1 };
    var br = BitReader.init(&[_]u8{0b11});
    try std.testing.expectEqual(@as(u32, 7), try config.readValue(&br, 7));
    // token 16: lsb = 0, msb = 0 with the implicit leading 1 -> 0b10, two
    // extra bits 0b11: value = ((0b10 << 2) | 0b11) << 1 | 0 = 22.
    try std.testing.expectEqual(@as(u32, 22), try config.readValue(&br, 16));
}
