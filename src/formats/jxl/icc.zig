//! Compressed ICC profiles (ISO/IEC 18181-1, Annex F). The profile bytes
//! are entropy coded with a context depending on the previous two bytes,
//! and the decoded stream is a command list that rebuilds the profile from
//! predicted header bytes, a compact tag table and shuffled data.
//!
//! Port of jxl-oxide (crates/jxl-color/src/icc/decode.rs).

const std = @import("std");
const Image = @import("../../Image.zig");
const bit_reader = @import("bit_reader.zig");
const entropy = @import("entropy.zig");

const BitReader = bit_reader.BitReader;

pub const Error = Image.ReadError;

const MAX_ICC_SIZE = 1 << 28;
const NUM_ICC_CONTEXTS = 41;

/// Reads the encoded ICC stream from the codestream and decodes it into a
/// complete ICC profile.
pub fn readProfile(allocator: std.mem.Allocator, br: *BitReader) Error![]u8 {
    const encoded = try readEncoded(allocator, br);
    defer allocator.free(encoded);
    return decodeStream(allocator, encoded);
}

/// Reads the entropy coded bytes of the ICC stream.
pub fn readEncoded(allocator: std.mem.Allocator, br: *BitReader) Error![]u8 {
    const enc_size = try br.readU64();
    if (enc_size > MAX_ICC_SIZE) return Error.InvalidData;

    var histograms = try entropy.Histograms.read(allocator, br, NUM_ICC_CONTEXTS);
    defer histograms.deinit();
    var reader = entropy.SymbolReader.init(&histograms);
    defer reader.deinit(allocator);
    try reader.begin(br);

    const encoded = try allocator.alloc(u8, @intCast(enc_size));
    errdefer allocator.free(encoded);
    var b1: u8 = 0;
    var b2: u8 = 0;
    for (encoded, 0..) |*byte, idx| {
        const sym = try reader.read(allocator, br, context(idx, b1, b2));
        if (sym >= 256) return Error.InvalidData;
        byte.* = @intCast(sym);
        b2 = b1;
        b1 = byte.*;

        // Early validation once the sizes are known.
        if (idx == 17 or (idx + 1 == encoded.len and idx < 17)) {
            var cursor = Cursor{ .data = encoded[0 .. idx + 1] };
            const output_size = try cursor.varint();
            const commands_size = try cursor.varint();
            if (cursor.pos + commands_size > enc_size) return Error.InvalidData;
            if (output_size > MAX_ICC_SIZE) return Error.InvalidData;
            if (output_size + 65536 < enc_size) return Error.InvalidData;
        }
    }
    try reader.finalize();
    return encoded;
}

fn context(idx: usize, b1: u8, b2: u8) u32 {
    if (idx <= 128) return 0;
    const p1: u32 = switch (b1) {
        'a'...'z', 'A'...'Z' => 0,
        '0'...'9', '.', ',' => 1,
        0...1 => 2 + @as(u32, b1),
        2...15 => 4,
        241...254 => 5,
        255 => 6,
        else => 7,
    };
    const p2: u32 = switch (b2) {
        'a'...'z', 'A'...'Z' => 0,
        '0'...'9', '.', ',' => 1,
        0...15 => 2,
        241...255 => 3,
        else => 4,
    };
    return 1 + p1 + 8 * p2;
}

const Cursor = struct {
    data: []const u8,
    pos: usize = 0,

    fn byte(self: *Cursor) ?u8 {
        if (self.pos >= self.data.len) return null;
        const b = self.data[self.pos];
        self.pos += 1;
        return b;
    }

    fn varint(self: *Cursor) Error!u64 {
        var value: u64 = 0;
        var shift: u6 = 0;
        while (shift < 63) : (shift += 7) {
            const b = self.byte() orelse return Error.InvalidData;
            value |= @as(u64, b & 0x7f) << shift;
            if (b & 0x80 == 0) break;
        }
        return value;
    }

    fn take(self: *Cursor, n: usize) Error![]const u8 {
        if (n > self.data.len - self.pos) return Error.InvalidData;
        const out = self.data[self.pos..][0..n];
        self.pos += n;
        return out;
    }
};

fn predictHeader(idx: usize, output_size: u32, header: []const u8) u8 {
    return switch (idx) {
        0...3 => @truncate(output_size >> @intCast(8 * (3 - idx))),
        8 => 4,
        12...23 => "mntrRGB XYZ "[idx - 12],
        36...39 => "acsp"[idx - 36],
        41, 42 => if (header[40] == 'A') 'P' else if (idx == 41 and header[40] == 'M') 'S' else if (idx == 42 and header[40] == 'M') 'F' else if (idx == 42 and header[40] == 'S' and header[41] == 'G') 'I' else if (idx == 42 and header[40] == 'S' and header[41] == 'U') 'N' else 0,
        43 => if (header[40] == 'A') 'L' else if (header[40] == 'M') 'T' else if (header[40] == 'S' and header[41] == 'G') ' ' else if (header[40] == 'S' and header[41] == 'U') 'W' else 0,
        70 => 246,
        71 => 214,
        73 => 1,
        78 => 211,
        79 => 45,
        80...83 => header[4 + idx - 80],
        else => 0,
    };
}

fn shuffle(allocator: std.mem.Allocator, bytes: []const u8, width: usize) Error![]u8 {
    const out = try allocator.alloc(u8, bytes.len);
    if (width == 2) {
        const height = bytes.len / 2;
        const odd = bytes.len % 2;
        for (0..height) |idx| {
            out[2 * idx] = bytes[idx];
            out[2 * idx + 1] = bytes[idx + height + odd];
        }
        if (odd != 0) out[bytes.len - 1] = bytes[height];
    } else {
        const step = bytes.len / 4;
        const wide_count = bytes.len % 4;
        var pos: usize = 0;
        for (0..step) |idx| {
            var base = idx;
            for (0..wide_count) |_| {
                out[pos] = bytes[base];
                pos += 1;
                base += step + 1;
            }
            for (wide_count..4) |_| {
                out[pos] = bytes[base];
                pos += 1;
                base += step;
            }
        }
        for (1..wide_count + 1) |idx| {
            out[pos] = bytes[(step + 1) * idx - 1];
            pos += 1;
        }
    }
    return out;
}

/// Rebuilds the ICC profile from the decoded command stream.
pub fn decodeStream(allocator: std.mem.Allocator, stream: []const u8) Error![]u8 {
    const common_tags = [19][]const u8{
        "rTRC", "rXYZ", "cprt", "wtpt", "bkpt", "rXYZ", "gXYZ", "bXYZ", "kXYZ", "rTRC",
        "gTRC", "bTRC", "kTRC", "chad", "desc", "chrm", "dmnd", "dmdd", "lumi",
    };
    const common_data = [8][]const u8{ "XYZ ", "desc", "text", "mluc", "para", "curv", "sf32", "gbd " };

    var head = Cursor{ .data = stream };
    const output_size = try head.varint();
    const commands_size = try head.varint();
    if (head.pos + commands_size > stream.len) return Error.InvalidData;
    if (output_size > MAX_ICC_SIZE) return Error.InvalidData;

    var commands = Cursor{ .data = stream[head.pos..][0..@intCast(commands_size)] };
    var data = Cursor{ .data = stream[head.pos + @as(usize, @intCast(commands_size)) ..] };
    const header_size: usize = @intCast(@min(output_size, 128));
    const header_data = try data.take(header_size);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, @intCast(output_size));

    for (header_data, 0..) |e, idx| {
        out.appendAssumeCapacity(predictHeader(idx, @intCast(output_size), header_data) +% e);
    }
    if (output_size <= 128) return out.toOwnedSlice(allocator);

    // Tag table.
    const v = try commands.varint();
    if (v > 0) {
        const num_tags = v - 1;
        if ((output_size - 128) / 12 < num_tags) return Error.InvalidData;
        try appendBe32(allocator, &out, @intCast(num_tags));

        var prev_tagstart: u32 = @intCast(num_tags * 12 + 128);
        var prev_tagsize: u32 = 0;
        while (commands.byte()) |command| {
            const tagcode = command & 63;
            const tag: []const u8 = switch (tagcode) {
                0 => break,
                1 => try data.take(4),
                2...20 => common_tags[tagcode - 2],
                else => return Error.InvalidData,
            };
            const tagstart: u32 = if (command & 64 == 0) prev_tagstart + prev_tagsize else @intCast(try commands.varint());
            var tagsize: u32 = prev_tagsize;
            if (command & 128 != 0) {
                tagsize = @intCast(try commands.varint());
            } else if (std.mem.eql(u8, tag, "rXYZ") or std.mem.eql(u8, tag, "gXYZ") or std.mem.eql(u8, tag, "bXYZ") or
                std.mem.eql(u8, tag, "kXYZ") or std.mem.eql(u8, tag, "wtpt") or std.mem.eql(u8, tag, "bkpt") or std.mem.eql(u8, tag, "lumi"))
            {
                tagsize = 20;
            }
            if (@as(u64, tagstart) + tagsize > output_size) return Error.InvalidData;
            prev_tagstart = tagstart;
            prev_tagsize = tagsize;

            try out.appendSlice(allocator, tag);
            try appendBe32(allocator, &out, tagstart);
            try appendBe32(allocator, &out, tagsize);
            if (tagcode == 2) {
                try out.appendSlice(allocator, "gTRC");
                try appendBe32(allocator, &out, tagstart);
                try appendBe32(allocator, &out, tagsize);
                try out.appendSlice(allocator, "bTRC");
                try appendBe32(allocator, &out, tagstart);
                try appendBe32(allocator, &out, tagsize);
            } else if (tagcode == 3) {
                try out.appendSlice(allocator, "gXYZ");
                try appendBe32(allocator, &out, tagstart + tagsize);
                try appendBe32(allocator, &out, tagsize);
                try out.appendSlice(allocator, "bXYZ");
                try appendBe32(allocator, &out, tagstart + tagsize * 2);
                try appendBe32(allocator, &out, tagsize);
            }
        }
    }

    // Main data.
    while (commands.byte()) |command| {
        switch (command) {
            1 => {
                const num: usize = @intCast(try commands.varint());
                try out.appendSlice(allocator, try data.take(num));
            },
            2, 3 => {
                const num: usize = @intCast(try commands.varint());
                const shuffled = try shuffle(allocator, try data.take(num), if (command == 2) 2 else 4);
                defer allocator.free(shuffled);
                try out.appendSlice(allocator, shuffled);
            },
            4 => {
                const flags = commands.byte() orelse return Error.InvalidData;
                const width: usize = (flags & 3) + 1;
                const order = (flags >> 2) & 3;
                if (width == 3 or order == 3) return Error.InvalidData;
                var stride: usize = width;
                if (flags & 16 != 0) {
                    stride = @intCast(try commands.varint());
                    if (stride < width) return Error.InvalidData;
                }
                if (stride *| 4 >= out.items.len) return Error.InvalidData;

                const num: usize = @intCast(try commands.varint());
                const raw = try data.take(num);
                const bytes = if (width == 1) raw else try shuffle(allocator, raw, width);
                defer if (width != 1) allocator.free(bytes);

                var i: usize = 0;
                while (i < num) : (i += width) {
                    var prev: [3]u32 = @splat(0);
                    for (prev[0 .. @as(usize, order) + 1], 0..) |*p, j| {
                        const offset = out.items.len - stride * (j + 1);
                        var be: [4]u8 = @splat(0);
                        @memcpy(be[4 - width ..], out.items[offset..][0..width]);
                        p.* = std.mem.readInt(u32, &be, .big);
                    }
                    const p: u32 = switch (order) {
                        0 => prev[0],
                        1 => 2 *% prev[0] -% prev[1],
                        2 => 3 *% (prev[0] -% prev[1]) +% prev[2],
                        else => unreachable,
                    };
                    for (0..@min(width, num - i)) |j| {
                        const value = @as(u32, bytes[i + j]) +% (p >> @intCast(8 * (width - 1 - j)));
                        try out.append(allocator, @truncate(value));
                    }
                }
            },
            10 => {
                try out.appendSlice(allocator, &[_]u8{ 'X', 'Y', 'Z', ' ', 0, 0, 0, 0 });
                try out.appendSlice(allocator, try data.take(12));
            },
            16...23 => {
                try out.appendSlice(allocator, common_data[command - 16]);
                try out.appendSlice(allocator, &[_]u8{ 0, 0, 0, 0 });
            },
            else => return Error.InvalidData,
        }
    }
    if (out.items.len != output_size) return Error.InvalidData;
    return out.toOwnedSlice(allocator);
}

fn appendBe32(allocator: std.mem.Allocator, out: *std.ArrayList(u8), value: u32) Error!void {
    var be: [4]u8 = undefined;
    std.mem.writeInt(u32, &be, value, .big);
    try out.appendSlice(allocator, &be);
}

test "icc shuffle" {
    const in2 = [_]u8{ 1, 2, 3, 4, 5 };
    const out2 = try shuffle(std.testing.allocator, &in2, 2);
    defer std.testing.allocator.free(out2);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 1, 4, 2, 5, 3 }, out2);

    const in4 = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const out4 = try shuffle(std.testing.allocator, &in4, 4);
    defer std.testing.allocator.free(out4);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 1, 3, 5, 7, 2, 4, 6, 8 }, out4);
}
