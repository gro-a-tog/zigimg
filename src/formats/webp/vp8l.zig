//! VP8L (WebP lossless) bitstream decoder.
//!
//! This is a port of the reference decoder found in libwebp
//! (src/dec/vp8l_dec.c, src/utils/huffman_utils.c and src/dsp/lossless.c),
//! written to produce bit-exact output.
//!
//! Specification: https://developers.google.com/speed/webp/docs/webp_lossless_bitstream_specification

const std = @import("std");
const Image = @import("../../Image.zig");

pub const Error = Image.ReadError;

pub const VP8L_MAGIC_BYTE: u8 = 0x2f;
const VP8L_IMAGE_SIZE_BITS = 14;
const VP8L_VERSION_BITS = 3;

const NUM_LITERAL_CODES = 256;
const NUM_LENGTH_CODES = 24;
const NUM_DISTANCE_CODES = 40;
const NUM_CODE_LENGTH_CODES = 19;
const MAX_ALLOWED_CODE_LENGTH = 15;
const DEFAULT_CODE_LENGTH = 8;
const MAX_CACHE_BITS = 11;
const HUFFMAN_CODES_PER_META_CODE = 5;
const NUM_TRANSFORMS = 4;
const MIN_TRANSFORM_BITS = 2;
const NUM_TRANSFORM_BITS = 3;
const MIN_HUFFMAN_BITS = 2;
const NUM_HUFFMAN_BITS = 3;
const ARGB_BLACK: u32 = 0xff000000;

const HUFFMAN_TABLE_BITS = 8;
const HUFFMAN_TABLE_MASK = (1 << HUFFMAN_TABLE_BITS) - 1;
const LENGTHS_TABLE_BITS = 7;
const LENGTHS_TABLE_MASK = (1 << LENGTHS_TABLE_BITS) - 1;

const CODE_TO_PLANE_CODES = 120;

// Five Huffman codes are used at each meta code:
const GREEN = 0;
const RED = 1;
const BLUE = 2;
const ALPHA = 3;
const DIST = 4;

const alphabet_sizes = [HUFFMAN_CODES_PER_META_CODE]u32{
    NUM_LITERAL_CODES + NUM_LENGTH_CODES,
    NUM_LITERAL_CODES,
    NUM_LITERAL_CODES,
    NUM_LITERAL_CODES,
    NUM_DISTANCE_CODES,
};

const code_length_code_order = [NUM_CODE_LENGTH_CODES]u8{
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
};

const code_length_extra_bits = [3]u8{ 2, 3, 7 };
const code_length_repeat_offsets = [3]u8{ 3, 3, 11 };

const code_to_plane = [CODE_TO_PLANE_CODES]u8{
    0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1a,
    0x26, 0x2a, 0x38, 0x05, 0x37, 0x39, 0x15, 0x1b, 0x36, 0x3a,
    0x25, 0x2b, 0x48, 0x04, 0x47, 0x49, 0x14, 0x1c, 0x35, 0x3b,
    0x46, 0x4a, 0x24, 0x2c, 0x58, 0x45, 0x4b, 0x34, 0x3c, 0x03,
    0x57, 0x59, 0x13, 0x1d, 0x56, 0x5a, 0x23, 0x2d, 0x44, 0x4c,
    0x55, 0x5b, 0x33, 0x3d, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1e,
    0x66, 0x6a, 0x22, 0x2e, 0x54, 0x5c, 0x43, 0x4d, 0x65, 0x6b,
    0x32, 0x3e, 0x78, 0x01, 0x77, 0x79, 0x53, 0x5d, 0x11, 0x1f,
    0x64, 0x6c, 0x42, 0x4e, 0x76, 0x7a, 0x21, 0x2f, 0x75, 0x7b,
    0x31, 0x3f, 0x63, 0x6d, 0x52, 0x5e, 0x00, 0x74, 0x7c, 0x41,
    0x4f, 0x10, 0x20, 0x62, 0x6e, 0x30, 0x73, 0x7d, 0x51, 0x5f,
    0x40, 0x72, 0x7e, 0x61, 0x6f, 0x50, 0x71, 0x7f, 0x60, 0x70,
};

// Memory needed for lookup tables of one Huffman tree group, indexed by the
// color cache bits (0..11). See libwebp's kTableSize for the derivation.
const FIXED_TABLE_SIZE = 630 * 3 + 410;
const table_sizes = [12]u32{
    FIXED_TABLE_SIZE + 654,
    FIXED_TABLE_SIZE + 656,
    FIXED_TABLE_SIZE + 658,
    FIXED_TABLE_SIZE + 662,
    FIXED_TABLE_SIZE + 670,
    FIXED_TABLE_SIZE + 686,
    FIXED_TABLE_SIZE + 718,
    FIXED_TABLE_SIZE + 782,
    FIXED_TABLE_SIZE + 912,
    FIXED_TABLE_SIZE + 1168,
    FIXED_TABLE_SIZE + 1680,
    FIXED_TABLE_SIZE + 2704,
};

//------------------------------------------------------------------------------
// Bit reader (LSB-first, 64-bit window)

pub const BitReader = struct {
    val: u64 = 0,
    buf: []const u8,
    pos: usize = 0,
    bit_pos: u32 = 0,
    eos: bool = false,

    const LBITS = 64;
    const WBITS = 32;
    const MAX_NUM_BIT_READ = 24;

    const bit_mask = blk: {
        var masks: [MAX_NUM_BIT_READ + 1]u32 = undefined;
        for (0..MAX_NUM_BIT_READ + 1) |i| {
            masks[i] = if (i == 0) 0 else (@as(u32, 1) << @intCast(i)) - 1;
        }
        break :blk masks;
    };

    pub fn init(buf: []const u8) BitReader {
        var br = BitReader{ .buf = buf };
        const length = @min(buf.len, @sizeOf(u64));
        var value: u64 = 0;
        for (0..length) |i| {
            value |= @as(u64, buf[i]) << @intCast(8 * i);
        }
        br.val = value;
        br.pos = length;
        return br;
    }

    pub inline fn isEndOfStream(self: *const BitReader) bool {
        return self.eos or (self.pos == self.buf.len and self.bit_pos > LBITS);
    }

    fn setEndOfStream(self: *BitReader) void {
        self.eos = true;
        self.bit_pos = 0; // To avoid undefined behaviour with shifts.
    }

    // If not at EOS, reload up to LBITS byte-by-byte
    fn shiftBytes(self: *BitReader) void {
        while (self.bit_pos >= 8 and self.pos < self.buf.len) {
            self.val >>= 8;
            self.val |= @as(u64, self.buf[self.pos]) << (LBITS - 8);
            self.pos += 1;
            self.bit_pos -= 8;
        }
        if (self.isEndOfStream()) {
            self.setEndOfStream();
        }
    }

    pub inline fn fillBitWindow(self: *BitReader) void {
        if (self.bit_pos >= WBITS) self.doFillBitWindow();
    }

    fn doFillBitWindow(self: *BitReader) void {
        if (self.pos + @sizeOf(u64) < self.buf.len) {
            self.val >>= WBITS;
            self.bit_pos -= WBITS;
            self.val |= @as(u64, std.mem.readInt(u32, self.buf[self.pos..][0..4], .little)) << (LBITS - WBITS);
            self.pos += 4;
            return;
        }
        self.shiftBytes(); // Slow path.
    }

    /// Return the prefetched bits, so they can be looked up.
    pub inline fn prefetchBits(self: *const BitReader) u32 {
        return @truncate(self.val >> @intCast(self.bit_pos & (LBITS - 1)));
    }

    /// Advance the bit position without checking end of stream. Use with care.
    pub inline fn setBitPos(self: *BitReader, val: u32) void {
        self.bit_pos = val;
    }

    /// Read `n_bits` bits (at most 24). Flags `eos` if reading past the end.
    pub fn readBits(self: *BitReader, n_bits: u32) u32 {
        if (!self.eos and n_bits <= MAX_NUM_BIT_READ) {
            const val = self.prefetchBits() & bit_mask[n_bits];
            self.bit_pos += n_bits;
            self.shiftBytes();
            return val;
        } else {
            self.setEndOfStream();
            return 0;
        }
    }
};

//------------------------------------------------------------------------------
// Huffman tables

const HuffmanCode = struct {
    bits: u8, // number of bits used for this symbol
    value: u16, // symbol value or table offset
};

/// Contiguous storage for Huffman lookup tables, grown by segments so that
/// slices handed out stay valid.
const TableStorage = struct {
    segments: std.ArrayList([]HuffmanCode) = .empty,
    used: usize = 0,

    fn init(allocator: std.mem.Allocator, size: usize) Error!TableStorage {
        var storage = TableStorage{};
        errdefer storage.deinit(allocator);
        const root = try allocator.alloc(HuffmanCode, size);
        try storage.segments.append(allocator, root);
        return storage;
    }

    fn deinit(self: *TableStorage, allocator: std.mem.Allocator) void {
        for (self.segments.items) |segment| allocator.free(segment);
        self.segments.deinit(allocator);
        self.* = .{};
    }

    /// Make sure `total_size` entries are available in the current segment,
    /// allocating a new one otherwise.
    fn reserve(self: *TableStorage, allocator: std.mem.Allocator, total_size: usize) Error!void {
        const segment = self.segments.items[self.segments.items.len - 1];
        if (self.used + total_size >= segment.len) {
            const segment_size = @max(total_size, segment.len);
            const next = try allocator.alloc(HuffmanCode, segment_size);
            errdefer allocator.free(next);
            try self.segments.append(allocator, next);
            self.used = 0;
        }
    }

    /// Slice from the current write position to the end of the current segment.
    fn current(self: *TableStorage) []HuffmanCode {
        const segment = self.segments.items[self.segments.items.len - 1];
        return segment[self.used..];
    }
};

/// Huffman table group: the five trees used for one meta code.
const HTreeGroup = struct {
    htrees: [HUFFMAN_CODES_PER_META_CODE][]const HuffmanCode,
    is_trivial_literal: bool = false, // Red, Blue & Alpha trees have a single code
    literal_arb: u32 = 0, // ARGB value with green set to zero, if trivial literal
    is_trivial_code: bool = false, // trivial literal and green has only one code
};

// Returns reverse(reverse(key, len) + 1, len), where reverse(key, len) is the
// bit-wise reversal of the len least significant bits of key.
inline fn getNextKey(key: u32, len: u32) u32 {
    var step: u32 = @as(u32, 1) << @intCast(len - 1);
    while (key & step != 0) {
        step >>= 1;
    }
    return if (step != 0) (key & (step - 1)) + step else key;
}

// Stores code in table[0], table[step], table[2*step], ..., table[end].
// Assumes that end is an integer multiple of step.
inline fn replicateValue(table: []HuffmanCode, step: usize, end: usize, code: HuffmanCode) void {
    std.debug.assert(end % step == 0);
    var e = end;
    while (true) {
        e -= step;
        table[e] = code;
        if (e == 0) break;
    }
}

// Returns the table width of the next 2nd level table. count is the histogram
// of bit lengths for the remaining symbols, len is the code length of the next
// processed symbol
inline fn nextTableBitSize(count: *const [MAX_ALLOWED_CODE_LENGTH + 1]u32, len_in: u32, root_bits: u32) u32 {
    var len = len_in;
    var left: i32 = @as(i32, 1) << @intCast(len - root_bits);
    while (len < MAX_ALLOWED_CODE_LENGTH) {
        left -= @intCast(count[len]);
        if (left <= 0) break;
        len += 1;
        left <<= 1;
    }
    return len - root_bits;
}

/// Builds a Huffman lookup table assuming code lengths are in symbol order.
/// When `root_table` is null only the required table size is computed.
/// Returns the total table size, or 0 in case of an invalid tree.
fn buildHuffmanTable(root_table: ?[]HuffmanCode, root_bits: u32, code_lengths: []const u8, sorted: ?[]u16) usize {
    var table_offset: usize = 0; // next available space in table
    var total_size: usize = @as(usize, 1) << @intCast(root_bits);
    // number of codes of each length:
    var count: [MAX_ALLOWED_CODE_LENGTH + 1]u32 = @splat(0);
    // offsets in sorted table for each length:
    var offset: [MAX_ALLOWED_CODE_LENGTH + 1]u32 = undefined;

    std.debug.assert(code_lengths.len != 0);
    std.debug.assert((root_table != null and sorted != null) or (root_table == null and sorted == null));

    // Build histogram of code lengths.
    for (code_lengths) |len| {
        if (len > MAX_ALLOWED_CODE_LENGTH) return 0;
        count[len] += 1;
    }

    // Error, all code lengths are zeros.
    if (count[0] == code_lengths.len) return 0;

    // Generate offsets into sorted symbol table by code length.
    offset[1] = 0;
    for (1..MAX_ALLOWED_CODE_LENGTH) |len| {
        if (count[len] > (@as(u32, 1) << @intCast(len))) return 0;
        offset[len + 1] = offset[len] + count[len];
    }

    // Sort symbols by length, by symbol order within each length.
    for (code_lengths, 0..) |symbol_code_length, symbol| {
        if (symbol_code_length > 0) {
            if (sorted) |s| {
                if (offset[symbol_code_length] >= code_lengths.len) return 0;
                s[offset[symbol_code_length]] = @intCast(symbol);
            }
            offset[symbol_code_length] += 1;
        }
    }

    // Special case code with only one value.
    if (offset[MAX_ALLOWED_CODE_LENGTH] == 1) {
        if (sorted) |s| {
            const code = HuffmanCode{ .bits = 0, .value = s[0] };
            replicateValue(root_table.?, 1, total_size, code);
        }
        return total_size;
    }

    {
        var step: usize = 2; // step size to replicate values in current table
        var low: u32 = 0xffffffff; // low bits for current root entry
        const mask: u32 = @intCast(total_size - 1); // mask for low bits
        var key: u32 = 0; // reversed prefix code
        var num_nodes: i32 = 1; // number of Huffman tree nodes
        var num_open: i32 = 1; // number of open branches in current tree level
        var table_bits: u32 = root_bits; // key length of current table
        var table_size: usize = @as(usize, 1) << @intCast(table_bits); // size of current table
        var symbol: usize = 0;

        // Fill in root table.
        var len: u32 = 1;
        while (len <= root_bits) : ({
            len += 1;
            step <<= 1;
        }) {
            num_open <<= 1;
            num_nodes += num_open;
            num_open -= @intCast(count[len]);
            if (num_open < 0) return 0;
            const table = root_table orelse continue;
            while (count[len] > 0) : (count[len] -= 1) {
                const code = HuffmanCode{ .bits = @intCast(len), .value = sorted.?[symbol] };
                symbol += 1;
                replicateValue(table[table_offset + key ..], step, table_size, code);
                key = getNextKey(key, len);
            }
        }

        // Fill in 2nd level tables and add pointers to root table.
        len = root_bits + 1;
        step = 2;
        while (len <= MAX_ALLOWED_CODE_LENGTH) : ({
            len += 1;
            step <<= 1;
        }) {
            num_open <<= 1;
            num_nodes += num_open;
            num_open -= @intCast(count[len]);
            if (num_open < 0) return 0;
            while (count[len] > 0) : (count[len] -= 1) {
                if ((key & mask) != low) {
                    if (root_table != null) table_offset += table_size;
                    table_bits = nextTableBitSize(&count, len, root_bits);
                    table_size = @as(usize, 1) << @intCast(table_bits);
                    total_size += table_size;
                    low = key & mask;
                    if (root_table) |table| {
                        table[low].bits = @intCast(table_bits + root_bits);
                        table[low].value = @intCast(table_offset - low);
                    }
                }
                if (root_table) |table| {
                    const code = HuffmanCode{ .bits = @intCast(len - root_bits), .value = sorted.?[symbol] };
                    symbol += 1;
                    replicateValue(table[table_offset + (key >> @intCast(root_bits)) ..], step, table_size, code);
                }
                key = getNextKey(key, len);
            }
        }

        // Check if tree is full.
        if (num_nodes != 2 * @as(i32, @intCast(offset[MAX_ALLOWED_CODE_LENGTH])) - 1) {
            return 0;
        }
    }

    return total_size;
}

/// Builds the table into `storage` (if given) at the current write position.
/// Returns the table size or 0 on invalid tree.
fn buildHuffmanTableInto(allocator: std.mem.Allocator, storage: ?*TableStorage, root_bits: u32, code_lengths: []const u8) Error!usize {
    const total_size = buildHuffmanTable(null, root_bits, code_lengths, null);
    if (total_size == 0) return 0;
    const table_storage = storage orelse return total_size;

    try table_storage.reserve(allocator, total_size);

    var sorted_stack: [512]u16 = undefined;
    if (code_lengths.len <= sorted_stack.len) {
        _ = buildHuffmanTable(table_storage.current(), root_bits, code_lengths, sorted_stack[0..code_lengths.len]);
    } else {
        const sorted = try allocator.alloc(u16, code_lengths.len);
        defer allocator.free(sorted);
        _ = buildHuffmanTable(table_storage.current(), root_bits, code_lengths, sorted);
    }
    return total_size;
}

//------------------------------------------------------------------------------
// Decoder

pub const TransformType = enum(u2) {
    predictor = 0,
    cross_color = 1,
    subtract_green = 2,
    color_indexing = 3,
};

const Transform = struct {
    type: TransformType,
    bits: u5 = 0, // subsampling bits defining transform window
    xsize: u32, // transform window X index
    ysize: u32, // transform window Y index
    data: ?[]u32 = null, // transform data
};

const Metadata = struct {
    color_cache_size: u32 = 0,
    color_cache: ?[]u32 = null,
    color_cache_shift: u5 = 0,

    huffman_mask: u32 = 0,
    huffman_subsample_bits: u5 = 0,
    huffman_xsize: u32 = 0,
    huffman_image: ?[]u32 = null,
    htree_groups: []HTreeGroup = &.{},
    tables: ?TableStorage = null,

    fn clear(self: *Metadata, allocator: std.mem.Allocator) void {
        if (self.huffman_image) |image| allocator.free(image);
        if (self.tables) |*tables| tables.deinit(allocator);
        if (self.htree_groups.len > 0) allocator.free(self.htree_groups);
        if (self.color_cache) |cache| allocator.free(cache);
        self.* = .{};
    }
};

const Decoder = struct {
    allocator: std.mem.Allocator,
    br: BitReader,
    width: u32 = 0,
    height: u32 = 0,
    hdr: Metadata = .{},
    transforms: [NUM_TRANSFORMS]Transform = undefined,
    next_transform: u8 = 0,
    transforms_seen: u4 = 0,

    fn deinit(self: *Decoder) void {
        self.hdr.clear(self.allocator);
        for (self.transforms[0..self.next_transform]) |*transform| {
            if (transform.data) |data| self.allocator.free(data);
            transform.data = null;
        }
        self.next_transform = 0;
        self.transforms_seen = 0;
    }

    fn readHuffmanCodeLengths(self: *Decoder, code_length_code_lengths: []const u8, num_symbols: usize, code_lengths: []u8) Error!void {
        const br = &self.br;
        var tables: [1 << LENGTHS_TABLE_BITS]HuffmanCode = undefined;
        var sorted: [NUM_CODE_LENGTH_CODES]u16 = undefined;

        if (buildHuffmanTable(&tables, LENGTHS_TABLE_BITS, code_length_code_lengths, &sorted) == 0) {
            return Error.InvalidData;
        }

        var max_symbol: usize = undefined;
        if (br.readBits(1) != 0) { // use length
            const length_nbits = 2 + 2 * br.readBits(3);
            max_symbol = 2 + br.readBits(length_nbits);
            if (max_symbol > num_symbols) {
                return Error.InvalidData;
            }
        } else {
            max_symbol = num_symbols;
        }

        var symbol: usize = 0;
        var prev_code_len: u8 = DEFAULT_CODE_LENGTH;
        while (symbol < num_symbols) {
            if (max_symbol == 0) break;
            max_symbol -= 1;
            br.fillBitWindow();
            const p = &tables[br.prefetchBits() & LENGTHS_TABLE_MASK];
            br.setBitPos(br.bit_pos + p.bits);
            const code_len: u8 = @intCast(p.value);
            if (code_len < 16) {
                code_lengths[symbol] = code_len;
                symbol += 1;
                if (code_len != 0) prev_code_len = code_len;
            } else {
                const use_prev = (code_len == 16);
                const slot = code_len - 16;
                const extra_bits = code_length_extra_bits[slot];
                const repeat_offset = code_length_repeat_offsets[slot];
                var repeat: usize = br.readBits(extra_bits) + repeat_offset;
                if (symbol + repeat > num_symbols) {
                    return Error.InvalidData;
                }
                const length: u8 = if (use_prev) prev_code_len else 0;
                while (repeat > 0) : (repeat -= 1) {
                    code_lengths[symbol] = length;
                    symbol += 1;
                }
            }
        }
    }

    /// Reads one Huffman code of `alphabet_size` symbols and builds its lookup
    /// table into `table` (if given). `code_lengths` is a pre-allocated scratch
    /// buffer. Returns the table size.
    fn readHuffmanCode(self: *Decoder, alphabet_size: usize, code_lengths: []u8, table: ?*TableStorage) Error!usize {
        const br = &self.br;
        const simple_code = br.readBits(1) != 0;

        @memset(code_lengths[0..alphabet_size], 0);

        if (simple_code) { // Read symbols, codes & code lengths directly.
            const num_symbols = br.readBits(1) + 1;
            const first_symbol_len_code = br.readBits(1);
            // The first code is either 1 bit or 8 bit code.
            var symbol = br.readBits(if (first_symbol_len_code == 0) 1 else 8);
            if (symbol >= alphabet_size) return Error.InvalidData;
            code_lengths[symbol] = 1;
            // The second code (if present), is always 8 bits long.
            if (num_symbols == 2) {
                symbol = br.readBits(8);
                if (symbol >= alphabet_size) return Error.InvalidData;
                code_lengths[symbol] = 1;
            }
        } else { // Decode Huffman-coded code lengths.
            var code_length_code_lengths: [NUM_CODE_LENGTH_CODES]u8 = @splat(0);
            const num_codes = br.readBits(4) + 4;
            std.debug.assert(num_codes <= NUM_CODE_LENGTH_CODES);

            for (0..num_codes) |i| {
                code_length_code_lengths[code_length_code_order[i]] = @intCast(br.readBits(3));
            }
            try self.readHuffmanCodeLengths(&code_length_code_lengths, alphabet_size, code_lengths);
        }

        if (br.eos) return Error.InvalidData;
        const size = try buildHuffmanTableInto(self.allocator, table, HUFFMAN_TABLE_BITS, code_lengths[0..alphabet_size]);
        if (size == 0) {
            return Error.InvalidData;
        }
        return size;
    }

    fn readHuffmanCodes(self: *Decoder, xsize: u32, ysize: u32, color_cache_bits: u32, allow_recursion: bool) Error!void {
        const allocator = self.allocator;
        const br = &self.br;
        const hdr = &self.hdr;
        var huffman_image: ?[]u32 = null;
        errdefer if (huffman_image) |image| allocator.free(image);
        var num_htree_groups: usize = 1;
        var num_htree_groups_max: usize = 1;
        var mapping: ?[]i32 = null;
        defer if (mapping) |m| allocator.free(m);

        if (allow_recursion and br.readBits(1) != 0) {
            // use meta Huffman codes.
            const huffman_precision: u5 = @intCast(MIN_HUFFMAN_BITS + br.readBits(NUM_HUFFMAN_BITS));
            const huffman_xsize = subSampleSize(xsize, huffman_precision);
            const huffman_ysize = subSampleSize(ysize, huffman_precision);
            const huffman_pixs = @as(usize, huffman_xsize) * huffman_ysize;
            const image = try self.decodeImageStream(huffman_xsize, huffman_ysize, false);
            huffman_image = image;
            hdr.huffman_subsample_bits = huffman_precision;
            for (image[0..huffman_pixs]) |*pixel| {
                // The huffman data is stored in red and green bytes.
                const group = (pixel.* >> 8) & 0xffff;
                pixel.* = group;
                if (group >= num_htree_groups_max) {
                    num_htree_groups_max = group + 1;
                }
            }
            // Check the validity of num_htree_groups_max. If it seems too big, use a
            // smaller value for later. This will prevent big memory allocations to end
            // up with a bad bitstream anyway.
            if (num_htree_groups_max > 1000 or num_htree_groups_max > @as(usize, xsize) * ysize) {
                // Create a mapping from the used indices to the minimal set of used
                // values [0, num_htree_groups)
                const m = try allocator.alloc(i32, num_htree_groups_max);
                mapping = m;
                // -1 means a value is unmapped, and therefore unused in the Huffman image.
                @memset(m, -1);
                num_htree_groups = 0;
                for (image[0..huffman_pixs]) |*pixel| {
                    // Get the current mapping for the group and remap the Huffman image.
                    const mapped_group = &m[pixel.*];
                    if (mapped_group.* == -1) {
                        mapped_group.* = @intCast(num_htree_groups);
                        num_htree_groups += 1;
                    }
                    pixel.* = @intCast(mapped_group.*);
                }
            } else {
                num_htree_groups = num_htree_groups_max;
            }
        }

        if (br.eos) return Error.InvalidData;

        try self.readHuffmanCodesHelper(color_cache_bits, num_htree_groups, num_htree_groups_max, mapping);

        // All OK. Finalize pointers.
        hdr.huffman_image = huffman_image;
        huffman_image = null;
    }

    fn readHuffmanCodesHelper(self: *Decoder, color_cache_bits: u32, num_htree_groups: usize, num_htree_groups_max: usize, mapping: ?[]const i32) Error!void {
        const allocator = self.allocator;
        const hdr = &self.hdr;
        const max_alphabet_size: usize = alphabet_sizes[0] + (if (color_cache_bits > 0) @as(usize, 1) << @intCast(color_cache_bits) else 0);
        const table_size = table_sizes[color_cache_bits];

        if ((mapping == null and num_htree_groups != num_htree_groups_max) or num_htree_groups > num_htree_groups_max) {
            return Error.InvalidData;
        }

        const code_lengths = try allocator.alloc(u8, max_alphabet_size);
        defer allocator.free(code_lengths);

        std.debug.assert(hdr.tables == null);
        std.debug.assert(hdr.htree_groups.len == 0);
        hdr.tables = try TableStorage.init(allocator, num_htree_groups * table_size);
        hdr.htree_groups = try allocator.alloc(HTreeGroup, num_htree_groups);
        const tables = &hdr.tables.?;

        for (0..num_htree_groups_max) |i| {
            // If the index "i" is unused in the Huffman image, just make sure the
            // coefficients are valid but do not store them.
            if (mapping != null and mapping.?[i] == -1) {
                for (0..HUFFMAN_CODES_PER_META_CODE) |j| {
                    var alphabet_size: usize = alphabet_sizes[j];
                    if (j == 0 and color_cache_bits > 0) {
                        alphabet_size += @as(usize, 1) << @intCast(color_cache_bits);
                    }
                    // Passing in null so that nothing gets filled.
                    _ = try self.readHuffmanCode(alphabet_size, code_lengths, null);
                }
            } else {
                const group_index: usize = if (mapping) |m| @intCast(m[i]) else i;
                const htree_group = &hdr.htree_groups[group_index];
                htree_group.* = .{ .htrees = undefined };
                var total_size: usize = 0;
                var is_trivial_literal = true;
                for (0..HUFFMAN_CODES_PER_META_CODE) |j| {
                    var alphabet_size: usize = alphabet_sizes[j];
                    if (j == 0 and color_cache_bits > 0) {
                        alphabet_size += @as(usize, 1) << @intCast(color_cache_bits);
                    }
                    const size = try self.readHuffmanCode(alphabet_size, code_lengths, tables);
                    htree_group.htrees[j] = tables.current();
                    if (is_trivial_literal and (j == RED or j == BLUE or j == ALPHA)) {
                        is_trivial_literal = (htree_group.htrees[j][0].bits == 0);
                    }
                    total_size += htree_group.htrees[j][0].bits;
                    tables.used += size;
                }
                htree_group.is_trivial_literal = is_trivial_literal;
                htree_group.is_trivial_code = false;
                if (is_trivial_literal) {
                    const red: u32 = htree_group.htrees[RED][0].value;
                    const blue: u32 = htree_group.htrees[BLUE][0].value;
                    const alpha: u32 = htree_group.htrees[ALPHA][0].value;
                    htree_group.literal_arb = (alpha << 24) | (red << 16) | blue;
                    if (total_size == 0 and htree_group.htrees[GREEN][0].value < NUM_LITERAL_CODES) {
                        htree_group.is_trivial_code = true;
                        htree_group.literal_arb |= @as(u32, htree_group.htrees[GREEN][0].value) << 8;
                    }
                }
            }
        }
    }

    inline fn getHtreeGroupForPos(self: *const Decoder, x: usize, y: usize) *const HTreeGroup {
        const hdr = &self.hdr;
        const meta_index: usize = if (hdr.huffman_subsample_bits == 0)
            0
        else
            hdr.huffman_image.?[hdr.huffman_xsize * (y >> hdr.huffman_subsample_bits) + (x >> hdr.huffman_subsample_bits)];
        return &hdr.htree_groups[meta_index];
    }

    fn decodeImageData(self: *Decoder, data: []u32, width: usize, height: usize) Error!void {
        const br = &self.br;
        const hdr = &self.hdr;
        var src: usize = 0;
        var last_cached: usize = 0;
        const src_end = width * height;
        const len_code_limit: u32 = NUM_LITERAL_CODES + NUM_LENGTH_CODES;
        const color_cache_limit: u32 = len_code_limit + hdr.color_cache_size;
        const color_cache = hdr.color_cache;
        const color_cache_shift = hdr.color_cache_shift;
        const mask = hdr.huffman_mask;
        var col: usize = 0;
        var row: usize = 0;
        var htree_group: *const HTreeGroup = if (src < src_end) self.getHtreeGroupForPos(col, row) else undefined;

        while (src < src_end) {
            var code: u32 = undefined;
            // Only update when changing tile.
            if ((col & mask) == 0) {
                htree_group = self.getHtreeGroupForPos(col, row);
            }
            var advance_by_one = false;
            if (htree_group.is_trivial_code) {
                data[src] = htree_group.literal_arb;
                advance_by_one = true;
            } else {
                br.fillBitWindow();
                code = readSymbol(htree_group.htrees[GREEN], br);
                if (br.isEndOfStream()) break;
                if (code < NUM_LITERAL_CODES) { // Literal
                    if (htree_group.is_trivial_literal) {
                        data[src] = htree_group.literal_arb | (code << 8);
                    } else {
                        const red = readSymbol(htree_group.htrees[RED], br);
                        br.fillBitWindow();
                        const blue = readSymbol(htree_group.htrees[BLUE], br);
                        const alpha = readSymbol(htree_group.htrees[ALPHA], br);
                        if (br.isEndOfStream()) break;
                        data[src] = (alpha << 24) | (red << 16) | (code << 8) | blue;
                    }
                    advance_by_one = true;
                } else if (code < len_code_limit) { // Backward reference
                    const length_sym = code - NUM_LITERAL_CODES;
                    const length: usize = getCopyLength(length_sym, br);
                    const dist_symbol = readSymbol(htree_group.htrees[DIST], br);
                    br.fillBitWindow();
                    const dist_code = getCopyDistance(dist_symbol, br);
                    const dist: usize = planeCodeToDistance(width, dist_code);

                    if (br.isEndOfStream()) break;
                    if (src < dist or src_end - src < length) {
                        return Error.InvalidData;
                    }
                    copyBlock32b(data, src, dist, length);
                    src += length;
                    col += length;
                    while (col >= width) {
                        col -= width;
                        row += 1;
                    }
                    if (col & mask != 0) htree_group = self.getHtreeGroupForPos(col, row);
                    if (color_cache) |cache| {
                        while (last_cached < src) : (last_cached += 1) {
                            colorCacheInsert(cache, color_cache_shift, data[last_cached]);
                        }
                    }
                } else if (code < color_cache_limit) { // Color cache
                    const key = code - len_code_limit;
                    const cache = color_cache orelse return Error.InvalidData;
                    while (last_cached < src) : (last_cached += 1) {
                        colorCacheInsert(cache, color_cache_shift, data[last_cached]);
                    }
                    data[src] = cache[key];
                    advance_by_one = true;
                } else { // Not reached
                    return Error.InvalidData;
                }
            }

            if (advance_by_one) {
                src += 1;
                col += 1;
                if (col >= width) {
                    col = 0;
                    row += 1;
                    if (color_cache) |cache| {
                        while (last_cached < src) : (last_cached += 1) {
                            colorCacheInsert(cache, color_cache_shift, data[last_cached]);
                        }
                    }
                }
            }
        }

        br.eos = br.isEndOfStream();
        if (br.eos) {
            // if we are past the end of buffer (eos=1), then this is a real bitstream error.
            return Error.InvalidData;
        }
    }

    fn readTransform(self: *Decoder, xsize: *u32, ysize: u32) Error!void {
        const br = &self.br;
        const transform_type: TransformType = @fromBackingInt(@intCast(br.readBits(2)));

        // Each transform type can only be present once in the stream.
        const type_bit = @as(u4, 1) << @backingInt(transform_type);
        if (self.transforms_seen & type_bit != 0) {
            return Error.InvalidData; // Already there, let's not accept the second same transform.
        }
        self.transforms_seen |= type_bit;

        if (self.next_transform >= NUM_TRANSFORMS) return Error.InvalidData;
        const transform = &self.transforms[self.next_transform];
        transform.* = .{
            .type = transform_type,
            .xsize = xsize.*,
            .ysize = ysize,
        };
        self.next_transform += 1;

        switch (transform_type) {
            .predictor, .cross_color => {
                transform.bits = @intCast(MIN_TRANSFORM_BITS + br.readBits(NUM_TRANSFORM_BITS));
                transform.data = try self.decodeImageStream(
                    subSampleSize(transform.xsize, transform.bits),
                    subSampleSize(transform.ysize, transform.bits),
                    false,
                );
            },
            .color_indexing => {
                const num_colors = br.readBits(8) + 1;
                const bits: u5 = if (num_colors > 16) 0 else if (num_colors > 4) 1 else if (num_colors > 2) 2 else 3;
                xsize.* = subSampleSize(transform.xsize, bits);
                transform.bits = bits;
                const color_map = try self.decodeImageStream(num_colors, 1, false);
                transform.data = color_map;
                try self.expandColorMap(num_colors, transform);
            },
            .subtract_green => {},
        }
    }

    // For security reason, we need to remap the color map to span
    // the total possible bundled values, and not just the num_colors.
    fn expandColorMap(self: *Decoder, num_colors: u32, transform: *Transform) Error!void {
        const final_num_colors = @as(usize, 1) << @intCast(@as(u32, 8) >> transform.bits);
        const new_color_map = try self.allocator.alloc(u32, final_num_colors);
        const data = transform.data.?;
        new_color_map[0] = data[0];
        var i: usize = 1;
        while (i < num_colors) : (i += 1) {
            new_color_map[i] = addPixels(data[i], new_color_map[i - 1]);
        }
        while (i < final_num_colors) : (i += 1) {
            new_color_map[i] = 0; // black tail.
        }
        self.allocator.free(data);
        transform.data = new_color_map;
    }

    fn updateDecoder(self: *Decoder, width: u32, height: u32) void {
        const hdr = &self.hdr;
        const num_bits = hdr.huffman_subsample_bits;
        self.width = width;
        self.height = height;
        hdr.huffman_xsize = subSampleSize(width, num_bits);
        hdr.huffman_mask = if (num_bits == 0) ~@as(u32, 0) else (@as(u32, 1) << num_bits) - 1;
    }

    /// Decodes an image stream. For the level-0 stream (the main image), the
    /// metadata is left in `self.hdr` and null is returned: the caller must
    /// then call `decodeImageData`. For sub-streams (transform data, meta
    /// Huffman image), the decoded pixels are returned and the metadata cleared.
    fn decodeImageStream(self: *Decoder, xsize: u32, ysize: u32, is_level0: bool) Error!(if (true) []u32 else void) {
        const allocator = self.allocator;
        const br = &self.br;
        const hdr = &self.hdr;
        var transform_xsize = xsize;
        const transform_ysize = ysize;
        var color_cache_bits: u32 = 0;

        // Read the transforms (may recurse).
        if (is_level0) {
            while (br.readBits(1) != 0) {
                try self.readTransform(&transform_xsize, transform_ysize);
            }
        }

        // Color cache
        if (br.readBits(1) != 0) {
            color_cache_bits = br.readBits(4);
            if (!(color_cache_bits >= 1 and color_cache_bits <= MAX_CACHE_BITS)) {
                return Error.InvalidData;
            }
        }

        // Read the Huffman codes (may recurse).
        try self.readHuffmanCodes(transform_xsize, transform_ysize, color_cache_bits, is_level0);

        // Finish setting up the color-cache
        if (color_cache_bits > 0) {
            hdr.color_cache_size = @as(u32, 1) << @intCast(color_cache_bits);
            const cache = try allocator.alloc(u32, hdr.color_cache_size);
            @memset(cache, 0);
            hdr.color_cache = cache;
            hdr.color_cache_shift = @intCast(32 - color_cache_bits);
        } else {
            hdr.color_cache_size = 0;
        }
        self.updateDecoder(transform_xsize, transform_ysize);

        if (is_level0) { // level 0 complete
            return &.{};
        }

        const total_size = @as(usize, transform_xsize) * transform_ysize;
        const data = try allocator.alloc(u32, total_size);
        errdefer allocator.free(data);

        // Use the Huffman trees to decode the LZ77 encoded data.
        try self.decodeImageData(data, transform_xsize, transform_ysize);
        if (br.eos) return Error.InvalidData;

        hdr.clear(allocator); // Clean up temporary data behind.
        return data;
    }

    /// Applies the inverse transforms (in reverse order of appearance) to the
    /// decoded `pixels` (of size `self.width * height`), returning the final
    /// image of `final_width * height` pixels. Takes ownership of `pixels`.
    fn applyInverseTransforms(self: *Decoder, pixels: []u32, final_width: u32, height: u32) Error![]u32 {
        const allocator = self.allocator;
        var current = pixels;
        var current_width: usize = self.width;
        var n = self.next_transform;
        while (n > 0) {
            n -= 1;
            const transform = &self.transforms[n];
            switch (transform.type) {
                .subtract_green => addGreenToBlueAndRed(current),
                .predictor => predictorInverseTransform(transform, current),
                .cross_color => colorSpaceInverseTransform(transform, current),
                .color_indexing => {
                    if (transform.bits > 0) {
                        const expanded = try allocator.alloc(u32, @as(usize, transform.xsize) * transform.ysize);
                        colorIndexInverseTransform(transform, current, expanded);
                        allocator.free(current);
                        current = expanded;
                        current_width = transform.xsize;
                    } else {
                        colorIndexInverseTransform(transform, current, current);
                    }
                },
            }
        }
        std.debug.assert(current_width == final_width);
        std.debug.assert(current.len == @as(usize, final_width) * height);
        return current;
    }
};

inline fn subSampleSize(size: u32, sampling_bits: u5) u32 {
    return (size + (@as(u32, 1) << sampling_bits) - 1) >> sampling_bits;
}

/// Decodes the next Huffman code from the bit-stream.
/// `fillBitWindow` needs to be called at minimum every second call to
/// `readSymbol`, in order to pre-fetch enough bits.
inline fn readSymbol(table: []const HuffmanCode, br: *BitReader) u32 {
    var val = br.prefetchBits();
    var index: usize = val & HUFFMAN_TABLE_MASK;
    const nbits = @as(i32, table[index].bits) - HUFFMAN_TABLE_BITS;
    if (nbits > 0) {
        br.setBitPos(br.bit_pos + HUFFMAN_TABLE_BITS);
        val = br.prefetchBits();
        index += table[index].value;
        index += val & ((@as(u32, 1) << @intCast(nbits)) - 1);
    }
    br.setBitPos(br.bit_pos + table[index].bits);
    return table[index].value;
}

inline fn getCopyDistance(distance_symbol: u32, br: *BitReader) u32 {
    if (distance_symbol < 4) {
        return distance_symbol + 1;
    }
    const extra_bits = (distance_symbol - 2) >> 1;
    const offset = (2 + (distance_symbol & 1)) << @intCast(extra_bits);
    return offset + br.readBits(extra_bits) + 1;
}

inline fn getCopyLength(length_symbol: u32, br: *BitReader) u32 {
    // Length and distance prefixes are encoded the same way.
    return getCopyDistance(length_symbol, br);
}

inline fn planeCodeToDistance(xsize: usize, plane_code: u32) usize {
    if (plane_code > CODE_TO_PLANE_CODES) {
        return plane_code - CODE_TO_PLANE_CODES;
    } else {
        const dist_code = code_to_plane[plane_code - 1];
        const yoffset: i64 = dist_code >> 4;
        const xoffset: i64 = 8 - @as(i64, dist_code & 0xf);
        const dist = yoffset * @as(i64, @intCast(xsize)) + xoffset;
        return if (dist >= 1) @intCast(dist) else 1; // dist<1 can happen if xsize is very small
    }
}

inline fn copyBlock32b(data: []u32, dst: usize, dist: usize, length: usize) void {
    const src = dst - dist;
    if (dist >= length) { // no overlap
        @memcpy(data[dst .. dst + length], data[src .. src + length]);
    } else {
        for (0..length) |i| data[dst + i] = data[src + i];
    }
}

const color_cache_hash_mul: u32 = 0x1e35a7bd;

inline fn colorCacheInsert(cache: []u32, shift: u5, argb: u32) void {
    const key = (argb *% color_cache_hash_mul) >> shift;
    cache[key] = argb;
}

//------------------------------------------------------------------------------
// Inverse transforms (port of src/dsp/lossless.c)

/// Sum of each component, mod 256.
inline fn addPixels(a: u32, b: u32) u32 {
    const alpha_and_green = (a & 0xff00ff00) +% (b & 0xff00ff00);
    const red_and_blue = (a & 0x00ff00ff) +% (b & 0x00ff00ff);
    return (alpha_and_green & 0xff00ff00) | (red_and_blue & 0x00ff00ff);
}

inline fn average2(a0: u32, a1: u32) u32 {
    return (((a0 ^ a1) & 0xfefefefe) >> 1) + (a0 & a1);
}

inline fn average3(a0: u32, a1: u32, a2: u32) u32 {
    return average2(average2(a0, a2), a1);
}

inline fn average4(a0: u32, a1: u32, a2: u32, a3: u32) u32 {
    return average2(average2(a0, a1), average2(a2, a3));
}

inline fn clip255(a: u32) u32 {
    if (a < 256) {
        return a;
    }
    // return 0, when a is a negative integer.
    // return 255, when a is positive.
    return ~a >> 24;
}

inline fn addSubtractComponentFull(a: i32, b: i32, c: i32) u32 {
    return clip255(@bitCast(a + b - c));
}

inline fn clampedAddSubtractFull(c0: u32, c1: u32, c2: u32) u32 {
    const a = addSubtractComponentFull(@intCast(c0 >> 24), @intCast(c1 >> 24), @intCast(c2 >> 24));
    const r = addSubtractComponentFull(@intCast((c0 >> 16) & 0xff), @intCast((c1 >> 16) & 0xff), @intCast((c2 >> 16) & 0xff));
    const g = addSubtractComponentFull(@intCast((c0 >> 8) & 0xff), @intCast((c1 >> 8) & 0xff), @intCast((c2 >> 8) & 0xff));
    const b = addSubtractComponentFull(@intCast(c0 & 0xff), @intCast(c1 & 0xff), @intCast(c2 & 0xff));
    return (a << 24) | (r << 16) | (g << 8) | b;
}

inline fn addSubtractComponentHalf(a: i32, b: i32) u32 {
    return clip255(@bitCast(a + @divTrunc(a - b, 2)));
}

inline fn clampedAddSubtractHalf(c0: u32, c1: u32, c2: u32) u32 {
    const ave = average2(c0, c1);
    const a = addSubtractComponentHalf(@intCast(ave >> 24), @intCast(c2 >> 24));
    const r = addSubtractComponentHalf(@intCast((ave >> 16) & 0xff), @intCast((c2 >> 16) & 0xff));
    const g = addSubtractComponentHalf(@intCast((ave >> 8) & 0xff), @intCast((c2 >> 8) & 0xff));
    const b = addSubtractComponentHalf(@intCast(ave & 0xff), @intCast(c2 & 0xff));
    return (a << 24) | (r << 16) | (g << 8) | b;
}

inline fn sub3(a: i32, b: i32, c: i32) i32 {
    const pb = b - c;
    const pa = a - c;
    return @as(i32, @intCast(@abs(pb))) - @as(i32, @intCast(@abs(pa)));
}

inline fn select(a: u32, b: u32, c: u32) u32 {
    const pa_minus_pb =
        sub3(@intCast(a >> 24), @intCast(b >> 24), @intCast(c >> 24)) +
        sub3(@intCast((a >> 16) & 0xff), @intCast((b >> 16) & 0xff), @intCast((c >> 16) & 0xff)) +
        sub3(@intCast((a >> 8) & 0xff), @intCast((b >> 8) & 0xff), @intCast((c >> 8) & 0xff)) +
        sub3(@intCast(a & 0xff), @intCast(b & 0xff), @intCast(c & 0xff));
    return if (pa_minus_pb <= 0) a else b;
}

/// Prediction for one pixel. `top` is the row above, indexed so that top[1] is
/// the pixel directly above (top[0] is top-left, top[2] is top-right).
inline fn predict(mode: u32, left: u32, top: []const u32) u32 {
    return switch (mode) {
        0 => ARGB_BLACK,
        1 => left,
        2 => top[1],
        3 => top[2],
        4 => top[0],
        5 => average3(left, top[1], top[2]),
        6 => average2(left, top[0]),
        7 => average2(left, top[1]),
        8 => average2(top[0], top[1]),
        9 => average2(top[1], top[2]),
        10 => average4(left, top[0], top[1], top[2]),
        11 => select(top[1], left, top[0]),
        12 => clampedAddSubtractFull(left, top[1], top[0]),
        13 => clampedAddSubtractHalf(left, top[1], top[0]),
        else => ARGB_BLACK, // padding security sentinels
    };
}

fn predictorInverseTransform(transform: *const Transform, data: []u32) void {
    const width: usize = transform.xsize;
    const height: usize = transform.ysize;
    if (width == 0 or height == 0) return;

    // First Row follows the L (mode=1) mode.
    data[0] = addPixels(data[0], ARGB_BLACK);
    for (1..width) |x| {
        data[x] = addPixels(data[x], data[x - 1]);
    }

    const bits = transform.bits;
    const tile_width = @as(usize, 1) << bits;
    const mask = tile_width - 1;
    const tiles_per_row = subSampleSize(transform.xsize, bits);
    const modes = transform.data.?;

    var y: usize = 1;
    while (y < height) : (y += 1) {
        const row = y * width;
        const prev_row = row - width;
        const pred_mode_row = modes[(y >> bits) * tiles_per_row ..];
        // First pixel follows the T (mode=2) mode.
        data[row] = addPixels(data[row], data[prev_row]);
        // .. the rest:
        var x: usize = 1;
        while (x < width) {
            const mode = (pred_mode_row[x >> bits] >> 8) & 0xf;
            var x_end = (x & ~mask) + tile_width;
            if (x_end > width) x_end = width;
            var xx = x;
            while (xx < x_end) : (xx += 1) {
                // top[0] = top-left, top[1] = top, top[2] = top-right. For the
                // last column, the top-right pixel is the first pixel of the
                // current row (rows are contiguous), as in the reference decoder.
                const top = data[prev_row + xx - 1 .. prev_row + xx + 2];
                const pred = predict(mode, data[row + xx - 1], top);
                data[row + xx] = addPixels(data[row + xx], pred);
            }
            x = x_end;
        }
    }
}

/// Add green to blue and red channels (i.e. perform the inverse transform of
/// 'subtract green').
fn addGreenToBlueAndRed(data: []u32) void {
    for (data) |*pixel| {
        const argb = pixel.*;
        const green = (argb >> 8) & 0xff;
        var red_blue = argb & 0x00ff00ff;
        red_blue +%= (green << 16) | green;
        red_blue &= 0x00ff00ff;
        pixel.* = (argb & 0xff00ff00) | red_blue;
    }
}

inline fn colorTransformDelta(color_pred: i8, color: i8) i32 {
    return (@as(i32, color_pred) * @as(i32, color)) >> 5;
}

const Multipliers = struct {
    green_to_red: i8,
    green_to_blue: i8,
    red_to_blue: i8,

    fn fromCode(color_code: u32) Multipliers {
        return .{
            .green_to_red = @bitCast(@as(u8, @truncate(color_code))),
            .green_to_blue = @bitCast(@as(u8, @truncate(color_code >> 8))),
            .red_to_blue = @bitCast(@as(u8, @truncate(color_code >> 16))),
        };
    }
};

inline fn transformColorInverse(m: Multipliers, pixels: []u32) void {
    for (pixels) |*pixel| {
        const argb = pixel.*;
        const green: i8 = @bitCast(@as(u8, @truncate(argb >> 8)));
        const red = argb >> 16;
        var new_red: i32 = @intCast(red & 0xff);
        var new_blue: i32 = @intCast(argb & 0xff);
        new_red += colorTransformDelta(m.green_to_red, green);
        new_red &= 0xff;
        new_blue += colorTransformDelta(m.green_to_blue, green);
        new_blue += colorTransformDelta(m.red_to_blue, @bitCast(@as(u8, @intCast(new_red))));
        new_blue &= 0xff;
        pixel.* = (argb & 0xff00ff00) | (@as(u32, @intCast(new_red)) << 16) | @as(u32, @intCast(new_blue));
    }
}

fn colorSpaceInverseTransform(transform: *const Transform, data: []u32) void {
    const width: usize = transform.xsize;
    const height: usize = transform.ysize;
    const bits = transform.bits;
    const tile_width = @as(usize, 1) << bits;
    const mask = tile_width - 1;
    const safe_width = width & ~mask;
    const remaining_width = width - safe_width;
    const tiles_per_row = subSampleSize(transform.xsize, bits);
    const codes = transform.data.?;

    for (0..height) |y| {
        const pred_row = codes[(y >> bits) * tiles_per_row ..];
        const row = data[y * width .. (y + 1) * width];
        var x: usize = 0;
        var tile: usize = 0;
        while (x < safe_width) : ({
            x += tile_width;
            tile += 1;
        }) {
            transformColorInverse(Multipliers.fromCode(pred_row[tile]), row[x .. x + tile_width]);
        }
        if (x < width) { // Left-overs
            transformColorInverse(Multipliers.fromCode(pred_row[tile]), row[x .. x + remaining_width]);
        }
    }
}

/// Separate out pixels packed together using pixel-bundling and map them
/// through the color table. `src` and `dst` may alias only when bits == 0.
fn colorIndexInverseTransform(transform: *const Transform, src: []const u32, dst: []u32) void {
    const width: usize = transform.xsize;
    const height: usize = transform.ysize;
    const bits = transform.bits;
    const bits_per_pixel: u5 = @intCast(@as(u32, 8) >> bits);
    const color_map = transform.data.?;
    if (bits_per_pixel < 8) {
        const pixels_per_byte = @as(usize, 1) << bits;
        const count_mask = pixels_per_byte - 1;
        const bit_mask = (@as(u32, 1) << bits_per_pixel) - 1;
        const packed_width = subSampleSize(transform.xsize, bits);
        for (0..height) |y| {
            var packed_pixels: u32 = 0;
            var src_index = y * packed_width;
            const dst_row = dst[y * width .. (y + 1) * width];
            for (dst_row, 0..) |*out, x| {
                // We need to load fresh 'packed_pixels' once every 'pixels_per_byte'
                // increments of x. Fortunately, pixels_per_byte is a power of 2, so
                // can just use a mask for that, instead of decrementing a counter.
                if ((x & count_mask) == 0) {
                    packed_pixels = (src[src_index] >> 8) & 0xff;
                    src_index += 1;
                }
                out.* = color_map[packed_pixels & bit_mask];
                packed_pixels >>= bits_per_pixel;
            }
        }
    } else {
        for (src[0 .. width * height], dst[0 .. width * height]) |in, *out| {
            out.* = color_map[(in >> 8) & 0xff];
        }
    }
}

//------------------------------------------------------------------------------
// Public API

pub const DecodedImage = struct {
    width: u32,
    height: u32,
    /// The `alpha_is_used` hint from the header.
    has_alpha: bool,
    /// Pixels in ARGB order (alpha in the most significant byte), row-major.
    argb: []u32,

    pub fn deinit(self: DecodedImage, allocator: std.mem.Allocator) void {
        allocator.free(self.argb);
    }
};

/// Decodes a complete VP8L bitstream (the payload of a "VP8L" chunk).
pub fn decode(allocator: std.mem.Allocator, data: []const u8) Error!DecodedImage {
    var dec = Decoder{ .allocator = allocator, .br = BitReader.init(data) };
    defer dec.deinit();
    const br = &dec.br;

    if (br.readBits(8) != VP8L_MAGIC_BYTE) return Error.InvalidData;
    const width = br.readBits(VP8L_IMAGE_SIZE_BITS) + 1;
    const height = br.readBits(VP8L_IMAGE_SIZE_BITS) + 1;
    const has_alpha = br.readBits(1) != 0;
    if (br.readBits(VP8L_VERSION_BITS) != 0) return Error.InvalidData;
    if (br.eos) return Error.InvalidData;

    const argb = try decodeStream(&dec, width, height);
    return .{
        .width = width,
        .height = height,
        .has_alpha = has_alpha,
        .argb = argb,
    };
}

/// Decodes a headerless VP8L image stream of known dimensions, as used by the
/// "ALPH" chunk (compression method 1), returning the alpha plane.
pub fn decodeAlpha(allocator: std.mem.Allocator, data: []const u8, width: u32, height: u32) Error![]u8 {
    var dec = Decoder{ .allocator = allocator, .br = BitReader.init(data) };
    defer dec.deinit();

    const argb = try decodeStream(&dec, width, height);
    defer allocator.free(argb);

    // The alpha values are stored in the green channel.
    const alpha = try allocator.alloc(u8, argb.len);
    for (argb, alpha) |pixel, *out| {
        out.* = @truncate(pixel >> 8);
    }
    return alpha;
}

fn decodeStream(dec: *Decoder, width: u32, height: u32) Error![]u32 {
    const allocator = dec.allocator;
    _ = try dec.decodeImageStream(width, height, true);

    const num_pixels = @as(usize, dec.width) * dec.height;
    const pixels = try allocator.alloc(u32, num_pixels);
    errdefer allocator.free(pixels);
    try dec.decodeImageData(pixels, dec.width, dec.height);

    return try dec.applyInverseTransforms(pixels, width, height);
}

test "bit reader" {
    const data = [_]u8{ 0b10110010, 0b01011101, 0xff, 0x00, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc };
    var br = BitReader.init(&data);
    try std.testing.expectEqual(@as(u32, 0b010), br.readBits(3));
    try std.testing.expectEqual(@as(u32, 0b10110), br.readBits(5));
    try std.testing.expectEqual(@as(u32, 0b01011101), br.readBits(8));
    try std.testing.expectEqual(@as(u32, 0x0ff), br.readBits(16));
    try std.testing.expect(!br.eos);
}

test "huffman table single symbol" {
    const lengths = [_]u8{ 0, 0, 1, 0 };
    var table: [1 << HUFFMAN_TABLE_BITS]HuffmanCode = undefined;
    var sorted: [4]u16 = undefined;
    const size = buildHuffmanTable(&table, HUFFMAN_TABLE_BITS, &lengths, &sorted);
    try std.testing.expectEqual(@as(usize, 256), size);
    try std.testing.expectEqual(@as(u16, 2), table[0].value);
    try std.testing.expectEqual(@as(u8, 0), table[0].bits);
}

test "huffman table two-level" {
    // Lengths 1..10 plus two 10-bit codes: requires 2nd level tables.
    var lengths: [11]u8 = undefined;
    for (0..9) |i| lengths[i] = @intCast(i + 1);
    lengths[9] = 10;
    lengths[10] = 10;
    const size = buildHuffmanTable(null, HUFFMAN_TABLE_BITS, &lengths, null);
    try std.testing.expect(size > 256);
    const storage = try std.testing.allocator.alloc(HuffmanCode, size);
    defer std.testing.allocator.free(storage);
    var sorted: [11]u16 = undefined;
    try std.testing.expectEqual(size, buildHuffmanTable(storage, HUFFMAN_TABLE_BITS, &lengths, &sorted));
    // Symbol 0 has code '0' (1 bit).
    try std.testing.expectEqual(@as(u16, 0), storage[0].value);
    try std.testing.expectEqual(@as(u8, 1), storage[0].bits);
}
