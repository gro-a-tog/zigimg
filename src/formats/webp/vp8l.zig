//! VP8L (WebP Lossless) decoder
//!
//! Based on: https://developers.google.com/speed/webp/docs/webp_lossless_bitstream_specification
//!
//! VP8L uses:
//! - LZ77 backward references
//! - Huffman coding (up to 5 trees per meta-code)
//! - Color transforms (predictor, color, subtract green, color indexing)
//! - 2D distance coding

const std = @import("std");
const color = @import("../../color.zig");
const Image = @import("../../Image.zig");
const io = @import("../../io.zig");
const types = @import("types.zig");

/// Result of VP8L decoding
pub const DecodeResult = struct {
    pixels: color.PixelStorage,
    width: u32,
    height: u32,
};

/// VP8L transform types
pub const TransformType = enum(u2) {
    predictor = 0,
    color = 1,
    subtract_green = 2,
    color_indexing = 3,
};

/// Maximum Huffman code length in VP8L
const MAX_CODE_LENGTH = 15;

/// Number of code length codes
const NUM_CODE_LENGTH_CODES = 19;

/// Code length code order (as per spec)
const CODE_LENGTH_CODE_ORDER = [NUM_CODE_LENGTH_CODES]u5{
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
};

/// Extra bits for length codes (prefix code 256-279)
// WebP VP8L length tables (NOT the same as DEFLATE!)
// These follow the same pattern as distance codes: GetCopyLength uses GetCopyDistance formula
const LENGTH_EXTRA_BITS = [24]u4{
    0, 0, 0, 0, // Codes 0-3: lengths 1-4 (no extra bits)
    1, 1,       // Codes 4-5: lengths 5-6, 7-8 (1 extra bit each)
    2, 2,       // Codes 6-7: lengths 9-12, 13-16 (2 extra bits each)
    3, 3,       // Codes 8-9: lengths 17-24, 25-32 (3 extra bits each)
    4, 4,       // Codes 10-11: lengths 33-48, 49-64 (4 extra bits each)
    5, 5,       // Codes 12-13: lengths 65-96, 97-128 (5 extra bits each)
    6, 6,       // Codes 14-15: lengths 129-192, 193-256 (6 extra bits each)
    7, 7,       // Codes 16-17: lengths 257-384, 385-512 (7 extra bits each)
    8, 8,       // Codes 18-19: lengths 513-768, 769-1024 (8 extra bits each)
    9, 9,       // Codes 20-21: lengths 1025-1536, 1537-2048 (9 extra bits each)
    10, 10,     // Codes 22-23: lengths 2049-3072, 3073-4096 (10 extra bits each)
};

/// Base length for length codes (WebP VP8L formula)
const LENGTH_BASE = [24]u16{
    1, 2, 3, 4,         // Codes 0-3
    5, 7,               // Codes 4-5
    9, 13,              // Codes 6-7
    17, 25,             // Codes 8-9
    33, 49,             // Codes 10-11
    65, 97,             // Codes 12-13
    129, 193,           // Codes 14-15
    257, 385,           // Codes 16-17
    513, 769,           // Codes 18-19
    1025, 1537,         // Codes 20-21
    2049, 3073,         // Codes 22-23
};

/// Extra bits for distance codes
const DISTANCE_EXTRA_BITS = [40]u5{
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18,
};

/// Base distance for distance codes
const DISTANCE_BASE = [40]u32{
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    32769, 49153, 65537, 98305, 131073, 196609, 262145, 393217, 524289, 786433,
};

/// 2D distance mapping offsets (x, y) for distance codes 0-119
const DISTANCE_MAP: [120][2]i8 = .{
    .{ 0, 1 },  .{ 1, 0 },  .{ 1, 1 },  .{ -1, 1 }, .{ 0, 2 },  .{ 2, 0 },  .{ 1, 2 },  .{ -1, 2 },
    .{ 2, 1 },  .{ -2, 1 }, .{ 2, 2 },  .{ -2, 2 }, .{ 0, 3 },  .{ 3, 0 },  .{ 1, 3 },  .{ -1, 3 },
    .{ 3, 1 },  .{ -3, 1 }, .{ 2, 3 },  .{ -2, 3 }, .{ 3, 2 },  .{ -3, 2 }, .{ 0, 4 },  .{ 4, 0 },
    .{ 1, 4 },  .{ -1, 4 }, .{ 4, 1 },  .{ -4, 1 }, .{ 3, 3 },  .{ -3, 3 }, .{ 2, 4 },  .{ -2, 4 },
    .{ 4, 2 },  .{ -4, 2 }, .{ 0, 5 },  .{ 3, 4 },  .{ -3, 4 }, .{ 4, 3 },  .{ -4, 3 }, .{ 5, 0 },
    .{ 1, 5 },  .{ -1, 5 }, .{ 5, 1 },  .{ -5, 1 }, .{ 2, 5 },  .{ -2, 5 }, .{ 5, 2 },  .{ -5, 2 },
    .{ 4, 4 },  .{ -4, 4 }, .{ 3, 5 },  .{ -3, 5 }, .{ 5, 3 },  .{ -5, 3 }, .{ 0, 6 },  .{ 6, 0 },
    .{ 1, 6 },  .{ -1, 6 }, .{ 6, 1 },  .{ -6, 1 }, .{ 2, 6 },  .{ -2, 6 }, .{ 6, 2 },  .{ -6, 2 },
    .{ 4, 5 },  .{ -4, 5 }, .{ 5, 4 },  .{ -5, 4 }, .{ 3, 6 },  .{ -3, 6 }, .{ 6, 3 },  .{ -6, 3 },
    .{ 0, 7 },  .{ 7, 0 },  .{ 1, 7 },  .{ -1, 7 }, .{ 5, 5 },  .{ -5, 5 }, .{ 7, 1 },  .{ -7, 1 },
    .{ 4, 6 },  .{ -4, 6 }, .{ 6, 4 },  .{ -6, 4 }, .{ 2, 7 },  .{ -2, 7 }, .{ 7, 2 },  .{ -7, 2 },
    .{ 3, 7 },  .{ -3, 7 }, .{ 7, 3 },  .{ -7, 3 }, .{ 5, 6 },  .{ -5, 6 }, .{ 6, 5 },  .{ -6, 5 },
    .{ 8, 0 },  .{ 4, 7 },  .{ -4, 7 }, .{ 7, 4 },  .{ -7, 4 }, .{ 8, 1 },  .{ 8, 2 },  .{ 6, 6 },
    .{ -6, 6 }, .{ 8, 3 },  .{ 5, 7 },  .{ -5, 7 }, .{ 7, 5 },  .{ -7, 5 }, .{ 8, 4 },  .{ 6, 7 },
    .{ -6, 7 }, .{ 7, 6 },  .{ -7, 6 }, .{ 8, 5 },  .{ 7, 7 },  .{ -7, 7 }, .{ 8, 6 },  .{ 8, 7 },
};

/// Huffman tree for VP8L decoding
const HuffmanTree = struct {
    /// Lookup table for fast decoding (up to LUT_BITS codes)
    lut: [1 << LUT_BITS]LutEntry = undefined,
    /// For codes longer than LUT_BITS, store (symbol, code_length) pairs sorted by code
    overflow_symbols: []u16 = &.{},
    overflow_lengths: []u4 = &.{},
    overflow_codes: []u16 = &.{},
    /// Number of valid entries in overflow arrays
    overflow_count: u16 = 0,
    /// Maximum code length encountered
    max_code_length: u4 = 0,
    /// Single symbol tree (all codes map to one symbol)
    single_symbol: ?u16 = null,

    const LUT_BITS = 8;

    const LutEntry = packed struct(u32) {
        symbol: u16,
        bits: u8, // 0 means need overflow lookup, 0xFF means invalid
        _padding: u8 = 0,
    };

    fn init() HuffmanTree {
        return .{
            .lut = [_]LutEntry{.{ .symbol = 0, .bits = 0xFF }} ** (1 << LUT_BITS),
        };
    }

    fn deinit(self: *HuffmanTree, allocator: std.mem.Allocator) void {
        if (self.overflow_symbols.len > 0) {
            allocator.free(self.overflow_symbols);
            allocator.free(self.overflow_lengths);
            allocator.free(self.overflow_codes);
        }
    }

    /// Build Huffman tree from code lengths
    fn buildFromCodeLengths(self: *HuffmanTree, allocator: std.mem.Allocator, code_lengths: []const u4) !void {
        // Count symbols with each code length
        var bl_count = [_]u16{0} ** (MAX_CODE_LENGTH + 1);
        var max_code_length: u4 = 0;
        var num_symbols: u16 = 0;

        for (code_lengths) |len| {
            if (len > 0) {
                bl_count[len] += 1;
                if (len > max_code_length) max_code_length = len;
                num_symbols += 1;
            }
        }

        self.max_code_length = max_code_length;

        // Handle special cases
        if (num_symbols == 0) {
            return; // Empty tree
        }
        if (num_symbols == 1) {
            // Single symbol tree
            for (code_lengths, 0..) |len, i| {
                if (len > 0) {
                    self.single_symbol = @intCast(i);
                    break;
                }
            }
            return;
        }

        // Generate next_code array
        var next_code = [_]u16{0} ** (MAX_CODE_LENGTH + 1);
        var code: u16 = 0;
        for (1..MAX_CODE_LENGTH + 1) |bits| {
            code = (code + bl_count[bits - 1]) << 1;
            next_code[bits] = code;
        }

        // Assign codes to symbols and populate LUT
        var overflow_count: u16 = 0;

        for (code_lengths, 0..) |len, symbol| {
            if (len == 0) continue;

            const sym_code = next_code[len];
            next_code[len] += 1;

            if (len <= LUT_BITS) {
                // Fill LUT entries for this code
                // Code is stored MSB-first in the spec, but we read LSB-first
                // Reverse the code bits
                const reversed = reverseBits(sym_code, len);
                const fill_count = @as(u16, 1) << @intCast(LUT_BITS - len);

                for (0..fill_count) |i| {
                    const lut_index = reversed | (@as(u16, @intCast(i)) << @intCast(len));
                    self.lut[lut_index] = .{
                        .symbol = @intCast(symbol),
                        .bits = len,
                    };
                }
            } else {
                overflow_count += 1;
            }
        }

        // Handle overflow codes (longer than LUT_BITS)
        if (overflow_count > 0) {
            self.overflow_symbols = try allocator.alloc(u16, overflow_count);
            errdefer allocator.free(self.overflow_symbols);
            self.overflow_lengths = try allocator.alloc(u4, overflow_count);
            errdefer allocator.free(self.overflow_lengths);
            self.overflow_codes = try allocator.alloc(u16, overflow_count);

            // Reset next_code
            code = 0;
            for (1..MAX_CODE_LENGTH + 1) |bits| {
                code = (code + bl_count[bits - 1]) << 1;
                next_code[bits] = code;
            }

            var idx: u16 = 0;
            for (code_lengths, 0..) |len, symbol| {
                if (len == 0) continue;

                const sym_code = next_code[len];
                next_code[len] += 1;

                if (len > LUT_BITS) {
                    self.overflow_symbols[idx] = @intCast(symbol);
                    self.overflow_lengths[idx] = len;
                    self.overflow_codes[idx] = reverseBits(sym_code, len);
                    idx += 1;
                }
            }
            self.overflow_count = overflow_count;

            // Mark LUT entries that need overflow lookup
            for (&self.lut) |*entry| {
                if (entry.bits == 0xFF) {
                    entry.bits = 0; // Mark as needing overflow
                }
            }
        }
    }

    /// Reverse bits of a code
    fn reverseBits(code: u16, length: u4) u16 {
        var result: u16 = 0;
        var c = code;
        for (0..length) |_| {
            result = (result << 1) | (c & 1);
            c >>= 1;
        }
        return result;
    }

    /// Read a symbol from the bitstream
    fn readSymbol(self: *const HuffmanTree, bit_reader: *BitReader) !u16 {
        // Single symbol tree
        if (self.single_symbol) |sym| {
            return sym;
        }

        // Ensure we have enough bits for LUT lookup
        if (bit_reader.bit_pos + LUT_BITS > BitReader.LBITS) {
            bit_reader.fillBitWindow();
        }

        // Peek LUT_BITS
        const bits = bit_reader.peekBits(LUT_BITS);
        const entry = self.lut[bits];

        if (entry.bits > 0 and entry.bits != 0xFF) {
            // Code fits in LUT
            bit_reader.consumeBits(entry.bits);
            return entry.symbol;
        }

        // Check overflow codes
        if (self.overflow_count > 0) {
            // Need more bits for overflow lookup
            const max_bits = self.max_code_length;
            if (bit_reader.bit_pos + max_bits > BitReader.LBITS) {
                bit_reader.fillBitWindow();
            }

            const long_bits = bit_reader.peekBits(max_bits);

            for (0..self.overflow_count) |i| {
                const len = self.overflow_lengths[i];
                const code = self.overflow_codes[i];

                const code_mask = (@as(u32, 1) << @intCast(len)) - 1;
                if ((long_bits & code_mask) == code) {
                    bit_reader.consumeBits(len);
                    return self.overflow_symbols[i];
                }
            }
        }

        return Image.ReadError.InvalidData;
    }
};

/// Huffman code group (5 trees: green/length/cache, red, blue, alpha, distance)
const HuffmanGroup = struct {
    green: HuffmanTree = HuffmanTree.init(),
    red: HuffmanTree = HuffmanTree.init(),
    blue: HuffmanTree = HuffmanTree.init(),
    alpha: HuffmanTree = HuffmanTree.init(),
    distance: HuffmanTree = HuffmanTree.init(),

    fn deinit(self: *HuffmanGroup, allocator: std.mem.Allocator) void {
        self.green.deinit(allocator);
        self.red.deinit(allocator);
        self.blue.deinit(allocator);
        self.alpha.deinit(allocator);
        self.distance.deinit(allocator);
    }
};

/// VP8L bitstream reader (LSB-first bit ordering)
/// Based on libwebp's VP8LBitReader implementation
const BitReader = struct {
    buffer: u64 = 0, // Pre-fetched bits (up to 64 bits)
    bit_pos: u8 = 0, // Current bit position in buffer (0-63+)
    data: []const u8 = &.{}, // Input data buffer
    byte_pos: usize = 0, // Current byte position in data
    eos: bool = false, // End of stream flag

    const LBITS = 64; // Number of bits in buffer
    const WBITS = 32; // Minimum number of bits kept ready after fillBitWindow

    /// Get bit position for debug/logging (total bits read from start)
    /// Note: Returns bits remaining in buffer, not bits consumed
    /// For bits consumed, use: (byte_pos_start * 8) - getBitPosition()
    fn getBitPosition(self: *const BitReader) i32 {
        // During init, we prefetch bytes into the buffer, so bit_pos starts at 0
        // and byte_pos starts at prefetch_bytes (usually 8).
        // As we consume bits, bit_pos increases.
        // This returns the "virtual" bit position in the stream.
        // We want: total_bits_consumed = (bytes_read_into_buffer * 8) - bits_still_in_buffer
        return @as(i32, @intCast(self.byte_pos)) * 8 - @as(i32, @intCast(self.bit_pos));
    }

    fn init(data: []const u8) BitReader {
        var br = BitReader{ .data = data };
        // Pre-fetch initial bytes into buffer (up to 8 bytes = 64 bits)
        const prefetch_bytes = @min(data.len, 8);
        for (0..prefetch_bytes) |i| {
            br.buffer |= @as(u64, data[i]) << @intCast(i * 8);
        }
        br.byte_pos = prefetch_bytes;
        return br;
    }

    /// Fill bit window to ensure at least WBITS bits are available
    fn fillBitWindow(self: *BitReader) void {
        // if we can load 4 bytes at once
        if (self.bit_pos >= WBITS and self.byte_pos + 4 <= self.data.len) {
            // Shift out consumed bits and load 32 new bits
            self.buffer >>= WBITS;
            const new_bytes = std.mem.readInt(u32, self.data[self.byte_pos..][0..4], .little);
            self.buffer |= @as(u64, new_bytes) << (LBITS - WBITS);
            self.byte_pos += 4;
            self.bit_pos -= WBITS;
            return;
        }

        // if not shift bytes one at a time
        while (self.bit_pos >= 8 and self.byte_pos < self.data.len) {
            self.buffer >>= 8;
            self.buffer |= @as(u64, self.data[self.byte_pos]) << (LBITS - 8);
            self.byte_pos += 1;
            self.bit_pos -= 8;
        }

        // Check if we've exhausted the stream
        if (self.byte_pos >= self.data.len and self.bit_pos > LBITS) {
            self.eos = true;
            self.bit_pos = 0; // Avoid undefined behavior
        }
    }

    /// Peek at the next n bits without consuming them (matches VP8LPrefetchBits)
    fn peekBits(self: *const BitReader, n: u8) u32 {
        // libwebp: return (uint32_t)(br->val >> (br->bit_pos & (VP8L_LBITS - 1)));
        // Then caller masks with kBitMask[n_bits]
        const shift_amount: u6 = @intCast(self.bit_pos & (LBITS - 1));
        const shifted = self.buffer >> shift_amount;
        const mask = if (n == 0) 0 else (@as(u64, 1) << @intCast(n)) - 1;
        return @truncate(shifted & mask);
    }

    /// Consume n bits
    fn consumeBits(self: *BitReader, n: u8) void {
        self.bit_pos +|= n; // Saturating add to avoid overflow
        // Shift bytes if needed to keep bit_pos manageable
        if (self.bit_pos >= 8) {
            self.shiftBytes();
        }
    }

    /// Read n bits (LSB first)
    fn readBits(self: *BitReader, n: u8) !u32 {
        if (self.eos) {
            return Image.ReadError.EndOfStream;
        }

        // Ensure we have enough bits
        const new_bit_pos = @as(u16, self.bit_pos) + @as(u16, n);
        if (new_bit_pos > LBITS) {
            self.fillBitWindow();
            // After fill, check if we still can't read
            const check_pos = @as(u16, self.bit_pos) + @as(u16, n);
            if (check_pos > LBITS) {
                // Not enough data available
                self.eos = true;
                return Image.ReadError.EndOfStream;
            }
        }

        const result = self.peekBits(n);
        self.bit_pos +|= n; // Saturating add to avoid overflow

        // Refill if needed
        if (self.bit_pos >= 8) {
            self.shiftBytes();
        }

        return result;
    }

    /// Shift out consumed bytes
    fn shiftBytes(self: *BitReader) void {
        while (self.bit_pos >= 8 and self.byte_pos < self.data.len) {
            self.buffer >>= 8;
            self.buffer |= @as(u64, self.data[self.byte_pos]) << (LBITS - 8);
            self.byte_pos += 1;
            self.bit_pos -= 8;
        }

        // Check for end of stream
        if (self.byte_pos >= self.data.len and self.bit_pos > LBITS) {
            self.eos = true;
            self.bit_pos = 0;
        }
    }

    /// Read a single bit
    fn readBit(self: *BitReader) !bool {
        return (try self.readBits(1)) == 1;
    }
};

/// Color cache for LZ77 decoding
const ColorCache = struct {
    colors: []u32,
    hash_shift: u5,

    fn init(allocator: std.mem.Allocator, bits: u4) !ColorCache {
        const size = @as(usize, 1) << @intCast(bits);
        const colors = try allocator.alloc(u32, size);
        @memset(colors, 0);
        return .{
            .colors = colors,
            .hash_shift = @intCast(32 - @as(u6, bits)),
        };
    }

    fn deinit(self: *ColorCache, allocator: std.mem.Allocator) void {
        allocator.free(self.colors);
    }

    fn insert(self: *ColorCache, argb: u32) void {
        const hash = (argb *% 0x1e35a7bd) >> self.hash_shift;
        self.colors[hash] = argb;
    }

    fn lookup(self: *const ColorCache, index: usize) u32 {
        return self.colors[index];
    }
};

/// Decode VP8L bitstream
pub fn decode(allocator: std.mem.Allocator, reader: *std.Io.Reader, chunk_size: u32) Image.ReadError!DecodeResult {
    // Read the entire VP8L chunk into memory
    const data = reader.readAlloc(allocator, chunk_size) catch {
        return Image.ReadError.InvalidData;
    };
    defer allocator.free(data);

    var bit_reader = BitReader.init(data);

    // Read signature byte
    const signature = try bit_reader.readBits(8);
    if (signature != types.VP8L_SIGNATURE) {
        return Image.ReadError.InvalidData;
    }

    // Read VP8L header (28 bits)
    const width_minus_one = try bit_reader.readBits(14);
    const height_minus_one = try bit_reader.readBits(14);
    const alpha_is_used = try bit_reader.readBits(1);
    const version = try bit_reader.readBits(3);

    if (version != 0) {
        return Image.ReadError.InvalidData;
    }

    const width = width_minus_one + 1;
    const height = height_minus_one + 1;

    // Decode the main image
    var result = try decodeImage(allocator, &bit_reader, width, height);

    // If alpha is not used, set all alpha values to 255 (opaque)
    if (alpha_is_used == 0) {
        for (result.pixels.rgba32) |*pixel| {
            pixel.a = 255;
        }
    }

    return result;
}

/// Decode an image (main or sub-image for transforms)
fn decodeImage(
    allocator: std.mem.Allocator,
    bit_reader: *BitReader,
    width: u32,
    height: u32,
) Image.ReadError!DecodeResult {
    const pixel_count = @as(usize, width) * @as(usize, height);

    // Parse transforms (max 4)
    var transforms_buffer: [4]Transform = undefined;
    var transforms_len: usize = 0;
    var xsize = width;

    while (try bit_reader.readBit()) {
        if (transforms_len >= 4) {
            return Image.ReadError.InvalidData;
        }
        const transform = try parseTransform(bit_reader, allocator, xsize, height, transforms_buffer[0..transforms_len]);
        transforms_buffer[transforms_len] = transform;
        transforms_len += 1;

        // Color indexing transform may change effective width
        if (transform == .color_indexing) {
            const bits = transform.color_indexing.bits;
            if (bits > 0) {
                xsize = (width + (@as(u32, 1) << @intCast(bits)) - 1) >> @intCast(bits);
            }
        }
    }
    defer {
        for (transforms_buffer[0..transforms_len]) |*t| {
            t.deinit(allocator);
        }
    }

    // Read color cache size
    const use_color_cache = try bit_reader.readBit();
    var color_cache_bits: u4 = 0;
    if (use_color_cache) {
        color_cache_bits = @truncate(try bit_reader.readBits(4));
        if (color_cache_bits < 1 or color_cache_bits > 11) {
            return Image.ReadError.InvalidData;
        }
    }

    // Calculate the effective width after transform width changes
    const effective_width = xsize;

    // Read Huffman codes
    var meta_huffman: ?MetaHuffman = null;
    defer if (meta_huffman) |*mh| mh.deinit(allocator);

    const huffman_groups = try readHuffmanCodes(bit_reader, allocator, color_cache_bits, effective_width, height, &meta_huffman);
    defer {
        for (huffman_groups) |*group| {
            group.deinit(allocator);
        }
        allocator.free(huffman_groups);
    }

    // Allocate output pixels
    var pixels = try color.PixelStorage.init(allocator, .rgba32, pixel_count);
    errdefer pixels.deinit(allocator);

    // Initialize color cache if used
    var color_cache: ?ColorCache = null;
    if (color_cache_bits > 0) {
        color_cache = try ColorCache.init(allocator, color_cache_bits);
    }
    defer if (color_cache) |*cc| cc.deinit(allocator);

    // Decode image data using LZ77
    try decodeLZ77(
        bit_reader,
        &pixels,
        effective_width,
        height,
        huffman_groups,
        &color_cache,
        color_cache_bits,
        meta_huffman,
    );

    // Apply inverse transforms (in reverse order)
    var i = transforms_len;
    while (i > 0) {
        i -= 1;
        applyInverseTransform(&pixels, &transforms_buffer[i], width, height);
    }

    return DecodeResult{
        .pixels = pixels,
        .width = width,
        .height = height,
    };
}

/// Meta Huffman information for block-based Huffman group selection
const MetaHuffman = struct {
    /// Block size in bits (2-14)
    block_bits: u4,
    /// Meta Huffman image (indices into huffman_groups)
    data: []u16,
    /// Width of meta image in blocks
    block_width: u32,

    fn deinit(self: *MetaHuffman, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
    }

    fn getGroupIndex(self: *const MetaHuffman, x: u32, y: u32) u16 {
        const bx = x >> @intCast(self.block_bits);
        const by = y >> @intCast(self.block_bits);
        return self.data[by * self.block_width + bx];
    }
};

/// Transform data
const Transform = union(TransformType) {
    predictor: PredictorTransform,
    color: ColorTransform,
    subtract_green: void,
    color_indexing: ColorIndexingTransform,

    fn deinit(self: *Transform, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .predictor => |*p| p.deinit(allocator),
            .color => |*c| c.deinit(allocator),
            .subtract_green => {},
            .color_indexing => |*ci| ci.deinit(allocator),
        }
    }
};

const PredictorTransform = struct {
    size_bits: u4,
    data: []color.Rgba32,
    block_width: u32,

    fn deinit(self: *PredictorTransform, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
    }
};

const ColorTransform = struct {
    size_bits: u4,
    data: []ColorTransformElement,
    block_width: u32,

    fn deinit(self: *ColorTransform, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
    }
};

const ColorTransformElement = packed struct {
    green_to_red: u8,
    green_to_blue: u8,
    red_to_blue: u8,
    _padding: u8 = 0,
};

const ColorIndexingTransform = struct {
    palette: []color.Rgba32,
    bits: u4, // Packing bits: 3 for <=2 colors, 2 for <=4, 1 for <=16, 0 otherwise

    fn deinit(self: *ColorIndexingTransform, allocator: std.mem.Allocator) void {
        allocator.free(self.palette);
    }
};

fn parseTransform(
    bit_reader: *BitReader,
    allocator: std.mem.Allocator,
    width: u32,
    height: u32,
    existing_transforms: []const Transform,
) !Transform {
    const transform_type: TransformType = @enumFromInt(try bit_reader.readBits(2));

    // Check for duplicate transforms
    for (existing_transforms) |t| {
        if (std.meta.activeTag(t) == transform_type) {
            return Image.ReadError.InvalidData;
        }
    }

    switch (transform_type) {
        .predictor => {
            const size_bits: u4 = @truncate(try bit_reader.readBits(3) + 2);
            const block_width = (width + (@as(u32, 1) << @intCast(size_bits)) - 1) >> @intCast(size_bits);
            const block_height = (height + (@as(u32, 1) << @intCast(size_bits)) - 1) >> @intCast(size_bits);

            // Decode sub-image containing predictor modes (in green channel)
            const sub_image = try decodeSubImage(allocator, bit_reader, block_width, block_height);
            errdefer sub_image.pixels.deinit(allocator);

            return Transform{ .predictor = .{
                .size_bits = size_bits,
                .data = sub_image.pixels.rgba32,
                .block_width = block_width,
            } };
        },
        .color => {
            const size_bits: u4 = @truncate(try bit_reader.readBits(3) + 2);
            const block_width = (width + (@as(u32, 1) << @intCast(size_bits)) - 1) >> @intCast(size_bits);
            const block_height = (height + (@as(u32, 1) << @intCast(size_bits)) - 1) >> @intCast(size_bits);

            // Decode sub-image containing color transform elements
            const sub_image = try decodeSubImage(allocator, bit_reader, block_width, block_height);
            defer sub_image.pixels.deinit(allocator);

            // Convert RGBA to ColorTransformElement
            const data = try allocator.alloc(ColorTransformElement, sub_image.pixels.rgba32.len);
            errdefer allocator.free(data);

            for (sub_image.pixels.rgba32, 0..) |px, i| {
                data[i] = .{
                    .green_to_red = px.b,
                    .green_to_blue = px.g,
                    .red_to_blue = px.r,
                };
            }

            return Transform{ .color = .{
                .size_bits = size_bits,
                .data = data,
                .block_width = block_width,
            } };
        },
        .subtract_green => {
            return Transform{ .subtract_green = {} };
        },
        .color_indexing => {
            const palette_size_minus_one = try bit_reader.readBits(8);
            const palette_size = palette_size_minus_one + 1;

            // Decode palette as 1D sub-image
            const sub_image = try decodeSubImage(allocator, bit_reader, @intCast(palette_size), 1);
            errdefer sub_image.pixels.deinit(allocator);

            // Apply palette delta decoding (each color is delta from previous)
            const palette = sub_image.pixels.rgba32;
            for (1..palette.len) |i| {
                palette[i].r +%= palette[i - 1].r;
                palette[i].g +%= palette[i - 1].g;
                palette[i].b +%= palette[i - 1].b;
                palette[i].a +%= palette[i - 1].a;
            }

            const bits: u4 = if (palette_size <= 2)
                3
            else if (palette_size <= 4)
                2
            else if (palette_size <= 16)
                1
            else
                0;

            return Transform{ .color_indexing = .{
                .palette = palette,
                .bits = bits,
            } };
        },
    }
}

/// Decode a sub-image (used for transform data)
/// Sub-images don't have meta-huffman, unlike the main image
fn decodeSubImage(
    allocator: std.mem.Allocator,
    bit_reader: *BitReader,
    width: u32,
    height: u32,
) Image.ReadError!DecodeResult {
    const pixel_count = @as(usize, width) * @as(usize, height);
    // Read color cache
    const use_color_cache = try bit_reader.readBit();
    var color_cache_bits: u4 = 0;
    if (use_color_cache) {
        color_cache_bits = @truncate(try bit_reader.readBits(4));
        if (color_cache_bits < 1 or color_cache_bits > 11) {
            return Image.ReadError.InvalidData;
        }
    }

    // Sub-images do NOT have meta-huffman - read single huffman group directly
    const huffman_groups = try readHuffmanCodesNoMeta(bit_reader, allocator, color_cache_bits);
    defer {
        for (huffman_groups) |*group| {
            group.deinit(allocator);
        }
        allocator.free(huffman_groups);
    }

    // Allocate pixels
    var pixels = try color.PixelStorage.init(allocator, .rgba32, pixel_count);
    errdefer pixels.deinit(allocator);

    // Initialize color cache
    var color_cache: ?ColorCache = null;
    if (color_cache_bits > 0) {
        color_cache = try ColorCache.init(allocator, color_cache_bits);
    }
    defer if (color_cache) |*cc| cc.deinit(allocator);

    // Decode
    try decodeLZ77(bit_reader, &pixels, width, height, huffman_groups, &color_cache, color_cache_bits, null);

    return DecodeResult{
        .pixels = pixels,
        .width = width,
        .height = height,
    };
}

/// Read huffman codes for sub-images (no meta-huffman, single group only)
fn readHuffmanCodesNoMeta(
    bit_reader: *BitReader,
    allocator: std.mem.Allocator,
    color_cache_bits: u4,
) ![]HuffmanGroup {
    // Allocate single huffman group
    const groups = try allocator.alloc(HuffmanGroup, 1);
    errdefer allocator.free(groups);
    @memset(groups, HuffmanGroup{});

    // Calculate alphabet sizes
    const color_cache_size: u16 = if (color_cache_bits > 0) @as(u16, 1) << @intCast(color_cache_bits) else 0;
    const green_alphabet_size: u16 = 256 + 24 + color_cache_size;

    // Read the 5 huffman trees for the single group
    groups[0].green = try readHuffmanTree(bit_reader, allocator, green_alphabet_size);
    groups[0].red = try readHuffmanTree(bit_reader, allocator, 256);
    groups[0].blue = try readHuffmanTree(bit_reader, allocator, 256);
    groups[0].alpha = try readHuffmanTree(bit_reader, allocator, 256);
    groups[0].distance = try readHuffmanTree(bit_reader, allocator, 40);

    return groups;
}

fn readHuffmanCodes(
    bit_reader: *BitReader,
    allocator: std.mem.Allocator,
    color_cache_bits: u4,
    width: u32,
    height: u32,
    meta_huffman: *?MetaHuffman,
) ![]HuffmanGroup {
    // Check for meta huffman codes
    const bits_before_meta = bit_reader.getBitPosition();
    const use_meta_huffman = try bit_reader.readBit();
    const bits_after_meta = bit_reader.getBitPosition();
    _ = bits_before_meta;
    _ = bits_after_meta;

    var num_groups: usize = 1;

    if (use_meta_huffman) {
        // Read meta huffman block size
        const block_bits: u4 = @truncate(try bit_reader.readBits(3) + 2);
        const block_width = (width + (@as(u32, 1) << @intCast(block_bits)) - 1) >> @intCast(block_bits);
        const block_height = (height + (@as(u32, 1) << @intCast(block_bits)) - 1) >> @intCast(block_bits);

        // Decode entropy image (contains group indices in green channel)
        const entropy_image = try decodeSubImage(allocator, bit_reader, block_width, block_height);
        defer entropy_image.pixels.deinit(allocator);

        // Find max group index and build meta huffman data
        const meta_data = try allocator.alloc(u16, @as(usize, block_width) * @as(usize, block_height));
        errdefer allocator.free(meta_data);

        var max_group: u16 = 0;
        for (entropy_image.pixels.rgba32, 0..) |px, i| {
            // Group index is encoded in green and red channels
            const group_idx = (@as(u16, px.r) << 8) | @as(u16, px.g);
            meta_data[i] = group_idx;
            if (group_idx > max_group) max_group = group_idx;
        }

        num_groups = @as(usize, max_group) + 1;
        meta_huffman.* = .{
            .block_bits = block_bits,
            .data = meta_data,
            .block_width = block_width,
        };
    }

    // Allocate huffman groups
    const groups = try allocator.alloc(HuffmanGroup, num_groups);
    errdefer allocator.free(groups);
    @memset(groups, HuffmanGroup{});

    // Calculate alphabet sizes
    const color_cache_size: u16 = if (color_cache_bits > 0) @as(u16, 1) << @intCast(color_cache_bits) else 0;
    // Green alphabet is always 256 + 24, even for palette images
    // The palette transform is applied AFTER decoding, not before
    const green_alphabet_size: u16 = 256 + 24 + color_cache_size;

    // Read each group
    for (groups) |*group| {
        // Read the 5 huffman trees
        group.green = try readHuffmanTree(bit_reader, allocator, green_alphabet_size);
        group.red = try readHuffmanTree(bit_reader, allocator, 256);
        group.blue = try readHuffmanTree(bit_reader, allocator, 256);
        group.alpha = try readHuffmanTree(bit_reader, allocator, 256);
        group.distance = try readHuffmanTree(bit_reader, allocator, 40);
    }

    return groups;
}

fn readHuffmanTree(bit_reader: *BitReader, allocator: std.mem.Allocator, alphabet_size: u16) !HuffmanTree {
    var tree = HuffmanTree.init();
    errdefer tree.deinit(allocator);

    const bits_at_start = bit_reader.getBitPosition();
    _ = bits_at_start;
    const simple_code = try bit_reader.readBit();

    if (simple_code) {
        // Simple code: 1 or 2 symbols
        const num_symbols = (try bit_reader.readBits(1)) + 1;
        const is_first_8bit = try bit_reader.readBit();

        var symbols: [2]u16 = undefined;
        if (is_first_8bit) {
            symbols[0] = @truncate(try bit_reader.readBits(8));
        } else {
            symbols[0] = @truncate(try bit_reader.readBits(1));
        }

        if (num_symbols == 2) {
            symbols[1] = @truncate(try bit_reader.readBits(8));
        }

        // Build tree for simple code
        var code_lengths = try allocator.alloc(u4, alphabet_size);
        defer allocator.free(code_lengths);
        @memset(code_lengths, 0);

        if (num_symbols == 1) {
            code_lengths[symbols[0]] = 1;
        } else {
            code_lengths[symbols[0]] = 1;
            code_lengths[symbols[1]] = 1;
        }

        try tree.buildFromCodeLengths(allocator, code_lengths);
    } else {
        // Normal Huffman code
        // First read the code length code lengths
        const num_code_lengths = (try bit_reader.readBits(4)) + 4;

        var code_length_code_lengths = [_]u4{0} ** NUM_CODE_LENGTH_CODES;
        for (0..num_code_lengths) |i| {
            code_length_code_lengths[CODE_LENGTH_CODE_ORDER[i]] = @truncate(try bit_reader.readBits(3));
        }

        // Build code length tree
        var code_length_tree = HuffmanTree.init();
        defer code_length_tree.deinit(allocator);
        try code_length_tree.buildFromCodeLengths(allocator, &code_length_code_lengths);

        // Read actual code lengths
        var code_lengths = try allocator.alloc(u4, alphabet_size);
        defer allocator.free(code_lengths);
        @memset(code_lengths, 0);

        // Check max_symbol flag
        // max_symbol is the number of code length symbols to read (not the max index!)
        var num_symbols_to_read: usize = alphabet_size;
        const use_length = try bit_reader.readBit();
        if (use_length) {
            // Read length_nbits and num_symbols_to_read
            const length_nbits = (try bit_reader.readBits(3)) * 2 + 2;
            num_symbols_to_read = @as(usize, (try bit_reader.readBits(@intCast(length_nbits)))) + 2;
            if (num_symbols_to_read > alphabet_size) {
                return Image.ReadError.InvalidData;
            }
        }

        var symbol_index: usize = 0;
        var prev_code_length: u4 = 8;
        var max_symbol = num_symbols_to_read;

        while (symbol_index < alphabet_size) {
            // Check before reading symbol
            if (max_symbol == 0) break;
            max_symbol -= 1;

            const bits_before_symbol = bit_reader.getBitPosition();
            const symbol = try code_length_tree.readSymbol(bit_reader);
            const bits_after_symbol = bit_reader.getBitPosition();
            const bits_for_symbol = bits_before_symbol - bits_after_symbol; // Inverted because getBitPosition decreases as bits are consumed
            _ = bits_for_symbol;

            if (symbol < 16) {
                // Literal code length
                code_lengths[symbol_index] = @truncate(symbol);
                if (symbol != 0) {
                    prev_code_length = @truncate(symbol);
                }
                symbol_index += 1;
            } else if (symbol == 16) {
                // Repeat previous code length 3-6 times
                const repeat = (try bit_reader.readBits(2)) + 3;
                const end_i = @min(symbol_index + repeat, alphabet_size);
                while (symbol_index < end_i) : (symbol_index += 1) {
                    code_lengths[symbol_index] = prev_code_length;
                }
            } else if (symbol == 17) {
                // Repeat zero 3-10 times
                const repeat = (try bit_reader.readBits(3)) + 3;
                symbol_index = @min(symbol_index + repeat, alphabet_size);
            } else if (symbol == 18) {
                // Repeat zero 11-138 times
                const repeat = (try bit_reader.readBits(7)) + 11;
                symbol_index = @min(symbol_index + repeat, alphabet_size);
            }
        }
        try tree.buildFromCodeLengths(allocator, code_lengths);
    }

    const bits_at_end = bit_reader.getBitPosition();
    _ = bits_at_end;
    return tree;
}

fn decodeLZ77(
    bit_reader: *BitReader,
    pixels: *color.PixelStorage,
    width: u32,
    height: u32,
    huffman_groups: []HuffmanGroup,
    color_cache: *?ColorCache,
    color_cache_bits: u4,
    meta_huffman: ?MetaHuffman,
) !void {
    const pixel_count = @as(usize, width) * @as(usize, height);
    const data = pixels.rgba32;

    var pos: usize = 0;

    while (pos < pixel_count) {
        // Get huffman group for this position
        const group_idx = if (meta_huffman) |mh|
            mh.getGroupIndex(@intCast(pos % width), @intCast(pos / width))
        else
            0;

        if (group_idx >= huffman_groups.len) {
            return Image.ReadError.InvalidData;
        }

        const group = &huffman_groups[group_idx];

        // Read green/length symbol
        const green_symbol = try group.green.readSymbol(bit_reader);

        if (green_symbol < 256) {
            // Literal ARGB pixel
            const red = try group.red.readSymbol(bit_reader);
            const blue = try group.blue.readSymbol(bit_reader);
            const alpha = try group.alpha.readSymbol(bit_reader);

            const argb = (@as(u32, @as(u8, @truncate(alpha))) << 24) |
                (@as(u32, @as(u8, @truncate(red))) << 16) |
                (@as(u32, @as(u8, @truncate(green_symbol))) << 8) |
                @as(u32, @as(u8, @truncate(blue)));

            data[pos] = color.Rgba32{
                .r = @truncate(red),
                .g = @truncate(green_symbol),
                .b = @truncate(blue),
                .a = @truncate(alpha),
            };

            if (color_cache.*) |*cc| {
                cc.insert(argb);
            }

            pos += 1;
        } else if (green_symbol < 256 + 24) {
            // Backward reference (length, distance)
            const length_code = green_symbol - 256;
            const extra = LENGTH_EXTRA_BITS[length_code];
            const length = LENGTH_BASE[length_code] + @as(u16, @truncate(try bit_reader.readBits(extra)));

            // Read distance code
            const dist_code = try group.distance.readSymbol(bit_reader);
            const dist_extra = DISTANCE_EXTRA_BITS[dist_code];
            const dist_base = DISTANCE_BASE[dist_code];
            const distance = dist_base + try bit_reader.readBits(dist_extra);

            // Map distance using 2D distance code if < 120
            const actual_distance = if (distance <= 120)
                mapDistance(distance, width, pos)
            else
                distance - 120;

            if (actual_distance == 0 or actual_distance > pos) {
                return Image.ReadError.InvalidData;
            }

            // Copy pixels
            for (0..length) |j| {
                if (pos + j >= pixel_count) break;

                const src_idx = pos + j - actual_distance;
                data[pos + j] = data[src_idx];

                if (color_cache.*) |*cc| {
                    const px = data[pos + j];
                    const argb = (@as(u32, px.a) << 24) |
                        (@as(u32, px.r) << 16) |
                        (@as(u32, px.g) << 8) |
                        @as(u32, px.b);
                    cc.insert(argb);
                }
            }

            pos += length;
        } else {
            // Color cache lookup
            if (color_cache_bits == 0) {
                return Image.ReadError.InvalidData;
            }

            const cache_idx = green_symbol - 256 - 24;
            if (color_cache.*) |*cc| {
                const argb = cc.lookup(cache_idx);
                data[pos] = color.Rgba32{
                    .r = @truncate(argb >> 16),
                    .g = @truncate(argb >> 8),
                    .b = @truncate(argb),
                    .a = @truncate(argb >> 24),
                };
                cc.insert(argb);
            } else {
                return Image.ReadError.InvalidData;
            }

            pos += 1;
        }
    }
}

/// Map 2D distance code to linear distance
fn mapDistance(distance_code: u32, width: u32, pos: usize) usize {
    if (distance_code == 0) return 0;

    const idx = distance_code - 1;
    if (idx >= DISTANCE_MAP.len) {
        return distance_code - 120;
    }

    const dx = DISTANCE_MAP[idx][0];
    const dy = DISTANCE_MAP[idx][1];

    const x: i32 = @intCast(pos % width);
    const y: i32 = @intCast(pos / width);

    // Calculate source position
    const sx = x + dx;
    const sy = y + dy;

    if (sx < 0 or sy < 0) {
        return 1; // Default to distance 1 if out of bounds
    }

    const src_pos = @as(usize, @intCast(sy)) * width + @as(usize, @intCast(sx));
    if (src_pos >= pos) {
        return 1;
    }

    return pos - src_pos;
}

fn applyInverseTransform(
    pixels: *color.PixelStorage,
    transform: *const Transform,
    width: u32,
    height: u32,
) void {
    const data = pixels.rgba32;

    switch (transform.*) {
        .subtract_green => {
            // Add green back to red and blue
            for (data) |*pixel| {
                pixel.r +%= pixel.g;
                pixel.b +%= pixel.g;
            }
        },
        .predictor => |pred| {
            applyPredictorTransform(data, width, height, pred);
        },
        .color => |col| {
            applyColorTransform(data, width, height, col);
        },
        .color_indexing => |ci| {
            applyColorIndexingTransform(data, width, ci);
        },
    }
}

fn applyPredictorTransform(
    data: []color.Rgba32,
    width: u32,
    height: u32,
    transform: PredictorTransform,
) void {
    const block_size = @as(u32, 1) << @intCast(transform.size_bits);

    // First row: use predictor 0 (ARGB black)
    // First pixel stays as is (adds to black = no change)

    // Rest of first row: horizontal predictor (mode 1)
    for (1..width) |x| {
        data[x].r +%= data[x - 1].r;
        data[x].g +%= data[x - 1].g;
        data[x].b +%= data[x - 1].b;
        data[x].a +%= data[x - 1].a;
    }

    // Remaining rows
    for (1..height) |y| {
        const row_start = y * width;
        const prev_row = (y - 1) * width;

        // First column: vertical predictor (mode 2)
        data[row_start].r +%= data[prev_row].r;
        data[row_start].g +%= data[prev_row].g;
        data[row_start].b +%= data[prev_row].b;
        data[row_start].a +%= data[prev_row].a;

        // Rest of the row
        for (1..width) |x| {
            const idx = row_start + x;
            const block_x = x >> @intCast(transform.size_bits);
            const block_y = y >> @intCast(transform.size_bits);
            const block_idx = block_y * transform.block_width + block_x;

            // Predictor mode is in the green channel
            const mode = transform.data[block_idx].g & 0x0F;

            const left = data[idx - 1];
            const top = data[prev_row + x];
            const top_left = data[prev_row + x - 1];
            const top_right = if (x + 1 < width) data[prev_row + x + 1] else top;

            const pred = predict(mode, left, top, top_left, top_right);

            data[idx].r +%= pred.r;
            data[idx].g +%= pred.g;
            data[idx].b +%= pred.b;
            data[idx].a +%= pred.a;
        }

        _ = block_size;
    }
}

fn predict(mode: u8, left: color.Rgba32, top: color.Rgba32, top_left: color.Rgba32, top_right: color.Rgba32) color.Rgba32 {
    return switch (mode) {
        0 => .{ .r = 0, .g = 0, .b = 0, .a = 255 }, // Black
        1 => left, // Left
        2 => top, // Top
        3 => top_right, // Top-right
        4 => top_left, // Top-left
        5 => average2(average2(left, top_right), top), // Average2(Average2(L, TR), T)
        6 => average2(left, top_left), // Average2(L, TL)
        7 => average2(left, top), // Average2(L, T)
        8 => average2(top_left, top), // Average2(TL, T)
        9 => average2(top, top_right), // Average2(T, TR)
        10 => average2(average2(left, top_left), average2(top, top_right)), // Average2(Average2(L,TL), Average2(T,TR))
        11 => select(left, top, top_left), // Select(L, T, TL)
        12 => clampAddSubtractFull(left, top, top_left), // ClampAddSubtractFull(L, T, TL)
        13 => clampAddSubtractHalf(average2(left, top), top_left), // ClampAddSubtractHalf(Average2(L, T), TL)
        else => .{ .r = 0, .g = 0, .b = 0, .a = 255 },
    };
}

fn average2(a: color.Rgba32, b: color.Rgba32) color.Rgba32 {
    return .{
        .r = @intCast((@as(u16, a.r) + @as(u16, b.r)) >> 1),
        .g = @intCast((@as(u16, a.g) + @as(u16, b.g)) >> 1),
        .b = @intCast((@as(u16, a.b) + @as(u16, b.b)) >> 1),
        .a = @intCast((@as(u16, a.a) + @as(u16, b.a)) >> 1),
    };
}

fn select(left: color.Rgba32, top: color.Rgba32, top_left: color.Rgba32) color.Rgba32 {
    const pl = absDiff(top.r, top_left.r) + absDiff(top.g, top_left.g) +
        absDiff(top.b, top_left.b) + absDiff(top.a, top_left.a);
    const pt = absDiff(left.r, top_left.r) + absDiff(left.g, top_left.g) +
        absDiff(left.b, top_left.b) + absDiff(left.a, top_left.a);
    return if (pl < pt) left else top;
}

fn absDiff(a: u8, b: u8) u16 {
    return if (a > b) @as(u16, a) - @as(u16, b) else @as(u16, b) - @as(u16, a);
}

fn clampAddSubtractFull(a: color.Rgba32, b: color.Rgba32, c: color.Rgba32) color.Rgba32 {
    return .{
        .r = clamp8(@as(i16, a.r) + @as(i16, b.r) - @as(i16, c.r)),
        .g = clamp8(@as(i16, a.g) + @as(i16, b.g) - @as(i16, c.g)),
        .b = clamp8(@as(i16, a.b) + @as(i16, b.b) - @as(i16, c.b)),
        .a = clamp8(@as(i16, a.a) + @as(i16, b.a) - @as(i16, c.a)),
    };
}

fn clampAddSubtractHalf(a: color.Rgba32, b: color.Rgba32) color.Rgba32 {
    return .{
        .r = clamp8(@as(i16, a.r) + @divTrunc(@as(i16, a.r) - @as(i16, b.r), 2)),
        .g = clamp8(@as(i16, a.g) + @divTrunc(@as(i16, a.g) - @as(i16, b.g), 2)),
        .b = clamp8(@as(i16, a.b) + @divTrunc(@as(i16, a.b) - @as(i16, b.b), 2)),
        .a = clamp8(@as(i16, a.a) + @divTrunc(@as(i16, a.a) - @as(i16, b.a), 2)),
    };
}

fn clamp8(value: i16) u8 {
    return @intCast(std.math.clamp(value, 0, 255));
}

fn applyColorTransform(
    data: []color.Rgba32,
    width: u32,
    height: u32,
    transform: ColorTransform,
) void {
    for (0..height) |y| {
        for (0..width) |x| {
            const idx = y * width + x;
            const block_x = x >> @intCast(transform.size_bits);
            const block_y = y >> @intCast(transform.size_bits);
            const block_idx = block_y * transform.block_width + block_x;

            const elem = transform.data[block_idx];
            const px = &data[idx];

            // Match libwebp exactly:
            // const int8_t green = (int8_t)(argb >> 8);
            // int new_red = red & 0xff;
            // int new_blue = argb & 0xff;
            // new_red += ColorTransformDelta((int8_t)m->green_to_red, green);
            // new_red &= 0xff;
            // new_blue += ColorTransformDelta((int8_t)m->green_to_blue, green);
            // new_blue += ColorTransformDelta((int8_t)m->red_to_blue, (int8_t)new_red);
            // new_blue &= 0xff;
            const green: i8 = @bitCast(px.g);
            const green_to_red: i8 = @bitCast(elem.green_to_red);
            const green_to_blue: i8 = @bitCast(elem.green_to_blue);
            const red_to_blue: i8 = @bitCast(elem.red_to_blue);

            var new_red: i32 = @as(i32, px.r);
            var new_blue: i32 = @as(i32, px.b);

            new_red += colorTransformDelta(green_to_red, green);
            new_red &= 0xFF;

            new_blue += colorTransformDelta(green_to_blue, green);
            new_blue += colorTransformDelta(red_to_blue, @bitCast(@as(u8, @intCast(new_red))));
            new_blue &= 0xFF;

            px.r = @intCast(new_red);
            px.b = @intCast(new_blue);
        }
    }
}

fn colorTransformDelta(t: i8, c: i8) i32 {
    // Match libwebp: ColorTransformDelta(int8_t color_pred, int8_t color)
    // returns ((int)color_pred * color) >> 5
    return (@as(i32, t) * @as(i32, c)) >> 5;
}

fn applyColorIndexingTransform(
    data: []color.Rgba32,
    width: u32,
    transform: ColorIndexingTransform,
) void {
    const bits = transform.bits;

    if (bits == 0) {
        // No packing, simple palette lookup
        for (data) |*pixel| {
            const index = pixel.g;
            if (index < transform.palette.len) {
                pixel.* = transform.palette[index];
            }
        }
    } else {
        // Packed pixels - need to unpack from green channel
        // bits indicates packing: 1 = 2 pixels/byte, 2 = 4 pixels/byte, 3 = 8 pixels/byte
        // The packed data is in the first (width >> bits) * height pixels
        const packed_width = (width + (@as(u32, 1) << @intCast(bits)) - 1) >> @intCast(bits);
        const height = data.len / width;
        const packed_size = packed_width * height;

        // Sanity check
        if (packed_size > data.len or packed_size == 0) {
            return; // Avoid crash
        }

        switch (bits) {
            1 => applyColorIndexingTransformPacked(data, width, transform, 1),
            2 => applyColorIndexingTransformPacked(data, width, transform, 2),
            3 => applyColorIndexingTransformPacked(data, width, transform, 3),
            else => unreachable,
        }
    }
}

fn applyColorIndexingTransformPacked(
    data: []color.Rgba32,
    width: u32,
    transform: ColorIndexingTransform,
    comptime bits: u4,
) void {
    const pixels_per_byte = 1 << bits;
    const bits_per_pixel = 8 >> bits;
    const mask = (@as(u8, 1) << bits_per_pixel) - 1;
    const packed_width = (width + pixels_per_byte - 1) >> bits;

    // Calculate height from data length and width
    const height = data.len / width;

    // The source data is packed in packed_width * height pixels
    const packed_size = packed_width * height;

    // Ensure we don't read beyond the packed data
    if (packed_size > data.len) {
        return; // safety check
    }

    // Move packed pixels to the end of the buffer to avoid overlap
    // Copy from [0..packed_size) to [data.len - packed_size..data.len)
    const src_start: usize = 0;
    const dst_start = data.len - packed_size;

    // Move the packed data to the end
    var i: usize = packed_size;
    while (i > 0) {
        i -= 1;
        data[dst_start + i] = data[src_start + i];
    }

    // Now unpack from the end, writing from the beginning
    // extract from LSB first, shift right
    for (0..height) |y| {
        var packed_pixels: u32 = 0;
        for (0..width) |x| {
            const dst_idx = y * width + x;

            // Bounds check
            if (dst_idx >= data.len) break;

            // Load fresh packed_pixels when needed (at x=0, pixels_per_byte, 2*pixels_per_byte, ...)
            if ((x & (pixels_per_byte - 1)) == 0) {
                const packed_x = x >> bits;
                const src_idx = dst_start + y * packed_width + packed_x;

                // Bounds check
                if (src_idx >= data.len) break;

                packed_pixels = data[src_idx].g;
            }

            // Extract index from LSB
            const index: u8 = @truncate(packed_pixels & mask);
            packed_pixels >>= bits_per_pixel;

            if (index < transform.palette.len) {
                data[dst_idx] = transform.palette[index];
            }
        }
    }
}

test "bit reader" {
    const buffer = [_]u8{ 0b10110100, 0b11001010 };
    var bit_reader = BitReader.init(&buffer);

    // LSB first: first byte is 0b10110100
    // Reading 4 bits should give 0b0100 = 4
    try std.testing.expectEqual(@as(u32, 0b0100), try bit_reader.readBits(4));
    // Next 4 bits: 0b1011 = 11
    try std.testing.expectEqual(@as(u32, 0b1011), try bit_reader.readBits(4));
}

test "huffman tree simple" {
    // Test building a simple huffman tree
    var tree = HuffmanTree.init();
    defer tree.deinit(std.testing.allocator);

    // Code lengths: symbol 0 = 1 bit, symbol 1 = 1 bit
    var code_lengths = [_]u4{ 1, 1, 0, 0 };
    try tree.buildFromCodeLengths(std.testing.allocator, &code_lengths);

    // Symbol 0 should have code 0, symbol 1 should have code 1
    try std.testing.expectEqual(@as(?u16, null), tree.single_symbol);
}

test "huffman tree single symbol" {
    var tree = HuffmanTree.init();
    defer tree.deinit(std.testing.allocator);

    var code_lengths = [_]u4{ 0, 1, 0, 0 };
    try tree.buildFromCodeLengths(std.testing.allocator, &code_lengths);

    try std.testing.expectEqual(@as(?u16, 1), tree.single_symbol);
}
