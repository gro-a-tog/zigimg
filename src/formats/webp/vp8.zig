//! VP8 (WebP lossy) key frame decoder.
//!
//! This is a port of the reference decoder found in libwebp (src/dec/vp8_dec.c,
//! tree_dec.c, quant_dec.c, frame_dec.c, src/dsp/dec.c, src/dsp/upsampling.c
//! and src/dsp/yuv.h), written to produce bit-exact output, including the
//! in-loop deblocking filter and the "fancy" chroma upsampling.
//!
//! Specification: RFC 6386 (VP8 Data Format and Decoding Guide).

const std = @import("std");
const color = @import("../../color.zig");
const Image = @import("../../Image.zig");
const tables = @import("vp8_tables.zig");

const NUM_TYPES = tables.NUM_TYPES;
const NUM_BANDS = tables.NUM_BANDS;
const NUM_CTX = tables.NUM_CTX;
const NUM_PROBAS = tables.NUM_PROBAS;
const NUM_BMODES = tables.NUM_BMODES;
const NUM_MB_SEGMENTS = 4;
const MB_FEATURE_TREE_PROBS = 3;
const NUM_REF_LF_DELTAS = 4;
const NUM_MODE_LF_DELTAS = 4;
const MAX_NUM_PARTITIONS = 8;

// Intra prediction modes.
const B_DC_PRED = 0; // 4x4 modes
const B_TM_PRED = 1;
const B_VE_PRED = 2;
const B_HE_PRED = 3;
const B_RD_PRED = 4;
const B_VR_PRED = 5;
const B_LD_PRED = 6;
const B_VL_PRED = 7;
const B_HD_PRED = 8;
const B_HU_PRED = 9;
// Luma16 or UV modes
const DC_PRED = B_DC_PRED;
const V_PRED = B_VE_PRED;
const H_PRED = B_HE_PRED;
const TM_PRED = B_TM_PRED;
// special modes
const B_DC_PRED_NOTOP = 4;
const B_DC_PRED_NOLEFT = 5;
const B_DC_PRED_NOTOPLEFT = 6;

// Work buffer layout (see libwebp's vp8i_dec.h): one 16x16 luma block and two
// 8x8 chroma blocks, with room for the top/left/top-left/top-right samples.
const BPS = 32; // bytes per scan-line of the work buffer
const YUV_SIZE = BPS * 17 + BPS * 9;
const Y_OFF = BPS * 1 + 8;
const U_OFF = Y_OFF + BPS * 16 + BPS;
const V_OFF = U_OFF + 16;

//------------------------------------------------------------------------------
// Boolean entropy decoder (RFC 6386 section 7)

const BitReader = struct {
    value: u64 = 0, // current value
    range: u32 = 255 - 1, // current range minus 1. In [127, 254] interval.
    bits: i32 = -8, // number of valid bits left
    buf: []const u8,
    pos: usize = 0, // next byte to be read
    eof: bool = false, // true if input is exhausted

    const BITS = 56; // number of bits cached ahead

    fn init(buf: []const u8) BitReader {
        var br = BitReader{ .buf = buf };
        br.loadNewBytes();
        return br;
    }

    // Makes sure `value` has at least BITS bits worth of data.
    fn loadNewBytes(self: *BitReader) void {
        if (self.pos + @sizeOf(u64) <= self.buf.len) {
            // Read 'BITS' bits at a time.
            const in_bits = std.mem.readInt(u64, self.buf[self.pos..][0..8], .big);
            self.pos += BITS >> 3;
            const bits = in_bits >> (64 - BITS);
            self.value = bits | (self.value << BITS);
            self.bits += BITS;
        } else {
            self.loadFinalBytes(); // only read 8 bits at a time
        }
    }

    fn loadFinalBytes(self: *BitReader) void {
        if (self.pos < self.buf.len) {
            self.bits += 8;
            self.value = @as(u64, self.buf[self.pos]) | (self.value << 8);
            self.pos += 1;
        } else if (!self.eof) {
            self.value <<= 8;
            self.bits += 8;
            self.eof = true;
        } else {
            self.bits = 0; // This is to avoid undefined behaviour with shifts.
        }
    }

    /// Reads a bit with probability `prob` (of it being 0).
    inline fn getBit(self: *BitReader, prob: u32) bool {
        var range = self.range;
        if (self.bits < 0) {
            self.loadNewBytes();
        }
        const pos: u6 = @intCast(self.bits);
        const split = (range * prob) >> 8;
        const value: u32 = @truncate(self.value >> pos);
        const bit = value > split;
        if (bit) {
            range -= split;
            self.value -= @as(u64, split + 1) << pos;
        } else {
            range = split + 1;
        }
        {
            const shift: u5 = @intCast(7 ^ (31 - @clz(range)));
            range <<= shift;
            self.bits -= shift;
        }
        self.range = range - 1;
        return bit;
    }

    /// Simplified version of `getBit` for prob=0x80 returning the signed value
    /// `v` or `-v` depending on the bit read.
    inline fn getSigned(self: *BitReader, v: i32) i32 {
        if (self.bits < 0) {
            self.loadNewBytes();
        }
        const pos: u6 = @intCast(self.bits);
        const split = self.range >> 1;
        const value: u32 = @truncate(self.value >> pos);
        const mask: i32 = @as(i32, @bitCast(split -% value)) >> 31; // -1 or 0
        self.bits -= 1;
        self.range +%= @bitCast(mask);
        self.range |= 1;
        self.value -= @as(u64, (split + 1) & @as(u32, @bitCast(mask))) << pos;
        return (v ^ mask) - mask;
    }

    /// Reads the next value made of `num_bits` bits.
    fn getValue(self: *BitReader, num_bits: u5) u32 {
        var v: u32 = 0;
        var bits = num_bits;
        while (bits > 0) {
            bits -= 1;
            v |= @as(u32, @intFromBool(self.getBit(0x80))) << bits;
        }
        return v;
    }

    /// Reads the next value with sign-extension.
    fn getSignedValue(self: *BitReader, num_bits: u5) i32 {
        const value: i32 = @intCast(self.getValue(num_bits));
        return if (self.getBit(0x80)) -value else value;
    }
};

//------------------------------------------------------------------------------
// Headers

const SegmentHeader = struct {
    use_segment: bool = false,
    update_map: bool = false, // whether to update the segment map or not
    absolute_delta: bool = true, // absolute or delta values for quantizer and filter
    quantizer: [NUM_MB_SEGMENTS]i8 = @splat(0), // quantization changes
    filter_strength: [NUM_MB_SEGMENTS]i8 = @splat(0), // filter strength for segments
};

const FilterHeader = struct {
    simple: bool = false, // false=complex, true=simple
    level: i32 = 0, // [0..63]
    sharpness: i32 = 0, // [0..7]
    use_lf_delta: bool = false,
    ref_lf_delta: [NUM_REF_LF_DELTAS]i32 = @splat(0),
    mode_lf_delta: [NUM_MODE_LF_DELTAS]i32 = @splat(0),
};

/// All the probabilities associated to one band.
const BandProbas = struct {
    probas: [NUM_CTX][NUM_PROBAS]u8,
};

const Proba = struct {
    segments: [MB_FEATURE_TREE_PROBS]u8 = @splat(255),
    // Type: 0:Intra16-AC  1:Intra16-DC   2:Chroma   3:Intra4
    bands: [NUM_TYPES][NUM_BANDS]BandProbas = undefined,
};

/// Filter specs for one macroblock.
const FInfo = struct {
    f_limit: u8 = 0, // filter limit in [3..189], or 0 if no filtering
    f_ilevel: u8 = 0, // inner limit in [1..63]
    f_inner: bool = false, // do inner filtering?
    hev_thresh: u8 = 0, // high edge variance threshold in [0..2]
};

/// Top/Left contexts used for syntax-parsing.
const MBContext = struct {
    nz: u8 = 0, // non-zero AC/DC coeffs (4bit for luma + 4bit for chroma)
    nz_dc: u8 = 0, // non-zero DC coeff (1bit)
};

/// Dequantization matrices, [DC / AC] pairs.
const QuantMatrix = struct {
    y1_mat: [2]i32 = @splat(0),
    y2_mat: [2]i32 = @splat(0),
    uv_mat: [2]i32 = @splat(0),
};

/// Data needed to reconstruct a macroblock.
const MBData = struct {
    coeffs: [384]i16 = @splat(0), // 384 coeffs = (16+4+4) * 4*4
    is_i4x4: bool = false, // true if intra4x4
    imodes: [16]u8 = @splat(0), // one 16x16 mode (#0) or sixteen 4x4 modes
    uvmode: u8 = 0, // chroma prediction mode
    // bit-wise info about the content of each sub-4x4 blocks (in decoding order).
    // Each of the 4x4 blocks for y/u/v is associated with a 2b code according to:
    //   code=0 -> no coefficient
    //   code=1 -> only DC
    //   code=2 -> first three coefficients are non-zero
    //   code=3 -> more than three coefficients are non-zero
    non_zero_y: u32 = 0,
    non_zero_uv: u32 = 0,
    skip: bool = false,
    segment: u8 = 0,
};

/// Saved top samples, per macroblock.
const TopSamples = struct {
    y: [16]u8,
    u: [8]u8,
    v: [8]u8,
};

const kBands = [16 + 1]u8{
    0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7,
    0, // extra entry as sentinel
};

const kZigzag = [16]u8{ 0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15 };

const kCat3 = [_]u8{ 173, 148, 140 };
const kCat4 = [_]u8{ 176, 155, 140, 135 };
const kCat5 = [_]u8{ 180, 157, 141, 134, 130 };
const kCat6 = [_]u8{ 254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129 };
const kCat3456 = [4][]const u8{ &kCat3, &kCat4, &kCat5, &kCat6 };

/// Offsets of the sixteen 4x4 luma blocks in the work buffer.
const kScan = blk: {
    var scan: [16]u16 = undefined;
    for (0..16) |n| {
        scan[n] = @intCast((n & 3) * 4 + (n >> 2) * 4 * BPS);
    }
    break :blk scan;
};

// How many extra lines are needed on the MB boundary for the filter.
const kFilterExtraRows = [3]u8{ 0, 2, 8 };

//------------------------------------------------------------------------------
// Frame information

pub const Info = struct {
    width: u32,
    height: u32,
};

/// Parses the frame header to get the picture dimensions, validating the frame
/// as libwebp's VP8GetInfo() does.
pub fn getInfo(data: []const u8) !Info {
    if (data.len < 10) return error.InvalidData;
    if (!checkSignature(data[3..])) return error.InvalidData;

    const bits = @as(u32, data[0]) | (@as(u32, data[1]) << 8) | (@as(u32, data[2]) << 16);
    const key_frame = (bits & 1) == 0;
    const w = ((@as(u32, data[7]) << 8) | data[6]) & 0x3fff;
    const h = ((@as(u32, data[9]) << 8) | data[8]) & 0x3fff;

    if (!key_frame) return error.Unsupported; // Not a keyframe.
    if (((bits >> 1) & 7) > 3) return error.InvalidData; // unknown profile
    if ((bits >> 4) & 1 == 0) return error.Unsupported; // first frame is invisible!
    if ((bits >> 5) >= data.len) return error.InvalidData; // inconsistent partition length
    if (w == 0 or h == 0) return error.InvalidData;

    return .{ .width = w, .height = h };
}

fn checkSignature(data: []const u8) bool {
    return data.len >= 3 and data[0] == 0x9d and data[1] == 0x01 and data[2] == 0x2a;
}

//------------------------------------------------------------------------------
// Decoder

const Decoder = struct {
    allocator: std.mem.Allocator,

    // headers
    width: u32 = 0,
    height: u32 = 0,
    filter_hdr: FilterHeader = .{},
    segment_hdr: SegmentHeader = .{},

    // dimension, in macroblock units.
    mb_w: usize = 0,
    mb_h: usize = 0,

    // Main data source (partition 0)
    br: BitReader,
    // per-partition boolean decoders.
    num_parts_minus_one: u32 = 0,
    parts: [MAX_NUM_PARTITIONS]BitReader = undefined,

    // dequantization (one set of DC/AC dequant factor per segment)
    dqm: [NUM_MB_SEGMENTS]QuantMatrix = @splat(.{}),

    // probabilities
    proba: Proba = .{},
    use_skip_proba: bool = false,
    skip_p: u8 = 0,

    // Boundary data cache and persistent buffers.
    intra_t: []u8 = &.{}, // top intra modes values: 4 * mb_w
    intra_l: [4]u8 = @splat(B_DC_PRED), // left intra modes values
    yuv_t: []TopSamples = &.{}, // top y/u/v samples
    mb_info: []MBContext = &.{}, // contextual macroblock info (mb_w + 1), index 0 is the left context
    f_info: []FInfo = &.{}, // filter strength info, per macroblock of the whole frame
    yuv_b: [YUV_SIZE]u8 = @splat(0), // main work block for Y/U/V

    // Reconstructed (and then filtered) planes for the whole frame.
    cache_y: []u8 = &.{},
    cache_u: []u8 = &.{},
    cache_v: []u8 = &.{},
    cache_y_stride: usize = 0,
    cache_uv_stride: usize = 0,

    // Per macroblock non-persistent infos.
    mb_x: usize = 0,
    mb_y: usize = 0,
    block: MBData = .{},

    // Filtering side-info
    filter_type: u8 = 0, // 0=off, 1=simple, 2=complex
    fstrengths: [NUM_MB_SEGMENTS][2]FInfo = @splat(@splat(.{})),

    fn deinit(self: *Decoder) void {
        const allocator = self.allocator;
        if (self.intra_t.len > 0) allocator.free(self.intra_t);
        if (self.yuv_t.len > 0) allocator.free(self.yuv_t);
        if (self.mb_info.len > 0) allocator.free(self.mb_info);
        if (self.f_info.len > 0) allocator.free(self.f_info);
        if (self.cache_y.len > 0) allocator.free(self.cache_y);
        if (self.cache_u.len > 0) allocator.free(self.cache_u);
        if (self.cache_v.len > 0) allocator.free(self.cache_v);
        self.* = .{ .allocator = allocator, .br = undefined };
    }

    // Paragraph 9.3
    fn parseSegmentHeader(self: *Decoder) !void {
        const br = &self.br;
        const hdr = &self.segment_hdr;
        const proba = &self.proba;
        hdr.use_segment = br.getBit(0x80);
        if (hdr.use_segment) {
            hdr.update_map = br.getBit(0x80);
            if (br.getBit(0x80)) { // update data
                hdr.absolute_delta = br.getBit(0x80);
                for (&hdr.quantizer) |*q| {
                    q.* = if (br.getBit(0x80)) @intCast(br.getSignedValue(7)) else 0;
                }
                for (&hdr.filter_strength) |*f| {
                    f.* = if (br.getBit(0x80)) @intCast(br.getSignedValue(6)) else 0;
                }
            }
            if (hdr.update_map) {
                for (&proba.segments) |*p| {
                    p.* = if (br.getBit(0x80)) @intCast(br.getValue(8)) else 255;
                }
            }
        } else {
            hdr.update_map = false;
        }
        if (br.eof) return error.InvalidData;
    }

    // Paragraph 9.4
    fn parseFilterHeader(self: *Decoder) !void {
        const br = &self.br;
        const hdr = &self.filter_hdr;
        hdr.simple = br.getBit(0x80);
        hdr.level = @intCast(br.getValue(6));
        hdr.sharpness = @intCast(br.getValue(3));
        hdr.use_lf_delta = br.getBit(0x80);
        if (hdr.use_lf_delta) {
            if (br.getBit(0x80)) { // update lf-delta?
                for (&hdr.ref_lf_delta) |*delta| {
                    if (br.getBit(0x80)) {
                        delta.* = br.getSignedValue(6);
                    }
                }
                for (&hdr.mode_lf_delta) |*delta| {
                    if (br.getBit(0x80)) {
                        delta.* = br.getSignedValue(6);
                    }
                }
            }
        }
        self.filter_type = if (hdr.level == 0) 0 else if (hdr.simple) 1 else 2;
        if (br.eof) return error.InvalidData;
    }

    // Paragraph 9.5
    fn parsePartitions(self: *Decoder, buf: []const u8) !void {
        const br = &self.br;
        self.num_parts_minus_one = (@as(u32, 1) << @intCast(br.getValue(2))) - 1;
        const last_part = self.num_parts_minus_one;
        if (buf.len < 3 * last_part) {
            // we can't even read the sizes with sz[]! That's a failure.
            return error.InvalidData;
        }
        var part_start: usize = last_part * 3;
        var size_left: usize = buf.len - part_start;
        var sz: usize = 0;
        for (0..last_part) |p| {
            var psize: usize = @as(usize, buf[sz]) | (@as(usize, buf[sz + 1]) << 8) | (@as(usize, buf[sz + 2]) << 16);
            if (psize > size_left) psize = size_left;
            self.parts[p] = BitReader.init(buf[part_start .. part_start + psize]);
            part_start += psize;
            size_left -= psize;
            sz += 3;
        }
        self.parts[last_part] = BitReader.init(buf[part_start..]);
        if (part_start >= buf.len) return error.InvalidData; // not enough data
    }

    // Paragraph 9.6
    fn parseQuant(self: *Decoder) void {
        const br = &self.br;
        const base_q0: i32 = @intCast(br.getValue(7));
        const dqy1_dc: i32 = if (br.getBit(0x80)) br.getSignedValue(4) else 0;
        const dqy2_dc: i32 = if (br.getBit(0x80)) br.getSignedValue(4) else 0;
        const dqy2_ac: i32 = if (br.getBit(0x80)) br.getSignedValue(4) else 0;
        const dquv_dc: i32 = if (br.getBit(0x80)) br.getSignedValue(4) else 0;
        const dquv_ac: i32 = if (br.getBit(0x80)) br.getSignedValue(4) else 0;

        const hdr = &self.segment_hdr;
        for (0..NUM_MB_SEGMENTS) |i| {
            var q: i32 = undefined;
            if (hdr.use_segment) {
                q = hdr.quantizer[i];
                if (!hdr.absolute_delta) {
                    q += base_q0;
                }
            } else {
                if (i > 0) {
                    self.dqm[i] = self.dqm[0];
                    continue;
                } else {
                    q = base_q0;
                }
            }
            const m = &self.dqm[i];
            m.y1_mat[0] = tables.dc_table[clip(q + dqy1_dc, 127)];
            m.y1_mat[1] = tables.ac_table[clip(q + 0, 127)];

            m.y2_mat[0] = @as(i32, tables.dc_table[clip(q + dqy2_dc, 127)]) * 2;
            // For all x in [0..284], x*155/100 is bitwise equal to (x*101581) >> 16.
            m.y2_mat[1] = (@as(i32, tables.ac_table[clip(q + dqy2_ac, 127)]) * 101581) >> 16;
            if (m.y2_mat[1] < 8) m.y2_mat[1] = 8;

            m.uv_mat[0] = tables.dc_table[clip(q + dquv_dc, 117)];
            m.uv_mat[1] = tables.ac_table[clip(q + dquv_ac, 127)];
        }
    }

    // Paragraph 13
    fn parseProba(self: *Decoder) void {
        const br = &self.br;
        const proba = &self.proba;
        for (0..NUM_TYPES) |t| {
            for (0..NUM_BANDS) |b| {
                for (0..NUM_CTX) |c| {
                    for (0..NUM_PROBAS) |p| {
                        const v: u8 = if (br.getBit(tables.coeffs_update_proba[t][b][c][p]))
                            @intCast(br.getValue(8))
                        else
                            tables.coeffs_proba0[t][b][c][p];
                        proba.bands[t][b].probas[c][p] = v;
                    }
                }
            }
        }
        self.use_skip_proba = br.getBit(0x80);
        if (self.use_skip_proba) {
            self.skip_p = @intCast(br.getValue(8));
        }
    }

    /// Parses the frame headers (paragraphs 9.1 to 9.11 of RFC 6386).
    fn getHeaders(self: *Decoder, data: []const u8) !void {
        if (data.len < 4) return error.InvalidData; // Truncated header.

        // Paragraph 9.1
        const bits = @as(u32, data[0]) | (@as(u32, data[1]) << 8) | (@as(u32, data[2]) << 16);
        const key_frame = (bits & 1) == 0;
        const profile = (bits >> 1) & 7;
        const show = (bits >> 4) & 1;
        const partition_length = bits >> 5;
        if (profile > 3) return error.InvalidData; // Incorrect keyframe parameters.
        if (show == 0) return error.Unsupported; // Frame not displayable.
        if (!key_frame) return error.Unsupported; // Not a key frame.

        var buf = data[3..];

        // Paragraph 9.2
        if (buf.len < 7) return error.InvalidData; // cannot parse picture header
        if (!checkSignature(buf)) return error.InvalidData; // Bad code word
        self.width = ((@as(u32, buf[4]) << 8) | buf[3]) & 0x3fff;
        self.height = ((@as(u32, buf[6]) << 8) | buf[5]) & 0x3fff;
        // Note: the scaling bits (buf[4] >> 6, buf[6] >> 6) are ignored, as in libwebp.
        buf = buf[7..];
        if (self.width == 0 or self.height == 0) return error.InvalidData;

        self.mb_w = (self.width + 15) >> 4;
        self.mb_h = (self.height + 15) >> 4;

        self.proba = .{};
        self.segment_hdr = .{};

        // Check if we have all the partition #0 available, and initialize `br`
        // to read this partition (and this partition only).
        if (partition_length > buf.len) return error.InvalidData; // bad partition length
        self.br = BitReader.init(buf[0..partition_length]);
        buf = buf[partition_length..];

        _ = self.br.getBit(0x80); // colorspace (ignored)
        _ = self.br.getBit(0x80); // clamp type (ignored)
        try self.parseSegmentHeader();
        try self.parseFilterHeader();
        try self.parsePartitions(buf);

        // quantizer change
        self.parseQuant();

        _ = self.br.getBit(0x80); // ignore the value of 'update_proba'

        self.parseProba();
    }

    //--------------------------------------------------------------------------
    // Intra mode parsing (tree_dec.c)

    fn parseIntraMode(self: *Decoder) void {
        const br = &self.br;
        const top = self.intra_t[4 * self.mb_x ..][0..4];
        const left = &self.intra_l;
        const block = &self.block;

        if (self.segment_hdr.update_map) {
            // Hardcoded tree parsing
            block.segment = if (!br.getBit(self.proba.segments[0]))
                @intFromBool(br.getBit(self.proba.segments[1]))
            else
                @as(u8, @intFromBool(br.getBit(self.proba.segments[2]))) + 2;
        } else {
            block.segment = 0; // default for intra
        }
        if (self.use_skip_proba) block.skip = br.getBit(self.skip_p);

        block.is_i4x4 = !br.getBit(145);
        if (!block.is_i4x4) {
            // Hardcoded 16x16 intra-mode decision tree.
            const ymode: u8 = if (br.getBit(156))
                (if (br.getBit(128)) TM_PRED else H_PRED)
            else
                (if (br.getBit(163)) V_PRED else DC_PRED);
            block.imodes[0] = ymode;
            @memset(top, ymode);
            @memset(left, ymode);
        } else {
            var modes: usize = 0;
            for (0..4) |y| {
                var ymode = left[y];
                for (0..4) |x| {
                    const prob = &tables.bmodes_proba[top[x]][ymode];
                    // Hardcoded tree parsing
                    ymode = if (!br.getBit(prob[0]))
                        B_DC_PRED
                    else if (!br.getBit(prob[1]))
                        B_TM_PRED
                    else if (!br.getBit(prob[2]))
                        B_VE_PRED
                    else if (!br.getBit(prob[3]))
                        (if (!br.getBit(prob[4])) B_HE_PRED else (if (!br.getBit(prob[5])) B_RD_PRED else B_VR_PRED))
                    else
                        (if (!br.getBit(prob[6])) B_LD_PRED else (if (!br.getBit(prob[7])) B_VL_PRED else (if (!br.getBit(prob[8])) B_HD_PRED else B_HU_PRED)));
                    top[x] = ymode;
                }
                @memcpy(block.imodes[modes .. modes + 4], top);
                modes += 4;
                left[y] = ymode;
            }
        }
        // Hardcoded UVMode decision tree
        block.uvmode = if (!br.getBit(142))
            DC_PRED
        else if (!br.getBit(114))
            V_PRED
        else if (br.getBit(183))
            TM_PRED
        else
            H_PRED;
    }

    //--------------------------------------------------------------------------
    // Residual decoding (Paragraph 13.2 / 13.3)

    fn parseResiduals(self: *Decoder, token_br: *BitReader) bool {
        const block = &self.block;
        const q = &self.dqm[block.segment];
        const mb = &self.mb_info[1 + self.mb_x];
        const left_mb = &self.mb_info[0];
        const bands = &self.proba.bands;
        var dst: []i16 = &block.coeffs;
        var non_zero_y: u32 = 0;
        var non_zero_uv: u32 = 0;
        var first: u32 = undefined;
        var ac_proba: *const [NUM_BANDS]BandProbas = undefined;

        @memset(&block.coeffs, 0);
        if (!block.is_i4x4) { // parse DC
            var dc: [16]i16 = @splat(0);
            const ctx: u32 = @as(u32, mb.nz_dc) + left_mb.nz_dc;
            const nz = getCoeffs(token_br, &bands[1], ctx, q.y2_mat, 0, &dc);
            mb.nz_dc = @intFromBool(nz > 0);
            left_mb.nz_dc = mb.nz_dc;
            if (nz > 1) { // more than just the DC -> perform the full transform
                transformWHT(&dc, dst);
            } else { // only DC is non-zero -> inlined simplified transform
                const dc0: i16 = @intCast((@as(i32, dc[0]) + 3) >> 3);
                var i: usize = 0;
                while (i < 16 * 16) : (i += 16) dst[i] = dc0;
            }
            first = 1;
            ac_proba = &bands[0];
        } else {
            first = 0;
            ac_proba = &bands[3];
        }

        var tnz: u32 = mb.nz & 0x0f;
        var lnz: u32 = left_mb.nz & 0x0f;
        for (0..4) |_| {
            var l: u32 = lnz & 1;
            var nz_coeffs: u32 = 0;
            for (0..4) |_| {
                const ctx = l + (tnz & 1);
                const nz = getCoeffs(token_br, ac_proba, ctx, q.y1_mat, first, dst[0..16]);
                l = @intFromBool(nz > first);
                tnz = (tnz >> 1) | (l << 7);
                nz_coeffs = nzCodeBits(nz_coeffs, nz, dst[0] != 0);
                dst = dst[16..];
            }
            tnz >>= 4;
            lnz = (lnz >> 1) | (l << 7);
            non_zero_y = (non_zero_y << 8) | nz_coeffs;
        }
        var out_t_nz: u32 = tnz;
        var out_l_nz: u32 = lnz >> 4;

        var ch: u5 = 0;
        while (ch < 4) : (ch += 2) {
            var nz_coeffs: u32 = 0;
            tnz = @as(u32, mb.nz) >> (4 + ch);
            lnz = @as(u32, left_mb.nz) >> (4 + ch);
            for (0..2) |_| {
                var l: u32 = lnz & 1;
                for (0..2) |_| {
                    const ctx = l + (tnz & 1);
                    const nz = getCoeffs(token_br, &bands[2], ctx, q.uv_mat, 0, dst[0..16]);
                    l = @intFromBool(nz > 0);
                    tnz = (tnz >> 1) | (l << 3);
                    nz_coeffs = nzCodeBits(nz_coeffs, nz, dst[0] != 0);
                    dst = dst[16..];
                }
                tnz >>= 2;
                lnz = (lnz >> 1) | (l << 5);
            }
            // Note: we don't really need the per-4x4 details for U/V blocks.
            non_zero_uv |= nz_coeffs << (4 * ch);
            out_t_nz |= (tnz << 4) << ch;
            out_l_nz |= (lnz & 0xf0) << ch;
        }
        mb.nz = @truncate(out_t_nz);
        left_mb.nz = @truncate(out_l_nz);

        block.non_zero_y = non_zero_y;
        block.non_zero_uv = non_zero_uv;

        return (non_zero_y | non_zero_uv) == 0; // will be used for further optimization
    }

    /// Decodes one macroblock. Returns false if there is not enough data.
    fn decodeMB(self: *Decoder, token_br: *BitReader) bool {
        const left = &self.mb_info[0];
        const mb = &self.mb_info[1 + self.mb_x];
        const block = &self.block;
        var skip = if (self.use_skip_proba) block.skip else false;

        if (!skip) {
            skip = self.parseResiduals(token_br);
        } else {
            left.nz = 0;
            mb.nz = 0;
            if (!block.is_i4x4) {
                left.nz_dc = 0;
                mb.nz_dc = 0;
            }
            block.non_zero_y = 0;
            block.non_zero_uv = 0;
        }

        if (self.filter_type > 0) { // store filter info
            const finfo = &self.f_info[self.mb_y * self.mb_w + self.mb_x];
            finfo.* = self.fstrengths[block.segment][@intFromBool(block.is_i4x4)];
            finfo.f_inner = finfo.f_inner or !skip;
        }

        return !token_br.eof;
    }

    fn initScanline(self: *Decoder) void {
        const left = &self.mb_info[0];
        left.nz = 0;
        left.nz_dc = 0;
        @memset(&self.intra_l, B_DC_PRED);
        self.mb_x = 0;
    }

    //--------------------------------------------------------------------------
    // Frame setup (frame_dec.c)

    fn precomputeFilterStrengths(self: *Decoder) void {
        if (self.filter_type == 0) return;
        const hdr = &self.filter_hdr;
        for (0..NUM_MB_SEGMENTS) |s| {
            // First, compute the initial level
            var base_level: i32 = undefined;
            if (self.segment_hdr.use_segment) {
                base_level = self.segment_hdr.filter_strength[s];
                if (!self.segment_hdr.absolute_delta) {
                    base_level += hdr.level;
                }
            } else {
                base_level = hdr.level;
            }
            for (0..2) |i4x4| {
                const info = &self.fstrengths[s][i4x4];
                var level = base_level;
                if (hdr.use_lf_delta) {
                    level += hdr.ref_lf_delta[0];
                    if (i4x4 != 0) {
                        level += hdr.mode_lf_delta[0];
                    }
                }
                level = if (level < 0) 0 else if (level > 63) 63 else level;
                if (level > 0) {
                    var ilevel = level;
                    if (hdr.sharpness > 0) {
                        if (hdr.sharpness > 4) {
                            ilevel >>= 2;
                        } else {
                            ilevel >>= 1;
                        }
                        if (ilevel > 9 - hdr.sharpness) {
                            ilevel = 9 - hdr.sharpness;
                        }
                    }
                    if (ilevel < 1) ilevel = 1;
                    info.f_ilevel = @intCast(ilevel);
                    info.f_limit = @intCast(2 * level + ilevel);
                    info.hev_thresh = if (level >= 40) 2 else if (level >= 15) 1 else 0;
                } else {
                    info.f_limit = 0; // no filtering
                }
                info.f_inner = i4x4 != 0;
            }
        }
    }

    fn allocateMemory(self: *Decoder) !void {
        const allocator = self.allocator;
        const mb_w = self.mb_w;
        const mb_h = self.mb_h;

        self.intra_t = try allocator.alloc(u8, 4 * mb_w);
        @memset(self.intra_t, B_DC_PRED);

        self.yuv_t = try allocator.alloc(TopSamples, mb_w);

        self.mb_info = try allocator.alloc(MBContext, mb_w + 1);
        @memset(self.mb_info, .{});

        if (self.filter_type > 0) {
            self.f_info = try allocator.alloc(FInfo, mb_w * mb_h);
        }

        self.cache_y_stride = 16 * mb_w;
        self.cache_uv_stride = 8 * mb_w;
        self.cache_y = try allocator.alloc(u8, self.cache_y_stride * 16 * mb_h);
        self.cache_u = try allocator.alloc(u8, self.cache_uv_stride * 8 * mb_h);
        self.cache_v = try allocator.alloc(u8, self.cache_uv_stride * 8 * mb_h);

        self.initScanline();
    }

    //--------------------------------------------------------------------------
    // Reconstruction (frame_dec.c: ReconstructRow)

    /// Initializes the work buffer borders at the start of a macroblock row.
    fn initRowReconstruction(self: *Decoder) void {
        const yuv_b = &self.yuv_b;
        // Initialize left-most block.
        for (0..16) |j| {
            yuv_b[Y_OFF + j * BPS - 1] = 129;
        }
        for (0..8) |j| {
            yuv_b[U_OFF + j * BPS - 1] = 129;
            yuv_b[V_OFF + j * BPS - 1] = 129;
        }

        // Init top-left sample on left column too.
        if (self.mb_y > 0) {
            yuv_b[Y_OFF - 1 - BPS] = 129;
            yuv_b[U_OFF - 1 - BPS] = 129;
            yuv_b[V_OFF - 1 - BPS] = 129;
        } else {
            // we only need to do this init once at block (0,0).
            // Afterward, it remains valid for the whole topmost row.
            @memset(yuv_b[Y_OFF - BPS - 1 ..][0 .. 16 + 4 + 1], 127);
            @memset(yuv_b[U_OFF - BPS - 1 ..][0 .. 8 + 1], 127);
            @memset(yuv_b[V_OFF - BPS - 1 ..][0 .. 8 + 1], 127);
        }
    }

    /// Reconstructs the current macroblock into the work buffer and copies it
    /// to the frame planes.
    fn reconstructMB(self: *Decoder) void {
        const yuv_b = &self.yuv_b;
        const block = &self.block;
        const mb_x = self.mb_x;
        const mb_y = self.mb_y;

        // Rotate in the left samples from previously decoded block. We move four
        // pixels at a time for alignment reason, and because of in-loop filter.
        if (mb_x > 0) {
            var j: isize = -1;
            while (j < 16) : (j += 1) {
                const row: usize = @intCast(@as(isize, Y_OFF) + j * BPS);
                @memcpy(yuv_b[row - 4 .. row], yuv_b[row + 12 .. row + 16]);
            }
            j = -1;
            while (j < 8) : (j += 1) {
                const urow: usize = @intCast(@as(isize, U_OFF) + j * BPS);
                const vrow: usize = @intCast(@as(isize, V_OFF) + j * BPS);
                @memcpy(yuv_b[urow - 4 .. urow], yuv_b[urow + 4 .. urow + 8]);
                @memcpy(yuv_b[vrow - 4 .. vrow], yuv_b[vrow + 4 .. vrow + 8]);
            }
        }
        {
            // bring top samples into the cache
            const top_yuv = self.yuv_t[mb_x..];
            const coeffs = &block.coeffs;
            var bits = block.non_zero_y;

            if (mb_y > 0) {
                @memcpy(yuv_b[Y_OFF - BPS ..][0..16], &top_yuv[0].y);
                @memcpy(yuv_b[U_OFF - BPS ..][0..8], &top_yuv[0].u);
                @memcpy(yuv_b[V_OFF - BPS ..][0..8], &top_yuv[0].v);
            }

            // predict and add residuals
            if (block.is_i4x4) { // 4x4
                const top_right = yuv_b[Y_OFF - BPS + 16 ..][0..4];

                if (mb_y > 0) {
                    if (mb_x >= self.mb_w - 1) { // on rightmost border
                        @memset(top_right, top_yuv[0].y[15]);
                    } else {
                        @memcpy(top_right, top_yuv[1].y[0..4]);
                    }
                }
                // replicate the top-right pixels below (rows 3, 7 and 11), so
                // that the right-most sub-blocks of every sub-block row use the
                // same top-right samples.
                const tr: [4]u8 = top_right.*;
                yuv_b[Y_OFF - BPS + 16 + 4 * BPS ..][0..4].* = tr;
                yuv_b[Y_OFF - BPS + 16 + 8 * BPS ..][0..4].* = tr;
                yuv_b[Y_OFF - BPS + 16 + 12 * BPS ..][0..4].* = tr;

                // predict and add residuals for all 4x4 blocks in turn.
                for (0..16) |n| {
                    const dst = Y_OFF + kScan[n];
                    predLuma4(block.imodes[n], yuv_b, dst);
                    doTransform(bits, coeffs[n * 16 ..][0..16], yuv_b, dst);
                    bits <<= 2;
                }
            } else { // 16x16
                const pred_func = checkMode(mb_x, mb_y, block.imodes[0]);
                predLuma16(pred_func, yuv_b, Y_OFF);
                if (bits != 0) {
                    for (0..16) |n| {
                        doTransform(bits, coeffs[n * 16 ..][0..16], yuv_b, Y_OFF + kScan[n]);
                        bits <<= 2;
                    }
                }
            }
            {
                // Chroma
                const bits_uv = block.non_zero_uv;
                const pred_func = checkMode(mb_x, mb_y, block.uvmode);
                predChroma8(pred_func, yuv_b, U_OFF);
                predChroma8(pred_func, yuv_b, V_OFF);
                doUVTransform(bits_uv >> 0, coeffs[16 * 16 ..][0..64], yuv_b, U_OFF);
                doUVTransform(bits_uv >> 8, coeffs[20 * 16 ..][0..64], yuv_b, V_OFF);
            }

            // stash away top samples for next block
            if (mb_y < self.mb_h - 1) {
                top_yuv[0].y = yuv_b[Y_OFF + 15 * BPS ..][0..16].*;
                top_yuv[0].u = yuv_b[U_OFF + 7 * BPS ..][0..8].*;
                top_yuv[0].v = yuv_b[V_OFF + 7 * BPS ..][0..8].*;
            }
        }
        // Transfer reconstructed samples from yuv_b cache to final destination.
        {
            const y_offset = mb_y * 16 * self.cache_y_stride;
            const uv_offset = mb_y * 8 * self.cache_uv_stride;
            const y_out = y_offset + mb_x * 16;
            const u_out = uv_offset + mb_x * 8;
            for (0..16) |j| {
                @memcpy(self.cache_y[y_out + j * self.cache_y_stride ..][0..16], yuv_b[Y_OFF + j * BPS ..][0..16]);
            }
            for (0..8) |j| {
                @memcpy(self.cache_u[u_out + j * self.cache_uv_stride ..][0..8], yuv_b[U_OFF + j * BPS ..][0..8]);
                @memcpy(self.cache_v[u_out + j * self.cache_uv_stride ..][0..8], yuv_b[V_OFF + j * BPS ..][0..8]);
            }
        }
    }

    //--------------------------------------------------------------------------
    // Filtering (frame_dec.c: DoFilter)

    fn doFilter(self: *Decoder, mb_x: usize, mb_y: usize) void {
        const y_bps = self.cache_y_stride;
        const f_info = &self.f_info[mb_y * self.mb_w + mb_x];
        const y_dst = mb_y * 16 * y_bps + mb_x * 16;
        const ilevel: i32 = f_info.f_ilevel;
        const limit: i32 = f_info.f_limit;
        if (limit == 0) {
            return;
        }
        std.debug.assert(limit >= 3);
        if (self.filter_type == 1) { // simple
            if (mb_x > 0) {
                simpleHFilter16(self.cache_y, y_dst, y_bps, limit + 4);
            }
            if (f_info.f_inner) {
                simpleHFilter16i(self.cache_y, y_dst, y_bps, limit);
            }
            if (mb_y > 0) {
                simpleVFilter16(self.cache_y, y_dst, y_bps, limit + 4);
            }
            if (f_info.f_inner) {
                simpleVFilter16i(self.cache_y, y_dst, y_bps, limit);
            }
        } else { // complex
            const uv_bps = self.cache_uv_stride;
            const uv_dst = mb_y * 8 * uv_bps + mb_x * 8;
            const hev_thresh: i32 = f_info.hev_thresh;
            if (mb_x > 0) {
                hFilter16(self.cache_y, y_dst, y_bps, limit + 4, ilevel, hev_thresh);
                hFilter8(self.cache_u, self.cache_v, uv_dst, uv_bps, limit + 4, ilevel, hev_thresh);
            }
            if (f_info.f_inner) {
                hFilter16i(self.cache_y, y_dst, y_bps, limit, ilevel, hev_thresh);
                hFilter8i(self.cache_u, self.cache_v, uv_dst, uv_bps, limit, ilevel, hev_thresh);
            }
            if (mb_y > 0) {
                vFilter16(self.cache_y, y_dst, y_bps, limit + 4, ilevel, hev_thresh);
                vFilter8(self.cache_u, self.cache_v, uv_dst, uv_bps, limit + 4, ilevel, hev_thresh);
            }
            if (f_info.f_inner) {
                vFilter16i(self.cache_y, y_dst, y_bps, limit, ilevel, hev_thresh);
                vFilter8i(self.cache_u, self.cache_v, uv_dst, uv_bps, limit, ilevel, hev_thresh);
            }
        }
    }

    //--------------------------------------------------------------------------
    // Main loop

    fn parseFrame(self: *Decoder) !void {
        self.mb_y = 0;
        while (self.mb_y < self.mb_h) : (self.mb_y += 1) {
            // Parse bitstream for this row.
            const token_br = &self.parts[self.mb_y & self.num_parts_minus_one];
            self.initRowReconstruction();
            self.mb_x = 0;
            while (self.mb_x < self.mb_w) : (self.mb_x += 1) {
                self.parseIntraMode();
                if (self.br.eof) return error.InvalidData; // Premature end-of-partition0 encountered.
                if (!self.decodeMB(token_br)) return error.InvalidData; // Premature end-of-file encountered.
                if (debug_trace) {
                    const b = &self.block;
                    std.debug.print("mb {d},{d}: seg={d} skip={} i4x4={} modes={any} uv={d} nzy={x} nzuv={x}\n", .{ self.mb_x, self.mb_y, b.segment, b.skip, b.is_i4x4, b.imodes, b.uvmode, b.non_zero_y, b.non_zero_uv });
                }
                self.reconstructMB();
            }
            self.initScanline(); // Prepare for next scanline
        }

        // Filter the whole frame, macroblock by macroblock in decoding order.
        // (Intra prediction only ever uses unfiltered samples, so this is
        // equivalent to the row-delayed filtering of the reference decoder.)
        if (self.filter_type > 0) {
            for (0..self.mb_h) |mb_y| {
                for (0..self.mb_w) |mb_x| {
                    self.doFilter(mb_x, mb_y);
                }
            }
        }
    }
};

inline fn clip(v: i32, max: i32) usize {
    return @intCast(if (v < 0) 0 else if (v > max) max else v);
}

fn checkMode(mb_x: usize, mb_y: usize, mode: u8) u8 {
    if (mode == B_DC_PRED) {
        if (mb_x == 0) {
            return if (mb_y == 0) B_DC_PRED_NOTOPLEFT else B_DC_PRED_NOLEFT;
        } else {
            return if (mb_y == 0) B_DC_PRED_NOTOP else B_DC_PRED;
        }
    }
    return mode;
}

inline fn nzCodeBits(nz_coeffs_in: u32, nz: u32, dc_nz: bool) u32 {
    var nz_coeffs = nz_coeffs_in << 2;
    nz_coeffs |= if (nz > 3) 3 else if (nz > 1) 2 else @as(u32, @intFromBool(dc_nz));
    return nz_coeffs;
}

// See section 13-2: https://datatracker.ietf.org/doc/html/rfc6386#section-13.2
fn getLargeValue(br: *BitReader, p: *const [NUM_PROBAS]u8) i32 {
    var v: i32 = undefined;
    if (!br.getBit(p[3])) {
        if (!br.getBit(p[4])) {
            v = 2;
        } else {
            v = 3 + @as(i32, @intFromBool(br.getBit(p[5])));
        }
    } else {
        if (!br.getBit(p[6])) {
            if (!br.getBit(p[7])) {
                v = 5 + @as(i32, @intFromBool(br.getBit(159)));
            } else {
                v = 7 + 2 * @as(i32, @intFromBool(br.getBit(165)));
                v += @intFromBool(br.getBit(145));
            }
        } else {
            const bit1: u32 = @intFromBool(br.getBit(p[8]));
            const bit0: u32 = @intFromBool(br.getBit(p[9 + bit1]));
            const cat = 2 * bit1 + bit0;
            v = 0;
            for (kCat3456[cat]) |tab| {
                v += v + @as(i32, @intFromBool(br.getBit(tab)));
            }
            v += 3 + (@as(i32, 8) << @intCast(cat));
        }
    }
    return v;
}

/// Returns the position of the last non-zero coeff plus one.
fn getCoeffs(br: *BitReader, prob: *const [NUM_BANDS]BandProbas, ctx: u32, dq: [2]i32, n_in: u32, out: *[16]i16) u32 {
    var n = n_in;
    var p: *const [NUM_PROBAS]u8 = &prob[kBands[n]].probas[ctx];
    while (n < 16) : (n += 1) {
        if (!br.getBit(p[0])) {
            return n; // previous coeff was last non-zero coeff
        }
        while (!br.getBit(p[1])) { // sequence of zero coeffs
            n += 1;
            if (n == 16) return 16;
            p = &prob[kBands[n]].probas[0];
        }
        { // non zero coeff
            const p_ctx = &prob[kBands[n + 1]].probas;
            var v: i32 = undefined;
            if (!br.getBit(p[2])) {
                v = 1;
                p = &p_ctx[1];
            } else {
                v = getLargeValue(br, p);
                p = &p_ctx[2];
            }
            const coeff = br.getSigned(v) *% dq[@intFromBool(n > 0)];
            // Stored as 16 bits, truncating like the reference decoder.
            out[kZigzag[n]] = @bitCast(@as(u16, @truncate(@as(u32, @bitCast(coeff)))));
        }
    }
    return 16;
}

//------------------------------------------------------------------------------
// Transforms (Paragraph 14.4)

const TRANSFORM_AC3_C1 = 20091;
const TRANSFORM_AC3_C2 = 35468;

// Both products wrap as in libwebp: with 16-bit coefficients at the end of their
// range, the first pass of `transformOne` leaves more than the second can take.
inline fn mul1(a: i32) i32 {
    return ((a *% TRANSFORM_AC3_C1) >> 16) + a;
}

inline fn mul2(a: i32) i32 {
    return (a *% TRANSFORM_AC3_C2) >> 16;
}

inline fn clip8b(v: i32) u8 {
    return if ((v & ~@as(i32, 0xff)) == 0) @intCast(v) else if (v < 0) 0 else 255;
}

inline fn store(dst: []u8, p: usize, x: usize, y: usize, v: i32) void {
    const index = p + x + y * BPS;
    dst[index] = clip8b(@as(i32, dst[index]) + (v >> 3));
}

fn transformOne(in: *const [16]i16, dst: []u8, p: usize) void {
    var c: [4 * 4]i32 = undefined;
    for (0..4) |i| { // vertical pass
        const a = @as(i32, in[0 + i]) + in[8 + i];
        const b = @as(i32, in[0 + i]) - in[8 + i];
        const cc = mul2(in[4 + i]) - mul1(in[12 + i]);
        const d = mul1(in[4 + i]) + mul2(in[12 + i]);
        c[4 * i + 0] = a + d;
        c[4 * i + 1] = b + cc;
        c[4 * i + 2] = b - cc;
        c[4 * i + 3] = a - d;
    }
    for (0..4) |i| { // horizontal pass
        const dc = c[i] + 4;
        const a = dc + c[8 + i];
        const b = dc - c[8 + i];
        const cc = mul2(c[4 + i]) - mul1(c[12 + i]);
        const d = mul1(c[4 + i]) + mul2(c[12 + i]);
        store(dst, p, 0, i, a + d);
        store(dst, p, 1, i, b + cc);
        store(dst, p, 2, i, b - cc);
        store(dst, p, 3, i, a - d);
    }
}

// Simplified transform when only in[0], in[1] and in[4] are non-zero
fn transformAC3(in: *const [16]i16, dst: []u8, p: usize) void {
    const a = @as(i32, in[0]) + 4;
    const c4 = mul2(in[4]);
    const d4 = mul1(in[4]);
    const c1 = mul2(in[1]);
    const d1 = mul1(in[1]);
    store2(dst, p, 0, a + d4, d1, c1);
    store2(dst, p, 1, a + c4, d1, c1);
    store2(dst, p, 2, a - c4, d1, c1);
    store2(dst, p, 3, a - d4, d1, c1);
}

inline fn store2(dst: []u8, p: usize, y: usize, dc: i32, d: i32, c: i32) void {
    store(dst, p, 0, y, dc + d);
    store(dst, p, 1, y, dc + c);
    store(dst, p, 2, y, dc - c);
    store(dst, p, 3, y, dc - d);
}

fn transformDC(in: *const [16]i16, dst: []u8, p: usize) void {
    const dc = @as(i32, in[0]) + 4;
    for (0..4) |j| {
        for (0..4) |i| {
            store(dst, p, i, j, dc);
        }
    }
}

fn transformUV(in: *const [64]i16, dst: []u8, p: usize) void {
    transformOne(in[0..16], dst, p);
    transformOne(in[16..32], dst, p + 4);
    transformOne(in[32..48], dst, p + 4 * BPS);
    transformOne(in[48..64], dst, p + 4 * BPS + 4);
}

fn transformDCUV(in: *const [64]i16, dst: []u8, p: usize) void {
    if (in[0 * 16] != 0) transformDC(in[0..16], dst, p);
    if (in[1 * 16] != 0) transformDC(in[16..32], dst, p + 4);
    if (in[2 * 16] != 0) transformDC(in[32..48], dst, p + 4 * BPS);
    if (in[3 * 16] != 0) transformDC(in[48..64], dst, p + 4 * BPS + 4);
}

// Paragraph 14.3: inverse Walsh-Hadamard transform of the DC coefficients.
// The results are cut to 16 bits as in libwebp.
fn transformWHT(in: *const [16]i16, out: []i16) void {
    var tmp: [16]i32 = undefined;
    for (0..4) |i| {
        const a0 = @as(i32, in[0 + i]) + in[12 + i];
        const a1 = @as(i32, in[4 + i]) + in[8 + i];
        const a2 = @as(i32, in[4 + i]) - in[8 + i];
        const a3 = @as(i32, in[0 + i]) - in[12 + i];
        tmp[0 + i] = a0 + a1;
        tmp[8 + i] = a0 - a1;
        tmp[4 + i] = a3 + a2;
        tmp[12 + i] = a3 - a2;
    }
    for (0..4) |i| {
        const dc = tmp[0 + i * 4] + 3; // w/ rounder
        const a0 = dc + tmp[3 + i * 4];
        const a1 = tmp[1 + i * 4] + tmp[2 + i * 4];
        const a2 = tmp[1 + i * 4] - tmp[2 + i * 4];
        const a3 = dc - tmp[3 + i * 4];
        const base = i * 64;
        out[base + 0] = @truncate((a0 + a1) >> 3);
        out[base + 16] = @truncate((a3 + a2) >> 3);
        out[base + 32] = @truncate((a0 - a1) >> 3);
        out[base + 48] = @truncate((a3 - a2) >> 3);
    }
}

inline fn doTransform(bits: u32, src: *const [16]i16, dst: []u8, p: usize) void {
    switch (bits >> 30) {
        3 => transformOne(src, dst, p),
        2 => transformAC3(src, dst, p),
        1 => transformDC(src, dst, p),
        else => {},
    }
}

fn doUVTransform(bits: u32, src: *const [64]i16, dst: []u8, p: usize) void {
    if (bits & 0xff != 0) { // any non-zero coeff at all?
        if (bits & 0xaa != 0) { // any non-zero AC coefficient?
            transformUV(src, dst, p); // note we don't use the AC3 variant for U/V
        } else {
            transformDCUV(src, dst, p);
        }
    }
}

//------------------------------------------------------------------------------
// Intra predictions (Paragraph 12). `dst` is the work buffer and `p` the
// offset of the block's top-left pixel; neighbours live at negative offsets.

inline fn trueMotion(dst: []u8, p: usize, size: usize) void {
    const top = p - BPS;
    const top_left: i32 = dst[top - 1];
    for (0..size) |y| {
        const left: i32 = dst[p + y * BPS - 1];
        const delta = left - top_left;
        for (0..size) |x| {
            dst[p + y * BPS + x] = clip8b(@as(i32, dst[top + x]) + delta);
        }
    }
}

fn predLuma16(mode: u8, dst: []u8, p: usize) void {
    switch (mode) {
        DC_PRED => { // DC
            var dc: u32 = 16;
            for (0..16) |j| {
                dc += @as(u32, dst[p - 1 + j * BPS]) + dst[p + j - BPS];
            }
            put16(@intCast(dc >> 5), dst, p);
        },
        TM_PRED => trueMotion(dst, p, 16),
        V_PRED => { // vertical
            for (0..16) |j| {
                @memcpy(dst[p + j * BPS ..][0..16], dst[p - BPS ..][0..16]);
            }
        },
        H_PRED => { // horizontal
            for (0..16) |j| {
                @memset(dst[p + j * BPS ..][0..16], dst[p + j * BPS - 1]);
            }
        },
        B_DC_PRED_NOTOP => { // DC with top samples not available
            var dc: u32 = 8;
            for (0..16) |j| {
                dc += dst[p - 1 + j * BPS];
            }
            put16(@intCast(dc >> 4), dst, p);
        },
        B_DC_PRED_NOLEFT => { // DC with left samples not available
            var dc: u32 = 8;
            for (0..16) |i| {
                dc += dst[p + i - BPS];
            }
            put16(@intCast(dc >> 4), dst, p);
        },
        B_DC_PRED_NOTOPLEFT => put16(0x80, dst, p), // DC with no top and left samples
        else => unreachable,
    }
}

inline fn put16(v: u8, dst: []u8, p: usize) void {
    for (0..16) |j| {
        @memset(dst[p + j * BPS ..][0..16], v);
    }
}

fn predChroma8(mode: u8, dst: []u8, p: usize) void {
    switch (mode) {
        DC_PRED => { // DC
            var dc0: u32 = 8;
            for (0..8) |i| {
                dc0 += @as(u32, dst[p + i - BPS]) + dst[p - 1 + i * BPS];
            }
            put8x8uv(@intCast(dc0 >> 4), dst, p);
        },
        TM_PRED => trueMotion(dst, p, 8),
        V_PRED => { // vertical
            for (0..8) |j| {
                @memcpy(dst[p + j * BPS ..][0..8], dst[p - BPS ..][0..8]);
            }
        },
        H_PRED => { // horizontal
            for (0..8) |j| {
                @memset(dst[p + j * BPS ..][0..8], dst[p + j * BPS - 1]);
            }
        },
        B_DC_PRED_NOTOP => { // DC with no top samples
            var dc0: u32 = 4;
            for (0..8) |i| {
                dc0 += dst[p - 1 + i * BPS];
            }
            put8x8uv(@intCast(dc0 >> 3), dst, p);
        },
        B_DC_PRED_NOLEFT => { // DC with no left samples
            var dc0: u32 = 4;
            for (0..8) |i| {
                dc0 += dst[p + i - BPS];
            }
            put8x8uv(@intCast(dc0 >> 3), dst, p);
        },
        B_DC_PRED_NOTOPLEFT => put8x8uv(0x80, dst, p), // DC with nothing
        else => unreachable,
    }
}

inline fn put8x8uv(v: u8, dst: []u8, p: usize) void {
    for (0..8) |j| {
        @memset(dst[p + j * BPS ..][0..8], v);
    }
}

inline fn avg3(a: u32, b: u32, c: u32) u8 {
    return @intCast((a + 2 * b + c + 2) >> 2);
}

inline fn avg2(a: u32, b: u32) u8 {
    return @intCast((a + b + 1) >> 1);
}

inline fn dstSet(dst: []u8, p: usize, x: usize, y: usize, v: u8) void {
    dst[p + x + y * BPS] = v;
}

fn predLuma4(mode: u8, dst: []u8, p: usize) void {
    const top = p - BPS;
    switch (mode) {
        B_DC_PRED => { // DC
            var dc: u32 = 4;
            for (0..4) |i| dc += @as(u32, dst[top + i]) + dst[p - 1 + i * BPS];
            dc >>= 3;
            for (0..4) |i| @memset(dst[p + i * BPS ..][0..4], @intCast(dc));
        },
        B_TM_PRED => trueMotion(dst, p, 4),
        B_VE_PRED => { // vertical
            const vals = [4]u8{
                avg3(dst[top - 1], dst[top + 0], dst[top + 1]),
                avg3(dst[top + 0], dst[top + 1], dst[top + 2]),
                avg3(dst[top + 1], dst[top + 2], dst[top + 3]),
                avg3(dst[top + 2], dst[top + 3], dst[top + 4]),
            };
            for (0..4) |i| {
                dst[p + i * BPS ..][0..4].* = vals;
            }
        },
        B_HE_PRED => { // horizontal
            const A: u32 = dst[p - 1 - BPS];
            const B: u32 = dst[p - 1];
            const C: u32 = dst[p - 1 + BPS];
            const D: u32 = dst[p - 1 + 2 * BPS];
            const E: u32 = dst[p - 1 + 3 * BPS];
            @memset(dst[p + 0 * BPS ..][0..4], avg3(A, B, C));
            @memset(dst[p + 1 * BPS ..][0..4], avg3(B, C, D));
            @memset(dst[p + 2 * BPS ..][0..4], avg3(C, D, E));
            @memset(dst[p + 3 * BPS ..][0..4], avg3(D, E, E));
        },
        B_RD_PRED => { // Down-right
            const I: u32 = dst[p - 1 + 0 * BPS];
            const J: u32 = dst[p - 1 + 1 * BPS];
            const K: u32 = dst[p - 1 + 2 * BPS];
            const L: u32 = dst[p - 1 + 3 * BPS];
            const X: u32 = dst[p - 1 - BPS];
            const A: u32 = dst[top + 0];
            const B: u32 = dst[top + 1];
            const C: u32 = dst[top + 2];
            const D: u32 = dst[top + 3];
            dstSet(dst, p, 0, 3, avg3(J, K, L));
            const vb = avg3(I, J, K);
            dstSet(dst, p, 1, 3, vb);
            dstSet(dst, p, 0, 2, vb);
            const v2 = avg3(X, I, J);
            dstSet(dst, p, 2, 3, v2);
            dstSet(dst, p, 1, 2, v2);
            dstSet(dst, p, 0, 1, v2);
            const v3 = avg3(A, X, I);
            dstSet(dst, p, 3, 3, v3);
            dstSet(dst, p, 2, 2, v3);
            dstSet(dst, p, 1, 1, v3);
            dstSet(dst, p, 0, 0, v3);
            const v4 = avg3(B, A, X);
            dstSet(dst, p, 3, 2, v4);
            dstSet(dst, p, 2, 1, v4);
            dstSet(dst, p, 1, 0, v4);
            const v5 = avg3(C, B, A);
            dstSet(dst, p, 3, 1, v5);
            dstSet(dst, p, 2, 0, v5);
            dstSet(dst, p, 3, 0, avg3(D, C, B));
        },
        B_LD_PRED => { // Down-Left
            const A: u32 = dst[top + 0];
            const B: u32 = dst[top + 1];
            const C: u32 = dst[top + 2];
            const D: u32 = dst[top + 3];
            const E: u32 = dst[top + 4];
            const F: u32 = dst[top + 5];
            const G: u32 = dst[top + 6];
            const H: u32 = dst[top + 7];
            dstSet(dst, p, 0, 0, avg3(A, B, C));
            const vb = avg3(B, C, D);
            dstSet(dst, p, 1, 0, vb);
            dstSet(dst, p, 0, 1, vb);
            const v2 = avg3(C, D, E);
            dstSet(dst, p, 2, 0, v2);
            dstSet(dst, p, 1, 1, v2);
            dstSet(dst, p, 0, 2, v2);
            const v3 = avg3(D, E, F);
            dstSet(dst, p, 3, 0, v3);
            dstSet(dst, p, 2, 1, v3);
            dstSet(dst, p, 1, 2, v3);
            dstSet(dst, p, 0, 3, v3);
            const v4 = avg3(E, F, G);
            dstSet(dst, p, 3, 1, v4);
            dstSet(dst, p, 2, 2, v4);
            dstSet(dst, p, 1, 3, v4);
            const v5 = avg3(F, G, H);
            dstSet(dst, p, 3, 2, v5);
            dstSet(dst, p, 2, 3, v5);
            dstSet(dst, p, 3, 3, avg3(G, H, H));
        },
        B_VR_PRED => { // Vertical-Right
            const I: u32 = dst[p - 1 + 0 * BPS];
            const J: u32 = dst[p - 1 + 1 * BPS];
            const K: u32 = dst[p - 1 + 2 * BPS];
            const X: u32 = dst[p - 1 - BPS];
            const A: u32 = dst[top + 0];
            const B: u32 = dst[top + 1];
            const C: u32 = dst[top + 2];
            const D: u32 = dst[top + 3];
            const vb = avg2(X, A);
            dstSet(dst, p, 0, 0, vb);
            dstSet(dst, p, 1, 2, vb);
            const v2 = avg2(A, B);
            dstSet(dst, p, 1, 0, v2);
            dstSet(dst, p, 2, 2, v2);
            const v3 = avg2(B, C);
            dstSet(dst, p, 2, 0, v3);
            dstSet(dst, p, 3, 2, v3);
            dstSet(dst, p, 3, 0, avg2(C, D));

            dstSet(dst, p, 0, 3, avg3(K, J, I));
            dstSet(dst, p, 0, 2, avg3(J, I, X));
            const v4 = avg3(I, X, A);
            dstSet(dst, p, 0, 1, v4);
            dstSet(dst, p, 1, 3, v4);
            const v5 = avg3(X, A, B);
            dstSet(dst, p, 1, 1, v5);
            dstSet(dst, p, 2, 3, v5);
            const v6 = avg3(A, B, C);
            dstSet(dst, p, 2, 1, v6);
            dstSet(dst, p, 3, 3, v6);
            dstSet(dst, p, 3, 1, avg3(B, C, D));
        },
        B_VL_PRED => { // Vertical-Left
            const A: u32 = dst[top + 0];
            const B: u32 = dst[top + 1];
            const C: u32 = dst[top + 2];
            const D: u32 = dst[top + 3];
            const E: u32 = dst[top + 4];
            const F: u32 = dst[top + 5];
            const G: u32 = dst[top + 6];
            const H: u32 = dst[top + 7];
            dstSet(dst, p, 0, 0, avg2(A, B));
            const vb = avg2(B, C);
            dstSet(dst, p, 1, 0, vb);
            dstSet(dst, p, 0, 2, vb);
            const v2 = avg2(C, D);
            dstSet(dst, p, 2, 0, v2);
            dstSet(dst, p, 1, 2, v2);
            const v3 = avg2(D, E);
            dstSet(dst, p, 3, 0, v3);
            dstSet(dst, p, 2, 2, v3);

            dstSet(dst, p, 0, 1, avg3(A, B, C));
            const v4 = avg3(B, C, D);
            dstSet(dst, p, 1, 1, v4);
            dstSet(dst, p, 0, 3, v4);
            const v5 = avg3(C, D, E);
            dstSet(dst, p, 2, 1, v5);
            dstSet(dst, p, 1, 3, v5);
            const v6 = avg3(D, E, F);
            dstSet(dst, p, 3, 1, v6);
            dstSet(dst, p, 2, 3, v6);
            dstSet(dst, p, 3, 2, avg3(E, F, G));
            dstSet(dst, p, 3, 3, avg3(F, G, H));
        },
        B_HD_PRED => { // Horizontal-Down
            const I: u32 = dst[p - 1 + 0 * BPS];
            const J: u32 = dst[p - 1 + 1 * BPS];
            const K: u32 = dst[p - 1 + 2 * BPS];
            const L: u32 = dst[p - 1 + 3 * BPS];
            const X: u32 = dst[p - 1 - BPS];
            const A: u32 = dst[top + 0];
            const B: u32 = dst[top + 1];
            const C: u32 = dst[top + 2];

            const vb = avg2(I, X);
            dstSet(dst, p, 0, 0, vb);
            dstSet(dst, p, 2, 1, vb);
            const v2 = avg2(J, I);
            dstSet(dst, p, 0, 1, v2);
            dstSet(dst, p, 2, 2, v2);
            const v3 = avg2(K, J);
            dstSet(dst, p, 0, 2, v3);
            dstSet(dst, p, 2, 3, v3);
            dstSet(dst, p, 0, 3, avg2(L, K));

            dstSet(dst, p, 3, 0, avg3(A, B, C));
            dstSet(dst, p, 2, 0, avg3(X, A, B));
            const v4 = avg3(I, X, A);
            dstSet(dst, p, 1, 0, v4);
            dstSet(dst, p, 3, 1, v4);
            const v5 = avg3(J, I, X);
            dstSet(dst, p, 1, 1, v5);
            dstSet(dst, p, 3, 2, v5);
            const v6 = avg3(K, J, I);
            dstSet(dst, p, 1, 2, v6);
            dstSet(dst, p, 3, 3, v6);
            dstSet(dst, p, 1, 3, avg3(L, K, J));
        },
        B_HU_PRED => { // Horizontal-Up
            const I: u32 = dst[p - 1 + 0 * BPS];
            const J: u32 = dst[p - 1 + 1 * BPS];
            const K: u32 = dst[p - 1 + 2 * BPS];
            const L: u32 = dst[p - 1 + 3 * BPS];
            dstSet(dst, p, 0, 0, avg2(I, J));
            const vb = avg2(J, K);
            dstSet(dst, p, 2, 0, vb);
            dstSet(dst, p, 0, 1, vb);
            const v2 = avg2(K, L);
            dstSet(dst, p, 2, 1, v2);
            dstSet(dst, p, 0, 2, v2);
            dstSet(dst, p, 1, 0, avg3(I, J, K));
            const v3 = avg3(J, K, L);
            dstSet(dst, p, 3, 0, v3);
            dstSet(dst, p, 1, 1, v3);
            const v4 = avg3(K, L, L);
            dstSet(dst, p, 3, 1, v4);
            dstSet(dst, p, 1, 2, v4);
            const l: u8 = @intCast(L);
            dstSet(dst, p, 3, 2, l);
            dstSet(dst, p, 2, 2, l);
            dstSet(dst, p, 0, 3, l);
            dstSet(dst, p, 1, 3, l);
            dstSet(dst, p, 2, 3, l);
            dstSet(dst, p, 3, 3, l);
        },
        else => unreachable,
    }
}

//------------------------------------------------------------------------------
// Edge filtering functions (Paragraph 15). `p` is the index of the first
// pixel after the edge, `step` the distance between pixels across the edge.

inline fn sclip1(v: i32) i32 { // clips [-1020, 1020] to [-128, 127]
    return if (v < -128) -128 else if (v > 127) 127 else v;
}

inline fn sclip2(v: i32) i32 { // clips [-112, 112] to [-16, 15]
    return if (v < -16) -16 else if (v > 15) 15 else v;
}

inline fn clip1(v: i32) u8 { // clips [-255,511] to [0,255]
    return if (v < 0) 0 else if (v > 255) 255 else @intCast(v);
}

inline fn abs0(v: i32) i32 {
    return if (v < 0) -v else v;
}

// 4 pixels in, 2 pixels out
inline fn doFilter2(buf: []u8, p: usize, step: usize) void {
    const p1: i32 = buf[p - 2 * step];
    const p0: i32 = buf[p - step];
    const q0: i32 = buf[p];
    const q1: i32 = buf[p + step];
    const a = 3 * (q0 - p0) + sclip1(p1 - q1); // in [-893,892]
    const a1 = sclip2((a + 4) >> 3); // in [-16,15]
    const a2 = sclip2((a + 3) >> 3);
    buf[p - step] = clip1(p0 + a2);
    buf[p] = clip1(q0 - a1);
}

// 4 pixels in, 4 pixels out
inline fn doFilter4(buf: []u8, p: usize, step: usize) void {
    const p1: i32 = buf[p - 2 * step];
    const p0: i32 = buf[p - step];
    const q0: i32 = buf[p];
    const q1: i32 = buf[p + step];
    const a = 3 * (q0 - p0);
    const a1 = sclip2((a + 4) >> 3);
    const a2 = sclip2((a + 3) >> 3);
    const a3 = (a1 + 1) >> 1;
    buf[p - 2 * step] = clip1(p1 + a3);
    buf[p - step] = clip1(p0 + a2);
    buf[p] = clip1(q0 - a1);
    buf[p + step] = clip1(q1 - a3);
}

// 6 pixels in, 6 pixels out
inline fn doFilter6(buf: []u8, p: usize, step: usize) void {
    const p2: i32 = buf[p - 3 * step];
    const p1: i32 = buf[p - 2 * step];
    const p0: i32 = buf[p - step];
    const q0: i32 = buf[p];
    const q1: i32 = buf[p + step];
    const q2: i32 = buf[p + 2 * step];
    const a = sclip1(3 * (q0 - p0) + sclip1(p1 - q1));
    // a is in [-128,127], a1 in [-27,27], a2 in [-18,18] and a3 in [-9,9]
    const a1 = (27 * a + 63) >> 7; // eq. to ((3 * a + 7) * 9) >> 7
    const a2 = (18 * a + 63) >> 7; // eq. to ((2 * a + 7) * 9) >> 7
    const a3 = (9 * a + 63) >> 7; // eq. to ((1 * a + 7) * 9) >> 7
    buf[p - 3 * step] = clip1(p2 + a3);
    buf[p - 2 * step] = clip1(p1 + a2);
    buf[p - step] = clip1(p0 + a1);
    buf[p] = clip1(q0 - a1);
    buf[p + step] = clip1(q1 - a2);
    buf[p + 2 * step] = clip1(q2 - a3);
}

inline fn hev(buf: []const u8, p: usize, step: usize, thresh: i32) bool {
    const p1: i32 = buf[p - 2 * step];
    const p0: i32 = buf[p - step];
    const q0: i32 = buf[p];
    const q1: i32 = buf[p + step];
    return (abs0(p1 - p0) > thresh) or (abs0(q1 - q0) > thresh);
}

inline fn needsFilter(buf: []const u8, p: usize, step: usize, t: i32) bool {
    const p1: i32 = buf[p - 2 * step];
    const p0: i32 = buf[p - step];
    const q0: i32 = buf[p];
    const q1: i32 = buf[p + step];
    return (4 * abs0(p0 - q0) + abs0(p1 - q1)) <= t;
}

inline fn needsFilter2(buf: []const u8, p: usize, step: usize, t: i32, it: i32) bool {
    const p3: i32 = buf[p - 4 * step];
    const p2: i32 = buf[p - 3 * step];
    const p1: i32 = buf[p - 2 * step];
    const p0: i32 = buf[p - step];
    const q0: i32 = buf[p];
    const q1: i32 = buf[p + step];
    const q2: i32 = buf[p + 2 * step];
    const q3: i32 = buf[p + 3 * step];
    if ((4 * abs0(p0 - q0) + abs0(p1 - q1)) > t) return false;
    return abs0(p3 - p2) <= it and abs0(p2 - p1) <= it and
        abs0(p1 - p0) <= it and abs0(q3 - q2) <= it and
        abs0(q2 - q1) <= it and abs0(q1 - q0) <= it;
}

// Simple In-loop filtering (Paragraph 15.2)

fn simpleVFilter16(buf: []u8, p: usize, stride: usize, thresh: i32) void {
    const thresh2 = 2 * thresh + 1;
    for (0..16) |i| {
        if (needsFilter(buf, p + i, stride, thresh2)) {
            doFilter2(buf, p + i, stride);
        }
    }
}

fn simpleHFilter16(buf: []u8, p: usize, stride: usize, thresh: i32) void {
    const thresh2 = 2 * thresh + 1;
    for (0..16) |i| {
        if (needsFilter(buf, p + i * stride, 1, thresh2)) {
            doFilter2(buf, p + i * stride, 1);
        }
    }
}

fn simpleVFilter16i(buf: []u8, p_in: usize, stride: usize, thresh: i32) void {
    var p = p_in;
    for (0..3) |_| {
        p += 4 * stride;
        simpleVFilter16(buf, p, stride, thresh);
    }
}

fn simpleHFilter16i(buf: []u8, p_in: usize, stride: usize, thresh: i32) void {
    var p = p_in;
    for (0..3) |_| {
        p += 4;
        simpleHFilter16(buf, p, stride, thresh);
    }
}

// Complex In-loop filtering (Paragraph 15.3)

inline fn filterLoop26(buf: []u8, p_in: usize, hstride: usize, vstride: usize, size: usize, thresh: i32, ithresh: i32, hev_thresh: i32) void {
    const thresh2 = 2 * thresh + 1;
    var p = p_in;
    for (0..size) |_| {
        if (needsFilter2(buf, p, hstride, thresh2, ithresh)) {
            if (hev(buf, p, hstride, hev_thresh)) {
                doFilter2(buf, p, hstride);
            } else {
                doFilter6(buf, p, hstride);
            }
        }
        p += vstride;
    }
}

inline fn filterLoop24(buf: []u8, p_in: usize, hstride: usize, vstride: usize, size: usize, thresh: i32, ithresh: i32, hev_thresh: i32) void {
    const thresh2 = 2 * thresh + 1;
    var p = p_in;
    for (0..size) |_| {
        if (needsFilter2(buf, p, hstride, thresh2, ithresh)) {
            if (hev(buf, p, hstride, hev_thresh)) {
                doFilter2(buf, p, hstride);
            } else {
                doFilter4(buf, p, hstride);
            }
        }
        p += vstride;
    }
}

// on macroblock edges
fn vFilter16(buf: []u8, p: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) void {
    filterLoop26(buf, p, stride, 1, 16, thresh, ithresh, hev_thresh);
}

fn hFilter16(buf: []u8, p: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) void {
    filterLoop26(buf, p, 1, stride, 16, thresh, ithresh, hev_thresh);
}

// on three inner edges
fn vFilter16i(buf: []u8, p_in: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) void {
    var p = p_in;
    for (0..3) |_| {
        p += 4 * stride;
        filterLoop24(buf, p, stride, 1, 16, thresh, ithresh, hev_thresh);
    }
}

fn hFilter16i(buf: []u8, p_in: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) void {
    var p = p_in;
    for (0..3) |_| {
        p += 4;
        filterLoop24(buf, p, 1, stride, 16, thresh, ithresh, hev_thresh);
    }
}

// 8-pixels wide variant, for chroma filtering
fn vFilter8(u: []u8, v: []u8, p: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) void {
    filterLoop26(u, p, stride, 1, 8, thresh, ithresh, hev_thresh);
    filterLoop26(v, p, stride, 1, 8, thresh, ithresh, hev_thresh);
}

fn hFilter8(u: []u8, v: []u8, p: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) void {
    filterLoop26(u, p, 1, stride, 8, thresh, ithresh, hev_thresh);
    filterLoop26(v, p, 1, stride, 8, thresh, ithresh, hev_thresh);
}

fn vFilter8i(u: []u8, v: []u8, p: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) void {
    filterLoop24(u, p + 4 * stride, stride, 1, 8, thresh, ithresh, hev_thresh);
    filterLoop24(v, p + 4 * stride, stride, 1, 8, thresh, ithresh, hev_thresh);
}

fn hFilter8i(u: []u8, v: []u8, p: usize, stride: usize, thresh: i32, ithresh: i32, hev_thresh: i32) void {
    filterLoop24(u, p + 4, 1, stride, 8, thresh, ithresh, hev_thresh);
    filterLoop24(v, p + 4, 1, stride, 8, thresh, ithresh, hev_thresh);
}

//------------------------------------------------------------------------------
// YUV -> RGB conversion (src/dsp/yuv.h) and upsampling (src/dsp/upsampling.c)

const YUV_FIX2 = 6; // fixed-point precision for YUV->RGB
const YUV_MASK2 = (256 << YUV_FIX2) - 1;

inline fn multHi(v: i32, coeff: i32) i32 { // _mm_mulhi_epu16 emulation
    return (v * coeff) >> 8;
}

inline fn yuvClip8(v: i32) u8 {
    return if ((v & ~@as(i32, YUV_MASK2)) == 0) @intCast(v >> YUV_FIX2) else if (v < 0) 0 else 255;
}

inline fn yuvToR(y: i32, v: i32) u8 {
    return yuvClip8(multHi(y, 19077) + multHi(v, 26149) - 14234);
}

inline fn yuvToG(y: i32, u: i32, v: i32) u8 {
    return yuvClip8(multHi(y, 19077) - multHi(u, 6419) - multHi(v, 13320) + 8708);
}

inline fn yuvToB(y: i32, u: i32) u8 {
    return yuvClip8(multHi(y, 19077) + multHi(u, 33050) - 17685);
}

inline fn setPixel(comptime Pixel: type, dst: *Pixel, y: u32, u: u32, v: u32) void {
    dst.r = yuvToR(@intCast(y), @intCast(v));
    dst.g = yuvToG(@intCast(y), @intCast(u), @intCast(v));
    dst.b = yuvToB(@intCast(y), @intCast(u));
    if (Pixel == color.Rgba32) dst.a = 0xff;
}

/// "Fancy" upsampling of a pair of rows, using the 9-3-3-1 bilinear kernel of
/// the reference decoder. `bottom_y` / `bottom_dst` may be null.
fn upsampleLinePair(
    comptime Pixel: type,
    top_y: []const u8,
    bottom_y: ?[]const u8,
    top_u: []const u8,
    top_v: []const u8,
    cur_u: []const u8,
    cur_v: []const u8,
    top_dst: []Pixel,
    bottom_dst: ?[]Pixel,
    len: usize,
) void {
    const last_pixel_pair = (len - 1) >> 1;
    var tl_u: u32 = top_u[0];
    var tl_v: u32 = top_v[0];
    var l_u: u32 = cur_u[0];
    var l_v: u32 = cur_v[0];
    {
        const ua = (3 * tl_u + l_u + 2) >> 2;
        const va = (3 * tl_v + l_v + 2) >> 2;
        setPixel(Pixel, &top_dst[0], top_y[0], ua, va);
    }
    if (bottom_y) |by| {
        const ua = (3 * l_u + tl_u + 2) >> 2;
        const va = (3 * l_v + tl_v + 2) >> 2;
        setPixel(Pixel, &bottom_dst.?[0], by[0], ua, va);
    }
    var x: usize = 1;
    while (x <= last_pixel_pair) : (x += 1) {
        const t_u: u32 = top_u[x];
        const t_v: u32 = top_v[x];
        const uu: u32 = cur_u[x];
        const vv: u32 = cur_v[x];
        // precompute invariant values associated with first and second diagonals
        const avg_u = tl_u + t_u + l_u + uu + 8;
        const avg_v = tl_v + t_v + l_v + vv + 8;
        const diag_12_u = (avg_u + 2 * (t_u + l_u)) >> 3;
        const diag_12_v = (avg_v + 2 * (t_v + l_v)) >> 3;
        const diag_03_u = (avg_u + 2 * (tl_u + uu)) >> 3;
        const diag_03_v = (avg_v + 2 * (tl_v + vv)) >> 3;
        {
            const ua = (diag_12_u + tl_u) >> 1;
            const va = (diag_12_v + tl_v) >> 1;
            const ub = (diag_03_u + t_u) >> 1;
            const vb = (diag_03_v + t_v) >> 1;
            setPixel(Pixel, &top_dst[2 * x - 1], top_y[2 * x - 1], ua, va);
            setPixel(Pixel, &top_dst[2 * x - 0], top_y[2 * x - 0], ub, vb);
        }
        if (bottom_y) |by| {
            const ua = (diag_03_u + l_u) >> 1;
            const va = (diag_03_v + l_v) >> 1;
            const ub = (diag_12_u + uu) >> 1;
            const vb = (diag_12_v + vv) >> 1;
            setPixel(Pixel, &bottom_dst.?[2 * x - 1], by[2 * x - 1], ua, va);
            setPixel(Pixel, &bottom_dst.?[2 * x + 0], by[2 * x + 0], ub, vb);
        }
        tl_u = t_u;
        tl_v = t_v;
        l_u = uu;
        l_v = vv;
    }
    if (len & 1 == 0) {
        {
            const ua = (3 * tl_u + l_u + 2) >> 2;
            const va = (3 * tl_v + l_v + 2) >> 2;
            setPixel(Pixel, &top_dst[len - 1], top_y[len - 1], ua, va);
        }
        if (bottom_y) |by| {
            const ua = (3 * l_u + tl_u + 2) >> 2;
            const va = (3 * l_v + tl_v + 2) >> 2;
            setPixel(Pixel, &bottom_dst.?[len - 1], by[len - 1], ua, va);
        }
    }
}

/// Converts the decoded planes to RGB(A) pixels with fancy upsampling.
fn emitFancyRGB(comptime Pixel: type, dec: *const Decoder, dst: []Pixel) void {
    const width: usize = dec.width;
    const height: usize = dec.height;
    const y_stride = dec.cache_y_stride;
    const uv_stride = dec.cache_uv_stride;
    const y_plane = dec.cache_y;
    const u_plane = dec.cache_u;
    const v_plane = dec.cache_v;

    // First line is special cased. We mirror the u/v samples at boundary.
    upsampleLinePair(Pixel, y_plane, null, u_plane, v_plane, u_plane, v_plane, dst, null, width);

    var y: usize = 1;
    while (y + 1 < height) : (y += 2) {
        const top_uv = ((y - 1) >> 1) * uv_stride;
        const cur_uv = ((y + 1) >> 1) * uv_stride;
        upsampleLinePair(
            Pixel,
            y_plane[y * y_stride ..],
            y_plane[(y + 1) * y_stride ..],
            u_plane[top_uv..],
            v_plane[top_uv..],
            u_plane[cur_uv..],
            v_plane[cur_uv..],
            dst[y * width ..],
            dst[(y + 1) * width ..],
            width,
        );
    }
    if (height & 1 == 0) {
        // Process the very last row of even-sized picture
        const uv = ((height - 1) >> 1) * uv_stride;
        upsampleLinePair(Pixel, y_plane[(height - 1) * y_stride ..], null, u_plane[uv..], v_plane[uv..], u_plane[uv..], v_plane[uv..], dst[(height - 1) * width ..], null, width);
    }
}

/// Converts the decoded planes to RGB(A) pixels with point-sampled chroma.
fn emitSampledRGB(comptime Pixel: type, dec: *const Decoder, dst: []Pixel) void {
    const width: usize = dec.width;
    const height: usize = dec.height;
    for (0..height) |y| {
        const y_row = dec.cache_y[y * dec.cache_y_stride ..];
        const u_row = dec.cache_u[(y >> 1) * dec.cache_uv_stride ..];
        const v_row = dec.cache_v[(y >> 1) * dec.cache_uv_stride ..];
        const out = dst[y * width ..][0..width];
        for (out, 0..) |*pixel, x| {
            setPixel(Pixel, pixel, y_row[x], u_row[x >> 1], v_row[x >> 1]);
        }
    }
}

//------------------------------------------------------------------------------
// Public API

pub const Options = struct {
    /// Use the bilinear "fancy" chroma upsampling of libwebp (default), or
    /// simple point sampling.
    fancy_upsampling: bool = true,
};

pub const Decoded = struct {
    width: u32,
    height: u32,
    /// `rgb24` when no alpha plane is given and `force_rgba` is false,
    /// `rgba32` otherwise.
    pixels: color.PixelStorage,
};

/// Decodes a VP8 key frame (the payload of a "VP8 " chunk). If `alpha_plane`
/// is given, it must hold `width * height` bytes and is merged into the output.
/// Options used by `decode`. Exposed so that callers can tune the output
/// (for instance to compare against other decoders).
pub var default_options: Options = .{};

/// Debug aid: print the parsed information of every macroblock to stderr.
pub var debug_trace: bool = false;

pub fn decode(allocator: std.mem.Allocator, data: []const u8, alpha_plane: ?[]const u8, force_rgba: bool) !Decoded {
    return decodeWithOptions(allocator, data, alpha_plane, force_rgba, default_options);
}

pub fn decodeWithOptions(allocator: std.mem.Allocator, data: []const u8, alpha_plane: ?[]const u8, force_rgba: bool, options: Options) !Decoded {
    var dec = Decoder{ .allocator = allocator, .br = undefined };
    defer dec.deinit();

    try dec.getHeaders(data);
    dec.precomputeFilterStrengths();
    try dec.allocateMemory();
    try dec.parseFrame();

    const num_pixels = @as(usize, dec.width) * dec.height;
    if (alpha_plane) |plane| {
        if (plane.len != num_pixels) return error.InvalidData;
    }

    if (alpha_plane != null or force_rgba) {
        const pixels = try allocator.alloc(color.Rgba32, num_pixels);
        errdefer allocator.free(pixels);
        if (options.fancy_upsampling) emitFancyRGB(color.Rgba32, &dec, pixels) else emitSampledRGB(color.Rgba32, &dec, pixels);
        if (alpha_plane) |plane| {
            for (pixels, plane) |*pixel, a| pixel.a = a;
        }
        return .{ .width = dec.width, .height = dec.height, .pixels = .{ .rgba32 = pixels } };
    } else {
        const pixels = try allocator.alloc(color.Rgb24, num_pixels);
        errdefer allocator.free(pixels);
        if (options.fancy_upsampling) emitFancyRGB(color.Rgb24, &dec, pixels) else emitSampledRGB(color.Rgb24, &dec, pixels);
        return .{ .width = dec.width, .height = dec.height, .pixels = .{ .rgb24 = pixels } };
    }
}

test "bit reader literal values" {
    // A stream of 0x00 bytes decodes to all-zero values with prob 0x80.
    const zeros: [16]u8 = @splat(0);
    var br = BitReader.init(&zeros);
    try std.testing.expectEqual(@as(u32, 0), br.getValue(7));
    try std.testing.expect(!br.eof);
}

test "transform WHT with DC only" {
    var in: [16]i16 = @splat(0);
    in[0] = 80;
    var out: [256]i16 = @splat(0);
    transformWHT(&in, &out);
    // (80 + 3) >> 3 = 10 for every block DC
    for (0..16) |i| try std.testing.expectEqual(@as(i16, 10), out[i * 16]);
}

test "transforms of the largest coefficients" {
    // A damaged file holds any coefficients, and libwebp lets the sums wrap
    for ([_]i16{ std.math.minInt(i16), std.math.maxInt(i16) }) |extreme| {
        for ([_]i16{ std.math.minInt(i16), 0, std.math.maxInt(i16) }) |other| {
            var in: [16]i16 = undefined;
            for (&in, 0..) |*coefficient, i| coefficient.* = if (i % 3 == 0) extreme else other;
            var out: [256]i16 = @splat(0);
            transformWHT(&in, &out);
            var pixels: [4 * BPS]u8 = @splat(128);
            transformOne(&in, &pixels, 0);
            transformAC3(&in, &pixels, 0);
            transformDC(&in, &pixels, 0);
        }
    }
}

test "frame info" {
    // Frame tag: keyframe, version 0, show_frame, partition length 1; then the
    // start code and 16x8 dimensions.
    const data = [_]u8{ 0x30, 0x00, 0x00, 0x9d, 0x01, 0x2a, 16, 0, 8, 0, 0, 0, 0 };
    const info = try getInfo(&data);
    try std.testing.expectEqual(@as(u32, 16), info.width);
    try std.testing.expectEqual(@as(u32, 8), info.height);
}
