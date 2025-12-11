//! VP8 (WebP Lossy) decoder
//!
//! Based on:
//! - VP8 Bitstream: RFC 6386
//! - libwebp reference implementation
//!
//! VP8 uses:
//! - Boolean arithmetic coding (not Huffman)
//! - DCT transforms (4x4 blocks for Y/U/V, plus WHT for Y2 DC)
//! - Intra-frame prediction (keyframes)
//! - Loop filtering to reduce blocking artifacts
//! - Macroblock-based processing (16x16 blocks)

const std = @import("std");
const color = @import("../../color.zig");
const Image = @import("../../Image.zig");
const io = @import("../../io.zig");
const types = @import("types.zig");
const probs = @import("vp8/probs.zig");
const token = @import("vp8/token.zig");
const dequant = @import("vp8/dequant.zig");
const transform = @import("vp8/transform.zig");
const predict = @import("vp8/predict.zig");
const yuv = @import("vp8/yuv.zig");
const filter = @import("vp8/filter.zig");

/// Result of VP8 decoding
pub const DecodeResult = struct {
    pixels: color.PixelStorage,
    width: u32,
    height: u32,
};

/// Boolean arithmetic decoder for VP8 entropy coding
/// Based on RFC 6386 Section 7 and libwebp's VP8BitReader
const BoolDecoder = struct {
    /// Current decoded value (maintains infinite precision via shifting)
    value: u64,
    /// Current range minus 1, kept in [127, 254] interval
    range: u32,
    /// Number of valid bits left in value
    bits: i32,
    /// Input data buffer
    data: []const u8,
    /// Current byte position in data
    pos: usize,
    /// End of stream flag
    eos: bool,

    fn init(data: []const u8) BoolDecoder {
        var decoder = BoolDecoder{
            .value = 0,
            .range = 255,
            .bits = -8, // Load first byte immediately
            .data = data,
            .pos = 0,
            .eos = false,
        };
        decoder.loadNewBytes();
        return decoder;
    }

    /// Load new bytes into the value buffer
    fn loadNewBytes(self: *BoolDecoder) void {
        // Ensure we have at least 8 bits available
        while (self.bits < 0 and self.pos < self.data.len) {
            // Use wrapping shift to match C behavior (bits shifted out are discarded)
            self.value = (self.value <<| 8) | @as(u64, self.data[self.pos]);
            self.pos += 1;
            self.bits += 8;
        }

        if (self.pos >= self.data.len and self.bits < 0) {
            self.eos = true;
            self.bits = 0;
        }
    }

    /// Read a single bit with given probability
    /// prob: probability of bit being 0, in range [1, 255]
    /// Returns true if bit is 1, false if bit is 0
    pub fn readBool(self: *BoolDecoder, prob: u8) Image.ReadError!bool {
        if (self.eos) {
            return Image.ReadError.EndOfStream;
        }

        // Ensure we have bits available
        if (self.bits < 0) {
            self.loadNewBytes();
        }

        const shift = @as(u6, @intCast(self.bits));
        const split = 1 + (((self.range - 1) * @as(u32, prob)) >> 8);
        const big_split = @as(u64, split) << shift;
        const bit = self.value >= big_split;

        if (bit) {
            self.range -= split;
            self.value -= big_split;
        } else {
            self.range = split;
        }

        // Normalize: keep range in [128, 255]
        while (self.range < 128) {
            self.range <<= 1;
            self.bits -= 1;

            if (self.bits < 0) {
                self.loadNewBytes();
            }
        }

        return bit;
    }

    /// Read n bits as a literal value (uniform probability)
    pub fn readLiteral(self: *BoolDecoder, n: u5) Image.ReadError!u32 {
        var result: u32 = 0;
        var i: u5 = 0;
        while (i < n) : (i += 1) {
            // Use wrapping shift for consistency with C behavior
            result = (result <<| 1) | @intFromBool(try self.readBool(128));
        }
        return result;
    }

    /// Read a signed value
    fn readSigned(self: *BoolDecoder, n: u5) Image.ReadError!i32 {
        const value = try self.readLiteral(n);
        const sign = try self.readBool(128);
        return if (sign) -@as(i32, @intCast(value)) else @as(i32, @intCast(value));
    }
};

/// Decode VP8 bitstream
pub fn decode(
    allocator: std.mem.Allocator,
    reader: *std.Io.Reader,
    chunk_size: u32,
    alpha_data: ?[]const u8,
) Image.ReadError!DecodeResult {
    // Read entire VP8 chunk into memory
    const data = reader.readAlloc(allocator, chunk_size) catch {
        return Image.ReadError.InvalidData;
    };
    defer allocator.free(data);

    if (data.len < 10) {
        return Image.ReadError.InvalidData;
    }

    // Parse frame tag (3 bytes)
    const frame_tag_bytes = data[0..3];
    const frame_tag_int = @as(u24, frame_tag_bytes[0]) |
        (@as(u24, frame_tag_bytes[1]) << 8) |
        (@as(u24, frame_tag_bytes[2]) << 16);
    const frame_tag: types.VP8FrameTag = @bitCast(frame_tag_int);

    if (!frame_tag.isKeyframe()) {
        // Only support keyframes for now
        return Image.Error.Unsupported;
    }

    // Parse keyframe header (7 bytes after frame tag)
    if (data.len < 10) {
        return Image.ReadError.InvalidData;
    }

    const keyframe_header = std.mem.bytesToValue(types.VP8KeyframeHeader, data[3..10]);
    if (!keyframe_header.validate()) {
        return Image.ReadError.InvalidData;
    }

    const width = keyframe_header.width();
    const height = keyframe_header.height();

    if (width == 0 or height == 0) {
        return Image.ReadError.InvalidData;
    }

    // Decode the frame
    var decoder = Decoder{
        .allocator = allocator,
        .width = width,
        .height = height,
        .alpha_data = alpha_data,
    };

    return try decoder.decodeFrame(data[10..], frame_tag.partition0_size);
}

/// Segmentation parameters (RFC 6386 Section 9.3)
const SegmentationParams = struct {
    enabled: bool,
    update_map: bool,
    update_data: bool,
    abs_delta: bool,
    quantizer: [4]i8,
    filter_strength: [4]i8,
    tree_probs: [3]u8,

    fn parse(decoder: *BoolDecoder) Image.ReadError!SegmentationParams {
        var params = SegmentationParams{
            .enabled = try decoder.readBool(128),
            .update_map = false,
            .update_data = false,
            .abs_delta = false,
            .quantizer = [_]i8{0} ** 4,
            .filter_strength = [_]i8{0} ** 4,
            .tree_probs = [_]u8{255} ** 3,
        };

        if (params.enabled) {
            params.update_map = try decoder.readBool(128);
            params.update_data = try decoder.readBool(128);

            if (params.update_data) {
                params.abs_delta = try decoder.readBool(128);

                // Read quantizer deltas
                for (&params.quantizer) |*q| {
                    if (try decoder.readBool(128)) {
                        q.* = @intCast(try decoder.readSigned(7));
                    }
                }

                // Read filter strength deltas
                for (&params.filter_strength) |*f| {
                    if (try decoder.readBool(128)) {
                        f.* = @intCast(try decoder.readSigned(6));
                    }
                }
            }

            if (params.update_map) {
                // Read tree probabilities
                for (&params.tree_probs) |*p| {
                    if (try decoder.readBool(128)) {
                        p.* = @intCast(try decoder.readLiteral(8));
                    }
                }
            }
        }

        return params;
    }
};

/// Filter parameters (RFC 6386 Section 9.4)
const FilterParams = struct {
    filter_type: bool, // false = normal, true = simple
    loop_filter_level: u6,
    sharpness_level: u3,

    fn parse(decoder: *BoolDecoder) Image.ReadError!FilterParams {
        return FilterParams{
            .filter_type = try decoder.readBool(128),
            .loop_filter_level = @intCast(try decoder.readLiteral(6)),
            .sharpness_level = @intCast(try decoder.readLiteral(3)),
        };
    }
};

/// Quantization parameters (RFC 6386 Section 9.6)
const QuantParams = struct {
    y_ac_qi: u7,
    y_dc_delta: i8,
    y2_dc_delta: i8,
    y2_ac_delta: i8,
    uv_dc_delta: i8,
    uv_ac_delta: i8,

    fn parse(decoder: *BoolDecoder) Image.ReadError!QuantParams {
        const y_ac_qi = @as(u7, @intCast(try decoder.readLiteral(7)));

        const y_dc_delta = if (try decoder.readBool(128))
            @as(i8, @intCast(try decoder.readSigned(4)))
        else
            0;

        const y2_dc_delta = if (try decoder.readBool(128))
            @as(i8, @intCast(try decoder.readSigned(4)))
        else
            0;

        const y2_ac_delta = if (try decoder.readBool(128))
            @as(i8, @intCast(try decoder.readSigned(4)))
        else
            0;

        const uv_dc_delta = if (try decoder.readBool(128))
            @as(i8, @intCast(try decoder.readSigned(4)))
        else
            0;

        const uv_ac_delta = if (try decoder.readBool(128))
            @as(i8, @intCast(try decoder.readSigned(4)))
        else
            0;

        return QuantParams{
            .y_ac_qi = y_ac_qi,
            .y_dc_delta = y_dc_delta,
            .y2_dc_delta = y2_dc_delta,
            .y2_ac_delta = y2_ac_delta,
            .uv_dc_delta = uv_dc_delta,
            .uv_ac_delta = uv_ac_delta,
        };
    }
};

/// Frame header parsed from partition 0
const FrameHeader = struct {
    color_space: bool,
    clamping_type: bool,
    segmentation: SegmentationParams,
    filter: FilterParams,
    num_partitions: u2, // log2 of actual number (1, 2, 4, or 8 partitions)
    quant: QuantParams,

    fn parse(decoder: *BoolDecoder) Image.ReadError!FrameHeader {
        return FrameHeader{
            .color_space = try decoder.readBool(128),
            .clamping_type = try decoder.readBool(128),
            .segmentation = try SegmentationParams.parse(decoder),
            .filter = try FilterParams.parse(decoder),
            .num_partitions = @intCast(try decoder.readLiteral(2)),
            .quant = try QuantParams.parse(decoder),
        };
    }
};

/// Partition data for coefficient decoding
const Partitions = struct {
    data: []const u8,
    sizes: [8]usize,
    count: u8,

    fn parse(
        data: []const u8,
        partition0_size: u19,
        num_partitions_log2: u2,
    ) Image.ReadError!Partitions {
        const num_partitions = @as(u8, 1) <<| num_partitions_log2;

        if (partition0_size > data.len) {
            return Image.ReadError.InvalidData;
        }

        var partitions = Partitions{
            .data = data[partition0_size..],
            .sizes = [_]usize{0} ** 8,
            .count = num_partitions,
        };

        // After partition 0, we have partition sizes (3 bytes each, little-endian)
        // for partitions 1..(N-1). The last partition extends to end of data.
        var offset: usize = 0;

        if (num_partitions > 1) {
            const size_bytes_needed = @as(usize, num_partitions - 1) * 3;
            if (partitions.data.len < size_bytes_needed) {
                return Image.ReadError.InvalidData;
            }

            // Read sizes for partitions 0..(N-2)
            for (0..num_partitions - 1) |i| {
                const size_offset = i * 3;
                const size = @as(usize, partitions.data[size_offset]) |
                    (@as(usize, partitions.data[size_offset + 1]) << 8) |
                    (@as(usize, partitions.data[size_offset + 2]) << 16);

                partitions.sizes[i] = size;
                offset += size;
            }

            // Last partition goes to end of data
            const total_consumed = size_bytes_needed + offset;
            const remaining = if (partitions.data.len > total_consumed)
                partitions.data.len - total_consumed
            else
                0;

            partitions.sizes[num_partitions - 1] = remaining;

            // Skip the size bytes
            partitions.data = partitions.data[size_bytes_needed..];
        } else {
            // Single partition, use all remaining data
            partitions.sizes[0] = partitions.data.len;
        }

        return partitions;
    }

    fn getPartition(self: *const Partitions, index: u8) ?[]const u8 {
        if (index >= self.count) return null;

        var offset: usize = 0;
        for (0..index) |i| {
            offset +%= self.sizes[i];
        }

        const end = offset + self.sizes[index];
        if (end > self.data.len) return null;

        return self.data[offset..end];
    }
};

const Decoder = struct {
    allocator: std.mem.Allocator,
    width: u16,
    height: u16,
    alpha_data: ?[]const u8,

    fn decodeFrame(
        self: *Decoder,
        data: []const u8,
        partition0_size: u19,
    ) Image.ReadError!DecodeResult {
        if (partition0_size > data.len) {
            return Image.ReadError.InvalidData;
        }

        // Initialize boolean decoder for partition 0
        var bool_decoder = BoolDecoder.init(data[0..partition0_size]);

        // Parse frame header from partition 0
        const header = try FrameHeader.parse(&bool_decoder);

        // Calculate number of macroblocks
        const mb_cols = (self.width + 15) / 16;
        const mb_rows = (self.height + 15) / 16;

        // Parse coefficient partitions
        const partitions = try Partitions.parse(data, partition0_size, header.num_partitions);

        // Parse MB skip coefficient (RFC 6386 Section 9.10)
        const mb_no_skip_coeff = try bool_decoder.readBool(128);
        _ = mb_no_skip_coeff;

        // Initialize probability tables with defaults
        var probabilities = probs.Probs.initDefault();

        // Check if probabilities should be updated
        const update_probabilities = try bool_decoder.readBool(128);
        if (update_probabilities) {
            try probabilities.update(&bool_decoder);
        }

        // std.debug.print("VP8 Decode: {}x{} ({} MB cols x {} MB rows)\n", .{ self.width, self.height, mb_cols, mb_rows });
        // std.debug.print("  Quantizer: y_ac={} partitions={}\n", .{ header.quant.y_ac_qi, partitions.count });
        // std.debug.print("  Filter: level={} type={s}\n", .{ header.filter.loop_filter_level, if (header.filter.filter_type) "simple" else "normal" });

        // Decode all macroblocks
        const frame_result = try self.decodeMacroblocks(
            &bool_decoder,
            &partitions,
            &probabilities,
            &header,
            mb_cols,
            mb_rows,
        );
        defer {
            self.allocator.free(frame_result.y_plane_full);
            self.allocator.free(frame_result.u_plane_full);
            self.allocator.free(frame_result.v_plane_full);
        }

        // Convert YUV to RGB
        const pixel_count = @as(usize, self.width) * @as(usize, self.height);
        const pixels = try self.allocator.alloc(color.Rgb24, pixel_count);

        yuv.yuv420ToRgb24(
            frame_result.y_plane,
            frame_result.u_plane,
            frame_result.v_plane,
            self.width,
            self.height,
            frame_result.y_stride,
            frame_result.uv_stride,
            pixels,
        );

        return DecodeResult{
            .pixels = color.PixelStorage{ .rgb24 = pixels },
            .width = self.width,
            .height = self.height,
        };
    }

    const FrameBuffers = struct {
        y_plane: []u8,
        u_plane: []u8,
        v_plane: []u8,
        y_stride: usize,
        uv_stride: usize,
        // Full allocations (including padding) for cleanup
        y_plane_full: []u8,
        u_plane_full: []u8,
        v_plane_full: []u8,
    };

    /// Filter strength parameters for one macroblock
    const FilterInfo = struct {
        f_limit: u8, // Filter limit (0 = no filtering)
        f_ilevel: u8, // Inner level
        f_inner: bool, // Do inner filtering?
        hev_thresh: u8, // High edge variance threshold

        /// Compute filter strength for a macroblock
        fn compute(
            header: *const FrameHeader,
            segment: u2,
            is_intra_4x4: bool,
        ) FilterInfo {
            const seg_params = &header.segmentation;
            const filter_params = &header.filter;

            // Compute base level
            var base_level: i32 = filter_params.loop_filter_level;

            if (seg_params.enabled) {
                const seg_delta = seg_params.filter_strength[segment];
                if (seg_params.abs_delta) {
                    base_level = seg_delta;
                } else {
                    base_level += seg_delta;
                }
            }

            // Clamp to [0, 63]
            base_level = if (base_level < 0) 0 else if (base_level > 63) 63 else base_level;

            if (base_level == 0) {
                return FilterInfo{
                    .f_limit = 0,
                    .f_ilevel = 0,
                    .f_inner = false,
                    .hev_thresh = 0,
                };
            }

            // Compute inner level based on sharpness
            var ilevel = base_level;
            const sharpness = filter_params.sharpness_level;
            if (sharpness > 0) {
                if (sharpness > 4) {
                    ilevel >>= 2;
                } else {
                    ilevel >>= 1;
                }
                const limit = 9 - @as(i32, sharpness);
                if (ilevel > limit) {
                    ilevel = limit;
                }
            }
            if (ilevel < 1) ilevel = 1;

            return FilterInfo{
                .f_limit = @intCast(2 * base_level + ilevel),
                .f_ilevel = @intCast(ilevel),
                .f_inner = is_intra_4x4,
                .hev_thresh = if (base_level >= 40) 2 else if (base_level >= 15) 1 else 0,
            };
        }
    };

    fn decodeMacroblocks(
        self: *Decoder,
        partition0_decoder: *BoolDecoder,
        partitions: *const Partitions,
        probabilities: *const probs.Probs,
        header: *const FrameHeader,
        mb_cols: u16,
        mb_rows: u16,
    ) Image.ReadError!FrameBuffers {
        // Allocate YUV planes (YUV420: U and V are half resolution)
        // Add padding rows for loop filter (complex filter needs 8 rows extra, simple needs 2)
        // libwebp uses 8 extra rows for complex filter, 2 for simple filter
        const y_stride = @as(usize, mb_cols) * 16;
        const uv_stride = @as(usize, mb_cols) * 8;
        const filter_padding_rows: usize = if (header.filter.filter_type) 2 else 8; // simple: 2, complex: 8
        const y_padding = filter_padding_rows * y_stride;
        const uv_padding = (filter_padding_rows / 2) * uv_stride;

        // Allocate extra padding AFTER the image for filtering
        const y_size = y_stride * @as(usize, mb_rows) * 16 + 2 * y_padding; // padding before and after
        const uv_size = uv_stride * @as(usize, mb_rows) * 8 + 2 * uv_padding;

        const y_plane_full = try self.allocator.alloc(u8, y_size);
        errdefer self.allocator.free(y_plane_full);
        const y_plane = y_plane_full[y_padding..]; // Start after padding, like libwebp

        const u_plane_full = try self.allocator.alloc(u8, uv_size);
        errdefer self.allocator.free(u_plane_full);
        const u_plane = u_plane_full[uv_padding..];

        const v_plane_full = try self.allocator.alloc(u8, uv_size);
        errdefer self.allocator.free(v_plane_full);
        const v_plane = v_plane_full[uv_padding..];

        // Initialize to mid-gray (128 for Y, 128 for U/V)
        @memset(y_plane, 128);
        @memset(u_plane, 128);
        @memset(v_plane, 128);

        // Build dequantization matrices
        const quant_matrix = dequant.QuantMatrix.build(
            header.quant.y_ac_qi,
            header.quant.y_dc_delta,
            header.quant.y2_dc_delta,
            header.quant.y2_ac_delta,
            header.quant.uv_dc_delta,
            header.quant.uv_ac_delta,
            0, // segment quantizer (simplified: no segmentation)
            false, // segment enabled
            false, // segment absolute
        );

        // Initialize coefficient partition decoders
        var coeff_decoders: [8]BoolDecoder = undefined;
        for (0..partitions.count) |i| {
            const part_data = partitions.getPartition(@intCast(i)) orelse return Image.ReadError.InvalidData;
            coeff_decoders[i] = BoolDecoder.init(part_data);
        }

        // Allocate array to store filter info per macroblock
        const total_mbs = @as(usize, mb_cols) * @as(usize, mb_rows);
        const mb_filter_info = try self.allocator.alloc(FilterInfo, total_mbs);
        defer self.allocator.free(mb_filter_info);

        // Decode each macroblock row
        var mb_y: usize = 0;
        while (mb_y < mb_rows) : (mb_y += 1) {
            // Decode macroblock modes for this row
            var mb_x: usize = 0;
            while (mb_x < mb_cols) : (mb_x += 1) {
                // Parse macroblock mode from partition 0
                const mb_mode = try self.parseMacroblockMode(
                    partition0_decoder,
                    &header.segmentation,
                    mb_x == 0,
                    mb_y == 0,
                );

                // Compute filter strength for this macroblock
                const mb_idx = mb_y * @as(usize, mb_cols) + mb_x;
                mb_filter_info[mb_idx] = FilterInfo.compute(
                    header,
                    mb_mode.segment,
                    !mb_mode.is_intra_16x16,
                );

                // Select coefficient decoder (round-robin based on MB column)
                // partitions.count is guaranteed to be >= 1 (from 1 << num_partitions_log2 where log2 >= 0)
                const decoder_idx = if (partitions.count > 1)
                    mb_x % @as(usize, partitions.count)
                else
                    0;
                const coeff_decoder = &coeff_decoders[decoder_idx];

                // Decode coefficients and reconstruct macroblock
                try self.decodeMacroblock(
                    &mb_mode,
                    coeff_decoder,
                    probabilities,
                    &quant_matrix,
                    y_plane,
                    u_plane,
                    v_plane,
                    y_stride,
                    uv_stride,
                    mb_x,
                    mb_y,
                );
            }
        }

        // Apply loop filtering if enabled
        if (header.filter.loop_filter_level > 0) {
            try self.applyLoopFilter(
                header,
                mb_filter_info,
                y_plane_full,  // Use full buffer including padding
                u_plane_full,
                v_plane_full,
                y_stride,
                uv_stride,
                y_padding,     // Offset to actual data start
                uv_padding,
                mb_cols,
                mb_rows,
            );
        }

        return FrameBuffers{
            .y_plane = y_plane,
            .u_plane = u_plane,
            .v_plane = v_plane,
            .y_stride = y_stride,
            .uv_stride = uv_stride,
            .y_plane_full = y_plane_full,
            .u_plane_full = u_plane_full,
            .v_plane_full = v_plane_full,
        };
    }

    /// Apply loop filtering to the entire frame
    fn applyLoopFilter(
        self: *Decoder,
        header: *const FrameHeader,
        mb_filter_info: []const FilterInfo,
        y_plane_full: []u8,
        u_plane_full: []u8,
        v_plane_full: []u8,
        y_stride: usize,
        uv_stride: usize,
        y_padding: usize,
        uv_padding: usize,
        mb_cols: u16,
        mb_rows: u16,
    ) Image.ReadError!void {
        _ = self;

        const is_simple = header.filter.filter_type;

        // Filter each macroblock
        for (0..@as(usize, mb_rows)) |mb_y| {
            for (0..@as(usize, mb_cols)) |mb_x| {
                const mb_idx = mb_y * @as(usize, mb_cols) + mb_x;
                const finfo = &mb_filter_info[mb_idx];

                // Skip if no filtering needed
                if (finfo.f_limit == 0) continue;

                // Get macroblock position in the frame (including padding offset)
                const y_mb_offset = y_padding + mb_y * 16 * y_stride + mb_x * 16;
                const uv_mb_offset = uv_padding + mb_y * 8 * uv_stride + mb_x * 8;

                // Convert filter parameters to u8
                const limit: u8 = @intCast(finfo.f_limit);
                const ilevel: u8 = @intCast(finfo.f_ilevel);
                const hev_t: u8 = @intCast(finfo.hev_thresh);

                if (is_simple) {
                    // Simple filter
                    // libwebp uses limit + 4 for macroblock edges
                    const edge_thresh = limit +| 4; // saturating add

                    // Filter macroblock edges (horizontal and vertical)
                    // For edge filters, we pass a slice starting 4 pixels before the edge
                    if (mb_x > 0) {
                        filter.simpleHFilter16(y_plane_full[y_mb_offset - 4..], y_stride, edge_thresh);
                    }
                    if (mb_y > 0) {
                        filter.simpleVFilter16(y_plane_full[y_mb_offset - 4 * y_stride..], y_stride, edge_thresh);
                    }

                    // Filter inner edges if needed
                    if (finfo.f_inner) {
                        // Inner filters operate on boundaries at pixels 4, 8, 12 within the MB
                        filter.simpleHFilter16i(y_plane_full[y_mb_offset..], y_stride, limit);
                        filter.simpleVFilter16i(y_plane_full[y_mb_offset..], y_stride, limit);
                    }
                } else {
                    // Normal (complex) filter
                    // libwebp uses limit + 4 for macroblock edges
                    const edge_thresh = limit +| 4; // saturating add

                    // Filter macroblock edges
                    // For edge filters, we pass a slice starting 4 pixels before the edge
                    if (mb_x > 0) {
                        filter.hFilter16(y_plane_full[y_mb_offset - 4..], y_stride, edge_thresh, ilevel, hev_t);
                        filter.hFilter8(u_plane_full[uv_mb_offset - 4..], v_plane_full[uv_mb_offset - 4..], uv_stride, edge_thresh, ilevel, hev_t);
                    }
                    if (mb_y > 0) {
                        filter.vFilter16(y_plane_full[y_mb_offset - 4 * y_stride..], y_stride, edge_thresh, ilevel, hev_t);
                        filter.vFilter8(u_plane_full[uv_mb_offset - 4 * uv_stride..], v_plane_full[uv_mb_offset - 4 * uv_stride..], uv_stride, edge_thresh, ilevel, hev_t);
                    }

                    // Filter inner edges if needed
                    if (finfo.f_inner) {
                        // Inner filters operate on boundaries at pixels 4, 8, 12 within the MB
                        filter.hFilter16i(y_plane_full[y_mb_offset..], y_stride, limit, ilevel, hev_t);
                        filter.vFilter16i(y_plane_full[y_mb_offset..], y_stride, limit, ilevel, hev_t);
                        filter.hFilter8i(u_plane_full[uv_mb_offset..], v_plane_full[uv_mb_offset..], uv_stride, limit, ilevel, hev_t);
                        filter.vFilter8i(u_plane_full[uv_mb_offset..], v_plane_full[uv_mb_offset..], uv_stride, limit, ilevel, hev_t);
                    }
                }
            }
        }
    }

    const MacroblockMode = struct {
        is_intra_16x16: bool,
        y_mode: u8, // For 16x16: prediction mode; for 4x4: unused
        uv_mode: u8, // Chroma prediction mode
        skip: bool,
        segment: u2, // Segment ID (0-3)
        sub_modes: [16]u8, // 4x4 sub-block modes (only used when is_intra_16x16 == false)
    };

    fn parseMacroblockMode(
        self: *Decoder,
        decoder: *BoolDecoder,
        segmentation: *const SegmentationParams,
        is_left_edge: bool,
        is_top_edge: bool,
    ) Image.ReadError!MacroblockMode {
        _ = self;

        // Parse segment ID if segmentation map is being updated
        var segment: u2 = 0;
        if (segmentation.enabled and segmentation.update_map) {
            // Decode segment using tree: RFC 6386 Section 9.3
            // Tree structure:
            //   if (!bit[0]) segment = bit[1] ? 1 : 0
            //   else segment = bit[2] ? 3 : 2
            const bit0 = try decoder.readBool(segmentation.tree_probs[0]);
            if (!bit0) {
                segment = if (try decoder.readBool(segmentation.tree_probs[1])) 1 else 0;
            } else {
                segment = if (try decoder.readBool(segmentation.tree_probs[2])) 3 else 2;
            }
        }

        // Parse block size: true = intra 4x4, false = intra 16x16
        const is_intra_4x4 = try decoder.readBool(145);

        var y_mode: u8 = 0;
        if (!is_intra_4x4) {
            // Intra 16x16 mode decision tree (RFC 6386 Section 11.2)
            if (try decoder.readBool(156)) {
                y_mode = if (try decoder.readBool(128)) 3 else 2; // TM_PRED or H_PRED
            } else {
                y_mode = if (try decoder.readBool(163)) 1 else 0; // V_PRED or DC_PRED
            }
        }

        // UV mode decision tree (RFC 6386 Section 11.3)
        const uv_mode: u8 = if (!try decoder.readBool(142))
            0 // DC_PRED
        else if (!try decoder.readBool(114))
            1 // V_PRED
        else if (try decoder.readBool(183))
            3 // TM_PRED
        else
            2; // H_PRED

        var sub_modes: [16]u8 = [_]u8{0} ** 16;

        // Decode 4x4 sub-block modes if needed
        if (is_intra_4x4) {
            sub_modes = try decode4x4Modes(decoder, is_left_edge, is_top_edge);
        }

        return MacroblockMode{
            .is_intra_16x16 = !is_intra_4x4,
            .y_mode = y_mode,
            .uv_mode = uv_mode,
            .skip = false,
            .segment = segment,
            .sub_modes = sub_modes,
        };
    }

    /// Apply 4x4 intra prediction for a sub-block
    fn apply4x4Prediction(
        dst: []u8,
        stride: usize,
        mode: u8,
        bx: usize,
        by: usize,
        is_mb_left_edge: bool,
        is_mb_top_edge: bool,
        y_buf_full: []u8,
    ) Image.ReadError!void {
        const is_block_left_edge = is_mb_left_edge and (bx == 0);
        const is_block_top_edge = is_mb_top_edge and (by == 0);

        // Prepare edge samples for 4x4 prediction
        // Top samples: from y_buf at correct position, or from reconstructed blocks above
        var top_samples: [9]u8 = undefined; // Need 9 for some modes (4 + top-right + ...);
        var left_samples: [4]u8 = undefined;
        var top_left: u8 = 127;

        // Get top samples (need to extend by 4 for some prediction modes)
        if (!is_block_top_edge) {
            const top_offset = bx;
            for (0..4) |i| {
                if (top_offset + i < 16) {
                    top_samples[i] = y_buf_full[top_offset + i];
                } else {
                    top_samples[i] = 127;
                }
            }
            // Extended samples for modes that need them
            for (4..9) |i| {
                if (top_offset + i < 16) {
                    top_samples[i] = y_buf_full[top_offset + i];
                } else {
                    top_samples[i] = 127;
                }
            }
        } else {
            @memset(&top_samples, 127);
        }

        // Get left samples
        if (!is_block_left_edge) {
            for (0..4) |i| {
                left_samples[i] = dst[i * stride - 1];
            }
        } else {
            @memset(&left_samples, 129);
        }

        // Get top-left (at position -stride - 1 from dst)
        if (!is_block_top_edge and !is_block_left_edge and by > 0 and bx > 0) {
            // Access via offset calculation to avoid negative indexing
            const tl_offset = stride + 1; // This gets us to [-stride-1] position
            if (tl_offset <= dst.len) {
                // For internal blocks, get from already reconstructed area
                top_left = 127; // Simplified - would need proper tracking
            }
        }

        // Apply prediction based on mode
        switch (mode) {
            0 => predict.dc4(dst, stride, &top_samples, &left_samples), // B_DC_PRED
            1 => predict.ve4(dst, stride, &top_samples), // B_VE_PRED (needs extended top)
            2 => predict.he4(dst, stride, &left_samples, top_left), // B_HE_PRED
            3 => predict.tm4(dst, stride, &top_samples, &left_samples, top_left), // B_TM_PRED
            4 => predict.ld4(dst, stride, &top_samples), // B_LD_PRED
            5 => predict.rd4(dst, stride, &top_samples, &left_samples, top_left), // B_RD_PRED
            6 => predict.vr4(dst, stride, &top_samples, &left_samples, top_left), // B_VR_PRED
            7 => predict.vl4(dst, stride, &top_samples), // B_VL_PRED
            8 => predict.hd4(dst, stride, &top_samples, &left_samples, top_left), // B_HD_PRED
            9 => predict.hu4(dst, stride, &left_samples), // B_HU_PRED
            else => predict.dc4(dst, stride, &top_samples, &left_samples),
        }
    }

    /// Decode 4x4 sub-block prediction modes using context-based probabilities
    fn decode4x4Modes(
        decoder: *BoolDecoder,
        is_left_edge: bool,
        is_top_edge: bool,
    ) Image.ReadError![16]u8 {
        var modes: [16]u8 = undefined;
        var left_modes: [4]u8 = [_]u8{probs.NUM_BMODES - 1} ** 4; // B_DC_PRED for edge
        var top_modes: [4]u8 = [_]u8{probs.NUM_BMODES - 1} ** 4;

        // Initialize edge contexts
        if (!is_left_edge) {
            // Would need left MB's modes - for now use DC
            @memset(&left_modes, 0);
        }
        if (!is_top_edge) {
            // Would need top MB's modes - for now use DC
            @memset(&top_modes, 0);
        }

        // Decode each 4x4 block
        var y: usize = 0;
        while (y < 4) : (y += 1) {
            var ymode = left_modes[y];
            var x: usize = 0;
            while (x < 4) : (x += 1) {
                const prob = &probs.kBModesProba[top_modes[x]][ymode];

                // Hardcoded tree parsing (same as libwebp)
                ymode = if (!try decoder.readBool(prob[0]))
                    0 // B_DC_PRED
                else if (!try decoder.readBool(prob[1]))
                    3 // B_TM_PRED
                else if (!try decoder.readBool(prob[2]))
                    1 // B_VE_PRED
                else if (!try decoder.readBool(prob[3]))
                    if (!try decoder.readBool(prob[4]))
                        2 // B_HE_PRED
                    else if (!try decoder.readBool(prob[5]))
                        5 // B_RD_PRED
                    else
                        6 // B_VR_PRED
                else if (!try decoder.readBool(prob[6]))
                    4 // B_LD_PRED
                else if (!try decoder.readBool(prob[7]))
                    7 // B_VL_PRED
                else if (!try decoder.readBool(prob[8]))
                    8 // B_HD_PRED
                else
                    9; // B_HU_PRED

                top_modes[x] = ymode;
                modes[y * 4 + x] = ymode;
            }
            left_modes[y] = ymode;
        }

        return modes;
    }

    fn decodeMacroblock(
        self: *Decoder,
        mode: *const MacroblockMode,
        coeff_decoder: *BoolDecoder,
        probabilities: *const probs.Probs,
        quant_matrix: *const dequant.QuantMatrix,
        y_plane: []u8,
        u_plane: []u8,
        v_plane: []u8,
        y_stride: usize,
        uv_stride: usize,
        mb_x: usize,
        mb_y: usize,
    ) Image.ReadError!void {
        _ = self;

        // Macroblock position in the output planes
        const y_offset = mb_y *% 16 *% y_stride +% mb_x *% 16;
        const uv_offset = mb_y *% 8 *% uv_stride +% mb_x *% 8;

        // Working buffer for prediction + residual (matching libwebp's BPS=32 stride)
        const BPS = 32;
        var y_buf: [BPS * 17]u8 = undefined; // 16 rows + 1 for top samples
        var u_buf: [BPS * 9]u8 = undefined; // 8 rows + 1 for top samples
        var v_buf: [BPS * 9]u8 = undefined;

        // Initialize prediction buffers
        @memset(&y_buf, 127);
        @memset(&u_buf, 127);
        @memset(&v_buf, 127);

        const y_dst = y_buf[BPS..]; // Skip first row for top samples
        const u_dst = u_buf[BPS..];
        const v_dst = v_buf[BPS..];

        // Initialize left samples (column at offset -1)
        // Access via y_buf since we need to go before y_dst's start
        for (0..16) |j| {
            y_buf[BPS +% j *% BPS -% 1] = 129;
        }
        for (0..8) |j| {
            u_buf[BPS +% j *% BPS -% 1] = 129;
            v_buf[BPS +% j *% BPS -% 1] = 129;
        }

        // Extract edge samples from reconstructed neighbors
        const is_left_edge = (mb_x == 0);
        const is_top_edge = (mb_y == 0);

        // Get top samples from previous row (stored before y_dst in the buffer)
        if (!is_top_edge) {
            // Compute offset to the BOTTOM row of the previous macroblock
            // For Y: previous MB starts at (mb_y-1)*16 rows, we want row 15 (last row)
            // Compute as: (mb_y - 1) * 16 + 15 rows from top, then multiply by stride
            const prev_mb_y = mb_y - 1;
            const prev_y_row_num: usize = prev_mb_y *% 16 +% 15;
            const prev_uv_row_num: usize = prev_mb_y *% 8 +% 7;

            const top_y_offset: usize = prev_y_row_num *% y_stride +% mb_x *% 16;
            const top_uv_offset: usize = prev_uv_row_num *% uv_stride +% mb_x *% 8;

            // Copy top samples to buffer position before y_dst
            const end_y = top_y_offset +% 16;
            const end_uv = top_uv_offset +% 8;
            if (end_y > y_plane.len or end_uv > u_plane.len or end_uv > v_plane.len) {
                return Image.ReadError.InvalidData;
            }
            @memcpy(y_buf[0..16], y_plane[top_y_offset..end_y]);
            @memcpy(u_buf[0..8], u_plane[top_uv_offset..end_uv]);
            @memcpy(v_buf[0..8], v_plane[top_uv_offset..end_uv]);

            // Top-left corner (at position BPS - 1 in buffer, which is -1 relative to y_dst)
            if (!is_left_edge) {
                y_buf[BPS - 1] = y_plane[top_y_offset - 1];
                u_buf[BPS - 1] = u_plane[top_uv_offset - 1];
                v_buf[BPS - 1] = v_plane[top_uv_offset - 1];
            } else {
                y_buf[BPS - 1] = 129;
                u_buf[BPS - 1] = 129;
                v_buf[BPS - 1] = 129;
            }
        }

        // Get left samples from previous macroblock in same row
        if (!is_left_edge) {
            const left_y_offset = mb_y *% 16 *% y_stride +% (mb_x - 1) *% 16;
            const left_uv_offset = mb_y *% 8 *% uv_stride +% (mb_x - 1) *% 8;

            // Copy rightmost column from left MB
            for (0..16) |j| {
                y_buf[BPS + j * BPS - 1] = y_plane[left_y_offset +% j *% y_stride +% 15];
            }
            for (0..8) |j| {
                u_buf[BPS + j * BPS - 1] = u_plane[left_uv_offset +% j *% uv_stride +% 7];
                v_buf[BPS + j * BPS - 1] = v_plane[left_uv_offset +% j *% uv_stride +% 7];
            }
        }

        if (mode.is_intra_16x16) {
            // Decode Y2 (DC coefficients) if intra 16x16
            var y2_coeffs: [16]i16 = [_]i16{0} ** 16;
            const y2_bands = probabilities.getAllBands(1); // Block type 1 = Y2
            _ = try token.decodeCoeffs(
                coeff_decoder,
                &y2_bands,
                0, // context
                quant_matrix.y2,
                0, // first coeff
                &y2_coeffs,
            );

            // Apply WHT transform to Y2 DC coefficients (in-place)
            var y2_output: [16]i16 = undefined;
            transform.iwht4x4(&y2_coeffs, &y2_output);
            y2_coeffs = y2_output;

            // Perform 16x16 prediction with proper edge samples
            // Top samples are stored in y_buf[0..16] (before y_dst which starts at BPS)
            const top_samples = y_buf[0..16];
            const left_samples_buf: [16]u8 = blk: {
                var buf: [16]u8 = undefined;
                for (0..16) |j| {
                    buf[j] = y_buf[BPS + j * BPS - 1];
                }
                break :blk buf;
            };

            switch (mode.y_mode) {
                0 => { // DC_PRED
                    if (is_top_edge and is_left_edge) {
                        predict.dc16NoTopLeft(y_dst, BPS);
                    } else if (is_top_edge) {
                        predict.dc16NoTop(y_dst, BPS, &left_samples_buf);
                    } else if (is_left_edge) {
                        predict.dc16NoLeft(y_dst, BPS, top_samples);
                    } else {
                        predict.dc16(y_dst, BPS, top_samples, &left_samples_buf);
                    }
                },
                1 => { // V_PRED (vertical)
                    if (!is_top_edge) {
                        predict.ve16(y_dst, BPS, top_samples);
                    } else {
                        predict.dc16NoTopLeft(y_dst, BPS);
                    }
                },
                2 => { // H_PRED (horizontal)
                    if (!is_left_edge) {
                        predict.he16(y_dst, BPS, &left_samples_buf);
                    } else {
                        predict.dc16NoTopLeft(y_dst, BPS);
                    }
                },
                3 => { // TM_PRED (TrueMotion)
                    if (!is_top_edge and !is_left_edge) {
                        const top_left = y_buf[BPS - 1]; // Top-left corner pixel
                        predict.tm16(y_dst, BPS, top_samples, &left_samples_buf, top_left);
                    } else {
                        predict.dc16NoTopLeft(y_dst, BPS);
                    }
                },
                else => predict.dc16NoTopLeft(y_dst, BPS),
            }

            // Decode and transform 16 Y blocks (4x4 each)
            const y_bands = probabilities.getAllBands(0); // Block type 0 = Y (AC)
            var block_idx: usize = 0;
            while (block_idx < 16) : (block_idx += 1) {
                var y_coeffs: [16]i16 = [_]i16{0} ** 16;
                _ = try token.decodeCoeffs(
                    coeff_decoder,
                    &y_bands,
                    0,
                    quant_matrix.y1,
                    1, // Skip DC, start from AC
                    &y_coeffs,
                );

                // Add Y2 DC value to this block's DC
                y_coeffs[0] = y2_coeffs[block_idx];

                // Get block position (4x4 blocks in scan order)
                const bx = (block_idx % 4) * 4;
                const by = (block_idx / 4) * 4;
                const block_offset = by * BPS + bx;

                // Apply IDCT and add to prediction
                transform.idct4x4(&y_coeffs, y_dst[block_offset..], BPS);
            }
        } else {
            // Intra 4x4 mode: decode each 4x4 block with its own prediction mode
            // Decode 16 Y blocks (4x4 each) without Y2
            const y_bands = probabilities.getAllBands(3); // Block type 3 = Y without Y2
            var block_idx: usize = 0;
            while (block_idx < 16) : (block_idx += 1) {
                // Get block position (4x4 blocks in scan order)
                const bx = (block_idx % 4) * 4;
                const by = (block_idx / 4) * 4;
                const block_offset = by * BPS + bx;

                // Apply 4x4 prediction for this sub-block
                const sub_mode = mode.sub_modes[block_idx];
                try apply4x4Prediction(y_dst[block_offset..], BPS, sub_mode, bx, by, is_left_edge, is_top_edge, y_buf[0..]);

                // Decode coefficients
                var y_coeffs: [16]i16 = [_]i16{0} ** 16;
                _ = try token.decodeCoeffs(
                    coeff_decoder,
                    &y_bands,
                    0,
                    quant_matrix.y1,
                    0, // Include DC for 4x4 mode
                    &y_coeffs,
                );

                // Apply IDCT and add to prediction
                transform.idct4x4(&y_coeffs, y_dst[block_offset..], BPS);
            }
        }

        // Decode chroma (U and V) with proper edge samples
        // Top samples are stored in u_buf/v_buf[0..8] (before u_dst/v_dst which starts at BPS)
        const uv_top_samples = u_buf[0..8];
        const uv_left_samples_buf: [8]u8 = blk: {
            var buf: [8]u8 = undefined;
            for (0..8) |j| {
                buf[j] = u_buf[BPS + j * BPS - 1];
            }
            break :blk buf;
        };

        switch (mode.uv_mode) {
            0 => { // DC_PRED
                if (is_top_edge and is_left_edge) {
                    predict.dc8uvNoTopLeft(u_dst, BPS);
                    predict.dc8uvNoTopLeft(v_dst, BPS);
                } else if (is_top_edge) {
                    predict.dc8uvNoTop(u_dst, BPS, &uv_left_samples_buf);
                    const v_left_samples_buf: [8]u8 = blk: {
                        var buf: [8]u8 = undefined;
                        for (0..8) |j| {
                            buf[j] = v_buf[BPS + j * BPS - 1];
                        }
                        break :blk buf;
                    };
                    predict.dc8uvNoTop(v_dst, BPS, &v_left_samples_buf);
                } else if (is_left_edge) {
                    const v_top_samples = v_buf[0..8];
                    predict.dc8uvNoLeft(u_dst, BPS, uv_top_samples);
                    predict.dc8uvNoLeft(v_dst, BPS, v_top_samples);
                } else {
                    const v_top_samples = v_buf[0..8];
                    const v_left_samples_buf: [8]u8 = blk: {
                        var buf: [8]u8 = undefined;
                        for (0..8) |j| {
                            buf[j] = v_buf[BPS + j * BPS - 1];
                        }
                        break :blk buf;
                    };
                    predict.dc8uv(u_dst, BPS, uv_top_samples, &uv_left_samples_buf);
                    predict.dc8uv(v_dst, BPS, v_top_samples, &v_left_samples_buf);
                }
            },
            1 => { // V_PRED (vertical)
                if (!is_top_edge) {
                    const v_top_samples = v_buf[0..8];
                    predict.ve8uv(u_dst, BPS, uv_top_samples);
                    predict.ve8uv(v_dst, BPS, v_top_samples);
                } else {
                    predict.dc8uvNoTopLeft(u_dst, BPS);
                    predict.dc8uvNoTopLeft(v_dst, BPS);
                }
            },
            2 => { // H_PRED (horizontal)
                if (!is_left_edge) {
                    const v_left_samples_buf: [8]u8 = blk: {
                        var buf: [8]u8 = undefined;
                        for (0..8) |j| {
                            buf[j] = v_buf[BPS + j * BPS - 1];
                        }
                        break :blk buf;
                    };
                    predict.he8uv(u_dst, BPS, &uv_left_samples_buf);
                    predict.he8uv(v_dst, BPS, &v_left_samples_buf);
                } else {
                    predict.dc8uvNoTopLeft(u_dst, BPS);
                    predict.dc8uvNoTopLeft(v_dst, BPS);
                }
            },
            3 => { // TM_PRED (TrueMotion)
                if (!is_top_edge and !is_left_edge) {
                    const v_top_samples = v_buf[0..8];
                    const v_left_samples_buf: [8]u8 = blk: {
                        var buf: [8]u8 = undefined;
                        for (0..8) |j| {
                            buf[j] = v_buf[BPS + j * BPS - 1];
                        }
                        break :blk buf;
                    };
                    const u_top_left = u_buf[BPS - 1];
                    const v_top_left = v_buf[BPS - 1];
                    predict.tm8uv(u_dst, BPS, uv_top_samples, &uv_left_samples_buf, u_top_left);
                    predict.tm8uv(v_dst, BPS, v_top_samples, &v_left_samples_buf, v_top_left);
                } else {
                    predict.dc8uvNoTopLeft(u_dst, BPS);
                    predict.dc8uvNoTopLeft(v_dst, BPS);
                }
            },
            else => {
                predict.dc8uvNoTopLeft(u_dst, BPS);
                predict.dc8uvNoTopLeft(v_dst, BPS);
            },
        }

        // Decode U blocks (4 blocks of 4x4)
        const uv_bands = probabilities.getAllBands(2); // Block type 2 = UV
        var uv_idx: usize = 0;
        while (uv_idx < 4) : (uv_idx += 1) {
            var u_coeffs: [16]i16 = [_]i16{0} ** 16;
            _ = try token.decodeCoeffs(
                coeff_decoder,
                &uv_bands,
                0,
                quant_matrix.uv,
                0,
                &u_coeffs,
            );

            const bx = (uv_idx % 2) * 4;
            const by = (uv_idx / 2) * 4;
            const block_offset = by * BPS + bx;
            transform.idct4x4(&u_coeffs, u_dst[block_offset..], BPS);
        }

        // Decode V blocks
        uv_idx = 0;
        while (uv_idx < 4) : (uv_idx += 1) {
            var v_coeffs: [16]i16 = [_]i16{0} ** 16;
            _ = try token.decodeCoeffs(
                coeff_decoder,
                &uv_bands,
                0,
                quant_matrix.uv,
                0,
                &v_coeffs,
            );

            const bx = (uv_idx % 2) * 4;
            const by = (uv_idx / 2) * 4;
            const block_offset = by * BPS + bx;
            transform.idct4x4(&v_coeffs, v_dst[block_offset..], BPS);
        }

        // Copy reconstructed samples to output planes
        var row: usize = 0;
        while (row < 16) : (row += 1) {
            const dst_row = y_plane[y_offset +% row *% y_stride ..];
            const src_row = y_dst[row * BPS ..];
            @memcpy(dst_row[0..16], src_row[0..16]);
        }

        row = 0;
        while (row < 8) : (row += 1) {
            const u_dst_row = u_plane[uv_offset +% row *% uv_stride ..];
            const u_src_row = u_dst[row * BPS ..];
            @memcpy(u_dst_row[0..8], u_src_row[0..8]);

            const v_dst_row = v_plane[uv_offset +% row *% uv_stride ..];
            const v_src_row = v_dst[row * BPS ..];
            @memcpy(v_dst_row[0..8], v_src_row[0..8]);
        }
    }
};

test {
    std.testing.refAllDecls(@This());
}
