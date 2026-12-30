//! VarDCT frames (ISO/IEC 18181-1, clause I): the LF and HF global
//! parameters, quantised LF image, varblock metadata, dequantisation
//! matrices, HF coefficient decoding and the reconstruction of samples
//! from coefficients.
//!
//! Structure follows jxl-oxide (crates/jxl-vardct and jxl-render/src/vardct).

const std = @import("std");
const Image = @import("../../Image.zig");
const bit_reader = @import("bit_reader.zig");
const dct = @import("dct.zig");
const entropy = @import("entropy.zig");
const grid = @import("grid.zig");
const headers = @import("headers.zig");
const modular = @import("modular.zig");
const parallel = @import("parallel.zig");
const quant_tables = @import("quant_tables.zig");

const BitReader = bit_reader.BitReader;
const U32 = bit_reader.U32;
const Plane = grid.Plane(i32);
const FloatPlane = grid.Plane(f32);
const FloatGrid = grid.View(f32);
const IntGrid = grid.View(i32);

//------------------------------------------------------------------------------
// Transform types

pub const TransformType = enum(u8) {
    dct8 = 0,
    hornuss = 1,
    dct2 = 2,
    dct4 = 3,
    dct16 = 4,
    dct32 = 5,
    dct16x8 = 6,
    dct8x16 = 7,
    dct32x8 = 8,
    dct8x32 = 9,
    dct32x16 = 10,
    dct16x32 = 11,
    dct4x8 = 12,
    dct8x4 = 13,
    afv0 = 14,
    afv1 = 15,
    afv2 = 16,
    afv3 = 17,
    dct64 = 18,
    dct64x32 = 19,
    dct32x64 = 20,
    dct128 = 21,
    dct128x64 = 22,
    dct64x128 = 23,
    dct256 = 24,
    dct256x128 = 25,
    dct128x256 = 26,

    pub fn fromInt(value: i32) !TransformType {
        if (value < 0 or value > 26) return error.InvalidData;
        return @fromBackingInt(@as(u8, @intCast(value)));
    }

    /// Size of the varblock in 8x8 blocks: {columns, rows}.
    pub fn blockSize(self: TransformType) [2]u32 {
        return switch (self) {
            .dct8, .hornuss, .dct2, .dct4, .dct4x8, .dct8x4, .afv0, .afv1, .afv2, .afv3 => .{ 1, 1 },
            .dct16 => .{ 2, 2 },
            .dct32 => .{ 4, 4 },
            .dct16x8 => .{ 1, 2 },
            .dct8x16 => .{ 2, 1 },
            .dct32x8 => .{ 1, 4 },
            .dct8x32 => .{ 4, 1 },
            .dct32x16 => .{ 2, 4 },
            .dct16x32 => .{ 4, 2 },
            .dct64 => .{ 8, 8 },
            .dct64x32 => .{ 4, 8 },
            .dct32x64 => .{ 8, 4 },
            .dct128 => .{ 16, 16 },
            .dct128x64 => .{ 8, 16 },
            .dct64x128 => .{ 16, 8 },
            .dct256 => .{ 32, 32 },
            .dct256x128 => .{ 16, 32 },
            .dct128x256 => .{ 32, 16 },
        };
    }

    /// Index of the dequantisation matrix family.
    pub fn matrixIndex(self: TransformType) usize {
        return switch (self) {
            .dct8 => 0,
            .hornuss => 1,
            .dct2 => 2,
            .dct4 => 3,
            .dct16 => 4,
            .dct32 => 5,
            .dct16x8, .dct8x16 => 6,
            .dct32x8, .dct8x32 => 7,
            .dct32x16, .dct16x32 => 8,
            .dct4x8, .dct8x4 => 9,
            .afv0, .afv1, .afv2, .afv3 => 10,
            .dct64 => 11,
            .dct64x32, .dct32x64 => 12,
            .dct128 => 13,
            .dct128x64, .dct64x128 => 14,
            .dct256 => 15,
            .dct256x128, .dct128x256 => 16,
        };
    }

    /// Size of the dequantisation matrix: {width, height}.
    pub fn matrixSize(self: TransformType) [2]u32 {
        return switch (self) {
            .dct8, .hornuss, .dct2, .dct4, .dct4x8, .dct8x4, .afv0, .afv1, .afv2, .afv3 => .{ 8, 8 },
            .dct16 => .{ 16, 16 },
            .dct32 => .{ 32, 32 },
            .dct16x8, .dct8x16 => .{ 16, 8 },
            .dct32x8, .dct8x32 => .{ 32, 8 },
            .dct32x16, .dct16x32 => .{ 32, 16 },
            .dct64 => .{ 64, 64 },
            .dct64x32, .dct32x64 => .{ 64, 32 },
            .dct128 => .{ 128, 128 },
            .dct128x64, .dct64x128 => .{ 128, 64 },
            .dct256 => .{ 256, 256 },
            .dct256x128, .dct128x256 => .{ 256, 128 },
        };
    }

    /// Index of the coefficient order used by the transform.
    pub fn orderId(self: TransformType) usize {
        return switch (self) {
            .dct8 => 0,
            .hornuss, .dct2, .dct4, .dct4x8, .dct8x4, .afv0, .afv1, .afv2, .afv3 => 1,
            .dct16 => 2,
            .dct32 => 3,
            .dct16x8, .dct8x16 => 4,
            .dct32x8, .dct8x32 => 5,
            .dct32x16, .dct16x32 => 6,
            .dct64 => 7,
            .dct64x32, .dct32x64 => 8,
            .dct128 => 9,
            .dct128x64, .dct64x128 => 10,
            .dct256 => 11,
            .dct256x128, .dct128x256 => 12,
        };
    }

    /// Whether the coefficients are stored transposed.
    pub fn needTranspose(self: TransformType) bool {
        return switch (self) {
            .hornuss, .dct2, .dct4, .dct4x8, .dct8x4, .afv0, .afv1, .afv2, .afv3 => false,
            else => blk: {
                const size = self.blockSize();
                break :blk size[1] >= size[0];
            },
        };
    }

    pub fn transformKind(self: TransformType) dct.TransformKind {
        return switch (self) {
            .dct2 => .dct2,
            .dct4 => .dct4,
            .hornuss => .hornuss,
            .dct4x8 => .dct4x8,
            .dct8x4 => .dct8x4,
            .afv0 => .afv0,
            .afv1 => .afv1,
            .afv2 => .afv2,
            .afv3 => .afv3,
            else => .dct,
        };
    }
};

/// Chroma subsampling of a channel derived from `jpeg_upsampling`.
pub const ChannelShift = struct {
    hshift: u5 = 0,
    vshift: u5 = 0,

    pub fn fromJpegUpsampling(jpeg_upsampling: [3]u32, idx: usize) ChannelShift {
        var hscale = false;
        var vscale = false;
        for (jpeg_upsampling) |v| {
            if (v == 1 or v == 2) hscale = true;
            if (v == 1 or v == 3) vscale = true;
        }
        return switch (jpeg_upsampling[idx]) {
            0 => .{ .hshift = @intFromBool(hscale), .vshift = @intFromBool(vscale) },
            1 => .{},
            2 => .{ .vshift = @intFromBool(vscale) },
            3 => .{ .hshift = @intFromBool(hscale) },
            else => .{},
        };
    }

    /// Dimensions of the channel for a full-resolution size. Channels that
    /// are not subsampled in a subsampled image round up to even sizes.
    pub fn shiftSize(self: ChannelShift, jpeg_upsampling: [3]u32, width: u32, height: u32) [2]u32 {
        var hscale = false;
        var vscale = false;
        for (jpeg_upsampling) |v| {
            if (v == 1 or v == 2) hscale = true;
            if (v == 1 or v == 3) vscale = true;
        }
        var w = width;
        var h = height;
        if (hscale) {
            const half = (width + 1) / 2;
            w = if (self.hshift != 0) half else half * 2;
        }
        if (vscale) {
            const half = (height + 1) / 2;
            h = if (self.vshift != 0) half else half * 2;
        }
        return .{ w, h };
    }
};

//------------------------------------------------------------------------------
// Global VarDCT parameters

pub const Quantizer = struct {
    global_scale: u32,
    quant_lf: u32,

    fn read(br: *BitReader) !Quantizer {
        return .{
            .global_scale = try br.readU32(.{ U32.bitsOffset(1, 11), U32.bitsOffset(2049, 11), U32.bitsOffset(4097, 12), U32.bitsOffset(8193, 16) }),
            .quant_lf = try br.readU32(.{ U32.constant(16), U32.bitsOffset(1, 5), U32.bitsOffset(1, 8), U32.bitsOffset(1, 16) }),
        };
    }
};

pub const LfChannelCorrelation = struct {
    colour_factor: u32 = 84,
    base_correlation_x: f32 = 0.0,
    base_correlation_b: f32 = 1.0,
    x_factor_lf: u32 = 128,
    b_factor_lf: u32 = 128,

    fn read(br: *BitReader) !LfChannelCorrelation {
        if (try br.readBool()) return .{};
        return .{
            .colour_factor = try br.readU32(.{ U32.constant(84), U32.constant(256), U32.bitsOffset(2, 8), U32.bitsOffset(258, 16) }),
            .base_correlation_x = try br.readF16(),
            .base_correlation_b = try br.readF16(),
            .x_factor_lf = try br.readBits(8),
            .b_factor_lf = try br.readBits(8),
        };
    }
};

/// Context configuration of the HF coefficient decoder.
pub const HfBlockContext = struct {
    qf_thresholds: []u32,
    lf_thresholds: [3][]i32,
    block_ctx_map: []u8,
    num_block_clusters: u32,

    fn read(allocator: std.mem.Allocator, br: *BitReader) !HfBlockContext {
        var ctx = HfBlockContext{ .qf_thresholds = &.{}, .lf_thresholds = .{ &.{}, &.{}, &.{} }, .block_ctx_map = &.{}, .num_block_clusters = 0 };
        errdefer ctx.deinit(allocator);

        if (try br.readBool()) {
            const default_map = [_]u8{ 0, 1, 2, 2, 3, 3, 4, 5, 6, 6, 6, 6, 6, 7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14, 7, 8, 9, 9, 10, 11, 12, 13, 14, 14, 14, 14, 14 };
            ctx.block_ctx_map = try allocator.dupe(u8, &default_map);
            ctx.num_block_clusters = 15;
            return ctx;
        }

        var bsize: u32 = 1;
        for (&ctx.lf_thresholds) |*thresholds| {
            const count = try br.readBits(4);
            bsize *= count + 1;
            thresholds.* = try allocator.alloc(i32, count);
            for (thresholds.*) |*t| {
                t.* = bit_reader.unpackSigned(try br.readU32(.{ U32.bitsOffset(0, 4), U32.bitsOffset(16, 8), U32.bitsOffset(272, 16), U32.bitsOffset(65808, 32) }));
            }
        }
        const num_qf = try br.readBits(4);
        bsize *= num_qf + 1;
        ctx.qf_thresholds = try allocator.alloc(u32, num_qf);
        for (ctx.qf_thresholds) |*t| {
            t.* = 1 + try br.readU32(.{ U32.bitsOffset(0, 2), U32.bitsOffset(4, 3), U32.bitsOffset(12, 5), U32.bitsOffset(44, 8) });
        }
        if (bsize > 64) return error.InvalidData;

        ctx.block_ctx_map = try entropy.readClusters(allocator, br, bsize * 39);
        var num_clusters: u32 = 0;
        for (ctx.block_ctx_map) |c| num_clusters = @max(num_clusters, @as(u32, c) + 1);
        if (num_clusters > 16) return error.InvalidData;
        ctx.num_block_clusters = num_clusters;
        return ctx;
    }

    fn deinit(self: *HfBlockContext, allocator: std.mem.Allocator) void {
        allocator.free(self.qf_thresholds);
        for (self.lf_thresholds) |t| allocator.free(t);
        allocator.free(self.block_ctx_map);
        self.* = undefined;
    }
};

pub const LfGlobalVarDct = struct {
    quantizer: Quantizer,
    hf_block_ctx: HfBlockContext,
    lf_chan_corr: LfChannelCorrelation,

    pub fn read(allocator: std.mem.Allocator, br: *BitReader) !LfGlobalVarDct {
        const quantizer = try Quantizer.read(br);
        const hf_block_ctx = try HfBlockContext.read(allocator, br);
        errdefer {
            var ctx = hf_block_ctx;
            ctx.deinit(allocator);
        }
        return .{ .quantizer = quantizer, .hf_block_ctx = hf_block_ctx, .lf_chan_corr = try LfChannelCorrelation.read(br) };
    }

    pub fn deinit(self: *LfGlobalVarDct, allocator: std.mem.Allocator) void {
        self.hf_block_ctx.deinit(allocator);
        self.* = undefined;
    }
};

//------------------------------------------------------------------------------
// LF group data

/// The quantised LF image of an LF group, channels in X, Y, B order.
pub const LfCoeff = struct {
    extra_precision: u32,
    /// Quantised LF samples of the X, Y and B channels.
    lf_quant: [3]Plane,

    pub fn read(
        allocator: std.mem.Allocator,
        br: *BitReader,
        lf_group_idx: u32,
        lf_width: u32,
        lf_height: u32,
        jpeg_upsampling: [3]u32,
        bits_per_sample: u32,
        global_tree: ?*const modular.MaTree,
    ) !LfCoeff {
        const extra_precision = try br.readBits(2);
        const width = (lf_width + 7) / 8;
        const height = (lf_height + 7) / 8;
        // Stored in Y, X, B order.
        var params: [3]modular.ChannelParams = undefined;
        for (&params, [_]usize{ 1, 0, 2 }) |*p, idx| {
            const shift = ChannelShift.fromJpegUpsampling(jpeg_upsampling, idx);
            const size = shift.shiftSize(jpeg_upsampling, width, height);
            p.* = .{ .width = size[0], .height = size[1] };
        }
        var image = try modular.ModularImage.read(allocator, br, .{ .group_dim = 0, .bit_depth = bits_per_sample, .channels = &params, .global_tree = global_tree });
        defer image.deinit(allocator);
        image.bindTree(global_tree);
        var sub = try image.prepareSubimage(allocator);
        defer sub.deinit(allocator);
        try sub.decode(allocator, br, 1 + lf_group_idx);
        try sub.finish(allocator, .serial);

        // Take the planes out of the image in X, Y, B order.
        var lf_quant: [3]Plane = undefined;
        lf_quant[0] = image.image_channels[1];
        lf_quant[1] = image.image_channels[0];
        lf_quant[2] = image.image_channels[2];
        for (image.image_channels) |*p| p.* = Plane.empty;
        return .{ .extra_precision = extra_precision, .lf_quant = lf_quant };
    }

    pub fn deinit(self: *LfCoeff, allocator: std.mem.Allocator) void {
        for (&self.lf_quant) |*p| p.deinit(allocator);
        self.* = undefined;
    }
};

pub const BlockInfo = union(enum) {
    uninit,
    occupied,
    data: struct {
        dct_select: TransformType,
        hf_mul: i32,
    },
};

/// Varblock layout, chroma-from-luma factors and EPF sigma of an LF group.
pub const HfMetadata = struct {
    x_from_y: Plane,
    b_from_y: Plane,
    block_info: []BlockInfo,
    block_width: usize,
    block_height: usize,
    epf_sigma: FloatPlane,

    pub fn read(
        allocator: std.mem.Allocator,
        br: *BitReader,
        num_lf_groups: u32,
        lf_group_idx: u32,
        lf_width: u32,
        lf_height: u32,
        jpeg_upsampling: [3]u32,
        bits_per_sample: u32,
        global_tree: ?*const modular.MaTree,
        epf: ?struct { quant_mul: f32, sharp_lut: [8]f32 },
        quantizer_global_scale: u32,
    ) !HfMetadata {
        var bw: usize = (lf_width + 7) / 8;
        var bh: usize = (lf_height + 7) / 8;
        var h_upsample = false;
        var v_upsample = false;
        for (jpeg_upsampling) |j| {
            if (j == 1 or j == 2) h_upsample = true;
            if (j == 1 or j == 3) v_upsample = true;
        }
        if (h_upsample) bw = (bw + 1) / 2 * 2;
        if (v_upsample) bh = (bh + 1) / 2 * 2;

        const nb_blocks = 1 + try br.readBits(entropy.ceilLog2Plus1(@intCast(bw * bh - 1)));
        const cfl_w = (lf_width + 63) / 64;
        const cfl_h = (lf_height + 63) / 64;
        const params = [4]modular.ChannelParams{
            .{ .width = cfl_w, .height = cfl_h },
            .{ .width = cfl_w, .height = cfl_h },
            .{ .width = nb_blocks, .height = 2 },
            .{ .width = @intCast(bw), .height = @intCast(bh) },
        };
        var image = try modular.ModularImage.read(allocator, br, .{ .group_dim = 0, .bit_depth = bits_per_sample, .channels = &params, .global_tree = global_tree });
        defer image.deinit(allocator);
        image.bindTree(global_tree);
        var sub = try image.prepareSubimage(allocator);
        defer sub.deinit(allocator);
        try sub.decode(allocator, br, 1 + 2 * num_lf_groups + lf_group_idx);
        try sub.finish(allocator, .serial);

        const block_info_raw = &image.image_channels[2];
        const sharpness = &image.image_channels[3];

        const block_info = try allocator.alloc(BlockInfo, bw * bh);
        errdefer allocator.free(block_info);
        @memset(block_info, .uninit);
        var epf_sigma = try FloatPlane.init(allocator, bw, bh);
        errdefer epf_sigma.deinit(allocator);
        const epf_scale: ?f32 = if (epf) |e| e.quant_mul * 65536.0 / @as(f32, @floatFromInt(quantizer_global_scale)) else null;

        var data_idx: usize = 0;
        for (0..bh) |y| {
            var x: usize = 0;
            while (x < bw) {
                if (block_info[y * bw + x] != .uninit) {
                    x += 1;
                    continue;
                }
                if (data_idx >= nb_blocks) return error.InvalidData;
                const dct_select = try TransformType.fromInt(block_info_raw.row(0)[data_idx]);
                const hf_mul = block_info_raw.row(1)[data_idx] +% 1;
                if (hf_mul <= 0) return error.InvalidData;
                const size = dct_select.blockSize();
                const dw: usize = size[0];
                const dh: usize = size[1];
                // A larger block has no counterpart in a subsampled channel.
                if ((h_upsample or v_upsample) and dw * dh > 1) return error.InvalidData;
                if (x % 32 + dw > 32 or y % 32 + dh > 32) return error.InvalidData;
                if (x + dw > bw or y + dh > bh) return error.InvalidData;

                for (0..dh) |dy| {
                    for (0..dw) |dx| {
                        const idx = (y + dy) * bw + x + dx;
                        if (block_info[idx] != .uninit) return error.InvalidData;
                        block_info[idx] = if (dx == 0 and dy == 0) .{ .data = .{ .dct_select = dct_select, .hf_mul = hf_mul } } else .occupied;
                        if (epf_scale) |scale| {
                            const sharp = sharpness.row(y + dy)[x + dx];
                            if (sharp < 0 or sharp >= 8) return error.InvalidData;
                            epf_sigma.row(y + dy)[x + dx] = scale / @as(f32, @floatFromInt(hf_mul)) * epf.?.sharp_lut[@intCast(sharp)];
                        }
                    }
                }
                data_idx += 1;
                x += dw;
            }
        }

        var result = HfMetadata{
            .x_from_y = image.image_channels[0],
            .b_from_y = image.image_channels[1],
            .block_info = block_info,
            .block_width = bw,
            .block_height = bh,
            .epf_sigma = epf_sigma,
        };
        _ = &result;
        image.image_channels[0] = Plane.empty;
        image.image_channels[1] = Plane.empty;
        return result;
    }

    pub fn deinit(self: *HfMetadata, allocator: std.mem.Allocator) void {
        self.x_from_y.deinit(allocator);
        self.b_from_y.deinit(allocator);
        allocator.free(self.block_info);
        self.epf_sigma.deinit(allocator);
        self.* = undefined;
    }

    pub inline fn block(self: *const HfMetadata, x: usize, y: usize) BlockInfo {
        return self.block_info[y * self.block_width + x];
    }
};

//------------------------------------------------------------------------------
// Coefficient orders and HF passes

const block_sizes = [13][2]usize{
    .{ 8, 8 },   .{ 8, 8 },   .{ 16, 16 },   .{ 32, 32 },  .{ 16, 8 },    .{ 32, 8 },    .{ 32, 16 },
    .{ 64, 64 }, .{ 64, 32 }, .{ 128, 128 }, .{ 128, 64 }, .{ 256, 256 }, .{ 256, 128 },
};

/// Natural (zig-zag) coefficient order of a block: {x, y} pairs.
fn fillNaturalOrder(bw: usize, bh: usize, output: [][2]u16) void {
    const y_scale = bw / bh;
    var idx: usize = 0;
    const lbw = bw / 8;
    const lbh = bh / 8;
    while (idx < lbw * lbh) : (idx += 1) {
        output[idx] = .{ @intCast(idx % lbw), @intCast(idx / lbw) };
    }
    var dist: usize = 1;
    while (dist < 2 * bw) : (dist += 1) {
        const margin = dist -| bw;
        var order = margin;
        while (order < dist - margin) : (order += 1) {
            const x = if (dist % 2 == 1) order else dist - 1 - order;
            const y = if (dist % 2 == 1) dist - 1 - order else order;
            if (x < lbw and y < lbw) continue;
            if (y % y_scale != 0) continue;
            output[idx] = .{ @intCast(x), @intCast(y / y_scale) };
            idx += 1;
        }
    }
}

/// Natural orders of all 13 block types, computed once.
const NaturalOrders = struct {
    orders: [13][][2]u16,

    fn init(allocator: std.mem.Allocator) !NaturalOrders {
        var self: NaturalOrders = undefined;
        var built: usize = 0;
        errdefer for (self.orders[0..built]) |o| allocator.free(o);
        for (&self.orders, block_sizes) |*order, size| {
            order.* = try allocator.alloc([2]u16, size[0] * size[1]);
            fillNaturalOrder(size[0], size[1], order.*);
            built += 1;
        }
        return self;
    }

    fn deinit(self: *NaturalOrders, allocator: std.mem.Allocator) void {
        for (self.orders) |o| allocator.free(o);
        self.* = undefined;
    }
};

/// Coefficient orders and histograms of one pass.
pub const HfPass = struct {
    /// Per order id and channel: an explicit order, or empty for the natural one.
    orders: [13][3][][2]u16,
    histograms: entropy.Histograms,

    fn read(allocator: std.mem.Allocator, br: *BitReader, natural: *const NaturalOrders, hf_block_ctx: *const HfBlockContext, num_hf_presets: u32) !HfPass {
        var orders: [13][3][][2]u16 = undefined;
        for (&orders) |*per_channel| {
            for (per_channel) |*o| o.* = &.{};
        }
        errdefer for (orders) |per_channel| {
            for (per_channel) |o| allocator.free(o);
        };

        var used_orders = try br.readU32(.{ U32.constant(0x5f), U32.constant(0x13), U32.constant(0), U32.bitsOffset(0, 13) });
        if (used_orders != 0) {
            var histograms = try entropy.Histograms.read(allocator, br, 8);
            defer histograms.deinit();
            var reader = entropy.SymbolReader.init(&histograms);
            defer reader.deinit(allocator);
            try reader.begin(br);
            for (&orders, block_sizes, 0..) |*per_channel, size, idx| {
                if (used_orders & 1 != 0) {
                    const count: u32 = @intCast(size[0] * size[1]);
                    const skip = count / 64;
                    for (per_channel) |*o| {
                        const perm = try entropy.readPermutation(allocator, br, &reader, count, skip);
                        defer allocator.free(perm);
                        const out = try allocator.alloc([2]u16, count);
                        for (out, perm) |*dst, p| dst.* = natural.orders[idx][p];
                        o.* = out;
                    }
                }
                used_orders >>= 1;
            }
            try reader.finalize();
        }

        const histograms = try entropy.Histograms.read(allocator, br, 495 * num_hf_presets * hf_block_ctx.num_block_clusters);
        return .{ .orders = orders, .histograms = histograms };
    }

    fn deinit(self: *HfPass, allocator: std.mem.Allocator) void {
        for (self.orders) |per_channel| {
            for (per_channel) |o| allocator.free(o);
        }
        self.histograms.deinit();
        self.* = undefined;
    }

    fn order(self: *const HfPass, natural: *const NaturalOrders, order_id: usize, channel: usize) [][2]u16 {
        const o = self.orders[order_id][channel];
        return if (o.len == 0) natural.orders[order_id] else o;
    }
};

//------------------------------------------------------------------------------
// Dequantisation matrices

const DequantEncoding = union(enum) {
    hornuss: [3][3]f32,
    dct2: [3][6]f32,
    dct4: struct { params: [3][2]f32, dct_params: [3][]f32 },
    dct4x8: struct { params: [3][1]f32, dct_params: [3][]f32 },
    afv: struct { params: [3][9]f32, dct_params: [3][]f32, dct4x4_params: [3][]f32 },
    dct: [3][]f32,
    raw: struct { denominator: f32, matrix: [3]Plane },

    fn deinit(self: *DequantEncoding, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .hornuss, .dct2 => {},
            .dct4 => |d| for (d.dct_params) |p| allocator.free(p),
            .dct4x8 => |d| for (d.dct_params) |p| allocator.free(p),
            .afv => |d| {
                for (d.dct_params) |p| allocator.free(p);
                for (d.dct4x4_params) |p| allocator.free(p);
            },
            .dct => |d| for (d) |p| allocator.free(p),
            .raw => |*r| for (&r.matrix) |*p| p.deinit(allocator),
        }
        self.* = undefined;
    }
};

fn dupeParams(allocator: std.mem.Allocator, comptime n: usize, params: [3][n]f32) ![3][]f32 {
    var out: [3][]f32 = undefined;
    var built: usize = 0;
    errdefer for (out[0..built]) |p| allocator.free(p);
    for (&out, params) |*o, p| {
        o.* = try allocator.dupe(f32, &p);
        built += 1;
    }
    return out;
}

fn commonSeqParams(allocator: std.mem.Allocator, first: [3]f32) ![3][]f32 {
    var out: [3][]f32 = undefined;
    var built: usize = 0;
    errdefer for (out[0..built]) |p| allocator.free(p);
    const seqs = [3][7]f32{ quant_tables.seq_a, quant_tables.seq_b, quant_tables.seq_c };
    for (&out, first, seqs) |*o, f, seq| {
        const p = try allocator.alloc(f32, 8);
        p[0] = f;
        @memcpy(p[1..], &seq);
        o.* = p;
        built += 1;
    }
    return out;
}

fn defaultEncoding(allocator: std.mem.Allocator, dct_select: TransformType) !DequantEncoding {
    return switch (dct_select) {
        .dct8 => .{ .dct = try dupeParams(allocator, 6, quant_tables.dct8) },
        .hornuss => .{ .hornuss = quant_tables.hornuss },
        .dct2 => .{ .dct2 = quant_tables.dct2 },
        .dct4 => .{ .dct4 = .{ .params = quant_tables.dct4_params, .dct_params = try dupeParams(allocator, 4, quant_tables.dct4_dct_params) } },
        .dct16 => .{ .dct = try dupeParams(allocator, 7, quant_tables.dct16) },
        .dct32 => .{ .dct = try dupeParams(allocator, 8, quant_tables.dct32) },
        .dct8x16, .dct16x8 => .{ .dct = try dupeParams(allocator, 7, quant_tables.dct8x16) },
        .dct8x32, .dct32x8 => .{ .dct = try dupeParams(allocator, 8, quant_tables.dct8x32) },
        .dct16x32, .dct32x16 => .{ .dct = try dupeParams(allocator, 8, quant_tables.dct16x32) },
        .dct4x8, .dct8x4 => .{ .dct4x8 = .{ .params = quant_tables.dct4x8_params, .dct_params = try dupeParams(allocator, 4, quant_tables.dct4x8_dct_params) } },
        .afv0, .afv1, .afv2, .afv3 => blk: {
            const dct_params = try dupeParams(allocator, 4, quant_tables.dct4x8_dct_params);
            errdefer for (dct_params) |p| allocator.free(p);
            break :blk .{ .afv = .{ .params = quant_tables.afv_params, .dct_params = dct_params, .dct4x4_params = try dupeParams(allocator, 4, quant_tables.dct4_dct_params) } };
        },
        .dct64 => .{ .dct = try commonSeqParams(allocator, quant_tables.dct64_first) },
        .dct32x64, .dct64x32 => .{ .dct = try commonSeqParams(allocator, quant_tables.dct32x64_first) },
        .dct128 => .{ .dct = try commonSeqParams(allocator, quant_tables.dct128_first) },
        .dct64x128, .dct128x64 => .{ .dct = try commonSeqParams(allocator, quant_tables.dct64x128_first) },
        .dct256 => .{ .dct = try commonSeqParams(allocator, quant_tables.dct256_first) },
        .dct128x256, .dct256x128 => .{ .dct = try commonSeqParams(allocator, quant_tables.dct128x256_first) },
    };
}

fn readFixed(comptime n: usize, br: *BitReader) ![3][n]f32 {
    var out: [3][n]f32 = undefined;
    for (&out) |*row| {
        for (row) |*v| v.* = try br.readF16();
    }
    return out;
}

fn readDctParams(allocator: std.mem.Allocator, br: *BitReader) ![3][]f32 {
    const num_params = try br.readBits(4) + 1;
    var out: [3][]f32 = undefined;
    var built: usize = 0;
    errdefer for (out[0..built]) |p| allocator.free(p);
    for (&out) |*o| {
        o.* = try allocator.alloc(f32, num_params);
        built += 1;
    }
    for (out) |o| {
        for (o) |*v| v.* = try br.readF16();
    }
    for (out) |o| o[0] *= 64.0;
    return out;
}

fn readEncoding(allocator: std.mem.Allocator, br: *BitReader, dct_select: TransformType, bit_depth: u32, stream_index: u32, global_tree: ?*const modular.MaTree) !DequantEncoding {
    const mode = try br.readBits(3);
    if (mode >= 1 and mode <= 5) {
        switch (dct_select.matrixIndex()) {
            0, 1, 2, 3, 9, 10 => {},
            else => return error.InvalidData,
        }
    }
    return switch (mode) {
        0 => defaultEncoding(allocator, dct_select),
        1 => .{ .hornuss = try readFixed(3, br) },
        2 => .{ .dct2 = try readFixed(6, br) },
        3 => .{ .dct4 = .{ .params = try readFixed(2, br), .dct_params = try readDctParams(allocator, br) } },
        4 => .{ .dct4x8 = .{ .params = try readFixed(1, br), .dct_params = try readDctParams(allocator, br) } },
        5 => blk: {
            var params = try readFixed(9, br);
            for (&params) |*row| {
                for (row[0..6]) |*v| v.* *= 64.0;
            }
            const dct_params = try readDctParams(allocator, br);
            errdefer for (dct_params) |p| allocator.free(p);
            break :blk .{ .afv = .{ .params = params, .dct_params = dct_params, .dct4x4_params = try readDctParams(allocator, br) } };
        },
        6 => .{ .dct = try readDctParams(allocator, br) },
        7 => blk: {
            const size = dct_select.matrixSize();
            const denominator = try br.readF16();
            const params = [3]modular.ChannelParams{
                .{ .width = size[0], .height = size[1] },
                .{ .width = size[0], .height = size[1] },
                .{ .width = size[0], .height = size[1] },
            };
            var image = try modular.ModularImage.read(allocator, br, .{ .group_dim = 256, .bit_depth = bit_depth, .channels = &params, .global_tree = global_tree });
            defer image.deinit(allocator);
            image.bindTree(global_tree);
            var sub = try image.prepareSubimage(allocator);
            defer sub.deinit(allocator);
            try sub.decode(allocator, br, stream_index);
            try sub.finish(allocator, .serial);
            var matrix: [3]Plane = undefined;
            for (&matrix, image.image_channels) |*m, *p| {
                m.* = p.*;
                p.* = Plane.empty;
            }
            break :blk .{ .raw = .{ .denominator = denominator, .matrix = matrix } };
        },
        else => unreachable,
    };
}

fn interpolate(pos: f32, max: f32, bands: []const f32) f32 {
    if (bands.len == 1) return bands[0];
    const scaled_pos = pos * @as(f32, @floatFromInt(bands.len - 1)) / max;
    const scaled_index: usize = @intFromFloat(scaled_pos);
    const frac = scaled_pos - @as(f32, @floatFromInt(scaled_index));
    const a = bands[scaled_index];
    const b = bands[@min(scaled_index + 1, bands.len - 1)];
    return a * std.math.pow(f32, b / a, frac);
}

fn mult(x: f32) f32 {
    return if (x > 0.0) 1.0 + x else 1.0 / (1.0 - x);
}

fn dctQuantWeights(allocator: std.mem.Allocator, params: []const f32, width: usize, height: usize) ![]f32 {
    const bands = try allocator.alloc(f32, params.len);
    defer allocator.free(bands);
    bands[0] = params[0];
    for (params[1..], 1..) |p, i| {
        bands[i] = bands[i - 1] * mult(p);
        if (bands[i] <= 0.0) return error.InvalidData;
    }
    const out = try allocator.alloc(f32, width * height);
    for (0..height) |y| {
        for (0..width) |x| {
            const dx = @as(f32, @floatFromInt(x)) / @as(f32, @floatFromInt(width - 1));
            const dy = @as(f32, @floatFromInt(y)) / @as(f32, @floatFromInt(height - 1));
            const distance = @sqrt(dx * dx + dy * dy);
            out[y * width + x] = interpolate(distance, std.math.sqrt2 + 1e-6, bands);
        }
    }
    return out;
}

/// Turns the encoded parameters into a dequantisation matrix per channel
/// (already inverted, in raster order of the matrix size).
fn buildMatrix(allocator: std.mem.Allocator, dct_select: TransformType, encoding: *const DequantEncoding) ![3][]f32 {
    const size = dct_select.matrixSize();
    const width: usize = size[0];
    const height: usize = size[1];
    var weights: [3][]f32 = undefined;
    var built: usize = 0;
    errdefer for (weights[0..built]) |w| allocator.free(w);

    switch (encoding.*) {
        .dct => |params| {
            for (&weights, params) |*w, p| {
                w.* = try dctQuantWeights(allocator, p, width, height);
                built += 1;
            }
        },
        .hornuss => |params| {
            for (&weights, params) |*w, p| {
                const m = try allocator.alloc(f32, 64);
                @memset(m, p[0]);
                m[0] = 1.0;
                m[1] = p[1];
                m[8] = p[1];
                m[9] = p[2];
                w.* = m;
                built += 1;
            }
        },
        .dct2 => |params| {
            for (&weights, params) |*w, p| {
                const m = try allocator.alloc(f32, 64);
                @memset(m, 0);
                m[0] = 1.0;
                for (p, 0..) |val, idx| {
                    const shift = idx / 2;
                    const dim = @as(usize, 1) << @intCast(shift);
                    if (idx % 2 == 0) {
                        for (0..dim) |y| {
                            for (dim..dim * 2) |x| {
                                m[y * 8 + x] = val;
                                m[x * 8 + y] = val;
                            }
                        }
                    } else {
                        for (dim..dim * 2) |y| {
                            for (dim..dim * 2) |x| m[y * 8 + x] = val;
                        }
                    }
                }
                w.* = m;
                built += 1;
            }
        },
        .dct4 => |d| {
            for (&weights, d.params, d.dct_params) |*w, p, dp| {
                const mat = try dctQuantWeights(allocator, dp, 4, 4);
                defer allocator.free(mat);
                const m = try allocator.alloc(f32, 64);
                for (0..4) |y| {
                    for (0..4) |x| {
                        m[y * 16 + x * 2] = mat[y * 4 + x];
                        m[y * 16 + x * 2 + 1] = mat[y * 4 + x];
                        m[(y * 2 + 1) * 8 + x * 2] = mat[y * 4 + x];
                        m[(y * 2 + 1) * 8 + x * 2 + 1] = mat[y * 4 + x];
                    }
                }
                m[1] /= p[0];
                m[8] /= p[0];
                m[9] /= p[1];
                w.* = m;
                built += 1;
            }
        },
        .dct4x8 => |d| {
            for (&weights, d.params, d.dct_params) |*w, p, dp| {
                const mat = try dctQuantWeights(allocator, dp, 8, 4);
                defer allocator.free(mat);
                const m = try allocator.alloc(f32, 64);
                for (0..4) |y| {
                    @memcpy(m[y * 16 ..][0..8], mat[y * 8 ..][0..8]);
                    @memcpy(m[y * 16 + 8 ..][0..8], mat[y * 8 ..][0..8]);
                }
                m[8] /= p[0];
                w.* = m;
                built += 1;
            }
        },
        .afv => |d| {
            const freq_lo = quant_tables.afv_freqs[2];
            const freq_hi = quant_tables.afv_freqs[15];
            for (&weights, d.params, d.dct_params, d.dct4x4_params) |*w, p, dp, dp4| {
                const weights_4x8 = try dctQuantWeights(allocator, dp, 8, 4);
                defer allocator.free(weights_4x8);
                const weights_4x4 = try dctQuantWeights(allocator, dp4, 4, 4);
                defer allocator.free(weights_4x4);
                var bands: [4]f32 = .{ p[5], 0, 0, 0 };
                for (1..4) |i| bands[i] = bands[i - 1] * mult(p[5 + i]);

                const m = try allocator.alloc(f32, 64);
                @memset(m, 0);
                for (0..4) |y| {
                    for (0..4) |x| {
                        m[16 * y + 2 * x] = if (x == 0 and y == 0) 1.0 else if (x == 0 and y == 1) p[2] else if (x == 1 and y == 0) p[3] else if (x == 1 and y == 1) p[4] else interpolate(quant_tables.afv_freqs[y * 4 + x] - freq_lo, freq_hi - freq_lo + 1e-6, &bands);
                    }
                }
                for (0..4) |y| {
                    for (0..8) |x| m[y * 16 + 8 + x] = if (y == 0 and x == 0) p[0] else weights_4x8[y * 8 + x];
                    for (0..4) |x| m[y * 16 + x * 2 + 1] = if (y == 0 and x == 0) p[1] else weights_4x4[y * 4 + x];
                }
                w.* = m;
                built += 1;
            }
        },
        .raw => |r| {
            for (&weights, r.matrix) |*w, plane| {
                const m = try allocator.alloc(f32, width * height);
                for (m, plane.data) |*dst, src| dst.* = @as(f32, @floatFromInt(src)) * r.denominator;
                w.* = m;
                built += 1;
            }
        },
    }

    const need_recip = encoding.* != .raw;
    for (weights) |w| {
        for (w) |*v| {
            if (need_recip) v.* = 1.0 / v.*;
            if (v.* >= 1e8 or v.* <= 0.0) return error.InvalidData;
        }
    }
    return weights;
}

const dct_select_list = [17]TransformType{
    .dct8,  .hornuss,  .dct2,   .dct4,      .dct16,  .dct32,      .dct8x16, .dct8x32, .dct16x32, .dct4x8, .afv0,
    .dct64, .dct32x64, .dct128, .dct64x128, .dct256, .dct128x256,
};

/// Builds the matrices of one family, with their transposes.
const MatrixTask = struct {
    allocator: std.mem.Allocator,
    used: [17]bool,
    set: *DequantMatrixSet,

    fn run(t: MatrixTask, idx: usize) !void {
        if (!t.used[idx] or t.set.matrices[idx][0].len > 0) return;
        const dct_select = dct_select_list[idx];
        const matrix = try buildMatrix(t.allocator, dct_select, &t.set.encodings[idx]);
        t.set.matrices[idx] = matrix;
        const size = dct_select.matrixSize();
        const width: usize = size[0];
        const height: usize = size[1];
        for (&t.set.matrices_tr[idx], matrix) |*transposed, m| {
            const tr = try t.allocator.alloc(f32, m.len);
            for (tr, 0..) |*v, i| {
                const mat_x = i % height;
                const mat_y = i / height;
                v.* = m[mat_x * width + mat_y];
            }
            transposed.* = tr;
        }
    }
};

pub const DequantMatrixSet = struct {
    /// The encoding of every family, as read from the bitstream.
    encodings: [17]DequantEncoding,
    /// Per family and channel, in raster order of the matrix size; empty
    /// until `build` computes the family.
    matrices: [17][3][]f32,
    /// The same matrices transposed.
    matrices_tr: [17][3][]f32,

    /// Reads the encodings of all 17 families; `build` computes matrices.
    pub fn read(allocator: std.mem.Allocator, br: *BitReader, bit_depth: u32, num_lf_groups: u32, global_tree: ?*const modular.MaTree) !DequantMatrixSet {
        var set: DequantMatrixSet = undefined;
        for (&set.matrices, &set.matrices_tr) |*matrix, *matrix_tr| {
            matrix.* = @splat(&.{});
            matrix_tr.* = @splat(&.{});
        }
        var built: usize = 0;
        errdefer for (set.encodings[0..built]) |*e| e.deinit(allocator);
        const all_default = try br.readBool();
        for (&set.encodings, dct_select_list, 0..) |*e, dct_select, idx| {
            e.* = if (all_default) try defaultEncoding(allocator, dct_select) else try readEncoding(allocator, br, dct_select, bit_depth, 1 + num_lf_groups * 3 + @as(u32, @intCast(idx)), global_tree);
            built += 1;
        }
        return set;
    }

    /// Builds the matrices of the families in `used`, concurrently.
    pub fn build(self: *DequantMatrixSet, allocator: std.mem.Allocator, used: [17]bool, par: parallel.Parallel) !void {
        try par.forEach(self.encodings.len, MatrixTask{ .allocator = allocator, .used = used, .set = self }, MatrixTask.run);
    }

    pub fn deinit(self: *DequantMatrixSet, allocator: std.mem.Allocator) void {
        for (&self.encodings) |*e| e.deinit(allocator);
        for (self.matrices, self.matrices_tr) |ms, ts| {
            for (ms) |m| allocator.free(m);
            for (ts) |t| allocator.free(t);
        }
        self.* = undefined;
    }

    pub fn get(self: *const DequantMatrixSet, channel: usize, dct_select: TransformType, transposed: bool) []const f32 {
        const idx = dct_select.matrixIndex();
        return if (transposed) self.matrices_tr[idx][channel] else self.matrices[idx][channel];
    }
};

/// The HfGlobal section.
pub const HfGlobal = struct {
    dequant_matrices: DequantMatrixSet,
    num_hf_presets: u32,
    passes: []HfPass,
    natural_orders: NaturalOrders,

    /// Reads the section; the dequantisation matrices still have to be built.
    pub fn read(allocator: std.mem.Allocator, br: *BitReader, bit_depth: u32, num_lf_groups: u32, num_groups: u32, num_passes: u32, hf_block_ctx: *const HfBlockContext, global_tree: ?*const modular.MaTree) !HfGlobal {
        var dequant_matrices = try DequantMatrixSet.read(allocator, br, bit_depth, num_lf_groups, global_tree);
        errdefer dequant_matrices.deinit(allocator);
        const num_hf_presets = 1 + try br.readBits(entropy.ceilLog2Plus1(num_groups - 1));
        var natural_orders = try NaturalOrders.init(allocator);
        errdefer natural_orders.deinit(allocator);

        const passes = try allocator.alloc(HfPass, num_passes);
        var built: usize = 0;
        errdefer {
            for (passes[0..built]) |*p| p.deinit(allocator);
            allocator.free(passes);
        }
        for (passes) |*pass| {
            pass.* = try HfPass.read(allocator, br, &natural_orders, hf_block_ctx, num_hf_presets);
            built += 1;
        }
        return .{ .dequant_matrices = dequant_matrices, .num_hf_presets = num_hf_presets, .passes = passes, .natural_orders = natural_orders };
    }

    pub fn deinit(self: *HfGlobal, allocator: std.mem.Allocator) void {
        for (self.passes) |*p| p.deinit(allocator);
        allocator.free(self.passes);
        self.natural_orders.deinit(allocator);
        self.dequant_matrices.deinit(allocator);
        self.* = undefined;
    }
};

//------------------------------------------------------------------------------
// HF coefficient decoding

const yxb_channel_order = [3]usize{ 1, 0, 2 };

const coeff_freq_context = [63]u32{
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 15, 16, 16, 17, 17, 18, 18, 19, 19,
    20, 20, 21, 21, 22, 22, 23, 23, 23, 23, 24, 24, 24, 24, 25, 25, 25, 25, 26, 26, 26, 26, 27, 27, 27,
    27, 28, 28, 28, 28, 29, 29, 29, 29, 30, 30, 30, 30,
};

const coeff_num_nonzero_context = [63]u32{
    0,   31,  62,  62,  93,  93,  93,  93,  123, 123, 123, 123, 152, 152, 152, 152, 152, 152, 152, 152,
    180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 180, 206, 206, 206, 206, 206, 206, 206, 206,
    206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206, 206,
    206, 206, 206,
};

pub const HfCoeffParams = struct {
    hf_global: *const HfGlobal,
    hf_block_ctx: *const HfBlockContext,
    hf_meta: *const HfMetadata,
    /// Position of the group's first block within the LF group's block grid.
    block_left: usize,
    block_top: usize,
    /// Size of the group in blocks.
    block_width: usize,
    block_height: usize,
    jpeg_upsampling: [3]u32,
    /// The quantised LF samples of the group (X, Y, B), or null for LF frames.
    lf_quant: ?[3]IntGrid,
    pass_idx: usize,
    coeff_shift: u32,
};

/// Decodes the HF coefficients of one pass group, adding them to the
/// coefficient grids (X, Y, B order, group-local, in 8x8 block raster).
pub fn decodeHfCoefficients(allocator: std.mem.Allocator, br: *BitReader, params: HfCoeffParams, coeff_out: [3]IntGrid) !void {
    const hf_pass = &params.hf_global.passes[params.pass_idx];
    const ctx = params.hf_block_ctx;
    const num_block_clusters = ctx.num_block_clusters;
    var lf_idx_mul: usize = 1;
    for (ctx.lf_thresholds) |t| lf_idx_mul *= t.len + 1;
    const hf_idx_mul = ctx.qf_thresholds.len + 1;

    var shifts: [3]ChannelShift = undefined;
    for (&shifts, 0..) |*s, idx| s.* = ChannelShift.fromJpegUpsampling(params.jpeg_upsampling, idx);

    const hfp_bits = entropy.ceilLog2Plus1(params.hf_global.num_hf_presets - 1);
    const hfp = try br.readBits(hfp_bits);
    if (hfp >= params.hf_global.num_hf_presets) return error.InvalidData;

    const ctx_size = 495 * num_block_clusters;
    const cluster_map = hf_pass.histograms.clusters[ctx_size * hfp ..][0..ctx_size];
    var reader = entropy.SymbolReader.init(&hf_pass.histograms);
    defer reader.deinit(allocator);
    try reader.begin(br);

    const width = params.block_width;
    const height = params.block_height;
    // Predicted number of nonzero coefficients of the block above, per channel.
    var non_zeros_rows: [3][]u32 = undefined;
    var built: usize = 0;
    defer for (non_zeros_rows[0..built]) |r| allocator.free(r);
    for (&non_zeros_rows, shifts) |*row, shift| {
        const len = (width + (@as(usize, 1) << shift.hshift) - 1) >> shift.hshift;
        row.* = try allocator.alloc(u32, len);
        @memset(row.*, 0);
        built += 1;
    }

    for (0..height) |y| {
        for (0..width) |x| {
            const info = params.hf_meta.block(params.block_left + x, params.block_top + y);
            const data = switch (info) {
                .data => |d| d,
                else => continue,
            };
            const dct_select = data.dct_select;
            const size = dct_select.blockSize();
            const w8: usize = size[0];
            const h8: usize = size[1];
            const num_blocks = w8 * h8;
            const num_blocks_log: u5 = @intCast(@ctz(num_blocks));
            const order_id = dct_select.orderId();

            var lf_idx: usize = 0;
            if (params.lf_quant) |lf_quant| {
                for ([_]usize{ 0, 2, 1 }) |c| {
                    const thresholds = ctx.lf_thresholds[c];
                    lf_idx *= thresholds.len + 1;
                    const q = lf_quant[c].get(x >> shifts[c].hshift, y >> shifts[c].vshift);
                    for (thresholds) |t| {
                        if (q > t) lf_idx += 1;
                    }
                }
            }
            var hf_idx: usize = 0;
            for (ctx.qf_thresholds) |t| {
                if (data.hf_mul > @as(i32, @intCast(t))) hf_idx += 1;
            }

            for (0..3) |ci| {
                const ch_idx = ci * 13 + order_id;
                const c = yxb_channel_order[ci];
                const hshift = shifts[c].hshift;
                const vshift = shifts[c].vshift;
                const sx = x >> hshift;
                const sy = y >> vshift;
                if (hshift != 0 or vshift != 0) {
                    if (sx << hshift != x or sy << vshift != y) continue;
                    if (params.hf_meta.block(params.block_left + sx, params.block_top + sy) != .data) continue;
                }

                const block_ctx: u32 = ctx.block_ctx_map[(ch_idx * hf_idx_mul + hf_idx) * lf_idx_mul + lf_idx];
                const non_zeros_row = non_zeros_rows[c];
                const predicted: u32 = if (sy == 0)
                    (if (sx == 0) 32 else non_zeros_row[sx - 1])
                else if (sx == 0)
                    non_zeros_row[sx]
                else
                    (non_zeros_row[sx] + non_zeros_row[sx - 1] + 1) >> 1;
                const nz_idx = if (predicted >= 8) 4 + predicted / 2 else predicted;
                const non_zeros_ctx = block_ctx + nz_idx * num_block_clusters;

                var non_zeros = try reader.readClustered(allocator, br, cluster_map[non_zeros_ctx], 0);
                if (non_zeros > (@as(u32, 63) << num_blocks_log)) return error.InvalidData;
                const non_zeros_val = (non_zeros + @as(u32, @intCast(num_blocks)) - 1) >> num_blocks_log;
                for (0..w8) |dx| non_zeros_row[sx + dx] = non_zeros_val;
                if (non_zeros == 0) continue;

                const coeff_grid = coeff_out[c];
                var is_prev_nonzero: u32 = @intFromBool(non_zeros <= num_blocks * 4);
                const order = hf_pass.order(&params.hf_global.natural_orders, order_id, c);
                const coeff_ctx_base = block_ctx * 458 + 37 * num_block_clusters;
                const coeff_clusters = cluster_map[coeff_ctx_base..][0..458];
                const transpose = dct_select.needTranspose();

                for (order[num_blocks..], 0..) |coord, idx| {
                    const nz = (non_zeros - 1) >> num_blocks_log;
                    const coeff_ctx = (coeff_num_nonzero_context[nz] + coeff_freq_context[idx >> num_blocks_log]) * 2 + is_prev_nonzero;
                    if (coeff_ctx >= coeff_clusters.len) return error.InvalidData;
                    const ucoeff = try reader.readClustered(allocator, br, coeff_clusters[coeff_ctx], 0);
                    if (ucoeff == 0) {
                        is_prev_nonzero = 0;
                        continue;
                    }
                    const coeff = bit_reader.unpackSigned(ucoeff) << @intCast(params.coeff_shift);
                    var dx: usize = coord[0];
                    var dy: usize = coord[1];
                    if (transpose) std.mem.swap(usize, &dx, &dy);
                    const px = sx * 8 + dx;
                    const py = sy * 8 + dy;
                    coeff_grid.set(px, py, coeff_grid.get(px, py) +% coeff);
                    is_prev_nonzero = 1;
                    non_zeros -= 1;
                    if (non_zeros == 0) break;
                }
            }
        }
    }
    try reader.finalize();
}

//------------------------------------------------------------------------------
// LF image

/// Dequantises the LF samples of one channel into `out`.
pub fn copyLfDequant(out: FloatGrid, quantizer: Quantizer, m_lf: f32, channel: IntGrid, extra_precision: u32) void {
    std.debug.assert(out.width >= channel.width and out.height >= channel.height);
    const precision_scale: f64 = @floatFromInt(@as(i32, 1) << @intCast(9 - extra_precision));
    const scale_inv: f64 = @floatFromInt(@as(u64, quantizer.global_scale) * quantizer.quant_lf);
    const scale: f32 = @floatCast(@as(f64, m_lf) * precision_scale / scale_inv);
    for (0..channel.height) |y| {
        const row = out.row(y);
        for (channel.row(y), 0..) |q, x| row[x] = @as(f32, @floatFromInt(q)) * scale;
    }
}

/// Chroma-from-luma of the LF image.
pub fn chromaFromLumaLf(x: FloatGrid, y: FloatGrid, b: FloatGrid, corr: LfChannelCorrelation) void {
    const x_factor: f32 = @floatFromInt(@as(i32, @intCast(corr.x_factor_lf)) - 128);
    const b_factor: f32 = @floatFromInt(@as(i32, @intCast(corr.b_factor_lf)) - 128);
    const colour_factor: f32 = @floatFromInt(corr.colour_factor);
    const kx = corr.base_correlation_x + x_factor / colour_factor;
    const kb = corr.base_correlation_b + b_factor / colour_factor;
    for (0..y.height) |row| {
        for (x.row(row), y.row(row), b.row(row)) |*px, py, *pb| {
            px.* += kx * py;
            pb.* += kb * py;
        }
    }
}

const SMOOTH_SCALE_SELF: f32 = 0.052262735;
const SMOOTH_SCALE_SIDE: f32 = 0.2034514;
const SMOOTH_SCALE_DIAG: f32 = 0.03348292;

/// Adaptive smoothing of the LF image, for images without chroma subsampling.
pub fn adaptiveLfSmoothing(allocator: std.mem.Allocator, planes: [3]*FloatPlane, lf_scale: [3]f32) !void {
    const width = planes[0].width;
    const height = planes[0].height;
    if (width <= 2 or height <= 2) return;

    // Sum of the rows above and below, for rows 1..height-1.
    var udsum: [3][]f32 = undefined;
    var built: usize = 0;
    defer for (udsum[0..built]) |u| allocator.free(u);
    for (&udsum, planes) |*u, plane| {
        u.* = try allocator.alloc(f32, width * (height - 2));
        built += 1;
        for (0..height - 2) |y| {
            for (u.*[y * width ..][0..width], plane.row(y), plane.row(y + 2)) |*o, up, down| o.* = up + down;
        }
    }

    for (1..height - 1) |y| {
        var rows: [3][]f32 = undefined;
        var sums: [3][]const f32 = undefined;
        for (&rows, &sums, planes, udsum) |*r, *s, plane, u| {
            r.* = plane.row(y);
            s.* = u[(y - 1) * width ..][0..width];
        }
        var prev: [3]f32 = .{ rows[0][0], rows[1][0], rows[2][0] };
        for (1..width - 1) |x| {
            var wa: [3]f32 = undefined;
            var self_v: [3]f32 = undefined;
            var gap: f32 = 0.5;
            for (0..3) |c| {
                self_v[c] = rows[c][x];
                const side = prev[c] + rows[c][x + 1] + sums[c][x];
                const diag = sums[c][x - 1] + sums[c][x + 1];
                wa[c] = self_v[c] * SMOOTH_SCALE_SELF + side * SMOOTH_SCALE_SIDE + diag * SMOOTH_SCALE_DIAG;
                gap = @max(gap, @abs(wa[c] - self_v[c]) / lf_scale[c]);
            }
            const gap_scale = @max(3.0 - 4.0 * gap, 0.0);
            for (0..3) |c| {
                rows[c][x] = (wa[c] - self_v[c]) * gap_scale + self_v[c];
                prev[c] = self_v[c];
            }
        }
    }
}

/// Adaptive smoothing of the LF image with chroma subsampling.
pub fn adaptiveLfSmoothingSubsampled(allocator: std.mem.Allocator, width: usize, height: usize, shifts: [3]ChannelShift, planes: [3]*FloatPlane, lf_scale: [3]f32) !void {
    for (planes) |p| {
        if (p.width <= 2 or p.height <= 2) return;
    }
    var wa: [3][]f32 = undefined;
    var built: usize = 0;
    defer for (wa[0..built]) |w| allocator.free(w);
    for (&wa, planes) |*w, p| {
        const cw = p.width - 2;
        w.* = try allocator.alloc(f32, cw * (p.height - 2));
        built += 1;
        for (0..p.height - 2) |y| {
            const up = p.row(y);
            const center = p.row(y + 1);
            const down = p.row(y + 2);
            for (0..cw) |x| {
                const me = center[x + 1];
                const side = up[x + 1] + center[x] + center[x + 2] + down[x + 1];
                const diag = up[x] + up[x + 2] + down[x] + down[x + 2];
                w.*[y * cw + x] = me * SMOOTH_SCALE_SELF + side * SMOOTH_SCALE_SIDE + diag * SMOOTH_SCALE_DIAG;
            }
        }
    }

    var current: [3][]f32 = undefined;
    var built_c: usize = 0;
    defer for (current[0..built_c]) |c| allocator.free(c);
    for (&current, planes) |*c, p| {
        c.* = try allocator.alloc(f32, p.width);
        built_c += 1;
    }

    var last_rows: [3]usize = .{ 0, 0, 0 };
    for (0..height) |row| {
        var coords_y: [3]usize = undefined;
        var skip = false;
        for (&coords_y, shifts, planes) |*cy, shift, p| {
            cy.* = row >> shift.vshift;
            if (cy.* == 0 or cy.* == p.height - 1) skip = true;
        }
        if (skip) continue;
        for (0..3) |c| {
            if (row == 0 or last_rows[c] != coords_y[c]) @memcpy(current[c], planes[c].row(coords_y[c]));
        }
        last_rows = coords_y;

        for (0..width) |col| {
            var coords_x: [3]usize = undefined;
            var skip_col = false;
            for (&coords_x, shifts, planes) |*cx, shift, p| {
                cx.* = col >> shift.hshift;
                if (cx.* == 0 or cx.* == p.width - 1) skip_col = true;
            }
            if (skip_col) continue;

            var gap: f32 = 0.5;
            var self_v: [3]f32 = undefined;
            var wa_v: [3]f32 = undefined;
            for (0..3) |c| {
                self_v[c] = current[c][coords_x[c]];
                wa_v[c] = wa[c][(coords_y[c] - 1) * (planes[c].width - 2) + coords_x[c] - 1];
                gap = @max(gap, @abs(wa_v[c] - self_v[c]) / lf_scale[c]);
            }
            const gap_scale = @max(3.0 - 4.0 * gap, 0.0);
            for (0..3) |c| {
                const shift = shifts[c];
                const skip_update = (coords_y[c] << shift.vshift) != row or (coords_x[c] << shift.hshift) != col;
                if (!skip_update) planes[c].row(coords_y[c])[coords_x[c]] = (wa_v[c] - self_v[c]) * gap_scale + self_v[c];
            }
        }
    }
}

//------------------------------------------------------------------------------
// Dequantisation and transforms

pub const VarblockIterator = struct {
    hf_meta: *const HfMetadata,
    block_left: usize,
    block_top: usize,
    block_width: usize,
    block_height: usize,
    shift: ChannelShift,
    bx: usize = 0,
    by: usize = 0,

    pub const Item = struct {
        /// Block position within the group, in the channel's subsampled block grid.
        bx: usize,
        by: usize,
        dct_select: TransformType,
        hf_mul: i32,
    };

    pub fn next(self: *VarblockIterator) ?Item {
        while (self.by < self.block_height) {
            const bx = self.bx;
            const by = self.by;
            self.bx += 1;
            if (self.bx == self.block_width) {
                self.bx = 0;
                self.by += 1;
            }
            const data = switch (self.hf_meta.block(self.block_left + bx, self.block_top + by)) {
                .data => |d| d,
                else => continue,
            };
            const sbx = bx >> self.shift.hshift;
            const sby = by >> self.shift.vshift;
            if (self.shift.hshift != 0 or self.shift.vshift != 0) {
                if (sbx << self.shift.hshift != bx or sby << self.shift.vshift != by) continue;
                if (self.hf_meta.block(self.block_left + sbx, self.block_top + sby) != .data) continue;
            }
            return .{ .bx = sbx, .by = sby, .dct_select = data.dct_select, .hf_mul = data.hf_mul };
        }
        return null;
    }
};

pub const DequantParams = struct {
    quantizer: Quantizer,
    dequant_matrices: *const DequantMatrixSet,
    oim: *const headers.OpsinInverseMatrix,
    x_qm_scale: u32,
    b_qm_scale: u32,
};

/// Dequantises eight coefficients: small ones are scaled by the quant bias,
/// the others pulled towards zero by the bias numerator.
inline fn dequantLanes(in: *const [8]i32, out: *[8]f32, matrix: *const [8]f32, quant_bias: f32, quant_bias_numerator: f32, mul: f32) void {
    const V = @Vector(8, f32);
    const q: V = @floatFromInt(@as(@Vector(8, i32), in.*));
    const small = q * @as(V, @splat(quant_bias));
    const large = q - @as(V, @splat(quant_bias_numerator)) / q;
    const v = @select(f32, @abs(q) <= @as(V, @splat(1.0)), small, large);
    out.* = v * @as(V, matrix.*) * @as(V, @splat(mul));
}

/// Dequantises the HF coefficients of a group (X, Y, B). `coeff_out` may
/// alias `coeff_in` sample for sample.
pub fn dequantHfVarblock(coeff_in: [3]IntGrid, coeff_out: [3]FloatGrid, hf_meta: *const HfMetadata, block_left: usize, block_top: usize, block_width: usize, block_height: usize, jpeg_upsampling: [3]u32, params: DequantParams) void {
    const qm_scale = [3]f32{
        std.math.pow(f32, 0.8, @as(f32, @floatFromInt(@as(i32, @intCast(params.x_qm_scale)) - 2))),
        1.0,
        std.math.pow(f32, 0.8, @as(f32, @floatFromInt(@as(i32, @intCast(params.b_qm_scale)) - 2))),
    };
    const quant_bias_numerator = params.oim.quant_bias_numerator;
    for (0..3) |channel| {
        const quant_bias = params.oim.quant_bias[channel];
        var it = VarblockIterator{
            .hf_meta = hf_meta,
            .block_left = block_left,
            .block_top = block_top,
            .block_width = block_width,
            .block_height = block_height,
            .shift = ChannelShift.fromJpegUpsampling(jpeg_upsampling, channel),
        };
        while (it.next()) |vb| {
            const size = vb.dct_select.blockSize();
            const width: usize = @as(usize, size[0]) * 8;
            const height: usize = @as(usize, size[1]) * 8;
            const left = vb.bx * 8;
            const top = vb.by * 8;
            const mul = 65536.0 / (@as(f32, @floatFromInt(params.quantizer.global_scale)) * @as(f32, @floatFromInt(vb.hf_mul))) * qm_scale[channel];
            const matrix = params.dequant_matrices.get(channel, vb.dct_select, vb.dct_select.needTranspose());
            for (0..height) |y| {
                const in_row = coeff_in[channel].row(top + y)[left .. left + width];
                const out_row = coeff_out[channel].row(top + y)[left .. left + width];
                const matrix_row = matrix[y * width ..][0..width];
                var x: usize = 0;
                while (x < width) : (x += 8) dequantLanes(in_row[x..][0..8], out_row[x..][0..8], matrix_row[x..][0..8], quant_bias, quant_bias_numerator, mul);
            }
        }
    }
}

/// Chroma-from-luma of the HF coefficients of a group. `x_from_y` and
/// `b_from_y` are the group's 64x64-tile factors.
pub fn chromaFromLumaHf(coeff: [3]FloatGrid, x_from_y: IntGrid, b_from_y: IntGrid, corr: LfChannelCorrelation) void {
    const colour_factor: f32 = @floatFromInt(corr.colour_factor);
    const gw = coeff[0].width;
    for (0..coeff[0].height) |y| {
        const kx_row = x_from_y.row(y / 64);
        const kb_row = b_from_y.row(y / 64);
        const cx = coeff[0].row(y);
        const cy = coeff[1].row(y);
        const cb = coeff[2].row(y);
        for (kx_row, kb_row, 0..) |kx_i, kb_i, x64| {
            const kx = corr.base_correlation_x + @as(f32, @floatFromInt(kx_i)) / colour_factor;
            const kb = corr.base_correlation_b + @as(f32, @floatFromInt(kb_i)) / colour_factor;
            const start = x64 * 64;
            if (start >= gw) break;
            for (start..@min(start + 64, gw)) |x| {
                cx[x] += kx * cy[x];
                cb[x] += kb * cy[x];
            }
        }
    }
}

/// Puts the LF samples into the coefficient grids of the group's varblocks
/// and applies the inverse transforms, producing samples in place.
pub fn transformWithLf(lf: [3]FloatGrid, coeff: [3]FloatGrid, hf_meta: *const HfMetadata, block_left: usize, block_top: usize, block_width: usize, block_height: usize, jpeg_upsampling: [3]u32, scratch: []f32) void {
    for (0..3) |channel| {
        var it = VarblockIterator{
            .hf_meta = hf_meta,
            .block_left = block_left,
            .block_top = block_top,
            .block_width = block_width,
            .block_height = block_height,
            .shift = ChannelShift.fromJpegUpsampling(jpeg_upsampling, channel),
        };
        while (it.next()) |vb| {
            const size = vb.dct_select.blockSize();
            const bw: usize = size[0];
            const bh: usize = size[1];
            const left = vb.bx * 8;
            const top = vb.by * 8;
            const out = coeff[channel].sub(left, top, bw, bh);
            if (bw * bh == 1) {
                out.set(0, 0, lf[channel].get(vb.bx, vb.by));
            } else {
                for (0..bh) |y| {
                    for (0..bw) |x| out.set(x, y, lf[channel].get(vb.bx + x, vb.by + y));
                }
                dct.dct2d(out, scratch, .forward);
                const logbw = @ctz(bw);
                const logbh = @ctz(bh);
                for (0..bh) |y| {
                    for (0..bw) |x| out.set(x, y, out.get(x, y) / (dct.scaleF(y, 5 - logbh) * dct.scaleF(x, 5 - logbw)));
                }
            }
            const block = coeff[channel].sub(left, top, bw * 8, bh * 8);
            dct.inverseTransform(block, vb.dct_select.transformKind(), scratch);
        }
    }
}

/// Fills a group's samples from the LF image alone (no HF metadata).
pub fn fillFromLf(lf: [3]FloatGrid, out: [3]FloatGrid) void {
    for (0..3) |c| {
        for (0..out[c].height) |y| {
            const lf_row = lf[c].row(y / 8);
            for (out[c].row(y), 0..) |*v, x| v.* = lf_row[x / 8];
        }
    }
}
