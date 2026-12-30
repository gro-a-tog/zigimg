const std = @import("std");

const Image = @import("../../Image.zig");
const io = @import("../../io.zig");

const Markers = @import("utils.zig").Markers;
const FrameHeader = @import("FrameHeader.zig");
const QuantizationTable = @import("quantization.zig").Table;
const HuffmanTable = @import("huffman.zig").Table;
const Upsampler = @import("Upsampler.zig");
const color = @import("../../color.zig");

const IDCTMultipliers = @import("utils.zig").IDCTMultipliers;
const MAX_COMPONENTS = @import("utils.zig").MAX_COMPONENTS;
const MAX_BLOCKS = @import("utils.zig").MAX_BLOCKS;
const Block = @import("utils.zig").Block;
const StoredBlock = @import("utils.zig").StoredBlock;

const Frame = @This();
const IDCT1DResult = struct { i32, i32, i32, i32, i32, i32, i32, i32 };

// 61214 is the largest absolute coefficient sum in a guarded 1-D IDCT pass,
// including the recombination before the shift.
const IDCT_COEFFICIENT_SUM_MAX = 61214;
const IDCT_ROUNDING_MAX = (1 << 18) / 2;
const IDCT_INPUT_MAX = (std.math.maxInt(i32) - IDCT_ROUNDING_MAX) / IDCT_COEFFICIENT_SUM_MAX;

allocator: std.mem.Allocator,
frame_header: FrameHeader,
quantization_tables: *[4]?QuantizationTable,
dc_huffman_tables: *[4]?HuffmanTable,
ac_huffman_tables: *[4]?HuffmanTable,
/// The blocks of all components, which `planes` divides.
block_storage: []StoredBlock,
planes: [MAX_COMPONENTS]Plane,
frame_type: Markers = undefined,

mcus_across: usize,
mcus_down: usize,

horizontal_sampling_factor_max: usize = 0,
vertical_sampling_factor_max: usize = 0,

const JPEG_DEBUG = false;

/// The blocks of one component, those that only fill the last MCUs too.
pub const Plane = struct {
    blocks: []StoredBlock = &.{},
    blocks_across: usize = 0,

    /// The blocks of row `y`, from the left.
    pub fn row(self: Plane, y: usize) []StoredBlock {
        return self.blocks[y * self.blocks_across ..][0..self.blocks_across];
    }
};

/// Returns `error.ImageTooBig` where the coefficients take more than
/// `Image.max_pixel_bytes`.
pub fn read(allocator: std.mem.Allocator, frame_type: Markers, quantization_tables: *[4]?QuantizationTable, dc_huffman_tables: *[4]?HuffmanTable, ac_huffman_tables: *[4]?HuffmanTable, reader: *std.Io.Reader) Image.ReadError!Frame {
    var frame_header = try FrameHeader.read(allocator, reader);
    errdefer frame_header.deinit();

    const horizontal_sampling_factor_max = frame_header.getMaxHorizontalSamplingFactor();
    const vertical_sampling_factor_max = frame_header.getMaxVerticalSamplingFactor();

    const mcus_across = std.math.divCeil(usize, frame_header.width, 8 * horizontal_sampling_factor_max) catch unreachable;
    const mcus_down = std.math.divCeil(usize, frame_header.height, 8 * vertical_sampling_factor_max) catch unreachable;
    var blocks_per_mcu: usize = 0;
    for (frame_header.components) |component| {
        blocks_per_mcu += @as(usize, component.horizontal_sampling_factor) * component.vertical_sampling_factor;
    }
    const block_count = mcus_across * mcus_down * blocks_per_mcu;
    if (block_count > Image.max_pixel_bytes / @sizeOf(StoredBlock)) return Image.ReadError.ImageTooBig;

    const block_storage = try allocator.alloc(StoredBlock, block_count);
    // A coefficient that no scan holds is zero.
    @memset(block_storage, @splat(0));

    var planes: [MAX_COMPONENTS]Plane = @splat(.{});
    var rest = block_storage;
    for (frame_header.components, planes[0..frame_header.components.len]) |component, *plane| {
        const blocks_across = mcus_across * component.horizontal_sampling_factor;
        const blocks_down = mcus_down * component.vertical_sampling_factor;
        plane.* = .{ .blocks = rest[0 .. blocks_across * blocks_down], .blocks_across = blocks_across };
        rest = rest[plane.blocks.len..];
    }

    return .{
        .allocator = allocator,
        .frame_header = frame_header,
        .quantization_tables = quantization_tables,
        .dc_huffman_tables = dc_huffman_tables,
        .ac_huffman_tables = ac_huffman_tables,
        .frame_type = frame_type,
        .block_storage = block_storage,
        .planes = planes,
        .mcus_across = mcus_across,
        .mcus_down = mcus_down,
        .horizontal_sampling_factor_max = horizontal_sampling_factor_max,
        .vertical_sampling_factor_max = vertical_sampling_factor_max,
    };
}

pub fn deinit(self: *Frame) void {
    self.allocator.free(self.block_storage);
    self.frame_header.deinit();
}

/// How many blocks of `component` across and down the picture shows.
pub fn shownBlocks(self: *const Frame, component: usize) struct { usize, usize } {
    const factors = self.frame_header.components[component];
    const width: usize = @as(usize, self.frame_header.width) * factors.horizontal_sampling_factor;
    const height: usize = @as(usize, self.frame_header.height) * factors.vertical_sampling_factor;
    return .{
        std.math.divCeil(usize, width, 8 * self.horizontal_sampling_factor_max) catch unreachable,
        std.math.divCeil(usize, height, 8 * self.vertical_sampling_factor_max) catch unreachable,
    };
}

pub fn renderToPixels(self: *Frame, pixels: *color.PixelStorage) Image.ReadError!void {
    switch (self.frame_header.components.len) {
        1 => self.renderToPixelsGrayscale(pixels.grayscale8), // Grayscale images is non-interleaved
        3 => try self.renderToPixelsRgb(pixels.rgb24),
        else => unreachable,
    }
}

fn renderToPixelsGrayscale(self: *Frame, pixels: []color.Grayscale8) void {
    const width: usize = self.frame_header.width;
    for (0..self.frame_header.height) |y| {
        const blocks = self.planes[0].row(y / 8);
        for (pixels[y * width ..][0..width], 0..) |*pixel, x| {
            pixel.value = @intCast(blocks[x / 8][(y % 8) * 8 + x % 8] + 128);
        }
    }
}

fn renderToPixelsRgb(self: *Frame, pixels: []color.Rgb24) Image.ReadError!void {
    const width: usize = self.frame_header.width;
    const buffer_len = Upsampler.bufferLen(width);
    const buffer = try self.allocator.alloc(i16, 3 * buffer_len);
    defer self.allocator.free(buffer);

    var luma: Upsampler = .init(self, 0, buffer[0..buffer_len]);
    var blue: Upsampler = .init(self, 1, buffer[buffer_len..][0..buffer_len]);
    var red: Upsampler = .init(self, 2, buffer[2 * buffer_len ..][0..buffer_len]);
    for (0..self.frame_header.height) |y| {
        yCbCrToRgb(pixels[y * width ..][0..width], luma.row(y), blue.row(y), red.row(y));
    }
}

/// The conversion of JFIF (T.871, 7), in the fixed point of libjpeg, which
/// gives the same levels. The rows hold levels less 128, and are as long as
/// `Upsampler.row` makes them.
fn yCbCrToRgb(pixels: []color.Rgb24, luma: []const i16, blue: []const i16, red: []const i16) void {
    const lanes = Upsampler.lanes;
    const Levels = @Vector(lanes, i32);
    const half: Levels = @splat(1 << 15);
    const middle: Levels = @splat(128);

    var x: usize = 0;
    while (x < pixels.len) : (x += lanes) {
        const y = @as(Levels, @as(@Vector(lanes, i16), luma[x..][0..lanes].*)) + middle;
        const cb: Levels = @as(@Vector(lanes, i16), blue[x..][0..lanes].*);
        const cr: Levels = @as(@Vector(lanes, i16), red[x..][0..lanes].*);

        const levels = std.simd.interlace(.{
            toLevels(y + ((cr * fixed(1.402) + half) >> @splat(16))),
            toLevels(y + ((half - cb * fixed(0.34414) - cr * fixed(0.71414)) >> @splat(16))),
            toLevels(y + ((cb * fixed(1.772) + half) >> @splat(16))),
        });
        const bytes = std.mem.sliceAsBytes(pixels[x..]);
        if (bytes.len >= levels.len) {
            bytes[0..levels.len].* = levels;
        } else {
            @memcpy(bytes, @as([levels.len]u8, levels)[0..bytes.len]);
        }
    }
}

/// `factor` with 16 bits after the point.
fn fixed(comptime factor: comptime_float) @Vector(Upsampler.lanes, i32) {
    return @splat(@round(factor * (1 << 16)));
}

fn toLevels(values: @Vector(Upsampler.lanes, i32)) @Vector(Upsampler.lanes, u8) {
    return @intCast(std.math.clamp(values, @as(@TypeOf(values), @splat(0)), @as(@TypeOf(values), @splat(255))));
}

/// Turns the coefficients of each block that the picture shows into samples
/// less 128.
pub fn transformBlocks(self: *Frame) Image.ReadError!void {
    for (self.frame_header.components, self.planes[0..self.frame_header.components.len], 0..) |component, plane, i| {
        const quantization_table = self.quantization_tables[component.quantization_table_id] orelse
            return Image.ReadError.InvalidData;
        const quantizers: @Vector(64, i32) = switch (quantization_table) {
            .q8 => |q8| @as(@Vector(64, u8), q8),
            .q16 => return Image.ReadError.Unsupported,
        };
        const across, const down = self.shownBlocks(i);
        for (0..down) |y| {
            for (plane.row(y)[0..across]) |*stored| {
                const coefficients: @Vector(64, i32) = @as(@Vector(64, i16), stored.*);
                var block: Block = coefficients * quantizers;
                try idctBlock(&block);
                stored.* = @as(@Vector(64, i16), @intCast(@as(@Vector(64, i32), block)));
            }
        }
    }
}

// directly from stb_image.h
// https://github.com/nothings/stb/blob/5c205738c191bcb0abc65c4febfa9bd25ff35234/stb_image.h#L2430C9-L2430C22
fn f2f(comptime x: f32) i32 {
    // 8192 = 1 << 13, the precision of libjpeg's accurate integer transform
    return @round(x * 8192);
}

fn idct1D(
    s0: i32,
    s1: i32,
    s2: i32,
    s3: i32,
    s4: i32,
    s5: i32,
    s6: i32,
    s7: i32,
) Image.ReadError!IDCT1DResult {
    for ([_]i32{ s0, s1, s2, s3, s4, s5, s6, s7 }) |sample| {
        if (sample < -IDCT_INPUT_MAX) {
            return Image.ReadError.Unsupported;
        }
        if (sample > IDCT_INPUT_MAX) {
            return Image.ReadError.Unsupported;
        }
    }

    var p2 = s2;
    var p3 = s6;

    var p1 = (p2 + p3) * f2f(0.5411961);
    var t2 = p1 + p3 * f2f(-1.847759065);
    var t3 = p1 + p2 * f2f(0.765366865);
    p2 = s0;
    p3 = s4;
    var t0 = (p2 + p3) * 8192;
    var t1 = (p2 - p3) * 8192;
    const x0 = t0 + t3;
    const x3 = t0 - t3;
    const x1 = t1 + t2;
    const x2 = t1 - t2;
    t0 = s7;
    t1 = s5;
    t2 = s3;
    t3 = s1;
    p3 = t0 + t2;
    var p4 = t1 + t3;
    p1 = t0 + t3;
    p2 = t1 + t2;
    const p5 = (p3 + p4) * f2f(1.175875602);
    t0 = t0 * f2f(0.298631336);
    t1 = t1 * f2f(2.053119869);
    t2 = t2 * f2f(3.072711026);
    t3 = t3 * f2f(1.501321110);
    p1 = p5 + p1 * f2f(-0.899976223);
    p2 = p5 + p2 * f2f(-2.562915447);
    p3 = p3 * f2f(-1.961570560);
    p4 = p4 * f2f(-0.390180644);
    t3 += p1 + p4;
    t2 += p2 + p3;
    t1 += p2 + p4;
    t0 += p1 + p3;

    return .{ x0, x1, x2, x3, t0, t1, t2, t3 };
}

/// Shifts a value of the second pass down to a sample, held to the range of
/// one (T.81, A.3.1).
fn toSample(value: i32) i32 {
    return std.math.clamp(value >> 18, -128, 127);
}

fn idctBlock(block: *Block) Image.ReadError!void {
    for (0..8) |x| {
        const s0 = block[0 * 8 + x];
        const s1 = block[1 * 8 + x];
        const s2 = block[2 * 8 + x];
        const s3 = block[3 * 8 + x];
        const s4 = block[4 * 8 + x];
        const s5 = block[5 * 8 + x];
        const s6 = block[6 * 8 + x];
        const s7 = block[7 * 8 + x];

        var x0: i32 = 0;
        var x1: i32 = 0;
        var x2: i32 = 0;
        var x3: i32 = 0;
        var t0: i32 = 0;
        var t1: i32 = 0;
        var t2: i32 = 0;
        var t3: i32 = 0;

        x0, x1, x2, x3, t0, t1, t2, t3 = try idct1D(s0, s1, s2, s3, s4, s5, s6, s7);

        x0 += 1024;
        x1 += 1024;
        x2 += 1024;
        x3 += 1024;

        block[0 * 8 + x] = (x0 + t3) >> 11;
        block[1 * 8 + x] = (x1 + t2) >> 11;
        block[2 * 8 + x] = (x2 + t1) >> 11;
        block[3 * 8 + x] = (x3 + t0) >> 11;
        block[4 * 8 + x] = (x3 - t0) >> 11;
        block[5 * 8 + x] = (x2 - t1) >> 11;
        block[6 * 8 + x] = (x1 - t2) >> 11;
        block[7 * 8 + x] = (x0 - t3) >> 11;
    }

    for (0..8) |y| {
        const s0 = block[y * 8 + 0];
        const s1 = block[y * 8 + 1];
        const s2 = block[y * 8 + 2];
        const s3 = block[y * 8 + 3];
        const s4 = block[y * 8 + 4];
        const s5 = block[y * 8 + 5];
        const s6 = block[y * 8 + 6];
        const s7 = block[y * 8 + 7];

        var x0: i32 = 0;
        var x1: i32 = 0;
        var x2: i32 = 0;
        var x3: i32 = 0;
        var t0: i32 = 0;
        var t1: i32 = 0;
        var t2: i32 = 0;
        var t3: i32 = 0;

        x0, x1, x2, x3, t0, t1, t2, t3 = try idct1D(s0, s1, s2, s3, s4, s5, s6, s7);

        // add 0.5 scaled up by factor
        x0 += (1 << 18) / 2;
        x1 += (1 << 18) / 2;
        x2 += (1 << 18) / 2;
        x3 += (1 << 18) / 2;

        block[y * 8 + 0] = toSample(x0 + t3);
        block[y * 8 + 1] = toSample(x1 + t2);
        block[y * 8 + 2] = toSample(x2 + t1);
        block[y * 8 + 3] = toSample(x3 + t0);
        block[y * 8 + 4] = toSample(x3 - t0);
        block[y * 8 + 5] = toSample(x2 - t1);
        block[y * 8 + 6] = toSample(x1 - t2);
        block[y * 8 + 7] = toSample(x0 - t3);
    }
}
