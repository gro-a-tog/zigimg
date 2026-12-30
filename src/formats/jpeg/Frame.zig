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
block_storage: [][MAX_COMPONENTS]Block,
frame_type: Markers = undefined,

block_height: u32 = 0,
block_width: u32 = 0,
block_width_actual: u32 = 0,
block_height_actual: u32 = 0,

horizontal_sampling_factor_max: usize = 0,
vertical_sampling_factor_max: usize = 0,

const JPEG_DEBUG = false;

pub fn read(allocator: std.mem.Allocator, frame_type: Markers, quantization_tables: *[4]?QuantizationTable, dc_huffman_tables: *[4]?HuffmanTable, ac_huffman_tables: *[4]?HuffmanTable, reader: *std.Io.Reader) Image.ReadError!Frame {
    const frame_header = try FrameHeader.read(allocator, reader);

    const horizontal_sampling_factor_max = frame_header.getMaxHorizontalSamplingFactor();
    const vertical_sampling_factor_max = frame_header.getMaxVerticalSamplingFactor();

    const mcu_width = 8 * horizontal_sampling_factor_max;
    const mcu_height = 8 * vertical_sampling_factor_max;
    const width_actual = ((frame_header.width + mcu_width - 1) / mcu_width) * mcu_width;

    const height_actual = ((frame_header.height + mcu_height - 1) / mcu_height) * mcu_height;
    const block_storage = try allocator.alloc([MAX_COMPONENTS]Block, width_actual * height_actual / 64);
    // A coefficient that no scan holds is zero.
    @memset(block_storage, @splat(@splat(0)));

    var self = Frame{
        .allocator = allocator,
        .frame_header = frame_header,
        .quantization_tables = quantization_tables,
        .dc_huffman_tables = dc_huffman_tables,
        .ac_huffman_tables = ac_huffman_tables,
        .frame_type = frame_type,
        .block_storage = block_storage,
        .block_height_actual = @intCast((height_actual + 7) / 8),
        .block_width_actual = @intCast((width_actual + 7) / 8),
        .block_height = (frame_header.height + 7) / 8,
        .block_width = (frame_header.width + 7) / 8,
        .horizontal_sampling_factor_max = horizontal_sampling_factor_max,
        .vertical_sampling_factor_max = vertical_sampling_factor_max,
    };
    errdefer self.deinit();

    return self;
}

pub fn deinit(self: *Frame) void {
    self.allocator.free(self.block_storage);
    for (self.dc_huffman_tables) |*maybe_huffman_table| {
        if (maybe_huffman_table.*) |*huffman_table| {
            huffman_table.deinit();
        }
    }

    for (self.ac_huffman_tables) |*maybe_huffman_table| {
        if (maybe_huffman_table.*) |*huffman_table| {
            huffman_table.deinit();
        }
    }

    self.frame_header.deinit();
}

/// Where in `block_storage` the block of `component` is that stands in column
/// `x` and row `y` of its own blocks. An MCU holds as many of them across and
/// down as the sampling factors of the component say.
pub fn blockIndex(self: *const Frame, component: usize, x: usize, y: usize) usize {
    const across: usize = self.frame_header.components[component].horizontal_sampling_factor;
    const down: usize = self.frame_header.components[component].vertical_sampling_factor;
    const block_x = x / across * self.horizontal_sampling_factor_max + x % across;
    const block_y = y / down * self.vertical_sampling_factor_max + y % down;
    return block_y * self.block_width_actual + block_x;
}

pub fn renderToPixels(self: *Frame, pixels: *color.PixelStorage) Image.ReadError!void {
    switch (self.frame_header.components.len) {
        1 => try self.renderToPixelsGrayscale(pixels.grayscale8), // Grayscale images is non-interleaved
        3 => try self.renderToPixelsRgb(pixels.rgb24),
        else => unreachable,
    }
}

fn renderToPixelsGrayscale(self: *Frame, pixels: []color.Grayscale8) Image.ReadError!void {
    var block_y: usize = 0;
    while (block_y < self.block_height) : (block_y += 1) {
        const pixel_y = block_y * 8;

        var block_x: usize = 0;
        while (block_x < self.block_width) : (block_x += 1) {
            const block_index = block_y * self.block_width_actual + block_x;

            const pixel_x = block_x * 8;

            for (0..8) |y| {
                for (0..8) |x| {
                    if (pixel_y + y >= self.frame_header.height or pixel_x + x >= self.frame_header.width) {
                        continue;
                    }
                    const pixel_index = (pixel_y + y) * self.frame_header.width + (pixel_x + x);
                    const Y = self.block_storage[block_index][0][y * 8 + x];

                    pixels[pixel_index] = .{
                        .value = @intCast(std.math.clamp(Y + 128, 0, 255)),
                    };
                }
            }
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

pub fn dequantizeBlocks(self: *Frame) Image.ReadError!void {
    for (self.frame_header.components) |component| {
        if (self.quantization_tables[component.quantization_table_id] == null) {
            return Image.ReadError.InvalidData;
        }
    }

    const y_step = self.vertical_sampling_factor_max;
    const x_step = self.horizontal_sampling_factor_max;

    var y: usize = 0;
    while (y < self.block_height) : (y += y_step) {
        var x: usize = 0;
        while (x < self.block_width) : (x += x_step) {
            for (self.frame_header.components, 0..) |component, component_id| {
                const quantization_table = self.quantization_tables[component.quantization_table_id].?;
                const v_max = component.vertical_sampling_factor;
                const h_max = component.horizontal_sampling_factor;

                for (0..v_max) |v| {
                    for (0..h_max) |h| {
                        const block_id = (y + v) * self.block_width_actual + (x + h);
                        const block = &self.block_storage[block_id][component_id];
                        if (y + v >= self.block_height) {
                            @memset(block, 0);
                            continue;
                        }

                        switch (quantization_table) {
                            .q8 => |q8| {
                                for (0..64) |sample_id| {
                                    block[sample_id] = std.math.mul(
                                        i32,
                                        block[sample_id],
                                        q8[sample_id],
                                    ) catch return Image.ReadError.Unsupported;
                                }
                            },
                            .q16 => return Image.ReadError.Unsupported,
                        }
                    }
                }
            }
        }
    }
}

pub fn idctBlocks(self: *Frame) Image.ReadError!void {
    const y_step = self.vertical_sampling_factor_max;
    const x_step = self.horizontal_sampling_factor_max;

    var y: usize = 0;
    while (y < self.block_height) : (y += y_step) {
        var x: usize = 0;
        while (x < self.block_width) : (x += x_step) {
            for (self.frame_header.components, 0..) |component, component_id| {
                const v_max = component.vertical_sampling_factor;
                const h_max = component.horizontal_sampling_factor;

                for (0..v_max) |v| {
                    for (0..h_max) |h| {
                        const block_id = (y + v) * self.block_width_actual + (x + h);
                        const block = &self.block_storage[block_id][component_id];
                        try idctBlock(block);
                    }
                }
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
