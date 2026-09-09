//! Integral transforms of VarDCT blocks (ISO/IEC 18181-1, clause I.4):
//! the recursive DCT used for every DCTnxm block type, and the special
//! DCT2, DCT4, Hornuss, DCT4x8 and AFV transforms of 8x8 blocks.
//!
//! Port of jxl-oxide (crates/jxl-render/src/vardct/generic), scalar for now.

const std = @import("std");
const grid = @import("grid.zig");

pub const Grid = grid.View(f32);

pub const Direction = enum { forward, inverse };

const SQRT2: f32 = std.math.sqrt2;

/// `1 / (2 cos((2k + 1) pi / 2n))` for k < n / 2, the twiddle factors of the
/// recursive DCT.
fn secHalfTable(comptime n: usize) [n / 2]f32 {
    return switch (n) {
        4 => .{ 0.541196100146197, 1.3065629648763764 },
        8 => .{ 0.5097955791041592, 0.6013448869350453, 0.8999762231364156, 2.5629154477415055 },
        16 => .{
            0.5024192861881557, 0.5224986149396889, 0.5669440348163577, 0.6468217833599901,
            0.7881546234512502, 1.060677685990347,  1.7224470982383342, 5.101148618689155,
        },
        32 => .{
            0.5006029982351963, 0.5054709598975436, 0.5154473099226246, 0.5310425910897841,
            0.5531038960344445, 0.5829349682061339, 0.6225041230356648, 0.6748083414550057,
            0.7445362710022984, 0.8393496454155268, 0.9725682378619608, 1.1694399334328847,
            1.4841646163141662, 2.057781009953411,  3.407608418468719,  10.190008123548033,
        },
        else => blk: {
            var table: [n / 2]f32 = undefined;
            for (&table, 0..) |*v, k| {
                const theta: f32 = @as(f32, @floatFromInt(2 * k + 1)) / @as(f32, @floatFromInt(2 * n)) * std.math.pi;
                v.* = 1.0 / @cos(theta) / 2.0;
            }
            break :blk table;
        },
    };
}

const sec_half_4 = secHalfTable(4);
const sec_half_8 = secHalfTable(8);
const sec_half_16 = secHalfTable(16);
const sec_half_32 = secHalfTable(32);
const sec_half_64 = secHalfTable(64);
const sec_half_128 = secHalfTable(128);
const sec_half_256 = secHalfTable(256);

fn secHalf(n: usize) []const f32 {
    return switch (n) {
        4 => &sec_half_4,
        8 => &sec_half_8,
        16 => &sec_half_16,
        32 => &sec_half_32,
        64 => &sec_half_64,
        128 => &sec_half_128,
        256 => &sec_half_256,
        else => unreachable,
    };
}

/// DCT scaling factors for the LF coefficients of large blocks,
/// precomputed for c = 0..32 and b = 256.
const scale_f_table = [32]f32{
    1.0000000000000000, 0.9996047255830407, 0.9984194528776054, 0.9964458326264695,
    0.9936866130906366, 0.9901456355893141, 0.9858278282666936, 0.9807391980963174,
    0.9748868211368796, 0.9682788310563117, 0.9609244059440204, 0.9528337534340876,
    0.9440180941651672, 0.9344896436056892, 0.9242615922757944, 0.9133480844001980,
    0.9017641950288744, 0.8895259056651056, 0.8766500784429904, 0.8631544288990163,
    0.8490574973847023, 0.8343786191696513, 0.8191378932865928, 0.8033561501721485,
    0.7870549181591013, 0.7702563888779096, 0.7529833816270532, 0.7352593067735488,
    0.7171081282466044, 0.6985543251889097, 0.6796228528314652, 0.6603391026591464,
};

pub inline fn scaleF(c: usize, logb: usize) f32 {
    return scale_f_table[c << @intCast(logb)];
}

//------------------------------------------------------------------------------
// One-dimensional DCT

inline fn dct4(input: [4]f32, direction: Direction) [4]f32 {
    const sec0: f32 = 0.5411961;
    const sec1: f32 = 1.306563;
    if (direction == .forward) {
        const sum03 = input[0] + input[3];
        const sum12 = input[1] + input[2];
        const tmp0 = (input[0] - input[3]) * sec0;
        const tmp1 = (input[1] - input[2]) * sec1;
        const out0 = (tmp0 + tmp1) / 4.0;
        const out1 = (tmp0 - tmp1) / 4.0;
        return .{ (sum03 + sum12) / 4.0, out0 * SQRT2 + out1, (sum03 - sum12) / 4.0, out1 };
    }
    const tmp0 = input[1] * SQRT2;
    const tmp1 = input[1] + input[3];
    const out0 = (tmp0 + tmp1) * sec0;
    const out1 = (tmp0 - tmp1) * sec1;
    const sum02 = input[0] + input[2];
    const sub02 = input[0] - input[2];
    return .{ sum02 + out0, sub02 + out1, sub02 - out1, sum02 - out0 };
}

/// In-place DCT of a power-of-two length; `scratch` must be as long as `io`.
pub fn dct1d(io: []f32, scratch: []f32, direction: Direction) void {
    const n = io.len;
    std.debug.assert(scratch.len >= n);
    if (n <= 1) return;
    if (n == 2) {
        const tmp0 = io[0] + io[1];
        const tmp1 = io[0] - io[1];
        if (direction == .forward) {
            io[0] = tmp0 / 2.0;
            io[1] = tmp1 / 2.0;
        } else {
            io[0] = tmp0;
            io[1] = tmp1;
        }
        return;
    }
    if (n == 4) {
        const out = dct4(.{ io[0], io[1], io[2], io[3] }, direction);
        @memcpy(io[0..4], &out);
        return;
    }
    if (n == 8) {
        const sec = &sec_half_8;
        if (direction == .forward) {
            const input0 = [4]f32{ (io[0] + io[7]) / 2.0, (io[1] + io[6]) / 2.0, (io[2] + io[5]) / 2.0, (io[3] + io[4]) / 2.0 };
            const input1 = [4]f32{
                (io[0] - io[7]) * sec[0] / 2.0,
                (io[1] - io[6]) * sec[1] / 2.0,
                (io[2] - io[5]) * sec[2] / 2.0,
                (io[3] - io[4]) * sec[3] / 2.0,
            };
            const output0 = dct4(input0, .forward);
            for (output0, 0..) |v, idx| io[idx * 2] = v;
            var output1 = dct4(input1, .forward);
            output1[0] *= SQRT2;
            for (0..3) |idx| io[idx * 2 + 1] = output1[idx] + output1[idx + 1];
            io[7] = output1[3];
        } else {
            const input0 = [4]f32{ io[0], io[2], io[4], io[6] };
            const input1 = [4]f32{ io[1] * SQRT2, io[3] + io[1], io[5] + io[3], io[7] + io[5] };
            const output0 = dct4(input0, .inverse);
            const output1 = dct4(input1, .inverse);
            for (sec, 0..) |s, idx| {
                const r = output1[idx] * s;
                io[idx] = output0[idx] + r;
                io[7 - idx] = output0[idx] - r;
            }
        }
        return;
    }

    std.debug.assert(std.math.isPowerOfTwo(n));
    const half = n / 2;
    const input0 = scratch[0..half];
    const input1 = scratch[half..n];
    const sec = secHalf(n);
    if (direction == .forward) {
        for (0..half) |idx| {
            input0[idx] = (io[idx] + io[n - idx - 1]) / 2.0;
            input1[idx] = (io[idx] - io[n - idx - 1]) / 2.0;
        }
        for (input1, sec) |*v, s| v.* *= s;
        dct1d(input0, io[0..half], .forward);
        dct1d(input1, io[half..n], .forward);
        input1[0] *= SQRT2;
        for (0..half - 1) |idx| input1[idx] += input1[idx + 1];
        for (input0, 0..) |v, idx| io[idx * 2] = v;
        for (input1, 0..) |v, idx| io[idx * 2 + 1] = v;
    } else {
        for (0..half) |idx| {
            input0[idx] = io[idx * 2];
            input1[idx] = io[idx * 2 + 1];
        }
        var idx: usize = 1;
        while (idx < half) : (idx += 1) input1[half - idx] += input1[half - idx - 1];
        input1[0] *= SQRT2;
        dct1d(input0, io[0..half], .inverse);
        dct1d(input1, io[half..n], .inverse);
        for (input1, sec) |*v, s| v.* *= s;
        for (0..half) |i| {
            io[i] = scratch[i] + scratch[i + half];
            io[n - i - 1] = scratch[i] - scratch[i + half];
        }
    }
}

//------------------------------------------------------------------------------
// Two-dimensional DCT

fn swapSamples(io: Grid, x0: usize, y0: usize, x1: usize, y1: usize) void {
    const a = io.get(x0, y0);
    io.set(x0, y0, io.get(x1, y1));
    io.set(x1, y1, a);
}

/// Transposes the square blocks of `block_size` tiling the view.
fn transposeBlocks(io: Grid, block_size: usize) void {
    var by: usize = 0;
    while (by < io.height) : (by += block_size) {
        var bx: usize = 0;
        while (bx < io.width) : (bx += block_size) {
            for (0..block_size) |dy| {
                for (dy + 1..block_size) |dx| swapSamples(io, bx + dx, by + dy, bx + dy, by + dx);
            }
        }
    }
}

/// In-place 2D DCT of a view whose sides are powers of two up to 256.
/// `scratch` needs at least `2 * max(width, height)` samples.
pub fn dct2d(io: Grid, scratch: []f32, direction: Direction) void {
    const width = io.width;
    const height = io.height;
    if (width * height <= 1) return;
    const mul: f32 = if (direction == .forward) 0.5 else 1.0;

    if (width == 2 and height == 1) {
        const v0 = io.get(0, 0);
        const v1 = io.get(1, 0);
        io.set(0, 0, (v0 + v1) * mul);
        io.set(1, 0, (v0 - v1) * mul);
        return;
    }
    if (width == 1 and height == 2) {
        const v0 = io.get(0, 0);
        const v1 = io.get(0, 1);
        io.set(0, 0, (v0 + v1) * mul);
        io.set(0, 1, (v0 - v1) * mul);
        return;
    }
    if (width == 2 and height == 2) {
        const v00 = io.get(0, 0);
        const v01 = io.get(1, 0);
        const v10 = io.get(0, 1);
        const v11 = io.get(1, 1);
        io.set(0, 0, (v00 + v01 + v10 + v11) * mul * mul);
        io.set(1, 0, (v00 - v01 + v10 - v11) * mul * mul);
        io.set(0, 1, (v00 + v01 - v10 - v11) * mul * mul);
        io.set(1, 1, (v00 - v01 - v10 + v11) * mul * mul);
        return;
    }

    const longest = @max(width, height);
    std.debug.assert(scratch.len >= 2 * longest);
    const buf = scratch[0..longest];
    const column = scratch[longest .. 2 * longest];

    if (height == 1) {
        dct1d(io.row(0), buf, direction);
        return;
    }
    if (width == 1) {
        for (0..height) |y| column[y] = io.get(0, y);
        dct1d(column[0..height], buf, direction);
        for (0..height) |y| io.set(0, y, column[y]);
        return;
    }
    if (height == 2) {
        const row0 = io.row(0);
        const row1 = io.row(1);
        for (row0, row1) |*v0, *v1| {
            const tv0 = v0.*;
            const tv1 = v1.*;
            v0.* = (tv0 + tv1) * mul;
            v1.* = (tv0 - tv1) * mul;
        }
        dct1d(row0, buf, direction);
        dct1d(row1, buf, direction);
        return;
    }
    if (width == 2) {
        const row0 = column[0..height];
        const row1 = buf[0..height];
        for (0..height) |y| {
            const v0 = io.get(0, y);
            const v1 = io.get(1, y);
            row0[y] = (v0 + v1) * mul;
            row1[y] = (v0 - v1) * mul;
        }
        var scratch2: [256]f32 = undefined;
        dct1d(row0, scratch2[0..height], direction);
        dct1d(row1, scratch2[0..height], direction);
        for (0..height) |y| {
            io.set(0, y, row0[y]);
            io.set(1, y, row1[y]);
        }
        return;
    }

    for (0..height) |y| dct1d(io.row(y), buf[0..width], direction);

    const block_size = @min(width, height);
    transposeBlocks(io, block_size);

    if (block_size == height) {
        // Rows are now `width / height` consecutive columns of length `height`.
        for (0..height) |y| {
            const grouped = io.row(y);
            var start: usize = 0;
            while (start < width) : (start += height) dct1d(grouped[start .. start + height], buf[0..height], direction);
        }
    } else {
        // Columns of length `height` are spread over `height / width` row blocks.
        const chunks = height / width;
        for (0..width) |y| {
            for (0..chunks) |idx| @memcpy(column[idx * width .. (idx + 1) * width], io.row(y + idx * block_size));
            dct1d(column[0..height], buf[0..height], direction);
            for (0..chunks) |idx| @memcpy(io.row(y + idx * block_size), column[idx * width .. (idx + 1) * width]);
        }
    }

    transposeBlocks(io, block_size);
}

//------------------------------------------------------------------------------
// Special 8x8 transforms

inline fn auxIdct2InPlace(comptime size: usize, block: Grid) void {
    const half = size / 2;
    var scratch: [size][size]f32 = undefined;
    for (0..half) |y| {
        for (0..half) |x| {
            const c00 = block.get(x, y);
            const c01 = block.get(x + half, y);
            const c10 = block.get(x, y + half);
            const c11 = block.get(x + half, y + half);
            scratch[2 * y][2 * x] = c00 + c01 + c10 + c11;
            scratch[2 * y][2 * x + 1] = c00 + c01 - c10 - c11;
            scratch[2 * y + 1][2 * x] = c00 - c01 + c10 - c11;
            scratch[2 * y + 1][2 * x + 1] = c00 - c01 - c10 + c11;
        }
    }
    for (scratch, 0..) |row, y| @memcpy(block.row(y)[0..size], &row);
}

fn transformDct2(coeff: Grid) void {
    auxIdct2InPlace(2, coeff);
    auxIdct2InPlace(4, coeff);
    auxIdct2InPlace(8, coeff);
}

fn transformDct4(coeff: Grid, scratch: []f32) void {
    auxIdct2InPlace(2, coeff);
    var blocks: [64]f32 = undefined;
    for (0..2) |y| {
        for (0..2) |x| {
            const sub = Grid{ .ptr = blocks[(y * 2 + x) * 16 ..].ptr, .width = 4, .height = 4, .stride = 4 };
            for (0..4) |iy| {
                for (0..4) |ix| sub.set(iy, ix, coeff.get(x + ix * 2, y + iy * 2));
            }
            dct2d(sub, scratch, .inverse);
        }
    }
    for (0..2) |y| {
        for (0..2) |x| {
            const sub = blocks[(y * 2 + x) * 16 ..][0..16];
            for (0..4) |iy| {
                for (0..4) |ix| coeff.set(x * 4 + ix, y * 4 + iy, sub[iy * 4 + ix]);
            }
        }
    }
}

fn transformHornuss(coeff: Grid) void {
    auxIdct2InPlace(2, coeff);
    var blocks: [64]f32 = undefined;
    for (0..2) |y| {
        for (0..2) |x| {
            const sub = blocks[(y * 2 + x) * 16 ..][0..16];
            for (0..4) |iy| {
                for (0..4) |ix| sub[iy * 4 + ix] = coeff.get(x + ix * 2, y + iy * 2);
            }
            var residual_sum: f32 = 0;
            for (sub[1..]) |v| residual_sum += v;
            const avg = sub[0] - residual_sum / 16.0;
            sub[0] = sub[5];
            sub[5] = 0.0;
            for (sub) |*v| v.* += avg;
        }
    }
    for (0..2) |y| {
        for (0..2) |x| {
            const sub = blocks[(y * 2 + x) * 16 ..][0..16];
            for (0..4) |iy| {
                for (0..4) |ix| coeff.set(x * 4 + ix, y * 4 + iy, sub[iy * 4 + ix]);
            }
        }
    }
}

fn transformDct4x8(comptime transpose: bool, coeff: Grid, scratch: []f32) void {
    const coeff0 = coeff.get(0, 0);
    const coeff1 = coeff.get(0, 1);
    coeff.set(0, 0, coeff0 + coeff1);
    coeff.set(0, 1, coeff0 - coeff1);

    var blocks: [64]f32 = undefined;
    for (0..2) |idx| {
        const sub = Grid{ .ptr = blocks[idx * 32 ..].ptr, .width = 8, .height = 4, .stride = 8 };
        for (0..4) |iy| {
            for (0..8) |ix| sub.set(ix, iy, coeff.get(ix, iy * 2 + idx));
        }
        dct2d(sub, scratch, .inverse);
    }
    if (transpose) {
        for (0..8) |y| {
            for (0..8) |x| coeff.set(y, x, blocks[y * 8 + x]);
        }
    } else {
        for (0..8) |y| @memcpy(coeff.row(y)[0..8], blocks[y * 8 ..][0..8]);
    }
}

fn transformAfv(comptime n: usize, coeff: Grid, scratch: []f32) void {
    const flip_x = n % 2;
    const flip_y = n / 2;

    var coeff_afv: [16]f32 = undefined;
    coeff_afv[0] = (coeff.get(0, 0) + coeff.get(1, 0) + coeff.get(0, 1)) * 4.0;
    for (1..16) |idx| coeff_afv[idx] = coeff.get(2 * (idx % 4), 2 * (idx / 4));

    var samples_afv: [16]f32 = @splat(0);
    for (coeff_afv, afv_basis) |c, basis| {
        for (&samples_afv, basis) |*sample, b| sample.* = @mulAdd(f32, c, b, sample.*);
    }

    var scratch_4x4: [16]f32 = @splat(0);
    var scratch_4x8: [32]f32 = @splat(0);
    scratch_4x4[0] = coeff.get(0, 0) - coeff.get(1, 0) + coeff.get(0, 1);
    for (0..4) |iy| {
        for (0..4) |ix| {
            if (ix | iy == 0) continue;
            scratch_4x4[ix * 4 + iy] = coeff.get(2 * ix + 1, 2 * iy);
        }
    }
    dct2d(.{ .ptr = &scratch_4x4, .width = 4, .height = 4, .stride = 4 }, scratch, .inverse);

    scratch_4x8[0] = coeff.get(0, 0) - coeff.get(0, 1);
    for (0..4) |iy| {
        for (0..8) |ix| {
            if (ix | iy == 0) continue;
            scratch_4x8[iy * 8 + ix] = coeff.get(ix, 2 * iy + 1);
        }
    }
    dct2d(.{ .ptr = &scratch_4x8, .width = 8, .height = 4, .stride = 8 }, scratch, .inverse);

    for (0..4) |iy| {
        const afv_y = if (flip_y == 0) iy else 3 - iy;
        for (0..4) |ix| {
            const afv_x = if (flip_x == 0) ix else 3 - ix;
            coeff.set(flip_x * 4 + ix, flip_y * 4 + iy, samples_afv[afv_y * 4 + afv_x]);
        }
    }
    for (0..4) |iy| {
        for (0..4) |ix| coeff.set((1 - flip_x) * 4 + ix, flip_y * 4 + iy, scratch_4x4[iy * 4 + ix]);
    }
    for (0..4) |iy| @memcpy(coeff.row((1 - flip_y) * 4 + iy)[0..8], scratch_4x8[iy * 8 ..][0..8]);
}

pub const TransformKind = enum {
    dct,
    dct2,
    dct4,
    hornuss,
    dct4x8,
    dct8x4,
    afv0,
    afv1,
    afv2,
    afv3,
};

/// Inverse transform of a varblock's dequantised coefficients in place.
/// `scratch` needs `2 * max(width, height)` samples.
pub fn inverseTransform(coeff: Grid, kind: TransformKind, scratch: []f32) void {
    switch (kind) {
        .dct => dct2d(coeff, scratch, .inverse),
        .dct2 => transformDct2(coeff),
        .dct4 => transformDct4(coeff, scratch),
        .hornuss => transformHornuss(coeff),
        .dct4x8 => transformDct4x8(false, coeff, scratch),
        .dct8x4 => transformDct4x8(true, coeff, scratch),
        .afv0 => transformAfv(0, coeff, scratch),
        .afv1 => transformAfv(1, coeff, scratch),
        .afv2 => transformAfv(2, coeff, scratch),
        .afv3 => transformAfv(3, coeff, scratch),
    }
}

const afv_basis = [16][16]f32{
    .{
        0.25, 0.25, 0.25, 0.25,
        0.25, 0.25, 0.25, 0.25,
        0.25, 0.25, 0.25, 0.25,
        0.25, 0.25, 0.25, 0.25,
    },
    .{
        0.876902929799142,    0.2206518106944235,   -0.10140050393753763, -0.1014005039375375,
        0.2206518106944236,   -0.10140050393753777, -0.10140050393753772, -0.10140050393753763,
        -0.10140050393753758, -0.10140050393753769, -0.1014005039375375,  -0.10140050393753768,
        -0.10140050393753768, -0.10140050393753759, -0.10140050393753763, -0.10140050393753741,
    },
    .{
        0.0,                  0.0,                  0.40670075830260755, 0.44444816619734445,
        0.0,                  0.0,                  0.19574399372042936, 0.2929100136981264,
        -0.40670075830260716, -0.19574399372042872, 0.0,                 0.11379074460448091,
        -0.44444816619734384, -0.29291001369812636, -0.1137907446044814, 0.0,
    },
    .{
        0.0,                  0.0,                  -0.21255748058288748, 0.3085497062849767,
        0.0,                  0.4706702258572536,   -0.1621205195722993,  0.0,
        -0.21255748058287047, -0.16212051957228327, -0.47067022585725277, -0.1464291867126764,
        0.3085497062849487,   0.0,                  -0.14642918671266536, 0.4251149611657548,
    },
    .{
        0.0,              -0.7071067811865474, 0.0, 0.0,
        std.math.sqrt1_2, 0.0,                 0.0, 0.0,
        0.0,              0.0,                 0.0, 0.0,
        0.0,              0.0,                 0.0, 0.0,
    },
    .{
        -0.4105377591765233,  0.6235485373547691,   -0.06435071657946274, -0.06435071657946266,
        0.6235485373547694,   -0.06435071657946284, -0.0643507165794628,  -0.06435071657946274,
        -0.06435071657946272, -0.06435071657946279, -0.06435071657946266, -0.06435071657946277,
        -0.06435071657946277, -0.06435071657946273, -0.06435071657946274, -0.0643507165794626,
    },
    .{
        0.0,                  0.0,                  -0.4517556589999482,   0.15854503551840063,
        0.0,                  -0.04038515160822202, 0.0074182263792423875, 0.39351034269210167,
        -0.45175565899994635, 0.007418226379244351, 0.1107416575309343,    0.08298163094882051,
        0.15854503551839705,  0.3935103426921022,   0.0829816309488214,    -0.45175565899994796,
    },
    .{
        0.0,                 0.0,                 -0.304684750724869,  0.5112616136591823,
        0.0,                 0.0,                 -0.290480129728998,  -0.06578701549142804,
        0.304684750724884,   0.2904801297290076,  0.0,                 -0.23889773523344604,
        -0.5112616136592012, 0.06578701549142545, 0.23889773523345467, 0.0,
    },
    .{
        0.0,                 0.0,                 0.3017929516615495,   0.25792362796341184,
        0.0,                 0.16272340142866204, 0.09520022653475037,  0.0,
        0.3017929516615503,  0.09520022653475055, -0.16272340142866173, -0.35312385449816297,
        0.25792362796341295, 0.0,                 -0.3531238544981624,  -0.6035859033230976,
    },
    .{
        0.0,                 0.0,                0.40824829046386274, 0.0,
        0.0,                 0.0,                0.0,                 -0.4082482904638628,
        -0.4082482904638635, 0.0,                0.0,                 -0.40824829046386296,
        0.0,                 0.4082482904638634, 0.408248290463863,   0.0,
    },
    .{
        0.0,                  0.0,                 0.1747866975480809,   0.0812611176717539,
        0.0,                  0.0,                 -0.3675398009862027,  -0.307882213957909,
        -0.17478669754808135, 0.3675398009862011,  0.0,                  0.4826689115059883,
        -0.08126111767175039, 0.30788221395790305, -0.48266891150598584, 0.0,
    },
    .{
        0.0,                  0.0,                  -0.21105601049335784, 0.18567180916109802,
        0.0,                  0.0,                  0.49215859013738733,  -0.38525013709251915,
        0.21105601049335806,  -0.49215859013738905, 0.0,                  0.17419412659916217,
        -0.18567180916109904, 0.3852501370925211,   -0.1741941265991621,  0.0,
    },
    .{
        0.0,                  0.0,                  -0.14266084808807264,  -0.3416446842253372,
        0.0,                  0.7367497537172237,   0.24627107722075148,   -0.08574019035519306,
        -0.14266084808807344, 0.24627107722075137,  0.14883399227113567,   -0.04768680350229251,
        -0.3416446842253373,  -0.08574019035519267, -0.047686803502292804, -0.14266084808807242,
    },
    .{
        0.0,                  0.0,                  -0.13813540350758585, 0.3302282550303788,
        0.0,                  0.08755115000587084,  -0.07946706605909573, -0.4613374887461511,
        -0.13813540350758294, -0.07946706605910261, 0.49724647109535086,  0.12538059448563663,
        0.3302282550303805,   -0.4613374887461554,  0.12538059448564315,  -0.13813540350758452,
    },
    .{
        0.0,                 0.0,                 -0.17437602599651067, 0.0702790691196284,
        0.0,                 -0.2921026642334881, 0.3623817333531167,   0.0,
        -0.1743760259965108, 0.36238173335311646, 0.29210266423348785,  -0.4326608024727445,
        0.07027906911962818, 0.0,                 -0.4326608024727457,  0.34875205199302267,
    },
    .{
        0.0,                  0.0,                 0.11354987314994337,  -0.07417504595810355,
        0.0,                  0.19402893032594343, -0.435190496523228,   0.21918684838857466,
        0.11354987314994257,  -0.4351904965232251, 0.5550443808910661,   -0.25468277124066463,
        -0.07417504595810233, 0.2191868483885728,  -0.25468277124066413, 0.1135498731499429,
    },
};

//------------------------------------------------------------------------------
// Tests

fn referenceForward(input: []const f32, output: []f32) void {
    const n = input.len;
    for (output, 0..) |*out, k| {
        var acc: f64 = 0;
        for (input, 0..) |v, i| {
            acc += @as(f64, v) * @cos(@as(f64, @floatFromInt(k * (2 * i + 1))) / @as(f64, @floatFromInt(n)) * std.math.pi / 2.0);
        }
        acc /= @floatFromInt(n);
        if (k != 0) acc *= std.math.sqrt2;
        out.* = @floatCast(acc);
    }
}

fn referenceInverse(input: []const f32, output: []f32) void {
    const n = input.len;
    for (output, 0..) |*out, k| {
        var acc: f64 = input[0];
        for (input[1..], 1..) |v, i| {
            acc += @as(f64, v) * @cos(@as(f64, @floatFromInt(i * (2 * k + 1))) / @as(f64, @floatFromInt(n)) * std.math.pi / 2.0) * std.math.sqrt2;
        }
        out.* = @floatCast(acc);
    }
}

test "1D DCT matches the definition" {
    var scratch: [64]f32 = undefined;
    inline for ([_]usize{ 2, 4, 8, 16, 32 }) |n| {
        var input: [n]f32 = undefined;
        for (&input, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 7) % 5)) - 2.0 + @as(f32, @floatFromInt(i)) * 0.1;
        var expected: [n]f32 = undefined;
        referenceForward(&input, &expected);
        var io = input;
        dct1d(&io, scratch[0..n], .forward);
        for (io, expected) |a, e| try std.testing.expectApproxEqAbs(e, a, 1e-4);

        referenceInverse(&input, &expected);
        io = input;
        dct1d(&io, scratch[0..n], .inverse);
        for (io, expected) |a, e| try std.testing.expectApproxEqAbs(e, a, 1e-3);
    }
}

test "2D DCT round trip on a 16x8 block" {
    var data: [128]f32 = undefined;
    for (&data, 0..) |*v, i| v.* = @floatFromInt((i * 13) % 17);
    const original = data;
    var scratch: [64]f32 = undefined;
    const view = Grid{ .ptr = &data, .width = 16, .height = 8, .stride = 16 };
    dct2d(view, &scratch, .forward);
    dct2d(view, &scratch, .inverse);
    for (data, original) |a, e| try std.testing.expectApproxEqAbs(e, a, 1e-3);
}

test "computed twiddle factors match the reference tables" {
    const computed = comptime blk: {
        var table: [4]f32 = undefined;
        for (&table, 0..) |*v, k| {
            const theta: f32 = @as(f32, @floatFromInt(2 * k + 1)) / 16.0 * std.math.pi;
            v.* = 1.0 / @cos(theta) / 2.0;
        }
        break :blk table;
    };
    for (computed, sec_half_8) |c, r| try std.testing.expectApproxEqRel(r, c, 1e-6);
}
