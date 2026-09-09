//! Colour conversions of the JPEG XL decoder: XYB to linear RGB, YCbCr to
//! RGB, transfer functions, primaries and white point conversion through
//! CIE XYZ, and the gamut mapping libjxl applies for perceptual intent.
//!
//! Follows jxl-oxide (crates/jxl-color) and libjxl for the fast sRGB curve.

const std = @import("std");
const Image = @import("../../Image.zig");
const headers = @import("headers.zig");

pub const Error = Image.ReadError;

pub const Mat3 = [9]f32;

pub const illuminant_d65 = [2]f32{ 0.3127, 0.329 };
pub const illuminant_e = [2]f32{ 1.0 / 3.0, 1.0 / 3.0 };
pub const illuminant_dci = [2]f32{ 0.314, 0.351 };
pub const primaries_srgb = [3][2]f32{ .{ 0.639998686, 0.330010138 }, .{ 0.300003784, 0.600003357 }, .{ 0.150002046, 0.059997204 } };
pub const primaries_bt2100 = [3][2]f32{ .{ 0.708, 0.292 }, .{ 0.170, 0.797 }, .{ 0.131, 0.046 } };
pub const primaries_p3 = [3][2]f32{ .{ 0.680, 0.320 }, .{ 0.265, 0.690 }, .{ 0.150, 0.060 } };

const mat_bradford = Mat3{ 0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296 };
const mat_bradford_inv = Mat3{ 0.9869929, -0.1470543, 0.1599627, 0.4323053, 0.5183603, 0.0492912, -0.0085287, 0.0400428, 0.9684867 };

//------------------------------------------------------------------------------
// Matrices

pub fn matmul3(a: Mat3, b: Mat3) Mat3 {
    var out: Mat3 = undefined;
    for (0..3) |r| {
        for (0..3) |c| out[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
    }
    return out;
}

pub inline fn matmul3vec(a: Mat3, v: [3]f32) [3]f32 {
    return .{
        a[0] * v[0] + a[1] * v[1] + a[2] * v[2],
        a[3] * v[0] + a[4] * v[1] + a[5] * v[2],
        a[6] * v[0] + a[7] * v[1] + a[8] * v[2],
    };
}

pub fn matinv(m: Mat3) Mat3 {
    const det = m[0] * (m[4] * m[8] - m[5] * m[7]) + m[1] * (m[5] * m[6] - m[3] * m[8]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
    return .{
        (m[4] * m[8] - m[5] * m[7]) / det,
        (m[7] * m[2] - m[8] * m[1]) / det,
        (m[1] * m[5] - m[2] * m[4]) / det,
        (m[5] * m[6] - m[3] * m[8]) / det,
        (m[8] * m[0] - m[6] * m[2]) / det,
        (m[2] * m[3] - m[0] * m[5]) / det,
        (m[3] * m[7] - m[4] * m[6]) / det,
        (m[6] * m[1] - m[7] * m[0]) / det,
        (m[0] * m[4] - m[1] * m[3]) / det,
    };
}

pub fn whitePointXy(wp: headers.WhitePoint) [2]f32 {
    return switch (wp) {
        .d65 => illuminant_d65,
        .custom => |xy| xy.asFloat(),
        .e => illuminant_e,
        .dci => illuminant_dci,
    };
}

pub fn primariesXy(p: headers.Primaries) [3][2]f32 {
    return switch (p) {
        .srgb => primaries_srgb,
        .custom => |c| .{ c.red.asFloat(), c.green.asFloat(), c.blue.asFloat() },
        .bt2100 => primaries_bt2100,
        .p3 => primaries_p3,
    };
}

fn illuminantToXyz(xy: [2]f32) [3]f32 {
    return .{ xy[0] / xy[1], 1.0, (1.0 - xy[0]) / xy[1] - 1.0 };
}

/// Bradford chromatic adaptation between two white points.
pub fn adaptMat(from: [2]f32, to: [2]f32) Mat3 {
    const from_w = illuminantToXyz(from);
    const to_w = illuminantToXyz(to);
    if (std.mem.eql(f32, &from_w, &to_w)) return .{ 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    const from_lms = matmul3vec(mat_bradford, from_w);
    const to_lms = matmul3vec(mat_bradford, to_w);
    var multiplied: Mat3 = undefined;
    for (&multiplied, mat_bradford, 0..) |*m, b, idx| m.* = b * (to_lms[idx / 3] / from_lms[idx / 3]);
    return matmul3(mat_bradford_inv, multiplied);
}

fn primariesMatrix(p: [3][2]f32) Mat3 {
    return .{
        p[0][0],                 p[1][0],                 p[2][0],
        p[0][1],                 p[1][1],                 p[2][1],
        1.0 - p[0][0] - p[0][1], 1.0 - p[1][0] - p[1][1], 1.0 - p[2][0] - p[2][1],
    };
}

/// RGB to XYZ for the given primaries and white point.
pub fn primariesToXyzMat(p: [3][2]f32, wp: [2]f32) Mat3 {
    var m = primariesMatrix(p);
    const mul = matmul3vec(matinv(m), illuminantToXyz(wp));
    for (&m, 0..) |*v, idx| v.* *= mul[idx % 3];
    return m;
}

/// XYZ to RGB for the given primaries and white point.
pub fn xyzToPrimariesMat(p: [3][2]f32, wp: [2]f32) Mat3 {
    const m = primariesMatrix(p);
    var inv = matinv(m);
    const mul = matmul3vec(inv, illuminantToXyz(wp));
    for (&inv, 0..) |*v, idx| v.* /= mul[idx / 3];
    return inv;
}

//------------------------------------------------------------------------------
// XYB and YCbCr

//------------------------------------------------------------------------------
// Vector kernels

const vec_len = std.simd.suggestVectorLength(f32) orelse 4;

/// Runs `body(n, ctx, i)` over `len` samples: whole vectors of `vec_len`
/// lanes, then the remaining samples one lane at a time.
inline fn forLanes(len: usize, ctx: anytype, comptime body: anytype) void {
    var i: usize = 0;
    while (i + vec_len <= len) : (i += vec_len) body(vec_len, ctx, i);
    while (i < len) : (i += 1) body(1, ctx, i);
}

inline fn load(comptime n: usize, samples: []const f32, i: usize) @Vector(n, f32) {
    return samples[i..][0..n].*;
}

inline fn store(comptime n: usize, samples: []f32, i: usize, v: @Vector(n, f32)) void {
    samples[i..][0..n].* = v;
}

/// Horner evaluation of a rational polynomial, fused like libjxl's.
inline fn rational(comptime n: usize, x: @Vector(n, f32), comptime p: []const f32, comptime q: []const f32) @Vector(n, f32) {
    const V = @Vector(n, f32);
    var num: V = @splat(p[p.len - 1]);
    var den: V = @splat(q[q.len - 1]);
    comptime var i = p.len - 1;
    inline while (i > 0) : (i -= 1) {
        num = @mulAdd(V, num, x, @splat(p[i - 1]));
        den = @mulAdd(V, den, x, @splat(q[i - 1]));
    }
    return num / den;
}

/// log2 with a rational polynomial on the mantissa (libjxl's FastLog2f).
inline fn fastLog2(comptime n: usize, x: @Vector(n, f32)) @Vector(n, f32) {
    const V = @Vector(n, f32);
    const I = @Vector(n, i32);
    const p = [_]f32{ -1.8503833400518310e-06, 1.4287160470083755e+00, 7.4245873327820566e-01 };
    const q = [_]f32{ 9.9032814277590719e-01, 1.0096718572241148e+00, 1.7409343003366853e-01 };
    const U = @Vector(n, u32);
    const x_bits: I = @bitCast(x);
    // Range reduction to [-1/3, 1/3].
    const exp_bits = x_bits -% @as(I, @splat(0x3f2aaaab));
    const exp_shifted = exp_bits >> @splat(23);
    const mantissa: V = @bitCast(x_bits -% @as(I, @bitCast(@as(U, @bitCast(exp_shifted)) << @splat(23))));
    const exp_val: V = @floatFromInt(exp_shifted);
    return rational(n, mantissa - @as(V, @splat(1.0)), &p, &q) + exp_val;
}

/// 2^x with a rational polynomial on the fraction (libjxl's FastPow2f).
/// Exponents are clamped to the normal float range.
inline fn fastPow2(comptime n: usize, x_in: @Vector(n, f32)) @Vector(n, f32) {
    const V = @Vector(n, f32);
    const I = @Vector(n, i32);
    const x = std.math.clamp(x_in, @as(V, @splat(-126.0)), @as(V, @splat(126.0)));
    const floor_x = @floor(x);
    const exp: V = @bitCast((@as(I, @intFromFloat(floor_x)) + @as(I, @splat(127))) << @splat(23));
    const frac = x - floor_x;
    var num = frac + @as(V, @splat(1.01749063e+01));
    num = @mulAdd(V, num, frac, @splat(4.88687798e+01));
    num = @mulAdd(V, num, frac, @splat(9.85506591e+01));
    num *= exp;
    var den = @mulAdd(V, frac, @splat(2.10242958e-01), @splat(-2.22328856e-02));
    den = @mulAdd(V, den, frac, @splat(-1.94414990e+01));
    den = @mulAdd(V, den, frac, @splat(9.85506633e+01));
    return num / den;
}

/// base^exponent for bases in the normal positive range, accurate to about
/// 1e-6 (libjxl's FastPowf). Callers clamp bases whose lanes are discarded.
inline fn fastPow(comptime n: usize, base: @Vector(n, f32), exponent: @Vector(n, f32)) @Vector(n, f32) {
    return fastPow2(n, fastLog2(n, base) * exponent);
}

inline fn copysign(comptime n: usize, magnitude: @Vector(n, f32), sign_of: @Vector(n, f32)) @Vector(n, f32) {
    const U = @Vector(n, u32);
    const sign_bit: U = @splat(0x8000_0000);
    return @bitCast((@as(U, @bitCast(magnitude)) & ~sign_bit) | (@as(U, @bitCast(sign_of)) & sign_bit));
}

//------------------------------------------------------------------------------
// Colour spaces

const XybContext = struct {
    x: []f32,
    y: []f32,
    b: []f32,
    cbrt_bias: [3]f32,
    bias: [3]f32,
    itscale: f32,
    inv: [3][3]f32,

    inline fn body(comptime n: usize, ctx: XybContext, i: usize) void {
        const V = @Vector(n, f32);
        const px = load(n, ctx.x, i);
        const py = load(n, ctx.y, i);
        const pb = load(n, ctx.b, i);
        const g_l = py + px - @as(V, @splat(ctx.cbrt_bias[0]));
        const g_m = py - px - @as(V, @splat(ctx.cbrt_bias[1]));
        const g_s = pb - @as(V, @splat(ctx.cbrt_bias[2]));
        const itscale: V = @splat(ctx.itscale);
        const l = @mulAdd(V, g_l * g_l, g_l, @splat(ctx.bias[0])) * itscale;
        const m = @mulAdd(V, g_m * g_m, g_m, @splat(ctx.bias[1])) * itscale;
        const s = @mulAdd(V, g_s * g_s, g_s, @splat(ctx.bias[2])) * itscale;
        const inv = ctx.inv;
        store(n, ctx.x, i, @as(V, @splat(inv[0][0])) * l + @as(V, @splat(inv[0][1])) * m + @as(V, @splat(inv[0][2])) * s);
        store(n, ctx.y, i, @as(V, @splat(inv[1][0])) * l + @as(V, @splat(inv[1][1])) * m + @as(V, @splat(inv[1][2])) * s);
        store(n, ctx.b, i, @as(V, @splat(inv[2][0])) * l + @as(V, @splat(inv[2][1])) * m + @as(V, @splat(inv[2][2])) * s);
    }
};

/// XYB to linear sRGB in place, given the opsin inverse matrix of the image.
pub fn xybToLinearSrgb(x: []f32, y: []f32, b: []f32, oim: *const headers.OpsinInverseMatrix, intensity_target: f32) void {
    const ob = oim.opsin_bias;
    const ctx = XybContext{
        .x = x,
        .y = y,
        .b = b,
        .cbrt_bias = .{ std.math.cbrt(ob[0]), std.math.cbrt(ob[1]), std.math.cbrt(ob[2]) },
        .bias = ob,
        .itscale = 255.0 / intensity_target,
        .inv = oim.inv_mat,
    };
    forLanes(x.len, ctx, XybContext.body);
}

const YcbcrContext = struct {
    cb: []f32,
    y: []f32,
    cr: []f32,

    inline fn body(comptime n: usize, ctx: YcbcrContext, i: usize) void {
        const V = @Vector(n, f32);
        const c_b = load(n, ctx.cb, i);
        const luma = load(n, ctx.y, i) + @as(V, @splat(128.0 / 255.0));
        const c_r = load(n, ctx.cr, i);
        store(n, ctx.cb, i, @mulAdd(V, c_r, @splat(1.402), luma));
        store(n, ctx.y, i, @mulAdd(V, c_b, @splat(-0.114 * 1.772 / 0.587), @mulAdd(V, c_r, @splat(-0.299 * 1.402 / 0.587), luma)));
        store(n, ctx.cr, i, @mulAdd(V, c_b, @splat(1.772), luma));
    }
};

/// YCbCr (channels in Cb, Y, Cr order) to RGB in place.
pub fn ycbcrToRgb(cb: []f32, y: []f32, cr: []f32) void {
    forLanes(cb.len, YcbcrContext{ .cb = cb, .y = y, .cr = cr }, YcbcrContext.body);
}

const MatrixContext = struct {
    r: []f32,
    g: []f32,
    b: []f32,
    mat: Mat3,

    inline fn body(comptime n: usize, ctx: MatrixContext, i: usize) void {
        const V = @Vector(n, f32);
        const r = load(n, ctx.r, i);
        const g = load(n, ctx.g, i);
        const b = load(n, ctx.b, i);
        const m = ctx.mat;
        store(n, ctx.r, i, @as(V, @splat(m[0])) * r + @as(V, @splat(m[1])) * g + @as(V, @splat(m[2])) * b);
        store(n, ctx.g, i, @as(V, @splat(m[3])) * r + @as(V, @splat(m[4])) * g + @as(V, @splat(m[5])) * b);
        store(n, ctx.b, i, @as(V, @splat(m[6])) * r + @as(V, @splat(m[7])) * g + @as(V, @splat(m[8])) * b);
    }
};

/// Applies a 3x3 matrix to three planes in place.
pub fn applyMatrix(r: []f32, g: []f32, b: []f32, mat: Mat3) void {
    forLanes(r.len, MatrixContext{ .r = r, .g = g, .b = b, .mat = mat }, MatrixContext.body);
}

//------------------------------------------------------------------------------
// Transfer functions

const SrgbContext = struct {
    samples: []f32,

    // libjxl's rational polynomial approximations (error about 5e-7).
    const to_srgb_p = [_]f32{ -5.135152395e-04, 5.287254571e-03, 3.903842876e-01, 1.474205315e+00, 7.352629620e-01 };
    const to_srgb_q = [_]f32{ 1.004519624e-02, 3.036675394e-01, 1.340816930e+00, 9.258482155e-01, 2.424867759e-02 };
    const to_linear_p = [_]f32{ 2.200248328e-4, 1.043637593e-2, 1.624820318e-1, 7.961564959e-1, 8.210152774e-1 };
    const to_linear_q = [_]f32{ 2.631846970e-1, 1.076976492, 4.987528350e-1, -5.512498495e-2, 6.521209011e-3 };

    inline fn encode(comptime n: usize, ctx: SrgbContext, i: usize) void {
        const V = @Vector(n, f32);
        const x = load(n, ctx.samples, i);
        const a = @abs(x);
        const linear = a * @as(V, @splat(12.92));
        const poly = rational(n, @sqrt(a), &to_srgb_p, &to_srgb_q);
        const magnitude = @select(f32, a > @as(V, @splat(0.0031308)), poly, linear);
        store(n, ctx.samples, i, copysign(n, magnitude, x));
    }

    inline fn decode(comptime n: usize, ctx: SrgbContext, i: usize) void {
        const V = @Vector(n, f32);
        const x = load(n, ctx.samples, i);
        const a = @abs(x);
        const linear = a * @as(V, @splat(1.0 / 12.92));
        const poly = rational(n, a, &to_linear_p, &to_linear_q);
        const magnitude = @select(f32, a > @as(V, @splat(0.04045)), poly, linear);
        store(n, ctx.samples, i, copysign(n, magnitude, x));
    }
};

/// Linear to sRGB, with libjxl's approximation.
pub fn linearToSrgb(samples: []f32) void {
    forLanes(samples.len, SrgbContext{ .samples = samples }, SrgbContext.encode);
}

/// sRGB to linear, with libjxl's approximation.
pub fn srgbToLinear(samples: []f32) void {
    forLanes(samples.len, SrgbContext{ .samples = samples }, SrgbContext.decode);
}

const Bt709Context = struct {
    samples: []f32,

    inline fn encode(comptime n: usize, ctx: Bt709Context, i: usize) void {
        const V = @Vector(n, f32);
        const x = load(n, ctx.samples, i);
        const low = x * @as(V, @splat(4.5));
        const hi = @mulAdd(V, @splat(1.099), fastPow(n, @max(x, @as(V, @splat(0.018))), @splat(0.45)), @splat(-0.099));
        store(n, ctx.samples, i, @select(f32, x <= @as(V, @splat(0.018)), low, hi));
    }

    inline fn decode(comptime n: usize, ctx: Bt709Context, i: usize) void {
        const V = @Vector(n, f32);
        const x = load(n, ctx.samples, i);
        const low = x * @as(V, @splat(1.0 / 4.5));
        const hi = fastPow(n, @mulAdd(V, @max(x, @as(V, @splat(0.081))), @splat(1.0 / 1.099), @splat(0.099 / 1.099)), @splat(1.0 / 0.45));
        store(n, ctx.samples, i, @select(f32, x < @as(V, @splat(0.081)), low, hi));
    }
};

pub fn linearToBt709(samples: []f32) void {
    forLanes(samples.len, Bt709Context{ .samples = samples }, Bt709Context.encode);
}

pub fn bt709ToLinear(samples: []f32) void {
    forLanes(samples.len, Bt709Context{ .samples = samples }, Bt709Context.decode);
}

const GammaContext = struct {
    samples: []f32,
    gamma: f32,

    inline fn body(comptime n: usize, ctx: GammaContext, i: usize) void {
        const V = @Vector(n, f32);
        const x = load(n, ctx.samples, i);
        const powered = fastPow(n, @max(x, @as(V, @splat(1e-7))), @splat(ctx.gamma));
        store(n, ctx.samples, i, @select(f32, x <= @as(V, @splat(1e-7)), @as(V, @splat(0.0)), powered));
    }
};

/// Raises samples to `gamma`; samples at or below 1e-7 become 0.
pub fn applyGamma(samples: []f32, gamma: f32) void {
    forLanes(samples.len, GammaContext{ .samples = samples, .gamma = gamma }, GammaContext.body);
}

const pq_m1: f32 = 2610.0 / 16384.0;
const pq_m2: f32 = 2523.0 / 4096.0 * 128.0;
const pq_c1: f32 = 3424.0 / 4096.0;
const pq_c2: f32 = 2413.0 / 4096.0 * 32.0;
const pq_c3: f32 = 2392.0 / 4096.0 * 32.0;

/// PQ signal to linear, scaled so that 1.0 corresponds to `intensity_target` nits.
pub fn pqToLinear(samples: []f32, intensity_target: f32) void {
    const scale = 10000.0 / intensity_target;
    for (samples) |*x| {
        const a = @abs(x.*);
        const e = std.math.pow(f32, a, 1.0 / pq_m2);
        const num = @max(e - pq_c1, 0.0);
        const den = pq_c2 - pq_c3 * e;
        const v = std.math.pow(f32, num / den, 1.0 / pq_m1) * scale;
        x.* = std.math.copysign(v, x.*);
    }
}

pub fn linearToPq(samples: []f32, intensity_target: f32) void {
    const scale = intensity_target / 10000.0;
    for (samples) |*x| {
        const a = @abs(x.*) * scale;
        const ym = std.math.pow(f32, a, pq_m1);
        const v = std.math.pow(f32, (pq_c1 + pq_c2 * ym) / (1.0 + pq_c3 * ym), pq_m2);
        x.* = std.math.copysign(v, x.*);
    }
}

const hlg_a: f32 = 0.17883277;
const hlg_b: f32 = 0.28466892;
const hlg_c: f32 = 0.5599107;

pub fn hlgToLinear(samples: []f32) void {
    for (samples) |*s| {
        const a = @abs(s.*);
        const v = if (a <= 0.5) a * a / 3.0 else (@exp((a - hlg_c) / hlg_a) + hlg_b) / 12.0;
        s.* = std.math.copysign(v, s.*);
    }
}

pub fn linearToHlg(samples: []f32) void {
    for (samples) |*s| {
        const a = @abs(s.*);
        const v = if (a <= 1.0 / 12.0) @sqrt(3.0 * a) else hlg_a * @log(@mulAdd(f32, a, 12.0, -hlg_b)) + hlg_c;
        s.* = std.math.copysign(v, s.*);
    }
}

/// HLG OOTF: scene light to display light.
pub fn hlgOotf(r: []f32, g: []f32, b: []f32, luminances: [3]f32, intensity_target: f32) void {
    const gamma = 1.2 * std.math.pow(f32, 1.111, std.math.log2(intensity_target / 1e3));
    const exp = gamma - 1.0;
    for (r, g, b) |*pr, *pg, *pb| {
        const mixed = pr.* * luminances[0] + pg.* * luminances[1] + pb.* * luminances[2];
        const mult = std.math.pow(f32, mixed, exp);
        pr.* *= mult;
        pg.* *= mult;
        pb.* *= mult;
    }
}

/// HLG inverse OOTF: display light to scene light.
pub fn hlgInverseOotf(r: []f32, g: []f32, b: []f32, luminances: [3]f32, intensity_target: f32) void {
    if (intensity_target >= 295.0 and intensity_target <= 305.0) return;
    const gamma = 1.2 * std.math.pow(f32, 1.111, std.math.log2(intensity_target / 1e3));
    const exp = (1.0 - gamma) / gamma;
    for (r, g, b) |*pr, *pg, *pb| {
        const mixed = pr.* * luminances[0] + pg.* * luminances[1] + pb.* * luminances[2];
        const mult = std.math.pow(f32, mixed, exp);
        pr.* *= mult;
        pg.* *= mult;
        pb.* *= mult;
    }
}

pub const HdrParams = struct {
    luminances: [3]f32,
    intensity_target: f32,
    min_nits: f32,
};

/// Applies (encodes with) a transfer function to linear channels.
pub fn applyTransferFunction(channels: [][]f32, tf: headers.TransferFunction, hdr: HdrParams) void {
    switch (tf) {
        .gamma => |g| for (channels) |ch| applyGamma(ch, @as(f32, @floatFromInt(g)) / 1e7),
        .bt709 => for (channels) |ch| linearToBt709(ch),
        .unknown, .linear => {},
        .srgb => for (channels) |ch| linearToSrgb(ch),
        .pq => for (channels) |ch| linearToPq(ch, hdr.intensity_target),
        .dci => for (channels) |ch| applyGamma(ch, 1.0 / 2.6),
        .hlg => {
            hlgInverseOotf(channels[0], channels[1], channels[2], hdr.luminances, hdr.intensity_target);
            for (channels[0..3]) |ch| linearToHlg(ch);
        },
    }
}

/// Inverts a transfer function, giving linear channels.
pub fn applyInverseTransferFunction(channels: [][]f32, tf: headers.TransferFunction, hdr: HdrParams) void {
    switch (tf) {
        .gamma => |g| for (channels) |ch| applyGamma(ch, 1e7 / @as(f32, @floatFromInt(g))),
        .bt709 => for (channels) |ch| bt709ToLinear(ch),
        .unknown, .linear => {},
        .srgb => for (channels) |ch| srgbToLinear(ch),
        .pq => for (channels) |ch| pqToLinear(ch, hdr.intensity_target),
        .dci => for (channels) |ch| applyGamma(ch, 2.6),
        .hlg => {
            for (channels[0..3]) |ch| hlgToLinear(ch);
            hlgOotf(channels[0], channels[1], channels[2], hdr.luminances, hdr.intensity_target);
        },
    }
}

//------------------------------------------------------------------------------
// Gamut mapping

/// libjxl's gamut mapping of out-of-gamut linear RGB samples.
pub fn mapGamut(rgb: [3]f32, luminance: [3]f32, saturation_factor: f32) [3]f32 {
    const y = rgb[0] * luminance[0] + rgb[1] * luminance[1] + rgb[2] * luminance[2];
    var gray_saturation: f32 = 0;
    var gray_luminance: f32 = 0;
    for (rgb) |v| {
        const v_sub_y = v - y;
        const inv_v_sub_y = 1.0 / (if (v_sub_y == 0.0) 1.0 else v_sub_y);
        const v_over_v_sub_y = v * inv_v_sub_y;
        if (v_sub_y < 0.0) gray_saturation = @max(gray_saturation, v_over_v_sub_y);
        const candidate = if (v_sub_y <= 0.0) gray_saturation else v_over_v_sub_y - inv_v_sub_y;
        gray_luminance = @max(candidate, gray_luminance);
    }
    const gray_mix = std.math.clamp(saturation_factor * (gray_saturation - gray_luminance) + gray_luminance, 0.0, 1.0);
    var mixed: [3]f32 = undefined;
    var max_color_val: f32 = 1.0;
    for (&mixed, rgb) |*m, v| {
        m.* = gray_mix * (y - v) + v;
        max_color_val = @max(max_color_val, v);
    }
    for (&mixed) |*m| m.* /= max_color_val;
    return mixed;
}

pub fn gamutMap(r: []f32, g: []f32, b: []f32, luminances: [3]f32, saturation_factor: f32) void {
    for (r, g, b) |*pr, *pg, *pb| {
        const mapped = mapGamut(.{ pr.*, pg.*, pb.* }, luminances, saturation_factor);
        pr.* = mapped[0];
        pg.* = mapped[1];
        pb.* = mapped[2];
    }
}

//------------------------------------------------------------------------------
// Conversion from linear sRGB to a colour encoding

/// Converts linear sRGB (D65) channels in place to the given enum colour
/// encoding, the way libjxl outputs XYB images. Returns the number of
/// output channels (1 for grey encodings).
pub fn linearSrgbToEncoding(r: []f32, g: []f32, b: []f32, encoding: headers.ColorEncoding, tone_mapping: headers.ToneMapping) Error!usize {
    if (encoding.want_icc or encoding.color_space == .xyb or encoding.color_space == .unknown) return Error.Unsupported;
    const intensity_target = tone_mapping.intensity_target;
    const target_wp = whitePointXy(encoding.white_point);
    const target_primaries = if (encoding.color_space == .gray) primaries_srgb else primariesXy(encoding.primaries);
    const src_mat = primariesToXyzMat(primaries_srgb, illuminant_d65);
    const src_luminances = [3]f32{ src_mat[3], src_mat[4], src_mat[5] };
    var num_channels: usize = 3;

    const different_space = encoding.color_space != .rgb or encoding.white_point != .d65 or encoding.primaries != .srgb;
    if (different_space) {
        // XYB output uses the perceptual intent: gamut map before converting.
        gamutMap(r, g, b, src_luminances, 0.3);
        var mat = src_mat;
        mat = matmul3(adaptMat(illuminant_d65, target_wp), mat);
        if (encoding.color_space == .rgb) {
            mat = matmul3(xyzToPrimariesMat(target_primaries, target_wp), mat);
            applyMatrix(r, g, b, mat);
        } else {
            // Luminance only.
            for (r, g, b) |*pr, pg, pb| pr.* = mat[3] * pr.* + mat[4] * pg + mat[5] * pb;
            num_channels = 1;
        }
    }

    const target_mat = primariesToXyzMat(target_primaries, target_wp);
    const hdr = HdrParams{ .luminances = .{ target_mat[3], target_mat[4], target_mat[5] }, .intensity_target = intensity_target, .min_nits = tone_mapping.min_nits };
    if (intensity_target > 255.0 and !encoding.transfer_function.isHdr()) return Error.Unsupported;
    var channels = [3][]f32{ r, g, b };
    applyTransferFunction(channels[0..num_channels], encoding.transfer_function, hdr);
    return num_channels;
}

test "fast pow matches pow" {
    const bases = [_]f32{ 1e-6, 0.018, 0.1, 0.5, 0.999, 1.0, 3.7, 1000.0 };
    for (bases) |b| {
        const got = fastPow(1, @splat(b), @splat(0.45))[0];
        try std.testing.expectApproxEqRel(std.math.pow(f32, b, 0.45), got, 1e-5);
    }
}

test "sRGB transfer round trip" {
    var samples = [_]f32{ 0.0, 0.001, 0.01, 0.1, 0.5, 0.9, 1.0 };
    const original = samples;
    linearToSrgb(&samples);
    try std.testing.expectApproxEqAbs(@as(f32, 0.735357), samples[4], 1e-3);
    srgbToLinear(&samples);
    for (samples, original) |s, o| try std.testing.expectApproxEqAbs(o, s, 1e-3);
}

test "primaries to XYZ maps white to the illuminant" {
    const m = primariesToXyzMat(primaries_srgb, illuminant_d65);
    const w = matmul3vec(m, .{ 1, 1, 1 });
    try std.testing.expectApproxEqAbs(@as(f32, 0.9505), w[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), w[1], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.089), w[2], 1e-3);
    const inv = xyzToPrimariesMat(primaries_srgb, illuminant_d65);
    const rgb = matmul3vec(inv, w);
    for (rgb) |v| try std.testing.expectApproxEqAbs(@as(f32, 1.0), v, 1e-4);
}

test "XYB neutral maps to gray" {
    var x = [_]f32{0.0};
    var y = [_]f32{0.5};
    var b = [_]f32{0.5};
    const oim = headers.OpsinInverseMatrix{};
    xybToLinearSrgb(&x, &y, &b, &oim, 255.0);
    try std.testing.expectApproxEqAbs(x[0], y[0], 1e-3);
    try std.testing.expectApproxEqAbs(y[0], b[0], 1e-3);
}
