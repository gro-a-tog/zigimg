//! VP8 inverse DCT and WHT transforms
//! Based on RFC 6386 Section 14.3-14.4 and libwebp dec.c

const std = @import("std");

/// Common stride for YUV buffers (matches libwebp BPS)
pub const BPS = 32;

/// Transform constants for AC3 optimization
/// These are used in the simplified transform when only coeffs[0], [1], and [4] are non-zero
const TRANSFORM_AC3_C1 = 20091;
const TRANSFORM_AC3_C2 = 35468;

inline fn transformAC3Mul1(a: i32) i32 {
    return ((a * TRANSFORM_AC3_C1) >> 16) + a;
}

inline fn transformAC3Mul2(a: i32) i32 {
    return (a * TRANSFORM_AC3_C2) >> 16;
}

/// Clip value to [0, 255] range
inline fn clip8b(v: i32) u8 {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return @intCast(v);
}

/// Inverse 4x4 DCT transform (RFC 6386 Section 14.4)
/// Transforms a 4x4 block of DCT coefficients and adds to prediction
/// in: 16 input DCT coefficients
/// dst: destination buffer (prediction + residual)
/// dst_stride: stride of destination buffer
pub fn idct4x4(in: *const [16]i16, dst: []u8, dst_stride: usize) void {
    var tmp: [16]i32 = undefined;

    // Vertical pass (process columns)
    for (0..4) |i| {
        const a = @as(i32, in[0 + i]) + @as(i32, in[8 + i]);
        const b = @as(i32, in[0 + i]) - @as(i32, in[8 + i]);
        const c = transformAC3Mul2(in[4 + i]) - transformAC3Mul1(in[12 + i]);
        const d = transformAC3Mul1(in[4 + i]) + transformAC3Mul2(in[12 + i]);

        tmp[0 + i] = a + d;
        tmp[4 + i] = b + c;
        tmp[8 + i] = b - c;
        tmp[12 + i] = a - d;
    }

    // Horizontal pass (process rows) and add to destination
    for (0..4) |i| {
        const dc = tmp[0 + i * 4] + 4; // Add rounder
        const a = dc + tmp[3 + i * 4];
        const b = dc - tmp[3 + i * 4];
        const c = transformAC3Mul2(tmp[1 + i * 4]) - transformAC3Mul1(tmp[2 + i * 4]);
        const d = transformAC3Mul1(tmp[1 + i * 4]) + transformAC3Mul2(tmp[2 + i * 4]);

        const base = i * dst_stride;
        dst[base + 0] = clip8b(@as(i32, dst[base + 0]) + ((a + d) >> 3));
        dst[base + 1] = clip8b(@as(i32, dst[base + 1]) + ((b + c) >> 3));
        dst[base + 2] = clip8b(@as(i32, dst[base + 2]) + ((b - c) >> 3));
        dst[base + 3] = clip8b(@as(i32, dst[base + 3]) + ((a - d) >> 3));
    }
}

/// Simplified IDCT when only in[0], in[1], and in[4] are non-zero
/// This is a common case optimization
pub fn idct4x4AC3(in: *const [16]i16, dst: []u8, dst_stride: usize) void {
    const a = @as(i32, in[0]) + 4;
    const c4 = transformAC3Mul2(in[4]);
    const d4 = transformAC3Mul1(in[4]);
    const c1 = transformAC3Mul2(in[1]);
    const d1 = transformAC3Mul1(in[1]);

    // Store a row with DC and AC components
    {
        const base = 0 * dst_stride;
        const dc = a + d4;
        dst[base + 0] = clip8b(@as(i32, dst[base + 0]) + ((dc + d1) >> 3));
        dst[base + 1] = clip8b(@as(i32, dst[base + 1]) + ((dc + c1) >> 3));
        dst[base + 2] = clip8b(@as(i32, dst[base + 2]) + ((dc - c1) >> 3));
        dst[base + 3] = clip8b(@as(i32, dst[base + 3]) + ((dc - d1) >> 3));
    }
    {
        const base = 1 * dst_stride;
        const dc = a + c4;
        dst[base + 0] = clip8b(@as(i32, dst[base + 0]) + ((dc + d1) >> 3));
        dst[base + 1] = clip8b(@as(i32, dst[base + 1]) + ((dc + c1) >> 3));
        dst[base + 2] = clip8b(@as(i32, dst[base + 2]) + ((dc - c1) >> 3));
        dst[base + 3] = clip8b(@as(i32, dst[base + 3]) + ((dc - d1) >> 3));
    }
    {
        const base = 2 * dst_stride;
        const dc = a - c4;
        dst[base + 0] = clip8b(@as(i32, dst[base + 0]) + ((dc + d1) >> 3));
        dst[base + 1] = clip8b(@as(i32, dst[base + 1]) + ((dc + c1) >> 3));
        dst[base + 2] = clip8b(@as(i32, dst[base + 2]) + ((dc - c1) >> 3));
        dst[base + 3] = clip8b(@as(i32, dst[base + 3]) + ((dc - d1) >> 3));
    }
    {
        const base = 3 * dst_stride;
        const dc = a - d4;
        dst[base + 0] = clip8b(@as(i32, dst[base + 0]) + ((dc + d1) >> 3));
        dst[base + 1] = clip8b(@as(i32, dst[base + 1]) + ((dc + c1) >> 3));
        dst[base + 2] = clip8b(@as(i32, dst[base + 2]) + ((dc - c1) >> 3));
        dst[base + 3] = clip8b(@as(i32, dst[base + 3]) + ((dc - d1) >> 3));
    }
}

/// Transform DC-only block (when only in[0] is non-zero)
pub fn idct4x4DC(in: *const [16]i16, dst: []u8, dst_stride: usize) void {
    const dc = (@as(i32, in[0]) + 4) >> 3;

    for (0..4) |j| {
        const base = j * dst_stride;
        for (0..4) |i| {
            dst[base + i] = clip8b(@as(i32, dst[base + i]) + dc);
        }
    }
}

/// Inverse Walsh-Hadamard Transform for Y2 (2nd order DC coefficients)
/// RFC 6386 Section 14.3
/// in: 16 input WHT coefficients (DC values from Y blocks)
/// out: 16 output values to be distributed to Y blocks
pub fn iwht4x4(in: *const [16]i16, out: *[16]i16) void {
    var tmp: [16]i32 = undefined;

    // Vertical pass
    for (0..4) |i| {
        const a0 = @as(i32, in[0 + i]) + @as(i32, in[12 + i]);
        const a1 = @as(i32, in[4 + i]) + @as(i32, in[8 + i]);
        const a2 = @as(i32, in[4 + i]) - @as(i32, in[8 + i]);
        const a3 = @as(i32, in[0 + i]) - @as(i32, in[12 + i]);

        tmp[0 + i] = a0 + a1;
        tmp[8 + i] = a0 - a1;
        tmp[4 + i] = a3 + a2;
        tmp[12 + i] = a3 - a2;
    }

    // Horizontal pass
    for (0..4) |i| {
        const dc = tmp[0 + i * 4] + 3; // Add rounder
        const a0 = dc + tmp[3 + i * 4];
        const a1 = tmp[1 + i * 4] + tmp[2 + i * 4];
        const a2 = tmp[1 + i * 4] - tmp[2 + i * 4];
        const a3 = dc - tmp[3 + i * 4];

        // Output in scan order for Y blocks
        out[0 + i * 4] = @intCast((a0 + a1) >> 3);
        out[1 + i * 4] = @intCast((a3 + a2) >> 3);
        out[2 + i * 4] = @intCast((a0 - a1) >> 3);
        out[3 + i * 4] = @intCast((a3 - a2) >> 3);
    }
}

test "idct4x4DC simple" {
    var coeffs = [_]i16{32} ++ @as([15]i16, @splat(0));
    var dst: [16]u8 = @splat(128);

    idct4x4DC(&coeffs, &dst, 4);

    // DC value should be (32 + 4) >> 3 = 4
    // Result should be 128 + 4 = 132 for all pixels
    for (dst) |pixel| {
        try std.testing.expectEqual(132, pixel);
    }
}

test "iwht4x4" {
    var input = [_]i16{16} ++ @as([15]i16, @splat(0));
    var output: [16]i16 = undefined;

    iwht4x4(&input, &output);

    // With all DC inputs, output should be uniform
    // (16 + 3) >> 3 = 2 for the (0,0) position
    try std.testing.expect(output[0] != 0);
}
