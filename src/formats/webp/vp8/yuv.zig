//! YUV to RGB color space conversion for VP8
//! Based on RFC 6386

const std = @import("std");
const color = @import("../../../color.zig");

/// Fixed-point precision for YUV->RGB conversion
const YUV_FIX2 = 6;
const YUV_MASK2: i32 = (256 << YUV_FIX2) - 1;

/// Multiply high byte (emulates _mm_mulhi_epu16)
inline fn multHi(v: i32, coeff: i32) i32 {
    return (v * coeff) >> 8;
}

/// Clip to [0, 255] range with fixed-point adjustment
inline fn clip8(v: i32) u8 {
    if ((v & ~YUV_MASK2) == 0) {
        return @intCast(v >> YUV_FIX2);
    }
    if (v < 0) return 0;
    return 255;
}

/// Convert YUV to R component
inline fn yuvToR(y: i32, v: i32) u8 {
    return clip8(multHi(y, 19077) + multHi(v, 26149) - 14234);
}

/// Convert YUV to G component
inline fn yuvToG(y: i32, u: i32, v: i32) u8 {
    return clip8(multHi(y, 19077) - multHi(u, 6419) - multHi(v, 13320) + 8708);
}

/// Convert YUV to B component
inline fn yuvToB(y: i32, u: i32) u8 {
    return clip8(multHi(y, 19077) + multHi(u, 33050) - 17685);
}

/// Convert single YUV pixel to RGB
pub inline fn yuvToRgb(y: u8, u: u8, v: u8) color.Rgb24 {
    const yi = @as(i32, y);
    const ui = @as(i32, u);
    const vi = @as(i32, v);

    return color.Rgb24{
        .r = yuvToR(yi, vi),
        .g = yuvToG(yi, ui, vi),
        .b = yuvToB(yi, ui),
    };
}

/// Convert single YUV pixel to RGBA (with alpha)
pub inline fn yuvToRgba(y: u8, u: u8, v: u8, a: u8) color.Rgba32 {
    const yi = @as(i32, y);
    const ui = @as(i32, u);
    const vi = @as(i32, v);

    return color.Rgba32{
        .r = yuvToR(yi, vi),
        .g = yuvToG(yi, ui, vi),
        .b = yuvToB(yi, ui),
        .a = a,
    };
}

/// Convert YUV420 plane to RGB24
/// VP8 uses YUV420: U and V are subsampled 2x2
pub fn yuv420ToRgb24(
    y_plane: []const u8,
    u_plane: []const u8,
    v_plane: []const u8,
    width: usize,
    height: usize,
    y_stride: usize,
    uv_stride: usize,
    rgb_out: []color.Rgb24,
) void {
    std.debug.assert(rgb_out.len >= width * height);

    var out_idx: usize = 0;

    for (0..height) |y_pos| {
        const y_row = y_plane[y_pos * y_stride ..];
        const uv_row_idx = (y_pos >> 1) * uv_stride;
        const u_row = u_plane[uv_row_idx..];
        const v_row = v_plane[uv_row_idx..];

        for (0..width) |x_pos| {
            const y_val = y_row[x_pos];
            const u_val = u_row[x_pos >> 1];
            const v_val = v_row[x_pos >> 1];

            rgb_out[out_idx] = yuvToRgb(y_val, u_val, v_val);
            out_idx += 1;
        }
    }
}

/// Convert YUV420 plane to RGBA32 (with alpha channel)
pub fn yuv420ToRgba32(
    y_plane: []const u8,
    u_plane: []const u8,
    v_plane: []const u8,
    alpha_plane: ?[]const u8,
    width: usize,
    height: usize,
    y_stride: usize,
    uv_stride: usize,
    rgba_out: []color.Rgba32,
) void {
    std.debug.assert(rgba_out.len >= width * height);

    var out_idx: usize = 0;

    for (0..height) |y_pos| {
        const y_row = y_plane[y_pos * y_stride ..];
        const uv_row_idx = (y_pos >> 1) * uv_stride;
        const u_row = u_plane[uv_row_idx..];
        const v_row = v_plane[uv_row_idx..];

        for (0..width) |x_pos| {
            const y_val = y_row[x_pos];
            const u_val = u_row[x_pos >> 1];
            const v_val = v_row[x_pos >> 1];
            const a_val = if (alpha_plane) |alpha| alpha[out_idx] else 255;

            rgba_out[out_idx] = yuvToRgba(y_val, u_val, v_val, a_val);
            out_idx += 1;
        }
    }
}

test "yuv to rgb conversion" {
    // Test black (Y=16, U=128, V=128 in video range, but VP8 uses full range)
    // For simplicity, test with Y=0, U=128, V=128 which should give near-black
    const rgb = yuvToRgb(0, 128, 128);
    try std.testing.expect(rgb.r < 30);
    try std.testing.expect(rgb.g < 30);
    try std.testing.expect(rgb.b < 30);

    // Test white (Y=255, U=128, V=128)
    const white = yuvToRgb(255, 128, 128);
    try std.testing.expect(white.r > 220);
    try std.testing.expect(white.g > 220);
    try std.testing.expect(white.b > 220);
}
