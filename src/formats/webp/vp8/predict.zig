//! VP8 intra-prediction modes
//! RFC 6386 Section 12

const std = @import("std");
const transform = @import("transform.zig");

/// Common stride for YUV buffers
pub const BPS = transform.BPS;

/// Clip value to [0, 255] range
inline fn clip8b(v: i32) u8 {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return @intCast(v);
}

/// Average of 3 values with rounding
inline fn avg3(a: u8, b: u8, c: u8) u8 {
    return @intCast(((@as(u32, a) + 2 * @as(u32, b) + @as(u32, c) + 2) >> 2));
}

/// Average of 2 values with rounding
inline fn avg2(a: u8, b: u8) u8 {
    return @intCast(((@as(u32, a) + @as(u32, b) + 1) >> 1));
}

// 16x16 Luma prediction modes

/// DC prediction for 16x16 block (average of top and left neighbors)
pub fn dc16(dst: []u8, stride: usize, top: []const u8, left: []const u8) void {
    var sum: u32 = 16; // Rounding bias

    for (0..16) |i| {
        sum += @as(u32, top[i]) + @as(u32, left[i]);
    }

    const dc_value: u8 = @intCast(sum >> 5);

    for (0..16) |y| {
        const base = y * stride;
        @memset(dst[base .. base + 16], dc_value);
    }
}

/// DC prediction when top samples are not available
pub fn dc16NoTop(dst: []u8, stride: usize, left: []const u8) void {
    var sum: u32 = 8; // Rounding bias

    for (0..16) |i| {
        sum += left[i];
    }

    const dc_value: u8 = @intCast(sum >> 4);

    for (0..16) |y| {
        const base = y * stride;
        @memset(dst[base .. base + 16], dc_value);
    }
}

/// DC prediction when left samples are not available
pub fn dc16NoLeft(dst: []u8, stride: usize, top: []const u8) void {
    var sum: u32 = 8; // Rounding bias

    for (0..16) |i| {
        sum += top[i];
    }

    const dc_value: u8 = @intCast(sum >> 4);

    for (0..16) |y| {
        const base = y * stride;
        @memset(dst[base .. base + 16], dc_value);
    }
}

/// DC prediction when no samples are available (use 128)
pub fn dc16NoTopLeft(dst: []u8, stride: usize) void {
    for (0..16) |y| {
        const base = y * stride;
        @memset(dst[base .. base + 16], 128);
    }
}

/// Vertical prediction (copy from top)
pub fn ve16(dst: []u8, stride: usize, top: []const u8) void {
    for (0..16) |y| {
        const base = y * stride;
        @memcpy(dst[base .. base + 16], top[0..16]);
    }
}

/// Horizontal prediction (copy from left)
pub fn he16(dst: []u8, stride: usize, left: []const u8) void {
    for (0..16) |y| {
        const base = y * stride;
        @memset(dst[base .. base + 16], left[y]);
    }
}

/// TrueMotion prediction (gradient prediction)
pub fn tm16(dst: []u8, stride: usize, top: []const u8, left: []const u8, top_left: u8) void {
    for (0..16) |y| {
        const base = y * stride;
        for (0..16) |x| {
            // Gradient: left + top - top_left
            const pred = @as(i32, left[y]) + @as(i32, top[x]) - @as(i32, top_left);
            dst[base + x] = clip8b(pred);
        }
    }
}

//------------------------------------------------------------------------------
// 8x8 Chroma prediction modes

/// DC prediction for 8x8 block
pub fn dc8uv(dst: []u8, stride: usize, top: []const u8, left: []const u8) void {
    var sum: u32 = 8; // Rounding bias

    for (0..8) |i| {
        sum += @as(u32, top[i]) + @as(u32, left[i]);
    }

    const dc_value: u8 = @intCast(sum >> 4);

    for (0..8) |y| {
        const base = y * stride;
        @memset(dst[base .. base + 8], dc_value);
    }
}

/// DC prediction for 8x8 when top is not available
pub fn dc8uvNoTop(dst: []u8, stride: usize, left: []const u8) void {
    var sum: u32 = 4; // Rounding bias

    for (0..8) |i| {
        sum += left[i];
    }

    const dc_value: u8 = @intCast(sum >> 3);

    for (0..8) |y| {
        const base = y * stride;
        @memset(dst[base .. base + 8], dc_value);
    }
}

/// DC prediction for 8x8 when left is not available
pub fn dc8uvNoLeft(dst: []u8, stride: usize, top: []const u8) void {
    var sum: u32 = 4; // Rounding bias

    for (0..8) |i| {
        sum += top[i];
    }

    const dc_value: u8 = @intCast(sum >> 3);

    for (0..8) |y| {
        const base = y * stride;
        @memset(dst[base .. base + 8], dc_value);
    }
}

/// DC prediction for 8x8 when no samples are available
pub fn dc8uvNoTopLeft(dst: []u8, stride: usize) void {
    for (0..8) |y| {
        const base = y * stride;
        @memset(dst[base .. base + 8], 128);
    }
}

/// Vertical prediction for 8x8
pub fn ve8uv(dst: []u8, stride: usize, top: []const u8) void {
    for (0..8) |y| {
        const base = y * stride;
        @memcpy(dst[base .. base + 8], top[0..8]);
    }
}

/// Horizontal prediction for 8x8
pub fn he8uv(dst: []u8, stride: usize, left: []const u8) void {
    for (0..8) |y| {
        const base = y * stride;
        @memset(dst[base .. base + 8], left[y]);
    }
}

/// TrueMotion prediction for 8x8
pub fn tm8uv(dst: []u8, stride: usize, top: []const u8, left: []const u8, top_left: u8) void {
    for (0..8) |y| {
        const base = y * stride;
        for (0..8) |x| {
            const pred = @as(i32, left[y]) + @as(i32, top[x]) - @as(i32, top_left);
            dst[base + x] = clip8b(pred);
        }
    }
}

//------------------------------------------------------------------------------
// 4x4 prediction modes for Intra4x4

/// DC prediction for 4x4 block
pub fn dc4(dst: []u8, stride: usize, top: []const u8, left: []const u8) void {
    var sum: u32 = 4; // Rounding bias

    for (0..4) |i| {
        sum += @as(u32, top[i]) + @as(u32, left[i]);
    }

    const dc_value: u8 = @intCast(sum >> 3);

    for (0..4) |y| {
        const base = y * stride;
        @memset(dst[base .. base + 4], dc_value);
    }
}

/// Vertical prediction for 4x4
pub fn ve4(dst: []u8, stride: usize, top: []const u8) void {
    // Use filtered values
    const vals = [4]u8{
        avg3(top[0], top[1], top[2]),
        avg3(top[1], top[2], top[3]),
        avg3(top[2], top[3], top[4]),
        avg3(top[3], top[4], top[5]),
    };

    for (0..4) |y| {
        const base = y * stride;
        @memcpy(dst[base .. base + 4], &vals);
    }
}

/// Horizontal prediction for 4x4
pub fn he4(dst: []u8, stride: usize, left: []const u8, top_left: u8) void {
    const a = top_left;
    const b = left[0];
    const c = left[1];
    const d = left[2];
    const e = left[3];

    const vals = [4]u8{
        avg3(a, b, c),
        avg3(b, c, d),
        avg3(c, d, e),
        avg3(d, e, e),
    };

    for (0..4) |y| {
        const base = y * stride;
        @memset(dst[base .. base + 4], vals[y]);
    }
}

/// TrueMotion prediction for 4x4
pub fn tm4(dst: []u8, stride: usize, top: []const u8, left: []const u8, top_left: u8) void {
    for (0..4) |y| {
        const base = y * stride;
        for (0..4) |x| {
            const pred = @as(i32, left[y]) + @as(i32, top[x]) - @as(i32, top_left);
            dst[base + x] = clip8b(pred);
        }
    }
}

/// Down-Right prediction for 4x4
pub fn rd4(dst: []u8, stride: usize, top: []const u8, left: []const u8, top_left: u8) void {
    const i = left[0];
    const j = left[1];
    const k = left[2];
    const l = left[3];
    const x = top_left;
    const a = top[0];
    const b = top[1];
    const c = top[2];
    const d = top[3];

    dst[0 * stride + 0] = avg3(a, x, i);
    dst[0 * stride + 1] = avg3(b, a, x);
    dst[0 * stride + 2] = avg3(c, b, a);
    dst[0 * stride + 3] = avg3(d, c, b);

    dst[1 * stride + 0] = avg3(x, i, j);
    dst[1 * stride + 1] = avg3(a, x, i);
    dst[1 * stride + 2] = avg3(b, a, x);
    dst[1 * stride + 3] = avg3(c, b, a);

    dst[2 * stride + 0] = avg3(i, j, k);
    dst[2 * stride + 1] = avg3(x, i, j);
    dst[2 * stride + 2] = avg3(a, x, i);
    dst[2 * stride + 3] = avg3(b, a, x);

    dst[3 * stride + 0] = avg3(j, k, l);
    dst[3 * stride + 1] = avg3(i, j, k);
    dst[3 * stride + 2] = avg3(x, i, j);
    dst[3 * stride + 3] = avg3(a, x, i);
}

/// Down-Left prediction for 4x4
pub fn ld4(dst: []u8, stride: usize, top: []const u8) void {
    // Need top[0..7] for this mode
    const a = top[0];
    const b = top[1];
    const c = top[2];
    const d = top[3];
    const e = top[4];
    const f = top[5];
    const g = top[6];
    const h = top[7];

    dst[0 * stride + 0] = avg3(a, b, c);
    dst[0 * stride + 1] = avg3(b, c, d);
    dst[0 * stride + 2] = avg3(c, d, e);
    dst[0 * stride + 3] = avg3(d, e, f);

    dst[1 * stride + 0] = avg3(b, c, d);
    dst[1 * stride + 1] = avg3(c, d, e);
    dst[1 * stride + 2] = avg3(d, e, f);
    dst[1 * stride + 3] = avg3(e, f, g);

    dst[2 * stride + 0] = avg3(c, d, e);
    dst[2 * stride + 1] = avg3(d, e, f);
    dst[2 * stride + 2] = avg3(e, f, g);
    dst[2 * stride + 3] = avg3(f, g, h);

    dst[3 * stride + 0] = avg3(d, e, f);
    dst[3 * stride + 1] = avg3(e, f, g);
    dst[3 * stride + 2] = avg3(f, g, h);
    dst[3 * stride + 3] = avg3(g, h, h);
}

/// Vertical-Right prediction for 4x4
pub fn vr4(dst: []u8, stride: usize, top: []const u8, left: []const u8, top_left: u8) void {
    const i = left[0];
    const j = left[1];
    const k = left[2];
    const x = top_left;
    const a = top[0];
    const b = top[1];
    const c = top[2];
    const d = top[3];

    dst[0 * stride + 0] = avg2(x, a);
    dst[0 * stride + 1] = avg2(a, b);
    dst[0 * stride + 2] = avg2(b, c);
    dst[0 * stride + 3] = avg2(c, d);

    dst[1 * stride + 0] = avg3(i, x, a);
    dst[1 * stride + 1] = avg3(x, a, b);
    dst[1 * stride + 2] = avg3(a, b, c);
    dst[1 * stride + 3] = avg3(b, c, d);

    dst[2 * stride + 0] = avg2(x, a);
    dst[2 * stride + 1] = avg2(a, b);
    dst[2 * stride + 2] = avg2(b, c);
    dst[2 * stride + 3] = avg2(c, d);

    dst[3 * stride + 0] = avg3(k, j, i);
    dst[3 * stride + 1] = avg3(i, x, a);
    dst[3 * stride + 2] = avg3(x, a, b);
    dst[3 * stride + 3] = avg3(a, b, c);
}

/// Vertical-Left prediction for 4x4
pub fn vl4(dst: []u8, stride: usize, top: []const u8) void {
    // Need top[0..7] for this mode
    const a = top[0];
    const b = top[1];
    const c = top[2];
    const d = top[3];
    const e = top[4];
    const f = top[5];
    const g = top[6];
    const h = top[7];
    _ = h; // Unused in this mode

    dst[0 * stride + 0] = avg2(a, b);
    dst[0 * stride + 1] = avg2(b, c);
    dst[0 * stride + 2] = avg2(c, d);
    dst[0 * stride + 3] = avg2(d, e);

    dst[1 * stride + 0] = avg3(a, b, c);
    dst[1 * stride + 1] = avg3(b, c, d);
    dst[1 * stride + 2] = avg3(c, d, e);
    dst[1 * stride + 3] = avg3(d, e, f);

    dst[2 * stride + 0] = avg2(b, c);
    dst[2 * stride + 1] = avg2(c, d);
    dst[2 * stride + 2] = avg2(d, e);
    dst[2 * stride + 3] = avg2(e, f);

    dst[3 * stride + 0] = avg3(b, c, d);
    dst[3 * stride + 1] = avg3(c, d, e);
    dst[3 * stride + 2] = avg3(d, e, f);
    dst[3 * stride + 3] = avg3(e, f, g);
}

/// Horizontal-Down prediction for 4x4
pub fn hd4(dst: []u8, stride: usize, top: []const u8, left: []const u8, top_left: u8) void {
    const i = left[0];
    const j = left[1];
    const k = left[2];
    const l = left[3];
    const x = top_left;
    const a = top[0];
    const b = top[1];
    const c = top[2];

    dst[0 * stride + 0] = avg2(x, i);
    dst[0 * stride + 1] = avg3(i, x, a);
    dst[0 * stride + 2] = avg3(x, a, b);
    dst[0 * stride + 3] = avg3(a, b, c);

    dst[1 * stride + 0] = avg2(i, j);
    dst[1 * stride + 1] = avg3(x, i, j);
    dst[1 * stride + 2] = avg2(x, i);
    dst[1 * stride + 3] = avg3(i, x, a);

    dst[2 * stride + 0] = avg2(j, k);
    dst[2 * stride + 1] = avg3(i, j, k);
    dst[2 * stride + 2] = avg2(i, j);
    dst[2 * stride + 3] = avg3(x, i, j);

    dst[3 * stride + 0] = avg2(k, l);
    dst[3 * stride + 1] = avg3(j, k, l);
    dst[3 * stride + 2] = avg2(j, k);
    dst[3 * stride + 3] = avg3(i, j, k);
}

/// Horizontal-Up prediction for 4x4
pub fn hu4(dst: []u8, stride: usize, left: []const u8) void {
    const i = left[0];
    const j = left[1];
    const k = left[2];
    const l = left[3];

    dst[0 * stride + 0] = avg2(i, j);
    dst[0 * stride + 1] = avg3(i, j, k);
    dst[0 * stride + 2] = avg2(j, k);
    dst[0 * stride + 3] = avg3(j, k, l);

    dst[1 * stride + 0] = avg2(j, k);
    dst[1 * stride + 1] = avg3(j, k, l);
    dst[1 * stride + 2] = avg2(k, l);
    dst[1 * stride + 3] = avg3(k, l, l);

    dst[2 * stride + 0] = avg2(k, l);
    dst[2 * stride + 1] = avg3(k, l, l);
    dst[2 * stride + 2] = l;
    dst[2 * stride + 3] = l;

    dst[3 * stride + 0] = l;
    dst[3 * stride + 1] = l;
    dst[3 * stride + 2] = l;
    dst[3 * stride + 3] = l;
}

test "dc16" {
    var dst: [256]u8 = @splat(0);
    const top: [16]u8 = @splat(100);
    const left: [16]u8 = @splat(100);

    dc16(&dst, 16, &top, &left);

    // Average of 100 for all = (16 + 16*100 + 16*100) >> 5 = 100
    try std.testing.expectEqual(100, dst[0]);
}
