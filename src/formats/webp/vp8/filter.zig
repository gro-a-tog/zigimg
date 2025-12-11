//! VP8 loop filtering (deblocking filter)
//! RFC 6386 Section 15
//! Based on libwebp implementation

const std = @import("std");

/// Clip tables for efficient loop filtering
/// VP8kclip1: clips [-255, 511] to [0, 255]
/// VP8ksclip1: clips [-1020, 1020] to [-128, 127]
/// VP8ksclip2: clips [-112, 112] to [-16, 15]
/// VP8kabs0: abs(x) for x in [-255, 255]

const ClipTables = struct {
    clip1: [255 + 511 + 1]u8,
    sclip1: [1020 + 1020 + 1]i8,
    sclip2: [112 + 112 + 1]i8,
    abs0: [255 + 255 + 1]u8,

    fn init() ClipTables {
        var tables: ClipTables = undefined;

        // Initialize abs0: absolute value table
        for (0..511) |i| {
            const val: i32 = @as(i32, @intCast(i)) - 255;
            tables.abs0[i] = @intCast(if (val < 0) -val else val);
        }

        // Initialize sclip1: signed clip to [-128, 127]
        for (0..2041) |i| {
            const val: i32 = @as(i32, @intCast(i)) - 1020;
            const clipped = if (val < -128) -128 else if (val > 127) 127 else val;
            tables.sclip1[i] = @intCast(clipped);
        }

        // Initialize sclip2: signed clip to [-16, 15]
        for (0..225) |i| {
            const val: i32 = @as(i32, @intCast(i)) - 112;
            const clipped = if (val < -16) -16 else if (val > 15) 15 else val;
            tables.sclip2[i] = @intCast(clipped);
        }

        // Initialize clip1: clip to [0, 255]
        for (0..767) |i| {
            const val: i32 = @as(i32, @intCast(i)) - 255;
            const clipped = if (val < 0) 0 else if (val > 255) 255 else val;
            tables.clip1[i] = @intCast(clipped);
        }

        return tables;
    }

    inline fn getClip1(self: *const ClipTables, val: i32) u8 {
        const idx = val + 255;
        const clamped = if (idx < 0) 0 else if (idx >= 767) 766 else idx;
        return self.clip1[@intCast(clamped)];
    }

    inline fn getSclip1(self: *const ClipTables, val: i32) i8 {
        const idx = val + 1020;
        const clamped = if (idx < 0) 0 else if (idx >= 2041) 2040 else idx;
        return self.sclip1[@intCast(clamped)];
    }

    inline fn getSclip2(self: *const ClipTables, val: i32) i8 {
        const idx = val + 112;
        const clamped = if (idx < 0) 0 else if (idx >= 225) 224 else idx;
        return self.sclip2[@intCast(clamped)];
    }

    inline fn getAbs0(self: *const ClipTables, val: i32) u8 {
        const idx = val + 255;
        const clamped = if (idx < 0) 0 else if (idx >= 511) 510 else idx;
        return self.abs0[@intCast(clamped)];
    }
};

// Global clip tables (initialized once)
var clip_tables: ?ClipTables = null;

fn getClipTables() *const ClipTables {
    if (clip_tables == null) {
        clip_tables = ClipTables.init();
    }
    return &clip_tables.?;
}

//------------------------------------------------------------------------------
// Simple In-loop filtering (Paragraph 15.2)

/// Simple 2-tap filter (for simple filter mode)
/// Note: The passed slice starts 4 pixels before the edge
inline fn doFilter2(p: []u8, step: usize, tables: *const ClipTables) void {
    const p1 = p[2 * step];
    const p0 = p[3 * step];
    const q0 = p[4 * step];
    const q1 = p[5 * step];

    const a = 3 * (@as(i32, q0) - @as(i32, p0)) + tables.getSclip1(@as(i32, p1) - @as(i32, q1));
    const a1 = tables.getSclip2((a + 4) >> 3);
    const a2 = tables.getSclip2((a + 3) >> 3);

    p[3 * step] = tables.getClip1(@as(i32, p0) + a2);
    p[4 * step] = tables.getClip1(@as(i32, q0) - a1);
}

/// Check if filter is needed (simple mode)
/// Note: The passed slice starts 4 pixels before the edge
inline fn needsFilter(p: []const u8, step: usize, thresh2: i32, tables: *const ClipTables) bool {
    const p1 = p[2 * step];
    const p0 = p[3 * step];
    const q0 = p[4 * step];
    const q1 = p[5 * step];

    return (4 * @as(i32, tables.getAbs0(@as(i32, p0) - @as(i32, q0))) +
            @as(i32, tables.getAbs0(@as(i32, p1) - @as(i32, q1)))) <= thresh2;
}

/// Simple vertical filter for 16 pixels
pub fn simpleVFilter16(p: []u8, stride: usize, thresh: u8) void {
    const tables = getClipTables();
    const thresh2 = 2 * @as(i32, thresh) + 1;

    for (0..16) |i| {
        if (needsFilter(p[i..], stride, thresh2, tables)) {
            doFilter2(p[i..], stride, tables);
        }
    }
}

/// Simple horizontal filter for 16 pixels
pub fn simpleHFilter16(p: []u8, stride: usize, thresh: u8) void {
    const tables = getClipTables();
    const thresh2 = 2 * @as(i32, thresh) + 1;

    for (0..16) |i| {
        const row_start = i * stride;
        if (needsFilter(p[row_start..], 1, thresh2, tables)) {
            doFilter2(p[row_start..], 1, tables);
        }
    }
}

/// Simple vertical filter for inner edges (3 inner edges at 4-pixel intervals)
pub fn simpleVFilter16i(p: []u8, stride: usize, thresh: u8) void {
    // Filter internal 4x4 boundaries at rows 4, 8, and 12
    // Each boundary needs -4 offset for the filter
    var k: usize = 1;
    while (k <= 3) : (k += 1) {
        const offset = k * 4 * stride;
        simpleVFilter16(p[offset - 4 * stride..], stride, thresh);
    }
}

/// Simple horizontal filter for inner edges (3 inner edges at 4-pixel intervals)
pub fn simpleHFilter16i(p: []u8, stride: usize, thresh: u8) void {
    // Filter internal 4x4 boundaries at columns 4, 8, and 12
    // Each boundary needs -4 offset for the filter
    var k: usize = 1;
    while (k <= 3) : (k += 1) {
        const offset = k * 4;
        simpleHFilter16(p[offset - 4..], stride, thresh);
    }
}

//------------------------------------------------------------------------------
// Complex In-loop filtering (Paragraph 15.3)

/// 4-tap filter
/// Note: The passed slice starts 4 pixels before the edge
inline fn doFilter4(p: []u8, step: usize, tables: *const ClipTables) void {
    const p1 = p[2 * step];
    const p0 = p[3 * step];
    const q0 = p[4 * step];
    const q1 = p[5 * step];

    const a = 3 * (@as(i32, q0) - @as(i32, p0));
    const a1 = tables.getSclip2((a + 4) >> 3);
    const a2 = tables.getSclip2((a + 3) >> 3);
    const a3 = (a1 + 1) >> 1;

    p[2 * step] = tables.getClip1(@as(i32, p1) + a3);
    p[3 * step] = tables.getClip1(@as(i32, p0) + a2);
    p[4 * step] = tables.getClip1(@as(i32, q0) - a1);
    p[5 * step] = tables.getClip1(@as(i32, q1) - a3);
}

/// 6-tap filter
/// Note: The passed slice starts 4 pixels before the edge
inline fn doFilter6(p: []u8, step: usize, tables: *const ClipTables) void {
    const p2 = p[1 * step];
    const p1 = p[2 * step];
    const p0 = p[3 * step];
    const q0 = p[4 * step];
    const q1 = p[5 * step];
    const q2 = p[6 * step];

    const a = tables.getSclip1(
        3 * (@as(i32, q0) - @as(i32, p0)) +
        tables.getSclip1(@as(i32, p1) - @as(i32, q1))
    );

    // a is in [-128,127], a1 in [-27,27], a2 in [-18,18] and a3 in [-9,9]
    const a1 = (27 * @as(i32, a) + 63) >> 7;
    const a2 = (18 * @as(i32, a) + 63) >> 7;
    const a3 = (9 * @as(i32, a) + 63) >> 7;

    p[1 * step] = tables.getClip1(@as(i32, p2) + a3);
    p[2 * step] = tables.getClip1(@as(i32, p1) + a2);
    p[3 * step] = tables.getClip1(@as(i32, p0) + a1);
    p[4 * step] = tables.getClip1(@as(i32, q0) - a1);
    p[5 * step] = tables.getClip1(@as(i32, q1) - a2);
    p[6 * step] = tables.getClip1(@as(i32, q2) - a3);
}

/// High Edge Variance test
/// Note: The passed slice starts 4 pixels before the edge
inline fn hev(p: []const u8, step: usize, hev_thresh: i32, tables: *const ClipTables) bool {
    const p1 = p[2 * step];
    const p0 = p[3 * step];
    const q0 = p[4 * step];
    const q1 = p[5 * step];

    return (@as(i32, tables.getAbs0(@as(i32, p1) - @as(i32, p0))) > hev_thresh) or
           (@as(i32, tables.getAbs0(@as(i32, q1) - @as(i32, q0))) > hev_thresh);
}

/// Check if complex filter is needed
/// Note: The passed slice starts 4 pixels/rows before the edge, so the edge is at index 4
inline fn needsFilter2(p: []const u8, step: usize, thresh2: i32, ithresh: i32, tables: *const ClipTables) bool {
    // The passed slice starts 4 pixels before the edge
    // p3..p0 are before the edge, q0..q3 are after

    // Safety check: ensure we have enough data
    // We need to access up to p[7 * step], so the slice must have at least 7 * step + 1 elements
    const required_len = 7 * step + 1;
    if (p.len < required_len) {
        // Not enough data - skip filtering
        return false;
    }

    const p3 = p[0];
    const p2 = p[step];
    const p1 = p[2 * step];
    const p0 = p[3 * step];
    const q0 = p[4 * step];
    const q1 = p[5 * step];
    const q2 = p[6 * step];
    const q3 = p[7 * step];

    if ((4 * @as(i32, tables.getAbs0(@as(i32, p0) - @as(i32, q0))) +
        @as(i32, tables.getAbs0(@as(i32, p1) - @as(i32, q1)))) > thresh2) {
        return false;
    }

    return @as(i32, tables.getAbs0(@as(i32, p3) - @as(i32, p2))) <= ithresh and
           @as(i32, tables.getAbs0(@as(i32, p2) - @as(i32, p1))) <= ithresh and
           @as(i32, tables.getAbs0(@as(i32, p1) - @as(i32, p0))) <= ithresh and
           @as(i32, tables.getAbs0(@as(i32, q3) - @as(i32, q2))) <= ithresh and
           @as(i32, tables.getAbs0(@as(i32, q2) - @as(i32, q1))) <= ithresh and
           @as(i32, tables.getAbs0(@as(i32, q1) - @as(i32, q0))) <= ithresh;
}

/// Filter loop using 6-tap or 2-tap filter based on HEV
inline fn filterLoop26(
    p: []u8,
    hstride: usize,
    vstride: usize,
    size: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
    tables: *const ClipTables,
) void {
    const thresh2 = 2 * thresh + 1;
    var offset: usize = 0;

    var i: usize = 0;
    while (i < size) : (i += 1) {
        // Bounds check before slicing
        if (offset > p.len) {
            // Not enough data - this shouldn't happen if caller passed correct slice
            return;
        }
        const ptr = p[offset..];
        if (needsFilter2(ptr, hstride, thresh2, ithresh, tables)) {
            if (hev(ptr, hstride, hev_thresh, tables)) {
                doFilter2(ptr, hstride, tables);
            } else {
                doFilter6(ptr, hstride, tables);
            }
        }
        offset +%= vstride;
    }
}

/// Filter loop using 4-tap or 2-tap filter based on HEV
inline fn filterLoop24(
    p: []u8,
    hstride: usize,
    vstride: usize,
    size: usize,
    thresh: i32,
    ithresh: i32,
    hev_thresh: i32,
    tables: *const ClipTables,
) void {
    const thresh2 = 2 * thresh + 1;
    var offset: usize = 0;

    var i: usize = 0;
    while (i < size) : (i += 1) {
        // Bounds check before slicing
        if (offset > p.len) {
            // Not enough data - this shouldn't happen if caller passed correct slice
            return;
        }
        const ptr = p[offset..];
        if (needsFilter2(ptr, hstride, thresh2, ithresh, tables)) {
            if (hev(ptr, hstride, hev_thresh, tables)) {
                doFilter2(ptr, hstride, tables);
            } else {
                doFilter4(ptr, hstride, tables);
            }
        }
        offset +%= vstride;
    }
}

/// Vertical filter on macroblock edge (16 pixels)
pub fn vFilter16(p: []u8, stride: usize, thresh: u8, ithresh: u8, hev_thresh: u8) void {
    const tables = getClipTables();
    filterLoop26(p, stride, 1, 16, thresh, ithresh, hev_thresh, tables);
}

/// Horizontal filter on macroblock edge (16 pixels)
pub fn hFilter16(p: []u8, stride: usize, thresh: u8, ithresh: u8, hev_thresh: u8) void {
    const tables = getClipTables();
    filterLoop26(p, 1, stride, 16, thresh, ithresh, hev_thresh, tables);
}

/// Vertical filter on inner edges (3 inner edges at 4-pixel intervals)
pub fn vFilter16i(p: []u8, stride: usize, thresh: u8, ithresh: u8, hev_thresh: u8) void {
    const tables = getClipTables();
    // Filter internal 4x4 boundaries at rows 4, 8, and 12
    // Each boundary needs -4 offset for the filter
    var k: usize = 1;
    while (k <= 3) : (k += 1) {
        const offset = k * 4 * stride;
        filterLoop24(p[offset - 4 * stride..], stride, 1, 16, thresh, ithresh, hev_thresh, tables);
    }
}

/// Horizontal filter on inner edges (3 inner edges at 4-pixel intervals)
pub fn hFilter16i(p: []u8, stride: usize, thresh: u8, ithresh: u8, hev_thresh: u8) void {
    const tables = getClipTables();
    // Filter internal 4x4 boundaries at columns 4, 8, and 12
    // Each boundary needs -4 offset for the filter
    var k: usize = 1;
    while (k <= 3) : (k += 1) {
        const offset = k * 4;
        filterLoop24(p[offset - 4..], 1, stride, 16, thresh, ithresh, hev_thresh, tables);
    }
}

/// Vertical filter for 8x8 chroma blocks
pub fn vFilter8(u: []u8, v: []u8, stride: usize, thresh: u8, ithresh: u8, hev_thresh: u8) void {
    const tables = getClipTables();
    filterLoop26(u, stride, 1, 8, thresh, ithresh, hev_thresh, tables);
    filterLoop26(v, stride, 1, 8, thresh, ithresh, hev_thresh, tables);
}

/// Horizontal filter for 8x8 chroma blocks
pub fn hFilter8(u: []u8, v: []u8, stride: usize, thresh: u8, ithresh: u8, hev_thresh: u8) void {
    const tables = getClipTables();
    filterLoop26(u, 1, stride, 8, thresh, ithresh, hev_thresh, tables);
    filterLoop26(v, 1, stride, 8, thresh, ithresh, hev_thresh, tables);
}

/// Vertical filter for inner edges of 8x8 chroma blocks
/// u and v should point to the start of the 8x8 block
pub fn vFilter8i(u: []u8, v: []u8, stride: usize, thresh: u8, ithresh: u8, hev_thresh: u8) void {
    const tables = getClipTables();
    // Filter at row 4 boundary. We need to pass a slice starting 4 pixels before
    // the edge, so we start at row 0 (4 rows before the edge at row 4).
    filterLoop24(u, stride, 1, 8, thresh, ithresh, hev_thresh, tables);
    filterLoop24(v, stride, 1, 8, thresh, ithresh, hev_thresh, tables);
}

/// Horizontal filter for inner edges of 8x8 chroma blocks
/// u and v should point to the start of the 8x8 block
pub fn hFilter8i(u: []u8, v: []u8, stride: usize, thresh: u8, ithresh: u8, hev_thresh: u8) void {
    const tables = getClipTables();
    // Filter at column 4 boundary. We need to pass a slice starting 4 pixels before
    // the edge, so we start at column 0 (4 columns before the edge at column 4).
    filterLoop24(u, 1, stride, 8, thresh, ithresh, hev_thresh, tables);
    filterLoop24(v, 1, stride, 8, thresh, ithresh, hev_thresh, tables);
}

test "clip tables initialization" {
    const tables = getClipTables();

    // Test clip1: should clip to [0, 255]
    try std.testing.expectEqual(@as(u8, 0), tables.getClip1(-100));
    try std.testing.expectEqual(@as(u8, 128), tables.getClip1(128));
    try std.testing.expectEqual(@as(u8, 255), tables.getClip1(500));

    // Test sclip1: should clip to [-128, 127]
    try std.testing.expectEqual(@as(i8, -128), tables.getSclip1(-2000));
    try std.testing.expectEqual(@as(i8, 0), tables.getSclip1(0));
    try std.testing.expectEqual(@as(i8, 127), tables.getSclip1(2000));

    // Test abs0
    try std.testing.expectEqual(@as(u8, 100), tables.getAbs0(-100));
    try std.testing.expectEqual(@as(u8, 100), tables.getAbs0(100));
    try std.testing.expectEqual(@as(u8, 0), tables.getAbs0(0));
}
