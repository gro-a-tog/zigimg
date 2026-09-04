//! WebP "ALPH" chunk decoding: alpha plane decompression and spatial
//! prediction (un)filtering, following libwebp (src/dec/alpha_dec.c and
//! src/dsp/filters.c).

const std = @import("std");
const Image = @import("../../Image.zig");
const vp8l = @import("vp8l.zig");

pub const Error = Image.ReadError;

pub const Filter = enum(u2) {
    none = 0,
    horizontal = 1,
    vertical = 2,
    gradient = 3,
};

/// Decodes the payload of an ALPH chunk into a `width * height` alpha plane.
pub fn decode(allocator: std.mem.Allocator, data: []const u8, width: u32, height: u32) Error![]u8 {
    if (data.len < 1) return Error.InvalidData;

    const method = data[0] & 0x03;
    const filter: Filter = @fromBackingInt(@intCast((data[0] >> 2) & 0x03));
    const pre_processing = (data[0] >> 4) & 0x03;
    const reserved = (data[0] >> 6) & 0x03;
    if (method > 1 or pre_processing > 1 or reserved != 0) {
        return Error.InvalidData;
    }

    const payload = data[1..];
    const plane_size = @as(usize, width) * height;

    const plane = if (method == 0) blk: {
        if (payload.len < plane_size) return Error.InvalidData;
        break :blk try allocator.dupe(u8, payload[0..plane_size]);
    } else try vp8l.decodeAlpha(allocator, payload, width, height);
    errdefer allocator.free(plane);

    if (plane.len != plane_size) return Error.InvalidData;

    unfilter(plane, width, height, filter);
    return plane;
}

/// Reverses the spatial prediction filter, in place.
pub fn unfilter(plane: []u8, width: u32, height: u32, filter: Filter) void {
    if (filter == .none or width == 0 or height == 0) return;

    const w: usize = width;
    // First row is always left-predicted.
    horizontalUnfilterRow(null, plane[0..w]);

    var y: usize = 1;
    while (y < height) : (y += 1) {
        const prev = plane[(y - 1) * w .. y * w];
        const row = plane[y * w .. (y + 1) * w];
        switch (filter) {
            .none => unreachable,
            .horizontal => horizontalUnfilterRow(prev, row),
            .vertical => {
                for (row, prev) |*out, top| {
                    out.* +%= top;
                }
            },
            .gradient => {
                var top = prev[0];
                var top_left = top;
                var left = top;
                for (row, 0..) |*out, i| {
                    top = prev[i];
                    left = out.* +% gradientPredictor(left, top, top_left);
                    top_left = top;
                    out.* = left;
                }
            },
        }
    }
}

fn horizontalUnfilterRow(prev: ?[]const u8, row: []u8) void {
    var pred: u8 = if (prev) |p| p[0] else 0;
    for (row) |*out| {
        out.* +%= pred;
        pred = out.*;
    }
}

inline fn gradientPredictor(a: u8, b: u8, c: u8) u8 {
    const g = @as(i32, a) + @as(i32, b) - @as(i32, c);
    return @intCast(std.math.clamp(g, 0, 255));
}

test "alpha unfilter horizontal" {
    var plane = [_]u8{ 10, 1, 1, 5, 1, 1 };
    unfilter(&plane, 3, 2, .horizontal);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 10, 11, 12, 15, 16, 17 }, &plane);
}

test "alpha unfilter vertical" {
    var plane = [_]u8{ 10, 1, 1, 5, 1, 1 };
    unfilter(&plane, 3, 2, .vertical);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 10, 11, 12, 15, 12, 13 }, &plane);
}

test "alpha unfilter gradient" {
    var plane = [_]u8{ 10, 1, 1, 5, 1, 1 };
    unfilter(&plane, 3, 2, .gradient);
    // row 0: 10, 11, 12; row 1: 15 (from top), then 15+11-10+1=17, 17+12-11+1=19
    try std.testing.expectEqualSlices(u8, &[_]u8{ 10, 11, 12, 15, 17, 19 }, &plane);
}
