//! Two-dimensional sample storage for the JPEG XL decoder.
//!
//! `Plane` owns a width x height buffer; `View` is a non-owning window into a
//! plane (or into another view) with its own stride, used to address groups,
//! squeezed halves and other sub-rectangles without copying.

const std = @import("std");
const Image = @import("../../Image.zig");

pub const Error = Image.ReadError;

pub fn Plane(comptime T: type) type {
    return struct {
        const Self = @This();

        data: []T,
        width: usize,
        height: usize,

        pub const empty = Self{ .data = &.{}, .width = 0, .height = 0 };

        /// Allocates a zero-filled plane.
        pub fn init(allocator: std.mem.Allocator, width: usize, height: usize) Error!Self {
            const data = try allocator.alloc(T, width * height);
            @memset(data, 0);
            return .{ .data = data, .width = width, .height = height };
        }

        /// Allocates a plane whose every sample the caller will write.
        pub fn initUndefined(allocator: std.mem.Allocator, width: usize, height: usize) Error!Self {
            return .{ .data = try allocator.alloc(T, width * height), .width = width, .height = height };
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator) void {
            allocator.free(self.data);
            self.* = empty;
        }

        pub fn view(self: *const Self) View(T) {
            return .{ .ptr = self.data.ptr, .width = self.width, .height = self.height, .stride = self.width };
        }

        pub inline fn row(self: *const Self, y: usize) []T {
            return self.data[y * self.width ..][0..self.width];
        }
    };
}

pub fn View(comptime T: type) type {
    return struct {
        const Self = @This();

        ptr: [*]T,
        width: usize,
        height: usize,
        stride: usize,

        pub const empty = Self{ .ptr = undefined, .width = 0, .height = 0, .stride = 0 };

        pub inline fn isEmpty(self: Self) bool {
            return self.width == 0 or self.height == 0;
        }

        pub inline fn row(self: Self, y: usize) []T {
            std.debug.assert(y < self.height);
            return self.ptr[y * self.stride ..][0..self.width];
        }

        pub inline fn get(self: Self, x: usize, y: usize) T {
            std.debug.assert(x < self.width and y < self.height);
            return self.ptr[y * self.stride + x];
        }

        pub inline fn set(self: Self, x: usize, y: usize, value: T) void {
            std.debug.assert(x < self.width and y < self.height);
            self.ptr[y * self.stride + x] = value;
        }

        /// A window of `width` x `height` samples starting at (`x`, `y`).
        pub fn sub(self: Self, x: usize, y: usize, width: usize, height: usize) Self {
            std.debug.assert(x + width <= self.width and y + height <= self.height);
            if (width == 0 or height == 0) return empty;
            return .{ .ptr = self.ptr + y * self.stride + x, .width = width, .height = height, .stride = self.stride };
        }

        /// Splits into the columns before `x` and the columns from `x` on.
        pub fn splitHorizontal(self: Self, x: usize) [2]Self {
            std.debug.assert(x <= self.width);
            return .{ self.sub(0, 0, x, self.height), self.sub(x, 0, self.width - x, self.height) };
        }

        /// Splits into the rows before `y` and the rows from `y` on.
        pub fn splitVertical(self: Self, y: usize) [2]Self {
            std.debug.assert(y <= self.height);
            return .{ self.sub(0, 0, self.width, y), self.sub(0, y, self.width, self.height - y) };
        }

        /// Splits into `cols` x `rows` tiles of at most `tile_width` x
        /// `tile_height` samples, in raster order. Tiles outside the view are
        /// empty.
        pub fn tiles(self: Self, allocator: std.mem.Allocator, tile_width: usize, tile_height: usize, cols: usize, rows: usize) Error![]Self {
            const out = try allocator.alloc(Self, cols * rows);
            for (0..rows) |ty| {
                for (0..cols) |tx| {
                    const x = tx * tile_width;
                    const y = ty * tile_height;
                    if (x >= self.width or y >= self.height) {
                        out[ty * cols + tx] = empty;
                    } else {
                        out[ty * cols + tx] = self.sub(x, y, @min(tile_width, self.width - x), @min(tile_height, self.height - y));
                    }
                }
            }
            return out;
        }
    };
}

test "plane views and tiles" {
    var plane = try Plane(i32).init(std.testing.allocator, 5, 3);
    defer plane.deinit(std.testing.allocator);
    for (plane.data, 0..) |*v, i| v.* = @intCast(i);

    const v = plane.view();
    try std.testing.expectEqual(@as(i32, 7), v.get(2, 1));
    const halves = v.splitHorizontal(3);
    try std.testing.expectEqual(@as(usize, 3), halves[0].width);
    try std.testing.expectEqual(@as(usize, 2), halves[1].width);
    try std.testing.expectEqual(@as(i32, 8), halves[1].get(0, 1));
    try std.testing.expectEqualSlices(i32, &[_]i32{ 13, 14 }, halves[1].row(2));

    const tiles = try v.tiles(std.testing.allocator, 2, 2, 3, 2);
    defer std.testing.allocator.free(tiles);
    try std.testing.expectEqual(@as(usize, 6), tiles.len);
    try std.testing.expectEqual(@as(usize, 1), tiles[2].width);
    try std.testing.expectEqual(@as(usize, 1), tiles[3].height);
    try std.testing.expectEqual(@as(i32, 14), tiles[5].get(0, 0));
}
