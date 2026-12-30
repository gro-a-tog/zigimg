const std = @import("std");
const zigimg = @import("zigimg");

pub const zigimg_test_allocator = std.testing.allocator;
pub const fixtures_path = "../test-suite/fixtures/";

pub const TestInput = struct {
    x: u32 = 0,
    y: u32 = 0,
    hex: u32 = 0,
};

pub inline fn expectEq(actual: anytype, expected: anytype) !void {
    try std.testing.expectEqual(@as(@TypeOf(actual), expected), actual);
}

pub inline fn expectEqSlice(comptime T: type, actual: []const T, expected: []const T) !void {
    try std.testing.expectEqualSlices(T, expected, actual);
}

pub inline fn expectError(actual: anytype, expected: anyerror) !void {
    try std.testing.expectError(expected, actual);
}

pub inline fn expectApproxEqAbs(actual: anytype, expected: anytype, tolerance: anytype) !void {
    return try std.testing.expectApproxEqAbs(expected, actual, tolerance);
}

pub inline fn expectApproxEqRel(actual: anytype, expected: anytype, tolerance: anytype) !void {
    return try std.testing.expectApproxEqRel(expected, actual, tolerance);
}

pub fn testOpenFile(io: std.Io, file_path: []const u8) !std.Io.File {
    return std.Io.Dir.cwd().openFile(io, file_path, .{}) catch |err|
        if (err == error.FileNotFound) return error.SkipZigTest else return err;
}

pub fn testDetectFormatFromFilePath(io: std.Io, file_path: []const u8, buffer: []u8) !zigimg.Image.Format {
    return zigimg.Image.detectFormatFromFilePath(io, file_path, buffer) catch |err|
        if (err == error.FileNotFound) return error.SkipZigTest else return err;
}

pub fn testImageFromFileWithAllocator(allocator: std.mem.Allocator, io: std.Io, image_path: []const u8, buffer: []u8) !zigimg.Image {
    return zigimg.Image.fromFilePath(allocator, io, image_path, buffer) catch |err|
        if (err == error.FileNotFound) return error.SkipZigTest else return err;
}

pub fn testImageFromFile(io: std.Io, image_path: []const u8, buffer: []u8) !zigimg.Image {
    return testImageFromFileWithAllocator(zigimg_test_allocator, io, image_path, buffer);
}

pub fn testReadFile(io: std.Io, file_path: []const u8, buffer: []u8) ![]u8 {
    return std.Io.Dir.cwd().readFile(io, file_path, buffer) catch |err|
        if (err == error.FileNotFound) return error.SkipZigTest else return err;
}

/// Reads `whole` with each of its bytes changed in turn, and cut off at every
/// fourth of them. A reader may refuse what it gets, and may not crash or leak.
/// `mend`, if any, makes the checksums of the changed bytes right again.
pub fn readDamaged(whole: []const u8, mend: ?*const fn (bytes: []u8) void) !void {
    const gpa = std.testing.allocator;
    const damaged = try gpa.alloc(u8, whole.len);
    defer gpa.free(damaged);
    for (0..whole.len) |i| {
        const original = whole[i];
        const values = [_]u8{ 0, 0x7F, 0xFF, original ^ 0x80, original +% 1 };
        @memcpy(damaged, whole);
        damaged[i] = values[i % values.len];
        if (mend) |mendFn| mendFn(damaged);
        readFixture(gpa, damaged) catch {};
        if (i % 4 == 0) readFixture(gpa, whole[0..i]) catch {};
    }
}

/// Reads `bytes` with each allocation failing in turn. Nothing may leak.
pub fn readWithoutMemory(bytes: []const u8) !void {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, readFixture, .{bytes});
}

fn readFixture(gpa: std.mem.Allocator, bytes: []const u8) !void {
    var image = try zigimg.Image.fromMemory(gpa, bytes);
    image.deinit(gpa);
}

/// Reads files of `fixtures/small`, each of which has to show the raw RGBA
/// that stands beside it. Damaged, it may be refused, and may not crash or
/// leak.
pub fn expectSmall(comptime fixtures: []const [2][]const u8) !void {
    const gpa = std.testing.allocator;
    inline for (fixtures) |fixture| {
        const name, const expected = fixture;
        errdefer std.debug.print("in {s}\n", .{name});
        const bytes = @embedFile("fixtures/small/" ++ name);

        var image = try zigimg.Image.fromMemory(gpa, bytes);
        defer image.deinit(gpa);
        try std.testing.expectEqual(17, image.width);
        try std.testing.expectEqual(5, image.height);
        try image.convert(gpa, .rgba32);
        try std.testing.expectEqualSlices(u8, @embedFile("fixtures/small/" ++ expected ++ ".rgba"), image.rawBytes());

        try readDamaged(bytes, null);
        try readWithoutMemory(bytes);
    }
}
