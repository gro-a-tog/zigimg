//! Files that ask for more memory than any picture may take, and reading a part
//! of them.
const std = @import("std");
const zigimg = @import("zigimg");
const Image = zigimg.Image;

test "a picture of more bytes than the limit is told from a damaged one" {
    try std.testing.expectEqual(1 << 28, Image.countPixels(1 << 14, 1 << 14, .rgba32, 1));
    try std.testing.expectError(error.ImageTooBig, Image.countPixels(1 << 14, 1 << 14, .rgba32, 2));
    try std.testing.expectError(error.ImageTooBig, Image.countPixels((1 << 14) + 1, 1 << 14, .rgba32, 1));
    try std.testing.expectError(error.ImageTooBig, Image.countPixels(std.math.maxInt(usize), 2, .grayscale8, 1));
    try std.testing.expectError(error.InvalidData, Image.countPixels(0, 1 << 14, .rgba32, 1));
}

/// Puts `patch` in place of the bytes of `file` at `offset`.
fn patched(comptime file: []const u8, comptime offset: usize, comptime patch: []const u8) []const u8 {
    return file[0..offset] ++ patch ++ file[offset + patch.len ..];
}

test "a small file of 65535 by 65535 pixels takes no memory" {
    @setEvalBranchQuota(100_000);
    const small = "fixtures/small/";
    const tiff = @embedFile(small ++ "rgb.tiff");
    const tiff_width = comptime std.mem.indexOf(u8, tiff, "\x00\x01\x03\x00\x01\x00\x00\x00").? + 8;
    const tiff_height = tiff_width + 12;
    const jpeg = @embedFile("fixtures/jpeg/blend_420.jpg");
    const jpeg_size = comptime std.mem.indexOf(u8, jpeg, "\xff\xc0").? + 5;
    // A codestream of its size and of the metadata that most have
    const jxl_header: [4]u8 = @bitCast(std.mem.nativeToLittle(u32, (2 << 1) | (65534 << 3) | (1 << 21) | (1 << 24)));

    const files = [_][]const u8{
        patched(@embedFile(small ++ "rgba.bmp"), 18, "\xff\xff\x00\x00\xff\xff\x00\x00"),
        patched(@embedFile(small ++ "rgba.ff"), 8, "\x00\x00\xff\xff\x00\x00\xff\xff"),
        patched(@embedFile(small ++ "palette_rle.iff"), 20, "\xff\xff\xff\xff"),
        patched(jpeg, jpeg_size, "\xff\xff\xff\xff"),
        "\xff\x0a" ++ jxl_header ++ @as([32]u8, @splat(0)),
        "P7\nWIDTH 65535\nHEIGHT 65535\nDEPTH 3\nMAXVAL 255\nTUPLTYPE RGB\nENDHDR\n",
        "P4\n65535 65535\n",
        "P5\n65535 65535\n255\n",
        "P6\n65535 65535\n255\n",
        patched(@embedFile(small ++ "bilevel.pcx"), 8, "\xfe\xff\xfe\xff"),
        patched(@embedFile(small ++ "rgb.qoi"), 4, "\x00\x00\xff\xff\x00\x00\xff\xff"),
        patched(@embedFile(small ++ "bilevel.ras"), 4, "\x00\x00\xff\xff\x00\x00\xff\xff"),
        patched(@embedFile(small ++ "gray_rle.sgi"), 6, "\xff\xff\xff\xff"),
        patched(@embedFile(small ++ "palette_rle.tga"), 12, "\xff\xff\xff\xff"),
        patched(patched(tiff, tiff_width, "\xff\xff"), tiff_height, "\xff\xff"),
        "RIFF\x40\x00\x00\x00WEBPVP8X\x0a\x00\x00\x00\x00\x00\x00\x00\xfe\xff\x00\xfe\xff\x00" ++
            @embedFile("fixtures/webp/lossy_16x16.webp")[12..],
        "#define a_width 65535\n#define a_height 65535\nstatic unsigned char a_bits[] = { 0x01 };\n",
    };
    for (files, 0..) |bytes, i| {
        errdefer std.debug.print("in the file {d}\n", .{i});
        var failing: std.testing.FailingAllocator = .init(std.testing.allocator, .{});
        try std.testing.expectError(error.ImageTooBig, Image.fromMemory(failing.allocator(), bytes));
        try std.testing.expect(failing.allocated_bytes < 1 << 20);
    }
}

test "the first frames of an animation are those of the whole" {
    const gpa = std.testing.allocator;
    for ([_][]const u8{
        @embedFile("fixtures/small/animation.gif"),
        @embedFile("fixtures/png/animation_16x12.png"),
        @embedFile("fixtures/webp/animation_64x48.webp"),
        @embedFile("fixtures/jxl/animation_2x2.jxl"),
        @embedFile("fixtures/small/animation.pam"),
    }, 0..) |bytes, i| {
        errdefer std.debug.print("in the file {d}\n", .{i});
        var whole = try Image.fromMemory(gpa, bytes);
        defer whole.deinit(gpa);
        const frames = whole.animation.frames.items;
        try std.testing.expect(frames.len > 2);

        for ([_]usize{ 1, 2, frames.len + 1 }) |max_frames| {
            var part = try Image.fromMemoryOptions(gpa, bytes, .{ .max_frames = max_frames });
            defer part.deinit(gpa);
            try std.testing.expectEqual(whole.width, part.width);
            try std.testing.expectEqual(whole.height, part.height);
            // One picture of a PAM file is no animation
            try std.testing.expectEqual(@min(max_frames, frames.len), @max(part.animation.frames.items.len, 1));
            try std.testing.expectEqualSlices(u8, whole.rawBytes(), part.rawBytes());
            for (part.animation.frames.items, frames[0..part.animation.frames.items.len]) |*frame, *expected| {
                try std.testing.expectEqual(expected.duration, frame.duration);
                try std.testing.expectEqualSlices(u8, expected.pixels.asConstBytes(), frame.pixels.asConstBytes());
            }
        }

        // The end of the file does not matter for the first frame
        var cut = try Image.fromMemoryOptions(gpa, bytes[0 .. bytes.len - 9], .{ .max_frames = 1 });
        cut.deinit(gpa);
    }
}

test "the limit counts the frames that are read" {
    const gpa = std.testing.allocator;
    const original = @embedFile("fixtures/png/animation_16x12.png");
    var bytes = original.*;
    const control = std.mem.indexOf(u8, &bytes, "acTL").?;
    std.mem.writeInt(u32, bytes[control + 4 ..][0..4], std.math.maxInt(u32), .big);
    std.mem.writeInt(u32, bytes[control + 12 ..][0..4], std.hash.Crc32.hash(bytes[control..][0..12]), .big);
    try std.testing.expectError(error.ImageTooBig, Image.fromMemory(gpa, &bytes));

    var first = try Image.fromMemoryOptions(gpa, &bytes, .{ .max_frames = 1 });
    defer first.deinit(gpa);
    try std.testing.expectEqual(1, first.animation.frames.items.len);
}
