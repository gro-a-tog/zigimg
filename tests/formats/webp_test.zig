const std = @import("std");
const zigimg = @import("zigimg");
const helpers = @import("../helpers.zig");

const color = zigimg.color;

test "WebP: decode simple lossless red 4x4" {
    const webp_data = @embedFile("../fixtures/webp/red_4x4_lossless.webp");

    var image = try zigimg.Image.fromMemory(helpers.zigimg_test_allocator, webp_data);
    defer image.deinit(helpers.zigimg_test_allocator);

    try std.testing.expectEqual(@as(usize, 4), image.width);
    try std.testing.expectEqual(@as(usize, 4), image.height);

    // Check pixel values - should be red (255, 0, 0, 255)
    switch (image.pixels) {
        .rgba32 => |data| {
            // All 16 pixels should be red
            for (data) |pixel| {
                try std.testing.expectEqual(@as(u8, 255), pixel.r);
                try std.testing.expectEqual(@as(u8, 0), pixel.g);
                try std.testing.expectEqual(@as(u8, 0), pixel.b);
                try std.testing.expectEqual(@as(u8, 255), pixel.a);
            }
        },
        else => return error.UnexpectedPixelFormat,
    }
}

test "WebP: decode simple lossless blue 8x8" {
    const webp_data = @embedFile("../fixtures/webp/blue_8x8_lossless.webp");

    var image = try zigimg.Image.fromMemory(helpers.zigimg_test_allocator, webp_data);
    defer image.deinit(helpers.zigimg_test_allocator);

    try std.testing.expectEqual(@as(usize, 8), image.width);
    try std.testing.expectEqual(@as(usize, 8), image.height);

    // Check pixel values - should be blue (0, 0, 255, 255)
    switch (image.pixels) {
        .rgba32 => |data| {
            try std.testing.expectEqual(@as(usize, 64), data.len);
            for (data) |pixel| {
                try std.testing.expectEqual(@as(u8, 0), pixel.r);
                try std.testing.expectEqual(@as(u8, 0), pixel.g);
                try std.testing.expectEqual(@as(u8, 255), pixel.b);
                try std.testing.expectEqual(@as(u8, 255), pixel.a);
            }
        },
        else => return error.UnexpectedPixelFormat,
    }
}

test "WebP: decode gradient 16x16" {
    const webp_data = @embedFile("../fixtures/webp/gradient_16x16_lossless.webp");

    var image = try zigimg.Image.fromMemory(helpers.zigimg_test_allocator, webp_data);
    defer image.deinit(helpers.zigimg_test_allocator);

    try std.testing.expectEqual(@as(usize, 16), image.width);
    try std.testing.expectEqual(@as(usize, 16), image.height);

    // Verify it's rgba32 format
    switch (image.pixels) {
        .rgba32 => |data| {
            try std.testing.expectEqual(@as(usize, 256), data.len);
            // First pixel should be red-ish, last pixel should be blue-ish
            try std.testing.expect(data[0].r > data[0].b);
            try std.testing.expect(data[255].b > data[255].r);
        },
        else => return error.UnexpectedPixelFormat,
    }
}
