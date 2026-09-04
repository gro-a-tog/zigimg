const std = @import("std");
const zigimg = @import("zigimg");
const helpers = @import("../helpers.zig");

const color = zigimg.color;
const Image = zigimg.Image;

// Reference pixel data was produced with libwebp (dwebp 1.6.0, and its
// animation decoder for the animated file).

const lossy_16x16 = @embedFile("../fixtures/webp/lossy_16x16.webp");
const lossy_48x48 = @embedFile("../fixtures/webp/lossy_48x48.webp");
const lossy_alpha_32x32 = @embedFile("../fixtures/webp/lossy_alpha_32x32.webp");

fn decode(data: []const u8) !Image {
    return Image.fromMemory(helpers.zigimg_test_allocator, data);
}

fn expectRgba32(image: Image, width: usize, height: usize, expected: []const u8) !void {
    try helpers.expectEq(image.width, width);
    try helpers.expectEq(image.height, height);
    try std.testing.expect(image.pixels == .rgba32);
    try std.testing.expectEqualSlices(u8, expected, std.mem.sliceAsBytes(image.pixels.rgba32));
}

fn expectRgb24(image: Image, width: usize, height: usize, expected: []const u8) !void {
    try helpers.expectEq(image.width, width);
    try helpers.expectEq(image.height, height);
    try std.testing.expect(image.pixels == .rgb24);
    try std.testing.expectEqualSlices(u8, expected, std.mem.sliceAsBytes(image.pixels.rgb24));
}

fn expectRgb24Crc(image: Image, width: usize, height: usize, expected_crc: u32) !void {
    try helpers.expectEq(image.width, width);
    try helpers.expectEq(image.height, height);
    try std.testing.expect(image.pixels == .rgb24);
    try helpers.expectEq(std.hash.Crc32.hash(std.mem.sliceAsBytes(image.pixels.rgb24)), expected_crc);
}

fn expectDecodeError(data: []const u8, expected_error: ?anyerror) !void {
    if (decode(data)) |decoded| {
        var image = decoded;
        image.deinit(helpers.zigimg_test_allocator);
        return error.TestExpectedError;
    } else |err| {
        if (expected_error) |expected| {
            try std.testing.expectEqual(expected, @as(anyerror, err));
        }
    }
}

test "WebP: detect format" {
    try helpers.expectEq(try Image.detectFormatFromMemory(lossy_16x16), .webp);
    try helpers.expectEq(try Image.detectFormatFromMemory(lossy_alpha_32x32), .webp);
    try helpers.expectEq(try Image.detectFormatFromMemory(@embedFile("../fixtures/webp/lossless_alpha_32x32.webp")), .webp);

    // A RIFF file that is not a WebP file must not be detected as WebP.
    const riff_wave = "RIFF\x24\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x44\xac\x00\x00\x88\x58\x01\x00\x02\x00\x10\x00data\x00\x00\x00\x00";
    if (Image.detectFormatFromMemory(riff_wave)) |format| {
        try std.testing.expect(format != .webp);
    } else |_| {}
}

test "WebP: decode simple lossless red 4x4" {
    var image = try decode(@embedFile("../fixtures/webp/red_4x4_lossless.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgba32(image, 4, 4, @embedFile("../fixtures/webp/red_4x4_lossless.rgba"));
    for (image.pixels.rgba32) |pixel| {
        try helpers.expectEq(pixel, color.Rgba32.from.rgba(255, 0, 0, 255));
    }
}

test "WebP: decode simple lossless blue 8x8" {
    var image = try decode(@embedFile("../fixtures/webp/blue_8x8_lossless.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgba32(image, 8, 8, @embedFile("../fixtures/webp/blue_8x8_lossless.rgba"));
}

test "WebP: decode lossless gradient 16x16" {
    var image = try decode(@embedFile("../fixtures/webp/gradient_16x16_lossless.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgba32(image, 16, 16, @embedFile("../fixtures/webp/gradient_16x16_lossless.rgba"));
}

test "WebP: decode lossless with alpha 32x32" {
    var image = try decode(@embedFile("../fixtures/webp/lossless_alpha_32x32.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgba32(image, 32, 32, @embedFile("../fixtures/webp/lossless_alpha_32x32.rgba"));
    // The image fades to transparent
    try helpers.expectEq(image.pixels.rgba32[0].a, 0);
    try helpers.expectEq(image.pixels.rgba32[32 * 32 - 1].a, 255);
}

test "WebP: decode lossless palette (color indexing transform with pixel bundling) 16x16" {
    var image = try decode(@embedFile("../fixtures/webp/lossless_palette_16x16.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgba32(image, 16, 16, @embedFile("../fixtures/webp/lossless_palette_16x16.rgba"));
}

test "WebP: decode lossless photo (predictor, cross-color and subtract green transforms) 64x48" {
    var image = try decode(@embedFile("../fixtures/webp/lossless_photo_64x48.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgba32(image, 64, 48, @embedFile("../fixtures/webp/lossless_photo_64x48.rgba"));
}

test "WebP: decode extended format with ICC profile and EXIF metadata chunks" {
    var image = try decode(@embedFile("../fixtures/webp/lossless_metadata_32x32.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    // Same pixels as the plain file, the metadata chunks are skipped.
    try expectRgba32(image, 32, 32, @embedFile("../fixtures/webp/lossless_alpha_32x32.rgba"));
}

test "WebP: decode lossy 16x16" {
    var image = try decode(lossy_16x16);
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgb24(image, 16, 16, @embedFile("../fixtures/webp/lossy_16x16.rgb"));
}

test "WebP: decode lossy with odd dimensions 17x9" {
    var image = try decode(@embedFile("../fixtures/webp/lossy_17x9.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgb24(image, 17, 9, @embedFile("../fixtures/webp/lossy_17x9.rgb"));
}

test "WebP: decode lossy 48x48 (intra 4x4 modes, segmentation and loop filter)" {
    var image = try decode(lossy_48x48);
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgb24(image, 48, 48, @embedFile("../fixtures/webp/lossy_48x48.rgb"));
}

test "WebP: decode lossy with multiple token partitions and simple loop filter 64x48" {
    var image = try decode(@embedFile("../fixtures/webp/lossy_partitions_64x48.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgb24(image, 64, 48, @embedFile("../fixtures/webp/lossy_partitions_64x48.rgb"));
}

test "WebP: decode lossy with compressed and filtered alpha 32x32" {
    var image = try decode(lossy_alpha_32x32);
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgba32(image, 32, 32, @embedFile("../fixtures/webp/lossy_alpha_32x32.rgba"));
}

test "WebP: decode lossy with uncompressed gradient-filtered alpha 32x32" {
    var image = try decode(@embedFile("../fixtures/webp/lossy_alpha_uncompressed_32x32.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgba32(image, 32, 32, @embedFile("../fixtures/webp/lossy_alpha_uncompressed_32x32.rgba"));
}

test "WebP: decode lossy gradient 64x64" {
    var image = try decode(@embedFile("../fixtures/webp/lossy_gradient_64x64.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgb24Crc(image, 64, 64, 0x0899a3eb);
    try helpers.expectEq(image.pixels.rgb24[0], color.Rgb24.from.rgb(253, 0, 0));
    try helpers.expectEq(image.pixels.rgb24[64 * 64 - 1], color.Rgb24.from.rgb(3, 1, 250));
}

test "WebP: decode lossy gradient 256x256" {
    var image = try decode(@embedFile("../fixtures/webp/lossy_gradient_256x256.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgb24Crc(image, 256, 256, 0xdefa9e3f);
}

test "WebP: decode lossy 512x512" {
    var image = try decode(@embedFile("../fixtures/webp/lossy_512x512.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgb24Crc(image, 512, 512, 0xaecab324);
}

test "WebP: decode lossy 1920x1080" {
    var image = try decode(@embedFile("../fixtures/webp/lossy_1920x1080.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectRgb24Crc(image, 1920, 1080, 0x49442c2c);
}

test "WebP: decode animation with offsets, blending and disposal" {
    var image = try decode(@embedFile("../fixtures/webp/animation_64x48.webp"));
    defer image.deinit(helpers.zigimg_test_allocator);

    const expected = @embedFile("../fixtures/webp/animation_64x48.rgba");
    const frame_size = 64 * 48 * 4;

    try helpers.expectEq(image.width, 64);
    try helpers.expectEq(image.height, 48);
    try std.testing.expect(image.isAnimation());
    try helpers.expectEq(image.animation.loop_count, 2);
    try helpers.expectEq(image.animation.frames.items.len, 3);

    // Every frame is a full canvas, composited like libwebp does.
    for (image.animation.frames.items, 0..) |frame, index| {
        try std.testing.expect(frame.pixels == .rgba32);
        try helpers.expectEq(frame.pixels.rgba32.len, 64 * 48);
        try std.testing.expectEqualSlices(u8, expected[index * frame_size .. (index + 1) * frame_size], std.mem.sliceAsBytes(frame.pixels.rgba32));
    }

    // The first frame is shared with the image pixels.
    try std.testing.expect(image.pixels == .rgba32);
    try std.testing.expect(image.pixels.rgba32.ptr == image.animation.frames.items[0].pixels.rgba32.ptr);

    const frames = image.animation.frames.items;
    try helpers.expectApproxEqAbs(frames[0].duration, 0.1, 0.0001);
    try helpers.expectApproxEqAbs(frames[1].duration, 0.15, 0.0001);
    try helpers.expectApproxEqAbs(frames[2].duration, 0.2, 0.0001);

    // Frame rectangles and disposal methods
    try helpers.expectEq(frames[0].left, 0);
    try helpers.expectEq(frames[0].top, 0);
    try helpers.expectEq(frames[0].frame_width, 64);
    try helpers.expectEq(frames[0].frame_height, 48);
    try helpers.expectEq(frames[0].disposal, 2);
    try helpers.expectEq(frames[1].left, 16);
    try helpers.expectEq(frames[1].top, 8);
    try helpers.expectEq(frames[1].frame_width, 32);
    try helpers.expectEq(frames[1].frame_height, 32);
    try helpers.expectEq(frames[1].disposal, 1);
    try helpers.expectEq(frames[2].left, 40);
    try helpers.expectEq(frames[2].top, 24);
    try helpers.expectEq(frames[2].frame_width, 16);
    try helpers.expectEq(frames[2].frame_height, 16);
    try helpers.expectEq(frames[2].disposal, 2);
}

test "WebP: truncated files are rejected" {
    try expectDecodeError(lossy_48x48[0..100], null);
    try expectDecodeError(lossy_alpha_32x32[0..60], null);
    try expectDecodeError(@embedFile("../fixtures/webp/lossless_photo_64x48.webp")[0..30], null);
    try expectDecodeError(@embedFile("../fixtures/webp/animation_64x48.webp")[0..200], null);
}

test "WebP: invalid data is rejected" {
    // Bad RIFF form type: not detected as WebP anymore
    var bad_magic = lossy_16x16[0..lossy_16x16.len].*;
    bad_magic[8] = 'X';
    try expectDecodeError(&bad_magic, null);

    // Canvas size of the VP8X header not matching the bitstream
    var bad_canvas = lossy_alpha_32x32[0..lossy_alpha_32x32.len].*;
    bad_canvas[12 + 8 + 4] = 40 - 1;
    try expectDecodeError(&bad_canvas, Image.ReadError.InvalidData);

    // Corrupted VP8L signature
    var bad_signature = @embedFile("../fixtures/webp/lossless_alpha_32x32.webp")[0..@embedFile("../fixtures/webp/lossless_alpha_32x32.webp").len].*;
    bad_signature[20] = 0x00;
    try expectDecodeError(&bad_signature, Image.ReadError.InvalidData);
}
