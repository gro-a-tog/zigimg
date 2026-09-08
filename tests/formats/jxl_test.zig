const std = @import("std");
const zigimg = @import("zigimg");
const helpers = @import("../helpers.zig");

const color = zigimg.color;
const Image = zigimg.Image;
const jxl = zigimg.formats.jxl;

// Reference sample data was produced with libjxl 0.12.0 (see
// tests/fixtures/jxl/gen.sh and jxl_dump.c).

const lossless_rgb_32x32 = @embedFile("../fixtures/jxl/lossless_rgb_32x32.jxl");
const lossless_rgba16_32x32 = @embedFile("../fixtures/jxl/lossless_rgba16_32x32.jxl");
const lossless_gray16_32x32 = @embedFile("../fixtures/jxl/lossless_gray16_32x32.jxl");
const lossless_float_32x32 = @embedFile("../fixtures/jxl/lossless_float_32x32.jxl");
const lossy_rgb_32x32 = @embedFile("../fixtures/jxl/lossy_rgb_32x32.jxl");
const jpeg_16x8 = @embedFile("../fixtures/jxl/jpeg_16x8.jxl");
const animation_2x2 = @embedFile("../fixtures/jxl/animation_2x2.jxl");

fn decode(data: []const u8) !Image {
    return Image.fromMemory(helpers.zigimg_test_allocator, data);
}

fn openDecoder(data: []const u8) !jxl.Decoder {
    return jxl.Decoder.init(helpers.zigimg_test_allocator, data, .{});
}

test "JPEG XL: detect format" {
    try helpers.expectEq(try Image.detectFormatFromMemory(lossless_rgb_32x32), .jxl);
    try helpers.expectEq(try Image.detectFormatFromMemory(lossy_rgb_32x32), .jxl);
    // Container file.
    try helpers.expectEq(try Image.detectFormatFromMemory(jpeg_16x8), .jxl);

    // Other ISO box files (here an HEIF file type box) are not JPEG XL.
    const heif = [_]u8{ 0, 0, 0, 0x18, 'f', 't', 'y', 'p', 'h', 'e', 'i', 'c', 0, 0, 0, 0, 'm', 'i', 'f', '1', 'h', 'e', 'i', 'c' } ++ @as([16]u8, @splat(0));
    if (Image.detectFormatFromMemory(&heif)) |format| {
        try std.testing.expect(format != .jxl);
    } else |_| {}
}

test "JPEG XL: image header of a lossless RGB codestream" {
    var decoder = try openDecoder(lossless_rgb_32x32);
    defer decoder.deinit();
    try helpers.expectEq(decoder.width(), 32);
    try helpers.expectEq(decoder.height(), 32);
    const metadata = decoder.metadata();
    try std.testing.expect(!metadata.xyb_encoded);
    try helpers.expectEq(metadata.bit_depth.bitsPerSample(), 8);
    try std.testing.expect(!metadata.bit_depth.isFloat());
    // The PngSuite source carries a linear gamma.
    try helpers.expectEq(metadata.color_encoding.color_space, .rgb);
    try helpers.expectEq(metadata.color_encoding.white_point, .d65);
    try helpers.expectEq(metadata.color_encoding.primaries, .srgb);
    try helpers.expectEq(metadata.color_encoding.transfer_function, .linear);
    try std.testing.expect(!metadata.color_encoding.want_icc);
    try helpers.expectEq(metadata.colorChannels(), 3);
    try helpers.expectEq(metadata.alphaChannel(), null);
    try std.testing.expect(metadata.animation == null);
    try helpers.expectEq(metadata.orientation, 1);
}

test "JPEG XL: image header with alpha, 16-bit and float samples" {
    var rgba16 = try openDecoder(lossless_rgba16_32x32);
    defer rgba16.deinit();
    try helpers.expectEq(rgba16.metadata().bit_depth.bitsPerSample(), 16);
    try helpers.expectEq(rgba16.metadata().alphaChannel(), 0);
    try helpers.expectEq(rgba16.metadata().extra_channels.len, 1);
    try std.testing.expect(!rgba16.metadata().extra_channels[0].type.alpha.premultiplied);

    var gray16 = try openDecoder(lossless_gray16_32x32);
    defer gray16.deinit();
    try std.testing.expect(gray16.metadata().isGrayscale());
    try helpers.expectEq(gray16.metadata().colorChannels(), 1);
    try helpers.expectEq(gray16.metadata().bit_depth.bitsPerSample(), 16);

    var float = try openDecoder(lossless_float_32x32);
    defer float.deinit();
    try std.testing.expect(float.metadata().bit_depth.isFloat());
    try helpers.expectEq(float.metadata().bit_depth.float.bits_per_sample, 32);
    try helpers.expectEq(float.metadata().bit_depth.float.exp_bits, 8);
}

test "JPEG XL: image header of XYB and JPEG-recompressed images" {
    var lossy = try openDecoder(lossy_rgb_32x32);
    defer lossy.deinit();
    try std.testing.expect(lossy.metadata().xyb_encoded);
    try helpers.expectEq(lossy.metadata().color_encoding.transfer_function, .linear);

    var jpeg = try openDecoder(jpeg_16x8);
    defer jpeg.deinit();
    try helpers.expectEq(jpeg.width(), 16);
    try helpers.expectEq(jpeg.height(), 8);
    try std.testing.expect(!jpeg.metadata().xyb_encoded);
    try std.testing.expect(jpeg.metadata().color_encoding.isSrgb());
    try std.testing.expect(jpeg.container.has_jpeg_reconstruction);
    // cjxl writes the codestream as two partial codestream boxes around the reconstruction data.
    try std.testing.expect(jpeg.container.owns_codestream);
}

test "JPEG XL: animation header" {
    var decoder = try openDecoder(animation_2x2);
    defer decoder.deinit();
    try helpers.expectEq(decoder.width(), 2);
    try helpers.expectEq(decoder.height(), 2);
    const animation = decoder.metadata().animation orelse return error.TestExpectedAnimation;
    try std.testing.expect(animation.tps_numerator > 0);
    try std.testing.expect(animation.tps_denominator > 0);
}

test "JPEG XL: invalid data" {
    try std.testing.expectError(error.InvalidData, openDecoder(jxl.CONTAINER_SIGNATURE ++ "junk"));
    try std.testing.expectError(error.EndOfStream, openDecoder(lossless_rgb_32x32[0..2]));
}
