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

//------------------------------------------------------------------------------
// Lossless (Modular) decoding against the libjxl dumps

fn expectSamples(image: Image, width: usize, height: usize, format: zigimg.PixelFormat, expected: []const u8) !void {
    try helpers.expectEq(image.width, width);
    try helpers.expectEq(image.height, height);
    try helpers.expectEq(std.meta.activeTag(image.pixels), format);
    try std.testing.expectEqualSlices(u8, expected, image.pixels.asConstBytes());
}

fn expectLossless(comptime name: []const u8, width: usize, height: usize, format: zigimg.PixelFormat, comptime reference: []const u8) !void {
    var image = try decode(@embedFile("../fixtures/jxl/" ++ name ++ ".jxl"));
    defer image.deinit(helpers.zigimg_test_allocator);
    try expectSamples(image, width, height, format, @embedFile("../fixtures/jxl/" ++ name ++ "." ++ reference));
}

test "JPEG XL: lossless 8-bit RGB, RGBA, gray and gray+alpha" {
    try expectLossless("lossless_rgb_32x32", 32, 32, .rgb24, "rgb");
    try expectLossless("lossless_rgba_32x32", 32, 32, .rgba32, "rgba");
    try expectLossless("lossless_gray_32x32", 32, 32, .grayscale8, "gray");
    try expectLossless("lossless_graya_32x32", 32, 32, .grayscale8Alpha, "graya");
}

test "JPEG XL: lossless 16-bit" {
    try expectLossless("lossless_gray16_32x32", 32, 32, .grayscale16, "gray16");
    try expectLossless("lossless_rgb16_32x32", 32, 32, .rgb48, "rgb16");
    try expectLossless("lossless_rgba16_32x32", 32, 32, .rgba64, "rgba16");
}

test "JPEG XL: lossless palette" {
    try expectLossless("lossless_palette_32x32", 32, 32, .rgb24, "rgb");
}

test "JPEG XL: lossless photo at different efforts" {
    try expectLossless("lossless_photo_e1_64x48", 64, 48, .rgb24, "rgb");
    try expectLossless("lossless_photo_e3_64x48", 64, 48, .rgb24, "rgb");
    try expectLossless("lossless_photo_e7_64x48", 64, 48, .rgb24, "rgb");
    try expectLossless("lossless_photo_e9_64x48", 64, 48, .rgb24, "rgb");
}

test "JPEG XL: lossless multi-group" {
    try expectLossless("lossless_photo_300x200", 300, 200, .rgb24, "rgb");
    try expectLossless("lossless_group_order_300x200", 300, 200, .rgb24, "rgb");
}

test "JPEG XL: lossless float" {
    var image = try decode(@embedFile("../fixtures/jxl/lossless_float_32x32.jxl"));
    defer image.deinit(helpers.zigimg_test_allocator);
    try helpers.expectEq(image.width, 32);
    try helpers.expectEq(image.height, 32);
    try std.testing.expect(image.pixels == .float32);
    const expected = std.mem.bytesAsSlice(f32, @as([]align(4) const u8, @alignCast(@embedFile("../fixtures/jxl/lossless_float_32x32.rgbf"))));
    for (image.pixels.float32, 0..) |pixel, i| {
        try helpers.expectEq(pixel.r, expected[3 * i]);
        try helpers.expectEq(pixel.g, expected[3 * i + 1]);
        try helpers.expectEq(pixel.b, expected[3 * i + 2]);
        try helpers.expectEq(pixel.a, 1.0);
    }
}

//------------------------------------------------------------------------------
// Lossy (VarDCT and lossy Modular) decoding against the libjxl dumps

/// Compares 8-bit samples with a tolerance in levels and reports the worst
/// difference on failure.
fn expectLossy(comptime name: []const u8, width: usize, height: usize, format: zigimg.PixelFormat, comptime reference: []const u8, max_levels: u8) !void {
    var image = try decode(@embedFile("../fixtures/jxl/" ++ name ++ ".jxl"));
    defer image.deinit(helpers.zigimg_test_allocator);
    try helpers.expectEq(image.width, width);
    try helpers.expectEq(image.height, height);
    try helpers.expectEq(std.meta.activeTag(image.pixels), format);
    const expected = @embedFile("../fixtures/jxl/" ++ name ++ "." ++ reference);
    const actual = image.pixels.asConstBytes();
    try helpers.expectEq(actual.len, expected.len);
    var worst: u8 = 0;
    for (actual, expected) |a, e| worst = @max(worst, @max(a, e) - @min(a, e));
    if (worst > max_levels) {
        std.debug.print("{s}: worst difference {d} levels, allowed {d}\n", .{ name, worst, max_levels });
        return error.TestExpectedApproxEq;
    }
}

test "JPEG XL: VarDCT without restoration filters" {
    try expectLossy("lossy_nofilters_64x48", 64, 48, .rgb24, "rgb", 1);
}

test "JPEG XL: VarDCT from recompressed JPEG" {
    try expectLossy("jpeg_16x8", 16, 8, .rgb24, "rgb", 0);
    try expectLossy("jpeg_420", 32, 32, .rgb24, "rgb", 1);
}

test "JPEG XL: lossy Modular (squeeze) in XYB" {
    try expectLossy("lossy_modular_64x48", 64, 48, .rgb24, "rgb", 1);
}

test "JPEG XL: VarDCT with restoration filters" {
    try expectLossy("lossy_rgb_32x32", 32, 32, .rgb24, "rgb", 1);
    try expectLossy("lossy_gray_32x32", 32, 32, .grayscale8, "gray", 1);
    try expectLossy("lossy_epf3_64x48", 64, 48, .rgb24, "rgb", 1);
    try expectLossy("lossy_tiles_96x64", 96, 64, .rgb24, "rgb", 1);
    try expectLossy("lossy_photo_300x200", 300, 200, .rgb24, "rgb", 1);
}

test "JPEG XL: VarDCT with upsampling" {
    try expectLossy("lossy_resampling2_256x256", 256, 256, .rgb24, "rgb", 2);
    try expectLossy("lossy_resampling4_64x48", 64, 48, .rgb24, "rgb", 2);
}

//------------------------------------------------------------------------------
// Frame features and multi-frame images

test "JPEG XL: patches" {
    try expectLossless("lossless_tiles_96x64", 96, 64, .rgb24, "rgb");
}

test "JPEG XL: splines and noise" {
    try expectLossy("lossy_dots_64x48", 64, 48, .rgb24, "rgb", 1);
    try expectLossy("lossy_noise_256x256", 256, 256, .rgb24, "rgb", 1);
}

test "JPEG XL: progressive frames" {
    try expectLossy("lossy_progressive_300x200", 300, 200, .rgb24, "rgb", 1);
    try expectLossy("lossy_progressive_dc_300x200", 300, 200, .rgb24, "rgb", 1);
}

/// Compares every frame of an animation with the concatenated frame dump.
fn expectAnimation(comptime name: []const u8, width: usize, height: usize, num_frames: usize, duration: f32, max_levels: u8) !void {
    var image = try decode(@embedFile("../fixtures/jxl/" ++ name ++ ".jxl"));
    defer image.deinit(helpers.zigimg_test_allocator);
    try helpers.expectEq(image.width, width);
    try helpers.expectEq(image.height, height);
    try helpers.expectEq(image.animation.frames.items.len, num_frames);
    try helpers.expectEq(image.animation.loop_count, Image.AnimationLoopInfinite);
    const expected = @embedFile("../fixtures/jxl/" ++ name ++ ".rgb");
    const frame_bytes = width * height * 3;
    try helpers.expectEq(expected.len, frame_bytes * num_frames);
    for (image.animation.frames.items, 0..) |frame, i| {
        try helpers.expectApproxEqAbs(frame.duration, duration, 1e-4);
        try helpers.expectEq(std.meta.activeTag(frame.pixels), .rgb24);
        const actual = frame.pixels.asConstBytes();
        try helpers.expectEq(actual.len, frame_bytes);
        var worst: u8 = 0;
        for (actual, expected[i * frame_bytes ..][0..frame_bytes]) |a, e| worst = @max(worst, @max(a, e) - @min(a, e));
        if (worst > max_levels) {
            std.debug.print("{s}: frame {d} worst difference {d} levels, allowed {d}\n", .{ name, i, worst, max_levels });
            return error.TestExpectedApproxEq;
        }
    }
    // The first frame is shared with the image pixels.
    try std.testing.expect(image.pixels.asConstBytes().ptr == image.animation.frames.items[0].pixels.asConstBytes().ptr);
}

test "JPEG XL: animations" {
    try expectAnimation("animation_2x2", 2, 2, 4, 0.5, 0);
    try expectAnimation("animation_64x48", 64, 48, 15, 0.04, 0);
    try expectAnimation("animation_lossy_64x48", 64, 48, 15, 0.04, 1);
}

//------------------------------------------------------------------------------
// Multithreaded decoding

/// Decodes with concurrent groups and filter strips and expects exactly the
/// samples of the serial decode.
fn expectThreadedMatches(comptime name: []const u8) !void {
    const data = @embedFile("../fixtures/jxl/" ++ name ++ ".jxl");
    var serial = try Image.fromMemory(helpers.zigimg_test_allocator, data);
    defer serial.deinit(helpers.zigimg_test_allocator);

    var threaded = std.Io.Threaded.init(helpers.zigimg_test_allocator, .{ .async_limit = .limited(4) });
    defer threaded.deinit();
    var decoder = try jxl.Decoder.init(helpers.zigimg_test_allocator, data, .{ .io = threaded.io(), .max_threads = 4 });
    defer decoder.deinit();
    var image = try decoder.decode();
    defer image.deinit(helpers.zigimg_test_allocator);
    try helpers.expectEq(image.width, serial.width);
    try helpers.expectEq(image.height, serial.height);
    try std.testing.expectEqualSlices(u8, serial.pixels.asConstBytes(), image.pixels.asConstBytes());
}

test "JPEG XL: threaded decoding matches serial decoding" {
    try expectThreadedMatches("lossless_photo_300x200");
    try expectThreadedMatches("lossless_group_order_300x200");
    try expectThreadedMatches("lossy_photo_300x200");
    try expectThreadedMatches("lossy_epf3_64x48");
    try expectThreadedMatches("lossy_progressive_300x200");
    try expectThreadedMatches("lossy_resampling2_256x256");
    try expectThreadedMatches("animation_64x48");
}

//------------------------------------------------------------------------------
// Robustness

/// Decoding damaged data may fail with any error, but must neither crash
/// nor leak. A small limit keeps damaged headers from claiming memory.
fn expectRobust(data: []const u8) !void {
    var decoder = jxl.Decoder.init(helpers.zigimg_test_allocator, data, .{ .max_samples = 1 << 24 }) catch return;
    defer decoder.deinit();
    var image = decoder.decode() catch return;
    image.deinit(helpers.zigimg_test_allocator);
}

test "JPEG XL: truncated and corrupted files are rejected without crashing" {
    const fixtures = [_][]const u8{
        lossless_rgb_32x32,
        lossless_rgba16_32x32,
        lossless_float_32x32,
        lossy_rgb_32x32,
        jpeg_16x8,
        animation_2x2,
        @embedFile("../fixtures/jxl/lossless_palette_32x32.jxl"),
        @embedFile("../fixtures/jxl/lossless_tiles_96x64.jxl"),
        @embedFile("../fixtures/jxl/lossy_tiles_96x64.jxl"),
        @embedFile("../fixtures/jxl/lossy_resampling4_64x48.jxl"),
        @embedFile("../fixtures/jxl/lossy_dots_64x48.jxl"),
        @embedFile("../fixtures/jxl/lossy_epf3_64x48.jxl"),
        @embedFile("../fixtures/jxl/lossless_group_order_300x200.jxl"),
        @embedFile("../fixtures/jxl/lossy_progressive_300x200.jxl"),
    };
    var prng = std.Random.DefaultPrng.init(0x6a786c);
    const random = prng.random();
    for (fixtures) |data| {
        // Truncations at forty points, including the empty and one-byte files.
        for (0..41) |i| try expectRobust(data[0 .. data.len * i / 40]);
        // Byte corruptions anywhere, single and in bursts.
        const copy = try helpers.zigimg_test_allocator.dupe(u8, data);
        defer helpers.zigimg_test_allocator.free(copy);
        for (0..96) |round| {
            @memcpy(copy, data);
            const flips: usize = if (round % 3 == 0) 1 else if (round % 3 == 1) 4 else 16;
            for (0..flips) |_| {
                const pos = random.uintLessThan(usize, data.len);
                copy[pos] ^= @as(u8, 1) << random.int(u3);
            }
            try expectRobust(copy);
        }
    }
}

test "JPEG XL: nothing leaks when an allocation fails" {
    // Between them a palette, floats, a converted JPEG, patches, every filter,
    // upsampling and frames that build on others
    try helpers.readWithoutMemory(lossless_rgb_32x32);
    try helpers.readWithoutMemory(lossless_float_32x32);
    try helpers.readWithoutMemory(jpeg_16x8);
    try helpers.readWithoutMemory(animation_2x2);
    try helpers.readWithoutMemory(@embedFile("../fixtures/jxl/lossless_palette_32x32.jxl"));
    try helpers.readWithoutMemory(@embedFile("../fixtures/jxl/lossy_dots_64x48.jxl"));
    try helpers.readWithoutMemory(@embedFile("../fixtures/jxl/lossy_epf3_64x48.jxl"));
    try helpers.readWithoutMemory(@embedFile("../fixtures/jxl/lossy_resampling4_64x48.jxl"));
}

test "JPEG XL: the limit counts the samples of every channel" {
    const gpa = helpers.zigimg_test_allocator;
    const sample_count = 32 * 32 * 3;
    var decoder = try jxl.Decoder.init(gpa, lossless_rgb_32x32, .{ .max_samples = sample_count });
    defer decoder.deinit();
    var image = try decoder.decode();
    image.deinit(gpa);
    try std.testing.expectError(error.ImageTooBig, jxl.Decoder.init(gpa, lossless_rgb_32x32, .{ .max_samples = sample_count - 1 }));
}

test "JPEG XL: frames come one at a time" {
    const gpa = helpers.zigimg_test_allocator;
    var decoder = try openDecoder(animation_2x2);
    defer decoder.deinit();
    const frames = try decoder.decodeFrames();
    defer decoder.freeFrames(frames);

    var iterator = try decoder.iterateFrames();
    defer iterator.deinit();
    for (frames) |*expected| {
        var frame = (try iterator.next()).?;
        defer frame.deinit(gpa);
        try helpers.expectEq(frame.width, expected.width);
        try helpers.expectEq(frame.height, expected.height);
        try helpers.expectEq(frame.duration, expected.duration);
    }
    try std.testing.expect(try iterator.next() == null);
}
