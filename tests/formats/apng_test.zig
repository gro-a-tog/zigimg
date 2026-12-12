const std = @import("std");
const helpers = @import("../helpers.zig");
const zigimg = @import("zigimg");

const color = zigimg.color;
const Image = zigimg.Image;
const png = zigimg.formats.png;
const Rgba32 = color.Rgba32;

// Most of the files are written here chunk by chunk, so that each test spells out the animation
// it reads. animation_16x12.png was written with Python's zlib module, with every filter type and
// with image data split over several chunks, and its reference frames in animation_16x12.rgba
// were composed by the APNG decoder of FFmpeg 8.1.3.

const red = Rgba32{ .r = 255, .g = 0, .b = 0, .a = 255 };
const green = Rgba32{ .r = 0, .g = 255, .b = 0, .a = 255 };
const blue = Rgba32{ .r = 0, .g = 0, .b = 255, .a = 255 };
const white = Rgba32{ .r = 255, .g = 255, .b = 255, .a = 255 };
const half_blue = Rgba32{ .r = 0, .g = 0, .b = 255, .a = 128 };
const clear = Rgba32{ .r = 0, .g = 0, .b = 0, .a = 0 };

const Format = struct {
    bit_depth: u8 = 8,
    color_type: png.ColorType = .rgba_color,
    interlaced: bool = false,
};

const Frame = struct {
    x: u32 = 0,
    y: u32 = 0,
    width: u32,
    height: u32,
    delay_num: u16 = 1,
    delay_den: u16 = 10,
    dispose_op: png.DisposeOp = .none,
    blend_op: png.BlendOp = .source,
};

/// Writes a PNG file chunk by chunk. It frees nothing, so it takes an arena.
const Builder = struct {
    arena: std.mem.Allocator,
    bytes: std.ArrayList(u8) = .empty,
    /// The sequence number of the next fcTL or fdAT chunk
    sequence: u32 = 0,

    /// Writes the signature and the IHDR chunk
    fn init(arena: std.mem.Allocator, width: u32, height: u32, format: Format) !Builder {
        var self = Builder{ .arena = arena };
        try self.bytes.appendSlice(arena, png.magic_header);

        var header: [13]u8 = undefined;
        std.mem.writeInt(u32, header[0..4], width, .big);
        std.mem.writeInt(u32, header[4..8], height, .big);
        header[8] = format.bit_depth;
        header[9] = @backingInt(format.color_type);
        header[10] = 0;
        header[11] = 0;
        header[12] = @intFromBool(format.interlaced);
        try self.chunk("IHDR", &header);

        return self;
    }

    fn chunk(self: *Builder, name: *const [4]u8, data: []const u8) !void {
        var length: [4]u8 = undefined;
        std.mem.writeInt(u32, &length, @intCast(data.len), .big);
        try self.bytes.appendSlice(self.arena, &length);
        try self.bytes.appendSlice(self.arena, name);
        try self.bytes.appendSlice(self.arena, data);

        var crc = std.hash.Crc32.init();
        crc.update(name);
        crc.update(data);
        var crc_bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &crc_bytes, crc.final(), .big);
        try self.bytes.appendSlice(self.arena, &crc_bytes);
    }

    fn animationControl(self: *Builder, num_frames: u32, num_plays: u32) !void {
        var data: [8]u8 = undefined;
        std.mem.writeInt(u32, data[0..4], num_frames, .big);
        std.mem.writeInt(u32, data[4..8], num_plays, .big);
        try self.chunk("acTL", &data);
    }

    fn frameControl(self: *Builder, control: Frame) !void {
        var data: [26]u8 = undefined;
        std.mem.writeInt(u32, data[0..4], self.sequence, .big);
        std.mem.writeInt(u32, data[4..8], control.width, .big);
        std.mem.writeInt(u32, data[8..12], control.height, .big);
        std.mem.writeInt(u32, data[12..16], control.x, .big);
        std.mem.writeInt(u32, data[16..20], control.y, .big);
        std.mem.writeInt(u16, data[20..22], control.delay_num, .big);
        std.mem.writeInt(u16, data[22..24], control.delay_den, .big);
        data[24] = @backingInt(control.dispose_op);
        data[25] = @backingInt(control.blend_op);
        self.sequence += 1;
        try self.chunk("fcTL", &data);
    }

    /// Writes an IDAT chunk that holds `compressed`
    fn imageData(self: *Builder, compressed: []const u8) !void {
        try self.chunk("IDAT", compressed);
    }

    /// Writes an fdAT chunk that holds `compressed`
    fn frameData(self: *Builder, compressed: []const u8) !void {
        const data = try self.arena.alloc(u8, 4 + compressed.len);
        std.mem.writeInt(u32, data[0..4], self.sequence, .big);
        @memcpy(data[4..], compressed);
        self.sequence += 1;
        try self.chunk("fdAT", data);
    }

    /// Writes the pixels of a picture `width` wide as one IDAT chunk
    fn image(self: *Builder, width: u32, pixels: []const Rgba32) !void {
        try self.imageData(try zlib(self.arena, try rows(self.arena, width * 4, std.mem.sliceAsBytes(pixels))));
    }

    /// Writes the pixels of a frame `width` wide as one fdAT chunk
    fn frame(self: *Builder, width: u32, pixels: []const Rgba32) !void {
        try self.frameData(try zlib(self.arena, try rows(self.arena, width * 4, std.mem.sliceAsBytes(pixels))));
    }

    /// Writes the IEND chunk and returns the file
    fn end(self: *Builder) ![]u8 {
        try self.chunk("IEND", "");
        return self.bytes.items;
    }
};

/// Puts the filter type 0 in front of each row of `row_bytes` bytes
fn rows(arena: std.mem.Allocator, row_bytes: usize, data: []const u8) ![]u8 {
    var result: std.ArrayList(u8) = .empty;
    var rest = data;
    while (rest.len > 0) : (rest = rest[row_bytes..]) {
        try result.append(arena, 0);
        try result.appendSlice(arena, rest[0..row_bytes]);
    }
    return result.items;
}

/// Wraps `data` in a Zlib stream of one stored block
fn zlib(arena: std.mem.Allocator, data: []const u8) ![]u8 {
    const length: u16 = @intCast(data.len);
    var result: std.ArrayList(u8) = .empty;
    try result.appendSlice(arena, &.{ 0x78, 0x01, 0x01 });
    try result.appendSlice(arena, &std.mem.toBytes(std.mem.nativeToLittle(u16, length)));
    try result.appendSlice(arena, &std.mem.toBytes(std.mem.nativeToLittle(u16, ~length)));
    try result.appendSlice(arena, data);
    try result.appendSlice(arena, &std.mem.toBytes(std.mem.nativeToBig(u32, std.hash.Adler32.hash(data))));
    return result.items;
}

fn decode(data: []const u8) !Image {
    return Image.fromMemory(helpers.zigimg_test_allocator, data);
}

fn expectFrame(image: Image, index: usize, expected: []const Rgba32) !void {
    const frame = image.animation.frames.items[index];
    try std.testing.expect(frame.pixels == .rgba32);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(frame.pixels.rgba32));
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

test "APNG: frames, delays and plays" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    var builder = try Builder.init(arena.allocator(), 2, 1, .{});
    try builder.animationControl(3, 3);
    try builder.frameControl(.{ .width = 2, .height = 1, .delay_num = 1, .delay_den = 10 });
    try builder.image(2, &.{ red, green });
    // A denominator of 0 stands for 100
    try builder.frameControl(.{ .width = 2, .height = 1, .delay_num = 3, .delay_den = 0 });
    try builder.frame(2, &.{ blue, blue });
    try builder.frameControl(.{ .width = 2, .height = 1, .delay_num = 0, .delay_den = 1 });
    try builder.frame(2, &.{ white, white });
    const file = try builder.end();

    try helpers.expectEq(try Image.detectFormatFromMemory(file), .png);

    var image = try decode(file);
    defer image.deinit(helpers.zigimg_test_allocator);

    try helpers.expectEq(image.width, 2);
    try helpers.expectEq(image.height, 1);
    try std.testing.expect(image.isAnimation());
    try helpers.expectEq(image.animation.loop_count, 3);
    try helpers.expectEq(image.animation.frames.items.len, 3);

    try expectFrame(image, 0, &.{ red, green });
    try expectFrame(image, 1, &.{ blue, blue });
    try expectFrame(image, 2, &.{ white, white });

    // The first frame is shared with the image pixels.
    try std.testing.expect(image.pixels == .rgba32);
    try std.testing.expect(image.pixels.rgba32.ptr == image.animation.frames.items[0].pixels.rgba32.ptr);

    const frames = image.animation.frames.items;
    try helpers.expectApproxEqAbs(frames[0].duration, 0.1, 0.0001);
    try helpers.expectApproxEqAbs(frames[1].duration, 0.03, 0.0001);
    try helpers.expectEq(frames[2].duration, 0.0);
}

test "APNG: an animation that plays without end" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    var builder = try Builder.init(arena.allocator(), 1, 1, .{});
    try builder.animationControl(1, 0);
    try builder.frameControl(.{ .width = 1, .height = 1 });
    try builder.image(1, &.{red});

    var image = try decode(try builder.end());
    defer image.deinit(helpers.zigimg_test_allocator);

    try helpers.expectEq(image.animation.loop_count, Image.AnimationLoopInfinite);
    try helpers.expectEq(image.animation.frames.items.len, 1);
    try expectFrame(image, 0, &.{red});
}

test "APNG: every dispose operation" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    var builder = try Builder.init(arena.allocator(), 2, 2, .{});
    try builder.animationControl(4, 0);
    try builder.frameControl(.{ .width = 2, .height = 2, .dispose_op = .none });
    try builder.image(2, &.{ red, red, red, red });
    // The right column, which is cleared once the frame has shown
    try builder.frameControl(.{ .x = 1, .y = 0, .width = 1, .height = 2, .dispose_op = .background });
    try builder.frame(1, &.{ green, green });
    // The top left pixel, which goes back to red once the frame has shown
    try builder.frameControl(.{ .x = 0, .y = 0, .width = 1, .height = 1, .dispose_op = .previous });
    try builder.frame(1, &.{blue});
    try builder.frameControl(.{ .x = 0, .y = 1, .width = 1, .height = 1, .dispose_op = .none });
    try builder.frame(1, &.{white});

    var image = try decode(try builder.end());
    defer image.deinit(helpers.zigimg_test_allocator);

    try helpers.expectEq(image.animation.frames.items.len, 4);
    try expectFrame(image, 0, &.{ red, red, red, red });
    try expectFrame(image, 1, &.{ red, green, red, green });
    try expectFrame(image, 2, &.{ blue, clear, red, clear });
    try expectFrame(image, 3, &.{ red, clear, white, clear });

    // Frame rectangles, and disposal methods by the numbers of the GIF ones
    const frames = image.animation.frames.items;
    try helpers.expectEq(frames[0].left, 0);
    try helpers.expectEq(frames[0].top, 0);
    try helpers.expectEq(frames[0].frame_width, 2);
    try helpers.expectEq(frames[0].frame_height, 2);
    try helpers.expectEq(frames[0].disposal, 1);
    try helpers.expectEq(frames[1].left, 1);
    try helpers.expectEq(frames[1].top, 0);
    try helpers.expectEq(frames[1].frame_width, 1);
    try helpers.expectEq(frames[1].frame_height, 2);
    try helpers.expectEq(frames[1].disposal, 2);
    try helpers.expectEq(frames[2].disposal, 3);
    try helpers.expectEq(frames[3].left, 0);
    try helpers.expectEq(frames[3].top, 1);
}

test "APNG: a first frame that asks for what was there before is cleared" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    var builder = try Builder.init(arena.allocator(), 1, 2, .{});
    try builder.animationControl(2, 0);
    try builder.frameControl(.{ .width = 1, .height = 2, .dispose_op = .previous });
    try builder.image(1, &.{ red, red });
    try builder.frameControl(.{ .width = 1, .height = 1 });
    try builder.frame(1, &.{green});

    var image = try decode(try builder.end());
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectFrame(image, 0, &.{ red, red });
    try expectFrame(image, 1, &.{ green, clear });
    try helpers.expectEq(image.animation.frames.items[0].disposal, 2);
}

test "APNG: every blend operation" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    var builder = try Builder.init(arena.allocator(), 3, 1, .{});
    try builder.animationControl(4, 0);
    // Over the cleared canvas a frame shows as it is
    try builder.frameControl(.{ .width = 3, .height = 1, .blend_op = .over });
    try builder.image(3, &.{ red, half_blue, clear });
    try builder.frameControl(.{ .width = 3, .height = 1, .blend_op = .over });
    try builder.frame(3, &.{ half_blue, half_blue, half_blue });
    try builder.frameControl(.{ .width = 3, .height = 1, .blend_op = .over });
    try builder.frame(3, &.{ clear, green, clear });
    try builder.frameControl(.{ .width = 3, .height = 1, .blend_op = .source });
    try builder.frame(3, &.{ clear, half_blue, clear });

    var image = try decode(try builder.end());
    defer image.deinit(helpers.zigimg_test_allocator);

    const blue_over_red = Rgba32{ .r = 127, .g = 0, .b = 128, .a = 255 };
    const blue_over_blue = Rgba32{ .r = 0, .g = 0, .b = 255, .a = 191 };
    try expectFrame(image, 0, &.{ red, half_blue, clear });
    try expectFrame(image, 1, &.{ blue_over_red, blue_over_blue, half_blue });
    try expectFrame(image, 2, &.{ blue_over_red, green, half_blue });
    try expectFrame(image, 3, &.{ clear, half_blue, clear });
}

test "APNG: a default image that is not part of the animation" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    // No fcTL chunk comes before the IDAT chunk
    var builder = try Builder.init(arena.allocator(), 2, 1, .{});
    try builder.animationControl(2, 0);
    try builder.image(2, &.{ white, white });
    try builder.frameControl(.{ .width = 2, .height = 1 });
    try builder.frame(2, &.{ red, red });
    try builder.frameControl(.{ .x = 1, .y = 0, .width = 1, .height = 1 });
    try builder.frame(1, &.{green});
    const file = try builder.end();

    var image = try decode(file);
    defer image.deinit(helpers.zigimg_test_allocator);

    try helpers.expectEq(image.animation.frames.items.len, 2);
    try expectFrame(image, 0, &.{ red, red });
    try expectFrame(image, 1, &.{ red, green });
    try std.testing.expect(image.pixels.rgba32.ptr == image.animation.frames.items[0].pixels.rgba32.ptr);

    // loadWithHeader gives the default image, as it does for any PNG
    var read_stream = zigimg.io.ReadStream.initMemory(file);
    const header = try png.loadHeader(&read_stream);
    var default_options = png.DefaultOptions.init(.{});
    const default_image = try png.loadWithHeader(&read_stream, &header, helpers.zigimg_test_allocator, default_options.get());
    defer default_image.deinit(helpers.zigimg_test_allocator);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&[_]Rgba32{ white, white }), std.mem.sliceAsBytes(default_image.rgba32));
}

test "APNG: image data split over several chunks" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();

    const first = try zlib(gpa, try rows(gpa, 8, std.mem.sliceAsBytes(&[_]Rgba32{ red, green, blue, white })));
    const second = try zlib(gpa, try rows(gpa, 8, std.mem.sliceAsBytes(&[_]Rgba32{ white, blue, green, red })));

    var builder = try Builder.init(gpa, 2, 2, .{});
    try builder.animationControl(2, 0);
    try builder.frameControl(.{ .width = 2, .height = 2 });
    try builder.imageData(first[0..5]);
    try builder.imageData(first[5..]);
    try builder.frameControl(.{ .width = 2, .height = 2 });
    try builder.frameData(second[0..1]);
    // A chunk of a sequence number and no data
    try builder.frameData("");
    try builder.frameData(second[1..9]);
    try builder.frameData(second[9..]);
    try builder.frameData("");

    var image = try decode(try builder.end());
    defer image.deinit(helpers.zigimg_test_allocator);

    try helpers.expectEq(image.animation.frames.items.len, 2);
    try expectFrame(image, 0, &.{ red, green, blue, white });
    try expectFrame(image, 1, &.{ white, blue, green, red });
}

test "APNG: truecolor frames without alpha are cleared to transparent" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();

    var builder = try Builder.init(gpa, 2, 1, .{ .color_type = .rgb_color });
    try builder.animationControl(2, 0);
    try builder.frameControl(.{ .width = 2, .height = 1, .dispose_op = .background });
    try builder.imageData(try zlib(gpa, &.{ 0, 255, 0, 0, 0, 255, 0 }));
    try builder.frameControl(.{ .x = 1, .y = 0, .width = 1, .height = 1, .blend_op = .over });
    try builder.frameData(try zlib(gpa, &.{ 0, 0, 0, 255 }));

    var image = try decode(try builder.end());
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectFrame(image, 0, &.{ red, green });
    try expectFrame(image, 1, &.{ clear, blue });
}

test "APNG: indexed frames take their colors and alpha from the palette" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();

    // Four pixels of two bits to a byte
    var builder = try Builder.init(gpa, 4, 1, .{ .bit_depth = 2, .color_type = .indexed });
    try builder.chunk("PLTE", &.{ 255, 0, 0, 0, 255, 0, 0, 0, 255 });
    try builder.chunk("tRNS", &.{ 255, 255, 128 });
    try builder.animationControl(2, 0);
    try builder.frameControl(.{ .width = 4, .height = 1 });
    try builder.imageData(try zlib(gpa, &.{ 0, 0b00_01_10_00 }));
    // The last index is past the palette, which shows as opaque black
    try builder.frameControl(.{ .x = 1, .y = 0, .width = 3, .height = 1, .blend_op = .over });
    try builder.frameData(try zlib(gpa, &.{ 0, 0b10_10_11_00 }));

    var image = try decode(try builder.end());
    defer image.deinit(helpers.zigimg_test_allocator);

    const black = Rgba32{ .r = 0, .g = 0, .b = 0, .a = 255 };
    try expectFrame(image, 0, &.{ red, green, half_blue, red });
    try expectFrame(image, 1, &.{ red, Rgba32{ .r = 0, .g = 127, .b = 128, .a = 255 }, Rgba32{ .r = 0, .g = 0, .b = 255, .a = 191 }, black });
}

test "APNG: a tRNS chunk with more entries than the palette is skipped" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();

    // The reader used to write the alpha of the third and fourth entries past the palette of two
    var builder = try Builder.init(gpa, 2, 1, .{ .bit_depth = 8, .color_type = .indexed });
    try builder.chunk("PLTE", &.{ 255, 0, 0, 0, 255, 0 });
    try builder.chunk("tRNS", &.{ 0, 64, 128, 255 });
    try builder.animationControl(2, 0);
    try builder.frameControl(.{ .width = 2, .height = 1 });
    try builder.imageData(try zlib(gpa, &.{ 0, 0, 1 }));
    try builder.frameControl(.{ .width = 2, .height = 1 });
    try builder.frameData(try zlib(gpa, &.{ 0, 1, 0 }));

    var image = try decode(try builder.end());
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectFrame(image, 0, &.{ red, green });
    try expectFrame(image, 1, &.{ green, red });

    // A still image with the same chunks
    var still_builder = try Builder.init(gpa, 2, 1, .{ .bit_depth = 8, .color_type = .indexed });
    try still_builder.chunk("PLTE", &.{ 255, 0, 0, 0, 255, 0 });
    try still_builder.chunk("tRNS", &.{ 0, 64, 128, 255 });
    try still_builder.imageData(try zlib(gpa, &.{ 0, 0, 1 }));

    var still = try decode(try still_builder.end());
    defer still.deinit(helpers.zigimg_test_allocator);

    try helpers.expectEq(still.animation.frames.items.len, 0);
    try std.testing.expectEqualSlices(Rgba32, &.{ red, green }, still.pixels.indexed8.palette[0..2]);
    try std.testing.expectEqualSlices(u8, &.{ 0, 1 }, still.pixels.indexed8.indices);
}

test "APNG: grayscale frames with alpha" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();

    var builder = try Builder.init(gpa, 2, 1, .{ .color_type = .grayscale_alpha });
    try builder.animationControl(2, 0);
    try builder.frameControl(.{ .width = 2, .height = 1 });
    try builder.imageData(try zlib(gpa, &.{ 0, 255, 255, 0, 255 }));
    try builder.frameControl(.{ .width = 2, .height = 1, .blend_op = .over });
    try builder.frameData(try zlib(gpa, &.{ 0, 0, 0, 100, 128 }));

    var image = try decode(try builder.end());
    defer image.deinit(helpers.zigimg_test_allocator);

    const black = Rgba32{ .r = 0, .g = 0, .b = 0, .a = 255 };
    try expectFrame(image, 0, &.{ white, black });
    try expectFrame(image, 1, &.{ white, Rgba32{ .r = 50, .g = 50, .b = 50, .a = 255 } });
}

test "APNG: frames of 16 bits a channel" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();

    var builder = try Builder.init(gpa, 1, 2, .{ .bit_depth = 16 });
    try builder.animationControl(2, 0);
    try builder.frameControl(.{ .width = 1, .height = 2 });
    try builder.imageData(try zlib(gpa, &.{
        0, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff,
        0, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xff, 0xff,
    }));
    try builder.frameControl(.{ .x = 0, .y = 0, .width = 1, .height = 1, .blend_op = .over });
    try builder.frameData(try zlib(gpa, &.{ 0, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0x80, 0x00 }));

    var image = try decode(try builder.end());
    defer image.deinit(helpers.zigimg_test_allocator);

    const Rgba64 = color.Rgba64;
    const frames = image.animation.frames.items;
    try helpers.expectEq(frames.len, 2);
    try std.testing.expect(image.pixels == .rgba64);
    try std.testing.expect(image.pixels.rgba64.ptr == frames[0].pixels.rgba64.ptr);
    try helpers.expectEq(frames[0].pixels.rgba64[0], Rgba64{ .r = 0xffff, .g = 0, .b = 0, .a = 0xffff });
    try helpers.expectEq(frames[0].pixels.rgba64[1], Rgba64{ .r = 0x1234, .g = 0x5678, .b = 0x9abc, .a = 0xffff });
    try helpers.expectEq(frames[1].pixels.rgba64[0], Rgba64{ .r = 0x7fff, .g = 0, .b = 0x8000, .a = 0xffff });
    try helpers.expectEq(frames[1].pixels.rgba64[1], Rgba64{ .r = 0x1234, .g = 0x5678, .b = 0x9abc, .a = 0xffff });
}

test "APNG: every color type and bit depth composes to RGBA" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();

    for ([_]struct { png.ColorType, []const u8 }{
        .{ .grayscale, &.{ 1, 2, 4, 8, 16 } },
        .{ .rgb_color, &.{ 8, 16 } },
        .{ .indexed, &.{ 1, 2, 4, 8 } },
        .{ .grayscale_alpha, &.{ 8, 16 } },
        .{ .rgba_color, &.{ 8, 16 } },
    }) |entry| {
        const color_type, const bit_depths = entry;
        for (bit_depths) |bit_depth| {
            errdefer std.debug.print("with the color type {t} and the bit depth {d}\n", .{ color_type, bit_depth });

            // Two frames of 3 by 1 pixels whose every bit is set
            const row_bytes = (@as(usize, bit_depth) * color_type.channelCount() * 3 + 7) / 8;
            const row = try gpa.alloc(u8, 1 + row_bytes);
            @memset(row, 0xff);
            row[0] = 0;

            var builder = try Builder.init(gpa, 3, 1, .{ .bit_depth = bit_depth, .color_type = color_type });
            if (color_type == .indexed) {
                const palette = try gpa.alloc(u8, (@as(usize, 1) << @intCast(bit_depth)) * 3);
                @memset(palette, 0xff);
                try builder.chunk("PLTE", palette);
            }
            try builder.animationControl(2, 0);
            try builder.frameControl(.{ .width = 3, .height = 1 });
            try builder.imageData(try zlib(gpa, row));
            try builder.frameControl(.{ .width = 3, .height = 1, .blend_op = .over });
            try builder.frameData(try zlib(gpa, row));

            var image = try decode(try builder.end());
            defer image.deinit(helpers.zigimg_test_allocator);

            try helpers.expectEq(image.animation.frames.items.len, 2);
            for (image.animation.frames.items) |frame| {
                try helpers.expectEq(frame.pixels.len(), 3);
                try helpers.expectEq(std.meta.activeTag(frame.pixels), if (bit_depth == 16) zigimg.PixelFormat.rgba64 else zigimg.PixelFormat.rgba32);
                // Opaque white
                for (frame.pixels.asBytes()) |byte| {
                    try helpers.expectEq(byte, 0xff);
                }
            }
        }
    }
}

test "APNG: an interlaced frame is interlaced by its own size" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const gpa = arena.allocator();

    var builder = try Builder.init(gpa, 2, 2, .{ .interlaced = true });
    try builder.animationControl(2, 0);
    try builder.frameControl(.{ .width = 2, .height = 2 });
    // Of 2 by 2 pixels the first pass holds the top left one, the sixth the top right one and
    // the seventh the bottom row
    try builder.imageData(try zlib(gpa, try std.mem.concat(gpa, u8, &.{
        &.{0},                   std.mem.asBytes(&red),
        &.{0},                   std.mem.asBytes(&green),
        &.{0},                   std.mem.asBytes(&blue),
        std.mem.asBytes(&white),
    })));
    // Of 1 by 2 pixels the first pass holds the top one and the seventh the bottom one
    try builder.frameControl(.{ .x = 1, .y = 0, .width = 1, .height = 2 });
    try builder.frameData(try zlib(gpa, try std.mem.concat(gpa, u8, &.{
        &.{0}, std.mem.asBytes(&half_blue),
        &.{0}, std.mem.asBytes(&red),
    })));

    var image = try decode(try builder.end());
    defer image.deinit(helpers.zigimg_test_allocator);

    try expectFrame(image, 0, &.{ red, green, blue, white });
    try expectFrame(image, 1, &.{ red, half_blue, blue, red });
}

test "APNG: decode animation with offsets, blending, disposal and every filter type" {
    var image = try decode(@embedFile("../fixtures/png/animation_16x12.png"));
    defer image.deinit(helpers.zigimg_test_allocator);

    const expected = @embedFile("../fixtures/png/animation_16x12.rgba");
    const frame_size = 16 * 12 * 4;

    try helpers.expectEq(image.width, 16);
    try helpers.expectEq(image.height, 12);
    try std.testing.expect(image.isAnimation());
    try helpers.expectEq(image.animation.loop_count, 2);
    try helpers.expectEq(image.animation.frames.items.len, 6);
    try helpers.expectEq(expected.len, 6 * frame_size);

    // Every frame is a full canvas, composited like FFmpeg does.
    for (image.animation.frames.items, 0..) |frame, index| {
        try std.testing.expect(frame.pixels == .rgba32);
        try helpers.expectEq(frame.pixels.rgba32.len, 16 * 12);
        try std.testing.expectEqualSlices(u8, expected[index * frame_size .. (index + 1) * frame_size], std.mem.sliceAsBytes(frame.pixels.rgba32));
    }

    const frames = image.animation.frames.items;
    try helpers.expectApproxEqAbs(frames[0].duration, 0.1, 0.0001);
    try helpers.expectApproxEqAbs(frames[1].duration, 0.15, 0.0001);
    try helpers.expectApproxEqAbs(frames[5].duration, 0.5, 0.0001);
}

const Fault = enum {
    none,
    no_frames,
    control_length,
    control_crc,
    second_control,
    frame_control_sequence,
    frame_control_length,
    frame_control_crc,
    region_outside,
    region_empty,
    first_region_small,
    dispose_op,
    blend_op,
    frame_without_data,
    data_without_frame,
    data_before_image,
    missing_frame,
    extra_frame,
    frame_data_sequence,
    frame_data_short,
    frame_data_crc,
    too_little_data,
    too_much_data,
};

/// Writes an animation of two frames of 2 by 2 pixels, with one fault
fn faulty(gpa: std.mem.Allocator, fault: Fault) ![]u8 {
    const full = [_]Rgba32{ red, green, blue, white };
    const part = [_]Rgba32{ white, red };

    var builder = try Builder.init(gpa, 2, 2, .{});

    switch (fault) {
        .no_frames => try builder.animationControl(0, 0),
        .control_length => try builder.chunk("acTL", &.{ 0, 0, 0, 2, 0, 0, 0, 0, 0 }),
        .missing_frame => try builder.animationControl(3, 0),
        .extra_frame => try builder.animationControl(1, 0),
        else => try builder.animationControl(2, 0),
    }
    if (fault == .control_crc) {
        builder.bytes.items[builder.bytes.items.len - 1] ^= 1;
    }
    if (fault == .second_control) {
        try builder.animationControl(2, 0);
    }

    if (fault == .data_before_image) {
        try builder.frameControl(.{ .width = 2, .height = 2 });
        try builder.frame(2, &full);
    }

    if (fault == .first_region_small) {
        try builder.frameControl(.{ .width = 1, .height = 2 });
    } else if (fault != .data_before_image) {
        try builder.frameControl(.{ .width = 2, .height = 2 });
    }
    try builder.image(2, &full);

    if (fault == .data_without_frame) {
        try builder.frame(1, &part);
    }

    if (fault == .frame_control_sequence) {
        builder.sequence += 1;
    }
    switch (fault) {
        .frame_control_length => {
            try builder.chunk("fcTL", &(.{ 0, 0, 0, 1 } ++ @as([21]u8, @splat(0))));
            builder.sequence += 1;
        },
        .region_outside => try builder.frameControl(.{ .x = 2, .y = 0, .width = 1, .height = 2 }),
        .region_empty => try builder.frameControl(.{ .x = 1, .y = 0, .width = 0, .height = 2 }),
        .dispose_op => try builder.frameControl(.{ .x = 1, .y = 0, .width = 1, .height = 2, .dispose_op = @fromBackingInt(3) }),
        .blend_op => try builder.frameControl(.{ .x = 1, .y = 0, .width = 1, .height = 2, .blend_op = @fromBackingInt(2) }),
        else => try builder.frameControl(.{ .x = 1, .y = 0, .width = 1, .height = 2 }),
    }
    if (fault == .frame_control_sequence) {
        builder.sequence -= 1;
    }
    if (fault == .frame_data_sequence) {
        builder.sequence += 1;
    }
    if (fault == .frame_control_crc) {
        builder.bytes.items[builder.bytes.items.len - 1] ^= 1;
    }
    if (fault == .frame_without_data) {
        try builder.frameControl(.{ .x = 1, .y = 0, .width = 1, .height = 2 });
    }

    const part_rows = try rows(gpa, 4, std.mem.sliceAsBytes(&part));
    switch (fault) {
        .frame_data_short => {
            try builder.chunk("fdAT", &.{ 0, 0 });
            builder.sequence += 1;
        },
        .too_little_data => try builder.frameData(try zlib(gpa, part_rows[0 .. part_rows.len - 1])),
        .too_much_data => try builder.frameData(try zlib(gpa, try std.mem.concat(gpa, u8, &.{ part_rows, &.{ 0, 1, 2, 3, 4 } }))),
        else => try builder.frame(1, &part),
    }
    if (fault == .frame_data_crc) {
        builder.bytes.items[builder.bytes.items.len - 1] ^= 1;
    }

    return builder.end();
}

test "APNG: a broken animation is rejected" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    for (std.enums.values(Fault)) |fault| {
        const file = try faulty(arena.allocator(), fault);
        errdefer std.debug.print("with the fault {t}\n", .{fault});

        switch (fault) {
            .none => {
                var image = try decode(file);
                defer image.deinit(helpers.zigimg_test_allocator);
                try expectFrame(image, 0, &.{ red, green, blue, white });
                try expectFrame(image, 1, &.{ red, white, blue, red });
            },
            // The Zlib stream of the frame ends before its last row does
            .too_little_data => try expectDecodeError(file, Image.ReadError.EndOfStream),
            else => try expectDecodeError(file, Image.ReadError.InvalidData),
        }
    }
}

test "APNG: truncated files are rejected" {
    const file = @embedFile("../fixtures/png/animation_16x12.png");
    for (0..file.len) |length| {
        try expectDecodeError(file[0..length], null);
    }
}

test "APNG: no changed byte crashes the reader" {
    // The reader of a still image, which a file with a changed acTL chunk is, leaks what it
    // decoded when a later chunk is broken, so an arena takes what it leaves
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    const file = try faulty(arena.allocator(), .none);
    for (file, 0..) |original, position| {
        for ([_]u8{ original ^ 0x01, original ^ 0x80, 0x00, 0xff }) |changed| {
            file[position] = changed;
            defer file[position] = original;

            var decode_arena = std.heap.ArenaAllocator.init(std.testing.allocator);
            defer decode_arena.deinit();
            _ = Image.fromMemory(decode_arena.allocator(), file) catch continue;
        }
    }
}

test "APNG: an animation over the limit is rejected before it allocates" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    // Two frames of 2 by 2 pixels of 4 bytes
    const file = try faulty(arena.allocator(), .none);
    var default_options = png.DefaultOptions.init(.{});

    var options = default_options.get();
    options.max_animation_bytes = 32;
    var read_stream = zigimg.io.ReadStream.initMemory(file);
    var image = try png.load(&read_stream, helpers.zigimg_test_allocator, options);
    image.deinit(helpers.zigimg_test_allocator);

    // With an allocator that never gives memory, the error is the limit's
    options.max_animation_bytes = 31;
    read_stream = zigimg.io.ReadStream.initMemory(file);
    try helpers.expectError(png.load(&read_stream, std.testing.failing_allocator, options), Image.ReadError.InvalidData);
}

test "APNG: a small file that announces a huge animation is rejected before it allocates" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    for ([_]struct { u32, u32, u32, u8 }{
        // A canvas of four pixels and more frames than the limit holds
        .{ 2, 2, std.math.maxInt(u32), 8 },
        // The largest canvas a PNG can have
        .{ std.math.maxInt(u31), std.math.maxInt(u31), 1, 16 },
        .{ std.math.maxInt(u31), std.math.maxInt(u31), std.math.maxInt(u32), 16 },
        // One frame under the default limit whose rows no 32 bits count
        .{ 200_000_000, 1, 1, 8 },
    }) |sizes| {
        var builder = try Builder.init(arena.allocator(), sizes[0], sizes[1], .{ .bit_depth = sizes[3] });
        try builder.animationControl(sizes[2], 0);
        try builder.frameControl(.{ .width = sizes[0], .height = sizes[1] });
        try builder.image(1, &.{red});
        const file = try builder.end();
        try std.testing.expect(file.len < 1024);

        var read_stream = zigimg.io.ReadStream.initMemory(file);
        var default_options = png.DefaultOptions.init(.{});
        try helpers.expectError(png.load(&read_stream, std.testing.failing_allocator, default_options.get()), Image.ReadError.InvalidData);
    }
}

test "APNG: animation chunks that are out of place leave a still image" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();

    const pixels = [_]Rgba32{ red, green, blue, white };

    var plain = try Builder.init(arena.allocator(), 2, 2, .{});
    try plain.image(2, &pixels);
    var plain_image = try decode(try plain.end());
    defer plain_image.deinit(helpers.zigimg_test_allocator);
    try std.testing.expect(!plain_image.isAnimation());

    // An acTL chunk after the image data
    var late = try Builder.init(arena.allocator(), 2, 2, .{});
    try late.image(2, &pixels);
    try late.animationControl(2, 0);
    try late.frameControl(.{ .width = 2, .height = 2 });
    try late.frame(2, &.{ white, white, white, white });

    // Frames and no acTL chunk
    var stray = try Builder.init(arena.allocator(), 2, 2, .{});
    try stray.frameControl(.{ .width = 2, .height = 2 });
    try stray.image(2, &pixels);
    try stray.frameControl(.{ .width = 2, .height = 2 });
    try stray.frame(2, &.{ white, white, white, white });

    for ([_][]u8{ try late.end(), try stray.end() }) |file| {
        var image = try decode(file);
        defer image.deinit(helpers.zigimg_test_allocator);

        try std.testing.expect(!image.isAnimation());
        try std.testing.expectEqual(plain_image.pixelFormat(), image.pixelFormat());
        try std.testing.expectEqualSlices(u8, plain_image.rawBytes(), image.rawBytes());
    }
}

test "APNG: every allocation that fails gives an error and leaks nothing" {
    const Check = struct {
        fn run(gpa: std.mem.Allocator, data: []const u8) !void {
            var image = try Image.fromMemory(gpa, data);
            image.deinit(gpa);
        }
    };

    try std.testing.checkAllAllocationFailures(std.testing.allocator, Check.run, .{@as([]const u8, @embedFile("../fixtures/png/animation_16x12.png"))});
}
