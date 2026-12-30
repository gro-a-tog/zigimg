//! The animation of an animated PNG (APNG): what its acTL and fcTL chunks say, and the composing
//! of each frame onto the canvas by its dispose and blend operations, so that every frame of
//! `Image.animation` is a whole picture, as the frames of the GIF and WebP readers are.
//!
//! Specification: https://www.w3.org/TR/png-3/#apng-frame-based-animation

const color = @import("../../color.zig");
const Image = @import("../../Image.zig");
const PixelFormat = @import("../../pixel_format.zig").PixelFormat;
const PixelFormatConverter = @import("../../PixelFormatConverter.zig");
const png = @import("types.zig");
const std = @import("std");

/// The size of the canvas and the format of the image data
header: *const png.HeaderData,
control: png.AnimationControl,
/// The output buffer of the specification: the canvas as the last frame left it, after that
/// frame's dispose operation. It is `.invalid` until the first frame is composed.
canvas: color.PixelStorage = .{ .invalid = {} },
/// Every frame composed so far, each as large as the canvas
frames: Image.Animation.FrameList = .empty,
/// The sequence number that the next fcTL or fdAT chunk must carry
next_sequence: u32 = 0,
/// The fcTL chunk whose image data has not been composed yet
pending: ?png.FrameControl = null,

const Animation = @This();

/// The row reader counts the bytes of a row and of a picture in 32 bits, so a canvas of more
/// bytes than this is refused whatever limit the caller sets.
const max_canvas_bytes = 1 << 29;

/// Starts the animation that `control` announces on the canvas of `header`.
/// An animation whose frames would together take more than `max_bytes` bytes is
/// `error.ImageTooBig`, before anything is allocated.
pub fn init(header: *const png.HeaderData, control: png.AnimationControl, max_bytes: u64) Image.ReadError!Animation {
    if (control.num_frames == 0) {
        return Image.ReadError.InvalidData;
    }

    const pixel_size: u64 = if (header.bit_depth == 16) @sizeOf(color.Rgba64) else @sizeOf(color.Rgba32);
    // Neither side of a PNG is over 2^31 - 1, so the product fits
    const pixel_count = @as(u64, header.width) * header.height;
    if (pixel_count > max_canvas_bytes / pixel_size) {
        return Image.ReadError.ImageTooBig;
    }
    // Under 2^29 bytes 2^32 times, so this product fits too
    if (pixel_count * pixel_size * control.num_frames > max_bytes) {
        return Image.ReadError.ImageTooBig;
    }

    return .{ .header = header, .control = control };
}

/// Frees the canvas and every frame that `finish` did not hand over
pub fn deinit(self: *Animation, allocator: std.mem.Allocator) void {
    self.canvas.deinit(allocator);
    for (self.frames.items) |frame| {
        frame.deinit(allocator);
    }
    self.frames.deinit(allocator);
}

/// Reads the data and the CRC of an acTL chunk whose header has been read
pub fn readControl(reader: *std.Io.Reader, chunk_length: u32) Image.ReadError!png.AnimationControl {
    return readChunk(png.AnimationControl, reader, png.Chunks.acTL, chunk_length);
}

/// Reads the data and the CRC of an fcTL chunk whose header has been read, and keeps it for the
/// image data that follows. `before_image_data` says whether the IDAT chunks are still to come,
/// in which case they hold this frame.
pub fn readFrameControl(self: *Animation, reader: *std.Io.Reader, chunk_length: u32, before_image_data: bool) Image.ReadError!void {
    const control = try readChunk(png.FrameControl, reader, png.Chunks.fcTL, chunk_length);

    if (control.sequence_number != self.next_sequence) {
        return Image.ReadError.InvalidData;
    }
    self.next_sequence = std.math.add(u32, self.next_sequence, 1) catch return Image.ReadError.InvalidData;

    // The frame before this one has no image data
    if (self.pending != null) {
        return Image.ReadError.InvalidData;
    }
    // More frames than the acTL chunk announced
    if (self.frames.items.len >= self.control.num_frames) {
        return Image.ReadError.InvalidData;
    }

    if (control.width == 0 or control.height == 0) {
        return Image.ReadError.InvalidData;
    }
    if (@as(u64, control.x_offset) + control.width > self.header.width or
        @as(u64, control.y_offset) + control.height > self.header.height)
    {
        return Image.ReadError.InvalidData;
    }
    // A frame that the IDAT chunks hold covers the canvas
    if (before_image_data and (control.width != self.header.width or control.height != self.header.height)) {
        return Image.ReadError.InvalidData;
    }

    switch (control.dispose_op) {
        .none, .background, .previous => {},
        _ => return Image.ReadError.InvalidData,
    }
    switch (control.blend_op) {
        .source, .over => {},
        _ => return Image.ReadError.InvalidData,
    }

    self.pending = control;
}

/// Composes the image data of the frame that the last fcTL chunk announced onto the canvas, and
/// adds the canvas as it then shows to the frames. `region` holds the pixels of the frame's
/// region, row by row, in the format the reader decoded them to, and stays the caller's.
pub fn addFrame(self: *Animation, allocator: std.mem.Allocator, region: *color.PixelStorage) Image.ReadError!void {
    const control = self.pending orelse return Image.ReadError.InvalidData;
    self.pending = null;

    const canvas_format: PixelFormat = if (self.header.bit_depth == 16) .rgba64 else .rgba32;
    if (self.canvas == .invalid) {
        self.canvas = try color.PixelStorage.init(allocator, canvas_format, @as(usize, self.header.width) * self.header.height);
        // Fully transparent black
        @memset(self.canvas.asBytes(), 0);
    }

    // The palette of an indexed picture is as long as its PLTE chunk. The entries past it are
    // opaque black, which is what an index past it then shows.
    if (region.isIndexed()) {
        region.resizePalette(self.header.maxPaletteSize());
    }

    var converted: color.PixelStorage = .{ .invalid = {} };
    defer converted.deinit(allocator);
    var source = region;
    if (std.meta.activeTag(region.*) != canvas_format) {
        converted = PixelFormatConverter.convert(allocator, region, canvas_format) catch |err| switch (err) {
            error.OutOfMemory => return Image.ReadError.OutOfMemory,
            else => return Image.ReadError.Unsupported,
        };
        source = &converted;
    }

    switch (self.canvas) {
        .rgba32 => |canvas| try self.compose(color.Rgba32, allocator, canvas, source.rgba32, control),
        .rgba64 => |canvas| try self.compose(color.Rgba64, allocator, canvas, source.rgba64, control),
        else => unreachable,
    }
}

/// Hands every frame to `animation` and returns the pixels of the first one, which the image
/// shares with it.
pub fn finish(self: *Animation, animation: *Image.Animation) Image.ReadError!color.PixelStorage {
    // The last fcTL chunk has no image data, or the acTL chunk announced more frames
    if (self.pending != null or self.frames.items.len != self.control.num_frames) {
        return Image.ReadError.InvalidData;
    }

    animation.frames = self.frames;
    animation.loop_count = if (self.control.num_plays == 0) Image.AnimationLoopInfinite else @intCast(@min(self.control.num_plays, std.math.maxInt(i32)));
    self.frames = .empty;

    return animation.frames.items[0].pixels;
}

fn readChunk(comptime T: type, reader: *std.Io.Reader, chunk: png.Chunk, chunk_length: u32) Image.ReadError!T {
    if (chunk_length != @sizeOf(T)) {
        return Image.ReadError.InvalidData;
    }

    const data = try reader.take(@sizeOf(T));

    var crc = std.hash.Crc32.init();
    crc.update(chunk.name);
    crc.update(data);
    const actual_crc = crc.final();

    var data_reader = std.Io.Reader.fixed(data);
    const result = try data_reader.takeStruct(T, .big);

    const expected_crc = try reader.takeInt(u32, .big);
    if (expected_crc != actual_crc) {
        return Image.ReadError.InvalidData;
    }

    return result;
}

fn compose(
    self: *Animation,
    comptime Pixel: type,
    allocator: std.mem.Allocator,
    canvas: []Pixel,
    source: []const Pixel,
    control: png.FrameControl,
) Image.ReadError!void {
    const stride: usize = self.header.width;
    const left: usize = control.x_offset;
    const top: usize = control.y_offset;
    const width: usize = control.width;
    const height: usize = control.height;
    if (source.len != width * height) {
        return Image.ReadError.InvalidData;
    }

    // There is nothing before the first frame to go back to
    const dispose_op: png.DisposeOp = if (self.frames.items.len == 0 and control.dispose_op == .previous) .background else control.dispose_op;

    var previous: []Pixel = &.{};
    defer allocator.free(previous);
    if (dispose_op == .previous) {
        previous = try allocator.alloc(Pixel, source.len);
        for (0..height) |row| {
            @memcpy(previous[row * width ..][0..width], canvas[(top + row) * stride + left ..][0..width]);
        }
    }

    try self.frames.ensureUnusedCapacity(allocator, 1);
    const frame_pixels = try allocator.alloc(Pixel, canvas.len);

    for (0..height) |row| {
        const canvas_row = canvas[(top + row) * stride + left ..][0..width];
        const source_row = source[row * width ..][0..width];
        switch (control.blend_op) {
            .source => @memcpy(canvas_row, source_row),
            .over => for (canvas_row, source_row) |*under, over| {
                under.* = blendOver(Pixel, over, under.*);
            },
            _ => unreachable,
        }
    }

    @memcpy(frame_pixels, canvas);
    self.frames.appendAssumeCapacity(.{
        .pixels = if (Pixel == color.Rgba32) .{ .rgba32 = frame_pixels } else .{ .rgba64 = frame_pixels },
        .duration = control.duration(),
        // The numbers of the GIF disposal methods, as the field says
        .disposal = switch (dispose_op) {
            .none => 1,
            .background => 2,
            .previous => 3,
            _ => unreachable,
        },
        .left = std.math.cast(u16, control.x_offset) orelse 0,
        .top = std.math.cast(u16, control.y_offset) orelse 0,
        .frame_width = std.math.cast(u16, control.width) orelse 0,
        .frame_height = std.math.cast(u16, control.height) orelse 0,
    });

    switch (dispose_op) {
        .none => {},
        .background => for (0..height) |row| {
            @memset(canvas[(top + row) * stride + left ..][0..width], .{ .r = 0, .g = 0, .b = 0, .a = 0 });
        },
        .previous => for (0..height) |row| {
            @memcpy(canvas[(top + row) * stride + left ..][0..width], previous[row * width ..][0..width]);
        },
        _ => unreachable,
    }
}

/// Composites `over` on `under`, neither premultiplied by its alpha, with the integer arithmetic
/// of the APNG Disassembler, the reference decoder of the specification's author.
fn blendOver(comptime Pixel: type, over: Pixel, under: Pixel) Pixel {
    const Channel = @FieldType(Pixel, "a");
    const Wide = if (Channel == u8) u32 else u64;
    const max = std.math.maxInt(Channel);

    if (over.a == max) {
        return over;
    }
    if (over.a == 0) {
        return under;
    }
    if (under.a == 0) {
        return over;
    }

    const over_weight = @as(Wide, over.a) * max;
    const under_weight = @as(Wide, max - over.a) * under.a;
    const alpha = over_weight + under_weight;

    return .{
        .r = @intCast((over.r * over_weight + under.r * under_weight) / alpha),
        .g = @intCast((over.g * over_weight + under.g * under_weight) / alpha),
        .b = @intCast((over.b * over_weight + under.b * under_weight) / alpha),
        .a = @intCast(alpha / max),
    };
}

test "blendOver" {
    const expectEqual = std.testing.expectEqual;
    const Rgba32 = color.Rgba32;
    const Rgba64 = color.Rgba64;

    const red = Rgba32{ .r = 255, .g = 0, .b = 0, .a = 255 };
    const half_blue = Rgba32{ .r = 0, .g = 0, .b = 255, .a = 128 };
    const clear = Rgba32{ .r = 10, .g = 20, .b = 30, .a = 0 };

    // An opaque pixel replaces what is under it, and so does any pixel over a clear one
    try expectEqual(red, blendOver(Rgba32, red, half_blue));
    try expectEqual(half_blue, blendOver(Rgba32, half_blue, clear));
    // A clear pixel leaves what is under it, whatever the color of either
    try expectEqual(half_blue, blendOver(Rgba32, clear, half_blue));
    try expectEqual(clear, blendOver(Rgba32, Rgba32{ .r = 1, .g = 2, .b = 3, .a = 0 }, clear));
    try expectEqual(Rgba32{ .r = 127, .g = 0, .b = 128, .a = 255 }, blendOver(Rgba32, half_blue, red));
    // Half over half covers three quarters
    try expectEqual(Rgba32{ .r = 0, .g = 0, .b = 255, .a = 191 }, blendOver(Rgba32, half_blue, half_blue));

    const red64 = Rgba64{ .r = 65535, .g = 0, .b = 0, .a = 65535 };
    const half_blue64 = Rgba64{ .r = 0, .g = 0, .b = 65535, .a = 32768 };
    try expectEqual(Rgba64{ .r = 32767, .g = 0, .b = 32768, .a = 65535 }, blendOver(Rgba64, half_blue64, red64));
}
