//! WebP image format decoder.
//!
//! Supports the RIFF container with simple lossy (VP8), simple lossless
//! (VP8L) and extended (VP8X) files, including alpha (ALPH) and animation
//! (ANIM/ANMF) chunks. Animated images are composited to full canvas frames,
//! following the behaviour of libwebp's WebPAnimDecoder.
//!
//! References:
//! - RIFF container: https://developers.google.com/speed/webp/docs/riff_container
//! - VP8 bitstream: RFC 6386
//! - VP8L bitstream: https://developers.google.com/speed/webp/docs/webp_lossless_bitstream_specification

const std = @import("std");
const color = @import("../color.zig");
const FormatInterface = @import("../FormatInterface.zig");
const Image = @import("../Image.zig");
const io = @import("../io.zig");
pub const alpha = @import("webp/alpha.zig");
pub const vp8 = @import("webp/vp8.zig");
pub const vp8l = @import("webp/vp8l.zig");

pub const RIFF_MAGIC = "RIFF";
pub const WEBP_MAGIC = "WEBP";

const RIFF_HEADER_SIZE = 12;
const CHUNK_HEADER_SIZE = 8;
const VP8X_CHUNK_SIZE = 10;
const ANIM_CHUNK_SIZE = 6;
const ANMF_CHUNK_SIZE = 16;
const MAX_CANVAS_SIZE = 1 << 24; // 24-bit max for VP8X width/height.

/// VP8X feature flags (first byte of the VP8X payload).
pub const Features = bitpack struct(u8) {
    reserved1: u1 = 0,
    animation: bool = false,
    xmp: bool = false,
    exif: bool = false,
    alpha: bool = false,
    icc: bool = false,
    reserved2: u2 = 0,
};

pub const ChunkType = enum {
    VP8,
    VP8L,
    VP8X,
    ALPH,
    ANIM,
    ANMF,
    ICCP,
    EXIF,
    XMP,
    unknown,

    fn fromFourCC(fourcc: *const [4]u8) ChunkType {
        const map = std.StaticStringMap(ChunkType).initComptime(.{
            .{ "VP8 ", .VP8 },
            .{ "VP8L", .VP8L },
            .{ "VP8X", .VP8X },
            .{ "ALPH", .ALPH },
            .{ "ANIM", .ANIM },
            .{ "ANMF", .ANMF },
            .{ "ICCP", .ICCP },
            .{ "EXIF", .EXIF },
            .{ "XMP ", .XMP },
        });
        return map.get(fourcc) orelse .unknown;
    }
};

const Chunk = struct {
    type: ChunkType,
    payload: []const u8,
};

/// Iterates over the chunks of a RIFF payload.
const ChunkIterator = struct {
    data: []const u8,
    pos: usize = 0,

    fn next(self: *ChunkIterator) Image.ReadError!?Chunk {
        if (self.pos >= self.data.len) return null;
        if (self.data.len - self.pos < CHUNK_HEADER_SIZE) return Image.ReadError.InvalidData;

        const header = self.data[self.pos..][0..CHUNK_HEADER_SIZE];
        const size = std.mem.readInt(u32, header[4..8], .little);
        const start = self.pos + CHUNK_HEADER_SIZE;
        if (size > self.data.len - start) return Image.ReadError.InvalidData;

        const payload = self.data[start .. start + size];
        // Chunks are padded to an even size.
        self.pos = start + size + (size & 1);
        if (self.pos > self.data.len) self.pos = self.data.len;

        return Chunk{ .type = ChunkType.fromFourCC(header[0..4]), .payload = payload };
    }
};

pub const WebP = struct {
    /// Writing WebP files is not supported.
    pub const EncoderOptions = struct {};

    pub fn formatInterface() FormatInterface {
        return FormatInterface{
            .formatDetect = formatDetect,
            .readImage = readImage,
            .readImageOptions = readImageOptions,
            .writeImage = writeImage,
        };
    }

    pub fn formatDetect(read_stream: *io.ReadStream) Image.ReadError!bool {
        const reader = read_stream.reader();
        const header = reader.peek(RIFF_HEADER_SIZE) catch return false;
        return std.mem.eql(u8, header[0..4], RIFF_MAGIC) and std.mem.eql(u8, header[8..12], WEBP_MAGIC);
    }

    pub fn readImage(allocator: std.mem.Allocator, read_stream: *io.ReadStream) Image.ReadError!Image {
        return readImageOptions(allocator, read_stream, .{});
    }

    pub fn readImageOptions(allocator: std.mem.Allocator, read_stream: *io.ReadStream, options: Image.ReadOptions) Image.ReadError!Image {
        const reader = read_stream.reader();

        const riff_header = try reader.takeArray(RIFF_HEADER_SIZE);
        if (!std.mem.eql(u8, riff_header[0..4], RIFF_MAGIC) or !std.mem.eql(u8, riff_header[8..12], WEBP_MAGIC)) {
            return Image.ReadError.InvalidData;
        }
        const riff_size = std.mem.readInt(u32, riff_header[4..8], .little);
        // The RIFF size covers the "WEBP" tag and everything after it.
        if (riff_size < 4 + CHUNK_HEADER_SIZE) return Image.ReadError.InvalidData;

        // Read the whole payload, bounded by what the stream actually holds.
        const remaining_in_stream = (read_stream.getEndPos() catch return Image.ReadError.InvalidData) -| read_stream.getPos();
        const body_len: usize = @intCast(@min(@as(u64, riff_size - 4), remaining_in_stream));
        const body = try reader.readAllocAll(allocator, body_len);
        defer allocator.free(body);

        return decodeBody(allocator, body, options);
    }

    pub fn writeImage(
        allocator: std.mem.Allocator,
        write_stream: *io.WriteStream,
        image: Image,
        encoder_options: Image.EncoderOptions,
    ) Image.WriteError!void {
        _ = allocator;
        _ = write_stream;
        _ = image;
        _ = encoder_options;
        return Image.Error.Unsupported;
    }
};

/// Decodes the chunks following the RIFF header.
fn decodeBody(allocator: std.mem.Allocator, body: []const u8, options: Image.ReadOptions) Image.ReadError!Image {
    var chunks = ChunkIterator{ .data = body };
    const first = (try chunks.next()) orelse return Image.ReadError.InvalidData;

    switch (first.type) {
        .VP8 => {
            const decoded = try vp8.decode(allocator, first.payload, null, false);
            return Image{ .width = decoded.width, .height = decoded.height, .pixels = decoded.pixels };
        },
        .VP8L => {
            const decoded = try vp8l.decode(allocator, first.payload);
            defer decoded.deinit(allocator);
            return Image{
                .width = decoded.width,
                .height = decoded.height,
                .pixels = try argbToPixelStorage(allocator, decoded.argb),
            };
        },
        .VP8X => return decodeExtended(allocator, first.payload, &chunks, options),
        else => return Image.ReadError.InvalidData,
    }
}

const Canvas = struct {
    width: u32,
    height: u32,
    features: Features,
};

fn decodeExtended(allocator: std.mem.Allocator, vp8x: []const u8, chunks: *ChunkIterator, options: Image.ReadOptions) Image.ReadError!Image {
    if (vp8x.len < VP8X_CHUNK_SIZE) return Image.ReadError.InvalidData;

    const canvas = Canvas{
        .features = @bitCast(vp8x[0]),
        .width = 1 + readLe24(vp8x[4..7]),
        .height = 1 + readLe24(vp8x[7..10]),
    };
    _ = try Image.countPixels(canvas.width, canvas.height, .rgba32, 1);

    if (canvas.features.animation) {
        return decodeAnimation(allocator, canvas, chunks, options);
    }

    var alpha_chunk: ?[]const u8 = null;
    while (try chunks.next()) |chunk| {
        switch (chunk.type) {
            .ALPH => alpha_chunk = chunk.payload,
            .VP8 => {
                var alpha_plane: ?[]u8 = null;
                defer if (alpha_plane) |plane| allocator.free(plane);
                if (alpha_chunk) |alph| {
                    const info = try vp8.getInfo(chunk.payload);
                    alpha_plane = try alpha.decode(allocator, alph, info.width, info.height);
                }
                const decoded = try vp8.decode(allocator, chunk.payload, alpha_plane, false);
                errdefer decoded.pixels.deinit(allocator);
                if (decoded.width != canvas.width or decoded.height != canvas.height) {
                    return Image.ReadError.InvalidData;
                }
                return Image{ .width = decoded.width, .height = decoded.height, .pixels = decoded.pixels };
            },
            .VP8L => {
                const decoded = try vp8l.decode(allocator, chunk.payload);
                defer decoded.deinit(allocator);
                if (decoded.width != canvas.width or decoded.height != canvas.height) {
                    return Image.ReadError.InvalidData;
                }
                return Image{
                    .width = decoded.width,
                    .height = decoded.height,
                    .pixels = try argbToPixelStorage(allocator, decoded.argb),
                };
            },
            // ANIM without the animation flag, metadata and unknown chunks are skipped.
            else => {},
        }
    }

    // No image data found.
    return Image.ReadError.InvalidData;
}

//------------------------------------------------------------------------------
// Animation

const FrameInfo = struct {
    x_offset: u32,
    y_offset: u32,
    width: u32,
    height: u32,
    duration_ms: u32,
    dispose_to_background: bool,
    blend: bool,
    has_alpha: bool = false,

    fn isFullCanvas(self: FrameInfo, canvas: Canvas) bool {
        return self.width == canvas.width and self.height == canvas.height;
    }
};

fn decodeAnimation(allocator: std.mem.Allocator, canvas: Canvas, chunks: *ChunkIterator, options: Image.ReadOptions) Image.ReadError!Image {
    var result = Image{ .width = canvas.width, .height = canvas.height };
    errdefer result.deinit(allocator);

    const canvas_pixels = @as(usize, canvas.width) * canvas.height;

    // The canvas of the previous frame after its disposal has been applied.
    const prev_canvas = try allocator.alloc(color.Rgba32, canvas_pixels);
    defer allocator.free(prev_canvas);
    @memset(prev_canvas, color.Rgba32.from.u32Rgba(0));

    var have_anim = false;
    var prev_frame: ?FrameInfo = null;
    var prev_frame_was_keyframe = false;

    while (try chunks.next()) |chunk| {
        switch (chunk.type) {
            .ANIM => {
                if (chunk.payload.len < ANIM_CHUNK_SIZE) return Image.ReadError.InvalidData;
                // Background color (BGRA) is intentionally ignored, as browsers do.
                const loop_count = std.mem.readInt(u16, chunk.payload[4..6], .little);
                result.animation.loop_count = if (loop_count == 0) Image.AnimationLoopInfinite else loop_count;
                have_anim = true;
            },
            .ANMF => {
                if (!have_anim) return Image.ReadError.InvalidData;
                if (chunk.payload.len < ANMF_CHUNK_SIZE) return Image.ReadError.InvalidData;
                const header = chunk.payload[0..ANMF_CHUNK_SIZE];
                var frame = FrameInfo{
                    .x_offset = 2 * readLe24(header[0..3]),
                    .y_offset = 2 * readLe24(header[3..6]),
                    .width = 1 + readLe24(header[6..9]),
                    .height = 1 + readLe24(header[9..12]),
                    .duration_ms = readLe24(header[12..15]),
                    .dispose_to_background = (header[15] & 0x01) != 0,
                    .blend = (header[15] & 0x02) == 0,
                };
                if (frame.x_offset + frame.width > canvas.width or frame.y_offset + frame.height > canvas.height) {
                    return Image.ReadError.InvalidData;
                }

                // Start from the previous (disposed) canvas, or a cleared one for key frames.
                const frame_num = result.animation.frames.items.len + 1;
                _ = try Image.countPixels(canvas.width, canvas.height, .rgba32, frame_num);
                const current = try allocator.alloc(color.Rgba32, canvas_pixels);
                errdefer allocator.free(current);

                try decodeFrameInto(allocator, canvas, &frame, chunk.payload[ANMF_CHUNK_SIZE..], current, prev_canvas, frame_num, prev_frame, prev_frame_was_keyframe);

                const is_key_frame = isKeyFrame(frame, frame_num, prev_frame, prev_frame_was_keyframe, canvas);

                // Prepare the disposed canvas for the next frame.
                @memcpy(prev_canvas, current);
                if (frame.dispose_to_background) {
                    zeroFillRect(prev_canvas, canvas.width, frame.x_offset, frame.y_offset, frame.width, frame.height);
                }
                prev_frame = frame;
                prev_frame_was_keyframe = is_key_frame;

                const animation_frame = Image.AnimationFrame{
                    .pixels = .{ .rgba32 = current },
                    .duration = @as(f32, @floatFromInt(frame.duration_ms)) / 1000.0,
                    .disposal = if (frame.dispose_to_background) 2 else 1,
                    .left = std.math.cast(u16, frame.x_offset) orelse 0,
                    .top = std.math.cast(u16, frame.y_offset) orelse 0,
                    .frame_width = std.math.cast(u16, frame.width) orelse 0,
                    .frame_height = std.math.cast(u16, frame.height) orelse 0,
                };
                try result.animation.frames.append(allocator, animation_frame);
                if (result.animation.frames.items.len == 1) {
                    // The first frame is shared with the image pixels.
                    result.pixels = animation_frame.pixels;
                }
                if (result.animation.frames.items.len == options.max_frames) return result;
            },
            else => {},
        }
    }

    if (result.animation.frames.items.len == 0) return Image.ReadError.InvalidData;
    return result;
}

fn isKeyFrame(frame: FrameInfo, frame_num: usize, prev_frame: ?FrameInfo, prev_frame_was_keyframe: bool, canvas: Canvas) bool {
    if (frame_num == 1) return true;
    if ((!frame.has_alpha or !frame.blend) and frame.isFullCanvas(canvas)) return true;
    const prev = prev_frame orelse return true;
    return prev.dispose_to_background and (prev.isFullCanvas(canvas) or prev_frame_was_keyframe);
}

/// Decodes the ANMF sub-chunks (optional ALPH followed by VP8/VP8L) and
/// composites the frame onto `current`.
fn decodeFrameInto(
    allocator: std.mem.Allocator,
    canvas: Canvas,
    frame: *FrameInfo,
    payload: []const u8,
    current: []color.Rgba32,
    prev_canvas: []const color.Rgba32,
    frame_num: usize,
    prev_frame: ?FrameInfo,
    prev_frame_was_keyframe: bool,
) Image.ReadError!void {
    var sub_chunks = ChunkIterator{ .data = payload };
    var alpha_chunk: ?[]const u8 = null;

    var decoded: ?color.PixelStorage = null;
    defer if (decoded) |pixels| pixels.deinit(allocator);
    var decoded_width: u32 = 0;
    var decoded_height: u32 = 0;

    while (try sub_chunks.next()) |chunk| {
        switch (chunk.type) {
            .ALPH => alpha_chunk = chunk.payload,
            .VP8 => {
                var alpha_plane: ?[]u8 = null;
                defer if (alpha_plane) |plane| allocator.free(plane);
                if (alpha_chunk) |alph| {
                    const info = try vp8.getInfo(chunk.payload);
                    alpha_plane = try alpha.decode(allocator, alph, info.width, info.height);
                    frame.has_alpha = true;
                }
                const result = try vp8.decode(allocator, chunk.payload, alpha_plane, true);
                decoded = result.pixels;
                decoded_width = result.width;
                decoded_height = result.height;
                break;
            },
            .VP8L => {
                const result = try vp8l.decode(allocator, chunk.payload);
                defer result.deinit(allocator);
                frame.has_alpha = result.has_alpha;
                decoded = try argbToPixelStorage(allocator, result.argb);
                decoded_width = result.width;
                decoded_height = result.height;
                break;
            },
            else => {},
        }
    }

    const pixels = decoded orelse return Image.ReadError.InvalidData;
    if (decoded_width != frame.width or decoded_height != frame.height) return Image.ReadError.InvalidData;
    const frame_pixels = pixels.rgba32;

    const is_key_frame = isKeyFrame(frame.*, frame_num, prev_frame, prev_frame_was_keyframe, canvas);
    if (is_key_frame) {
        @memset(current, color.Rgba32.from.u32Rgba(0));
    } else {
        @memcpy(current, prev_canvas);
    }

    // Copy the frame into its rectangle.
    const stride: usize = canvas.width;
    for (0..frame.height) |y| {
        const dst_start = (frame.y_offset + y) * stride + frame.x_offset;
        const src_start = y * frame.width;
        @memcpy(current[dst_start .. dst_start + frame.width], frame_pixels[src_start .. src_start + frame.width]);
    }

    // Blend the transparent pixels of the frame with the previous canvas.
    if (frame_num > 1 and frame.blend and !is_key_frame) {
        const prev = prev_frame.?;
        if (!prev.dispose_to_background) {
            for (0..frame.height) |y| {
                const offset = (frame.y_offset + y) * stride + frame.x_offset;
                blendRow(current[offset .. offset + frame.width], prev_canvas[offset .. offset + frame.width]);
            }
        } else {
            // Pixels inside the previous frame rectangle were disposed to
            // transparent: blending them is a no-op. Only the parts of the
            // current rectangle outside of it need blending.
            for (0..frame.height) |y| {
                const canvas_y = frame.y_offset + y;
                const ranges = findBlendRangesAtRow(frame.*, prev, canvas_y);
                for (ranges) |range| {
                    if (range.width == 0) continue;
                    const offset = canvas_y * stride + range.left;
                    blendRow(current[offset .. offset + range.width], prev_canvas[offset .. offset + range.width]);
                }
            }
        }
    }
}

const BlendRange = struct { left: usize = 0, width: usize = 0 };

/// Returns the two horizontal ranges at row `canvas_y` that belong to `src`
/// but not to `dst`. A range is empty when its width is 0.
fn findBlendRangesAtRow(src: FrameInfo, dst: FrameInfo, canvas_y: usize) [2]BlendRange {
    const src_max_x = src.x_offset + src.width;
    const dst_max_x = dst.x_offset + dst.width;
    const dst_max_y = dst.y_offset + dst.height;
    var ranges = [2]BlendRange{ .{}, .{} };

    if (canvas_y < dst.y_offset or canvas_y >= dst_max_y or src.x_offset >= dst_max_x or src_max_x <= dst.x_offset) {
        ranges[0] = .{ .left = src.x_offset, .width = src.width };
        return ranges;
    }
    if (src.x_offset < dst.x_offset) {
        ranges[0] = .{ .left = src.x_offset, .width = dst.x_offset - src.x_offset };
    }
    if (src_max_x > dst_max_x) {
        ranges[1] = .{ .left = dst_max_x, .width = src_max_x - dst_max_x };
    }
    return ranges;
}

fn blendRow(src: []color.Rgba32, dst: []const color.Rgba32) void {
    for (src, dst) |*s, d| {
        if (s.a != 0xff) {
            s.* = blendPixelNonPremult(s.*, d);
        }
    }
}

/// Blends `src` over `dst`, assuming they are NOT pre-multiplied by alpha.
/// Uses the same integer approximation as libwebp so that results match.
fn blendPixelNonPremult(src: color.Rgba32, dst: color.Rgba32) color.Rgba32 {
    const src_a: u32 = src.a;
    if (src_a == 0) return dst;

    const dst_a: u32 = dst.a;
    // This is the approximate integer arithmetic for the actual formula:
    // dst_factor_a = (dst_a * (255 - src_a)) / 255.
    const dst_factor_a = (dst_a * (256 - src_a)) >> 8;
    const blend_a = src_a + dst_factor_a;
    const scale = (@as(u32, 1) << 24) / blend_a;

    return .{
        .r = blendChannelNonPremult(src.r, src_a, dst.r, dst_factor_a, scale),
        .g = blendChannelNonPremult(src.g, src_a, dst.g, dst_factor_a, scale),
        .b = blendChannelNonPremult(src.b, src_a, dst.b, dst_factor_a, scale),
        .a = @intCast(blend_a),
    };
}

inline fn blendChannelNonPremult(src: u8, src_a: u32, dst: u8, dst_a: u32, scale: u32) u8 {
    const blend_unscaled: u64 = @as(u64, src) * src_a + @as(u64, dst) * dst_a;
    return @intCast((blend_unscaled * scale) >> 24);
}

fn zeroFillRect(canvas_pixels: []color.Rgba32, stride: u32, x: u32, y: u32, width: u32, height: u32) void {
    for (0..height) |row| {
        const start = (y + row) * @as(usize, stride) + x;
        @memset(canvas_pixels[start .. start + width], color.Rgba32.from.u32Rgba(0));
    }
}

//------------------------------------------------------------------------------
// Helpers

inline fn readLe24(bytes: *const [3]u8) u32 {
    return @as(u32, bytes[0]) | (@as(u32, bytes[1]) << 8) | (@as(u32, bytes[2]) << 16);
}

/// Converts decoded ARGB pixels to an owned rgba32 pixel storage.
fn argbToPixelStorage(allocator: std.mem.Allocator, argb: []const u32) Image.ReadError!color.PixelStorage {
    const pixels = try allocator.alloc(color.Rgba32, argb.len);
    for (argb, pixels) |in, *out| {
        out.* = argbToRgba32(in);
    }
    return .{ .rgba32 = pixels };
}

pub inline fn argbToRgba32(argb: u32) color.Rgba32 {
    return .{
        .r = @truncate(argb >> 16),
        .g = @truncate(argb >> 8),
        .b = @truncate(argb),
        .a = @truncate(argb >> 24),
    };
}

test {
    std.testing.refAllDecls(@This());
    _ = alpha;
    _ = vp8;
    _ = vp8l;
}
