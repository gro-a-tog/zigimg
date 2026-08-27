//! WebP image format decoder
//! Supports VP8 (lossy), VP8L (lossless), and animated WebP
//!
//! Based on:
//! - RIFF Container: https://developers.google.com/speed/webp/docs/riff_container
//! - VP8 Bitstream: RFC 6386
//! - VP8L Bitstream: https://developers.google.com/speed/webp/docs/webp_lossless_bitstream_specification

const std = @import("std");
const color = @import("../color.zig");
const FormatInterface = @import("../FormatInterface.zig");
const Image = @import("../Image.zig");
const io = @import("../io.zig");
const types = @import("webp/types.zig");
const vp8 = @import("webp/vp8.zig");
const vp8l = @import("webp/vp8l.zig");

pub const WebP = struct {
    /// Encoder options (not implemented - read-only format for now)
    pub const EncoderOptions = struct {};

    pub fn formatInterface() FormatInterface {
        return FormatInterface{
            .formatDetect = formatDetect,
            .readImage = readImage,
            .writeImage = writeImage,
        };
    }

    /// Detect if the stream contains a WebP file
    pub fn formatDetect(read_stream: *io.ReadStream) Image.ReadError!bool {
        const reader = read_stream.reader();

        // Need at least 12 bytes for RIFF header
        const header_bytes = reader.peek(12) catch return false;

        // Check RIFF magic at offset 0 and WEBP magic at offset 8
        return std.mem.eql(u8, header_bytes[0..4], types.RIFF_MAGIC) and
            std.mem.eql(u8, header_bytes[8..12], types.WEBP_MAGIC);
    }

    /// Read a WebP image
    pub fn readImage(allocator: std.mem.Allocator, read_stream: *io.ReadStream) Image.ReadError!Image {
        var result = Image{};
        errdefer result.deinit(allocator);

        const reader = read_stream.reader();

        // Parse RIFF header
        const riff_header = reader.takeStruct(types.RiffHeader, .little) catch
            return Image.ReadError.InvalidData;

        if (!riff_header.validate()) {
            return Image.ReadError.InvalidData;
        }

        // Peek at first chunk to determine format variant
        const chunk_header = reader.takeStruct(types.ChunkHeader, .little) catch
            return Image.ReadError.InvalidData;

        const chunk_type = chunk_header.chunkType();

        switch (chunk_type) {
            .VP8L => {
                // Simple lossless format (no VP8X header)
                const decoded = try vp8l.decode(allocator, reader, chunk_header.size);
                result.pixels = decoded.pixels;
                result.width = decoded.width;
                result.height = decoded.height;
            },
            .VP8 => {
                // Simple lossy format (no VP8X header)
                const decoded = try vp8.decode(allocator, reader, chunk_header.size, null);
                result.pixels = decoded.pixels;
                result.width = decoded.width;
                result.height = decoded.height;
            },
            .VP8X => {
                // Extended format
                try parseExtendedFormat(allocator, read_stream, chunk_header.size, &result);
            },
            else => {
                return Image.ReadError.InvalidData;
            },
        }

        return result;
    }

    /// Write a WebP image (not implemented)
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

    /// Parse extended WebP format (VP8X header present)
    fn parseExtendedFormat(
        allocator: std.mem.Allocator,
        read_stream: *io.ReadStream,
        vp8x_size: u32,
        image: *Image,
    ) Image.ReadError!void {
        const reader = read_stream.reader();

        // VP8X chunk should be exactly 10 bytes
        if (vp8x_size != 10) {
            return Image.ReadError.InvalidData;
        }

        const vp8x = reader.takeStruct(types.VP8XHeader, .little) catch
            return Image.ReadError.InvalidData;

        const canvas_width = vp8x.canvasWidth();
        const canvas_height = vp8x.canvasHeight();

        // Validate canvas dimensions
        if (canvas_width == 0 or canvas_height == 0) {
            return Image.ReadError.InvalidData;
        }

        // Check for overflow in pixel count
        const pixel_count = @as(u64, canvas_width) * @as(u64, canvas_height);
        if (pixel_count > std.math.maxInt(u32)) {
            return Image.ReadError.InvalidData;
        }

        image.width = canvas_width;
        image.height = canvas_height;

        // Process subsequent chunks
        var alpha_data: ?[]u8 = null;
        defer if (alpha_data) |a| allocator.free(a);

        while (true) {
            const chunk = reader.takeStruct(types.ChunkHeader, .little) catch break;
            const padded_size = chunk.paddedSize();

            switch (chunk.chunkType()) {
                .ICCP => {
                    // ICC color profile - skip for now
                    try reader.discardAll(padded_size);
                },
                .ANIM => {
                    // Animation header - parse animation
                    try parseAnimation(allocator, read_stream, chunk.size, vp8x, image);
                    return;
                },
                .ALPH => {
                    // Alpha channel data
                    alpha_data = try parseAlphaChunk(allocator, reader, chunk.size, canvas_width, canvas_height);
                },
                .VP8L => {
                    // Lossless image data
                    const decoded = try vp8l.decode(allocator, reader, chunk.size);

                    // VP8L includes its own alpha, so we use it directly
                    image.pixels = decoded.pixels;

                    // Dimensions from VP8X header take precedence
                    if (decoded.width != canvas_width or decoded.height != canvas_height) {
                        // VP8L dimensions must match canvas
                        return Image.ReadError.InvalidData;
                    }
                    return;
                },
                .VP8 => {
                    // Lossy image data
                    const decoded = try vp8.decode(allocator, reader, chunk.size, alpha_data);
                    image.pixels = decoded.pixels;

                    if (alpha_data) |a| {
                        allocator.free(a);
                    }
                    return;
                },
                .EXIF, .XMP => {
                    // Metadata - skip
                    try reader.discardAll(padded_size);
                },
                else => {
                    // Unknown chunk - skip
                    try reader.discardAll(padded_size);
                },
            }
        }

        // If we get here without finding image data, that's an error
        return Image.ReadError.InvalidData;
    }

    /// Parse ALPH chunk for alpha channel data
    fn parseAlphaChunk(
        allocator: std.mem.Allocator,
        reader: *std.Io.Reader,
        chunk_size: u32,
        width: u32,
        height: u32,
    ) Image.ReadError![]u8 {
        if (chunk_size < 1) {
            return Image.ReadError.InvalidData;
        }

        // Read alpha flags
        const flags_byte = try reader.takeByte();
        const flags: types.AlphaFlags = @bitCast(flags_byte);

        const data_size = chunk_size - 1;
        const pixel_count = @as(usize, width) * @as(usize, height);

        // Allocate alpha buffer
        const alpha = try allocator.alloc(u8, pixel_count);
        errdefer allocator.free(alpha);

        const compression: types.AlphaCompression = @fromBackingInt(@intCast(flags.compression));

        switch (compression) {
            .uncompressed => {
                // Raw alpha data
                if (data_size != pixel_count) {
                    return Image.ReadError.InvalidData;
                }
                _ = try reader.readSliceAll(alpha);
            },
            .lossless => {
                // Alpha compressed with VP8L lossless format
                // The green channel of the VP8L output is the alpha
                const decoded = try vp8l.decode(allocator, reader, data_size);
                defer decoded.pixels.deinit(allocator);

                // Extract green channel as alpha
                switch (decoded.pixels) {
                    .rgba32 => |pixels| {
                        if (pixels.len != pixel_count) {
                            return Image.ReadError.InvalidData;
                        }
                        for (pixels, 0..) |pixel, i| {
                            alpha[i] = pixel.g; // Green channel is alpha
                        }
                    },
                    else => return Image.ReadError.InvalidData,
                }
            },
            _ => return Image.ReadError.InvalidData,
        }

        // Apply inverse filtering if needed
        const filter: types.AlphaFilter = @fromBackingInt(@intCast(flags.filtering));
        try applyAlphaFilter(alpha, width, height, filter);

        return alpha;
    }

    /// Apply inverse alpha filtering
    fn applyAlphaFilter(alpha: []u8, width: u32, height: u32, filter: types.AlphaFilter) !void {
        switch (filter) {
            .none => {},
            .horizontal => {
                // Each pixel predicted from left neighbor
                for (0..height) |y| {
                    const row_start = y * width;
                    for (1..width) |x| {
                        const idx = row_start + x;
                        alpha[idx] +%= alpha[idx - 1];
                    }
                }
            },
            .vertical => {
                // Each pixel predicted from top neighbor
                for (1..height) |y| {
                    const row_start = y * width;
                    const prev_row_start = (y - 1) * width;
                    for (0..width) |x| {
                        alpha[row_start + x] +%= alpha[prev_row_start + x];
                    }
                }
            },
            .gradient => {
                // Gradient prediction: left + top - top_left
                for (1..height) |y| {
                    const row_start = y * width;
                    const prev_row_start = (y - 1) * width;

                    // First column: predict from top
                    alpha[row_start] +%= alpha[prev_row_start];

                    for (1..width) |x| {
                        const idx = row_start + x;
                        const left = alpha[idx - 1];
                        const top = alpha[prev_row_start + x];
                        const top_left = alpha[prev_row_start + x - 1];

                        // Gradient: left + top - top_left, clamped to [0, 255]
                        const pred = @as(i16, left) + @as(i16, top) - @as(i16, top_left);
                        const clamped: u8 = @intCast(std.math.clamp(pred, 0, 255));
                        alpha[idx] +%= clamped;
                    }
                }
            },
        }
    }

    /// Parse animated WebP
    fn parseAnimation(
        allocator: std.mem.Allocator,
        read_stream: *io.ReadStream,
        anim_chunk_size: u32,
        vp8x: types.VP8XHeader,
        image: *Image,
    ) Image.ReadError!void {
        const reader = read_stream.reader();

        if (anim_chunk_size != 6) {
            return Image.ReadError.InvalidData;
        }

        const anim_header = reader.takeStruct(types.AnimHeader, .little) catch
            return Image.ReadError.InvalidData;

        // Set loop count
        image.animation.loop_count = if (anim_header.loop_count == 0)
            Image.AnimationLoopInfinite
        else
            @intCast(anim_header.loop_count);

        // Initialize frame list (uses default empty list)

        const canvas_width = vp8x.canvasWidth();
        const canvas_height = vp8x.canvasHeight();
        const bg_color = anim_header.bgColor();

        // Parse ANMF frames
        while (true) {
            const chunk = reader.takeStruct(types.ChunkHeader, .little) catch break;

            if (chunk.chunkType() != .ANMF) {
                // Skip non-frame chunks at end (EXIF, XMP, etc.)
                try reader.discardAll(chunk.paddedSize());
                continue;
            }

            // Parse frame
            const frame = try parseAnimationFrame(
                allocator,
                reader,
                chunk.size,
                canvas_width,
                canvas_height,
                bg_color,
            );

            // First frame is also stored in image.pixels
            if (image.animation.frames.items.len == 0) {
                image.pixels = frame.pixels;
            }

            try image.animation.frames.append(allocator, frame);
        }

        // Must have at least one frame
        if (image.animation.frames.items.len == 0) {
            return Image.ReadError.InvalidData;
        }
    }

    /// Parse a single animation frame
    fn parseAnimationFrame(
        allocator: std.mem.Allocator,
        reader: *std.Io.Reader,
        frame_chunk_size: u32,
        canvas_width: u32,
        canvas_height: u32,
        bg_color: types.BgraColor,
    ) Image.ReadError!Image.AnimationFrame {
        _ = canvas_width;
        _ = canvas_height;
        _ = bg_color;

        if (frame_chunk_size < 16) {
            return Image.ReadError.InvalidData;
        }

        const frame_header = reader.takeStruct(types.FrameHeader, .little) catch
            return Image.ReadError.InvalidData;

        const frame_width = frame_header.frameWidth();
        const frame_height = frame_header.frameHeight();
        const duration_ms = frame_header.duration();

        // Remaining data is frame payload (ALPH + VP8/VP8L)
        const payload_size = frame_chunk_size - @sizeOf(types.FrameHeader);
        var remaining = payload_size;

        var alpha_data: ?[]u8 = null;
        defer if (alpha_data) |a| allocator.free(a);

        // Parse frame payload chunks
        while (remaining >= @sizeOf(types.ChunkHeader)) {
            const sub_chunk = reader.takeStruct(types.ChunkHeader, .little) catch
                return Image.ReadError.InvalidData;

            remaining -= @sizeOf(types.ChunkHeader);
            const sub_padded = sub_chunk.paddedSize();

            if (sub_padded > remaining) {
                return Image.ReadError.InvalidData;
            }

            switch (sub_chunk.chunkType()) {
                .ALPH => {
                    alpha_data = try parseAlphaChunk(allocator, reader, sub_chunk.size, frame_width, frame_height);
                },
                .VP8L => {
                    const decoded = try vp8l.decode(allocator, reader, sub_chunk.size);

                    // Duration is in milliseconds, convert to seconds as float
                    return Image.AnimationFrame{
                        .pixels = decoded.pixels,
                        .duration = @as(f32, @floatFromInt(duration_ms)) / 1000.0,
                    };
                },
                .VP8 => {
                    const decoded = try vp8.decode(allocator, reader, sub_chunk.size, alpha_data);

                    if (alpha_data) |a| {
                        allocator.free(a);
                    }

                    return Image.AnimationFrame{
                        .pixels = decoded.pixels,
                        .duration = @as(f32, @floatFromInt(duration_ms)) / 1000.0,
                    };
                },
                else => {
                    // Skip unknown sub-chunks
                    try reader.discardAll(sub_padded);
                },
            }

            remaining -= sub_padded;
        }

        // Should have found image data
        return Image.ReadError.InvalidData;
    }
};

test {
    std.testing.refAllDecls(@This());
}
