const color = @import("../color.zig");
const FormatInterface = @import("../FormatInterface.zig");
const Image = @import("../Image.zig");
const io = @import("../io.zig");
const PixelFormat = @import("../pixel_format.zig").PixelFormat;
const std = @import("std");
const utils = @import("../utils.zig");

pub const CompressionFlag = enum(u8) {
    uncompressed = 0x0,
    rle = 0x1,
    _,
};

pub const Dimensions = enum(u16) {
    // one long scanline
    scanline = 0x1,
    // single channel bitmap, size = x_size * y_size
    single_channel = 0x2,
    // multi channel bitmap, size = z_size
    multi_channel = 0x3,
    _,
};

pub const SgiPixelFormat = enum(u32) {
    // normal: black&white = 1 chan, color = 3 chans, color + alpha = 4 chans
    normal = 0x0,
    // obsolete
    dithered = 0x1,
    // obsolete
    need_cmap = 0x2,
    // image is cmap-only
    cmap_only = 0x3,
    _,
};

const Header = extern struct {
    const size = 510;
    const magic_number = [2]u8{ 0x1, 0xda };

    compression: CompressionFlag align(1),
    bytes_per_channel: u8 align(1),
    dimension: Dimensions align(1),
    x_size: u16 align(1),
    y_size: u16 align(1),
    z_size: u16 align(1),
    pix_min: u32 align(1),
    pix_max: u32 align(1),
    dummy1: u32 align(1),
    image_name: [80]u8 align(1),
    pixel_format: SgiPixelFormat align(1),
    dummy2: [404]u8 align(1),

    pub fn debug(self: *const Header) void {
        std.log.debug("{}", .{self});
    }

    comptime {
        std.debug.assert(@sizeOf(Header) == Header.size);
    }
};

pub const SGI = struct {
    header: Header = undefined,
    palette: utils.FixedStorage(color.Rgba32, 256) = .{},

    pub fn width(self: *SGI) usize {
        return self.header.x_size;
    }

    pub fn height(self: *SGI) usize {
        return self.header.y_size;
    }

    pub fn formatInterface() FormatInterface {
        return FormatInterface{
            .formatDetect = formatDetect,
            .readImage = readImage,
            .writeImage = writeImage,
        };
    }

    pub fn formatDetect(read_stream: *io.ReadStream) Image.ReadError!bool {
        const reader = read_stream.reader();

        const magic_buffer = try reader.peek(Header.magic_number.len);

        return std.mem.eql(u8, magic_buffer[0..], Header.magic_number[0..]);
    }

    pub fn pixelFormat(self: *SGI) Image.Error!PixelFormat {
        const is_wide = switch (self.header.bytes_per_channel) {
            1 => false,
            2 => true,
            else => return Image.Error.Unsupported,
        };
        switch (self.header.pixel_format) {
            .normal => {
                switch (self.header.dimension) {
                    .multi_channel => switch (self.header.z_size) {
                        3 => return if (is_wide) .rgb48 else .rgb24,
                        4 => return if (is_wide) .rgba64 else .rgba32,
                        else => return Image.Error.Unsupported,
                    },
                    .single_channel => return if (is_wide) .grayscale16 else .grayscale8,
                    else => return Image.Error.Unsupported,
                }
            },
            else => return Image.Error.Unsupported,
        }
    }

    /// The header of a single channel picture may hold any `z_size`.
    fn channelCount(self: *SGI) usize {
        return if (self.header.dimension == .multi_channel) self.header.z_size else 1;
    }

    pub fn writeImage(allocator: std.mem.Allocator, write_stream: *io.WriteStream, image: Image, encoder_options: Image.EncoderOptions) Image.WriteError!void {
        _ = allocator;
        _ = write_stream;
        _ = image;
        _ = encoder_options;
    }

    pub fn readImage(allocator: std.mem.Allocator, read_stream: *io.ReadStream) Image.ReadError!Image {
        var result = Image{};
        errdefer result.deinit(allocator);

        var sgi = SGI{};

        const pixels = try sgi.read(allocator, read_stream);

        result.pixels = pixels;
        result.width = sgi.width();
        result.height = sgi.height();

        return result;
    }

    /// Fills `buffer` with the channels one after the other, each with its lines
    /// from the bottom up. What a compressed line leaves out is zero.
    pub fn uncompressBitmap(
        self: *SGI,
        allocator: std.mem.Allocator,
        read_stream: *io.ReadStream,
        buffer: []u8,
    ) !void {
        const reader = read_stream.reader();

        switch (self.header.compression) {
            .uncompressed => try reader.readSliceAll(buffer),
            .rle => {
                const line_count = self.height() * self.channelCount();

                // Where each line starts in the file, and then how long each is
                const tables: []u8 = try allocator.alloc(u8, line_count * 2 * @sizeOf(u32));
                defer allocator.free(tables);
                try reader.readSliceAll(tables);
                const offsets = tables[0 .. line_count * @sizeOf(u32)];
                const sizes = tables[line_count * @sizeOf(u32) ..];

                const data_start = Header.magic_number.len + Header.size + tables.len;
                const data: []u8 = try allocator.alloc(
                    u8,
                    std.math.cast(usize, try read_stream.getEndPos() - read_stream.getPos()) orelse return Image.ReadError.StreamTooLong,
                );
                defer allocator.free(data);
                try reader.readSliceAll(data);

                @memset(buffer, 0);
                const line_size = buffer.len / line_count;
                for (0..line_count) |index| {
                    const offset = std.mem.readInt(u32, offsets[index * 4 ..][0..4], .big);
                    const size = std.mem.readInt(u32, sizes[index * 4 ..][0..4], .big);
                    if (offset < data_start or offset - data_start > data.len) return Image.ReadError.InvalidData;
                    const source = data[offset - data_start ..];
                    if (size > source.len) return Image.ReadError.InvalidData;
                    try uncompressLine(source[0..size], buffer[index * line_size ..][0..line_size], self.header.bytes_per_channel);
                }
            },
            _ => return Image.Error.Unsupported,
        }
    }

    /// Unpacks the packets of `source` into `line`, whose samples take
    /// `sample_size` bytes each.
    fn uncompressLine(source: []const u8, line: []u8, sample_size: usize) error{InvalidData}!void {
        var from: usize = 0;
        var to: usize = 0;
        while (source.len - from >= sample_size) {
            // A packet starts with a whole sample, whose low byte tells its kind
            const packet = source[from + sample_size - 1];
            from += sample_size;
            const size = @as(usize, packet & 0x7f) * sample_size;
            if (size == 0) return;
            if (size > line.len - to) return error.InvalidData;
            const run = line[to..][0..size];
            to += size;
            if (packet & 0x80 != 0) {
                if (size > source.len - from) return error.InvalidData;
                @memcpy(run, source[from..][0..size]);
                from += size;
            } else {
                if (sample_size > source.len - from) return error.InvalidData;
                for (run, 0..) |*byte, index| byte.* = source[from + index % sample_size];
                from += sample_size;
            }
        }
    }

    pub fn read(self: *SGI, allocator: std.mem.Allocator, read_stream: *io.ReadStream) Image.ReadError!color.PixelStorage {
        if (!try formatDetect(read_stream)) {
            return Image.ReadError.InvalidData;
        }

        const reader = read_stream.reader();

        // Toss the magic number
        reader.toss(Header.magic_number.len);

        self.header = reader.takeStruct(Header, .big) catch return Image.ReadError.InvalidData;

        const pixel_format = try self.pixelFormat();

        const image_width = self.width();
        const image_height = self.height();
        const pixel_count = try Image.countPixels(image_width, image_height, pixel_format, 1);
        var pixels = try color.PixelStorage.init(allocator, pixel_format, pixel_count);
        errdefer pixels.deinit(allocator);

        const buffer: []u8 = try allocator.alloc(u8, pixel_count * self.channelCount() * self.header.bytes_per_channel);
        defer allocator.free(buffer);

        try self.uncompressBitmap(allocator, read_stream, buffer);

        switch (pixels) {
            inline .grayscale8, .grayscale16, .rgb24, .rgb48, .rgba32, .rgba64 => |storage| {
                const Pixel = @typeInfo(@TypeOf(storage)).pointer.child;
                const channels: []const []const u8 = comptime if (@hasField(Pixel, "value"))
                    &.{"value"}
                else if (@hasField(Pixel, "a"))
                    &.{ "r", "g", "b", "a" }
                else
                    &.{ "r", "g", "b" };
                for (0..image_height) |y| {
                    // scanlines are stored bottom-up in sgi files
                    const line_start = (image_height - y - 1) * image_width;
                    for (storage[y * image_width ..][0..image_width], line_start..) |*pixel, offset| {
                        inline for (channels, 0..) |field_name, channel| {
                            const Sample = @FieldType(Pixel, field_name);
                            const start = (channel * pixel_count + offset) * @sizeOf(Sample);
                            @field(pixel, field_name) = std.mem.readInt(Sample, buffer[start..][0..@sizeOf(Sample)], .big);
                        }
                    }
                }
            },
            else => return Image.Error.Unsupported,
        }

        return pixels;
    }
};
