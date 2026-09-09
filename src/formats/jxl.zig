//! JPEG XL image format decoder.
//!
//! Supports bare codestreams (ISO/IEC 18181-1) and the box-based container
//! format (ISO/IEC 18181-2), including partial codestream boxes and the Exif
//! and XMP metadata boxes.
//!
//! References:
//! - ISO/IEC 18181-1:2024 (codestream) and ISO/IEC 18181-2:2024 (file format)
//! - jxl-oxide: https://github.com/tirr-c/jxl-oxide
//! - libjxl: https://github.com/libjxl/libjxl

const std = @import("std");
const color = @import("../color.zig");
const FormatInterface = @import("../FormatInterface.zig");
const Image = @import("../Image.zig");
const io = @import("../io.zig");
pub const bit_reader = @import("jxl/bit_reader.zig");
pub const colour = @import("jxl/colour.zig");
pub const dct = @import("jxl/dct.zig");
pub const entropy = @import("jxl/entropy.zig");
pub const filters = @import("jxl/filters.zig");
pub const frame = @import("jxl/frame.zig");
pub const grid = @import("jxl/grid.zig");
pub const modular = @import("jxl/modular.zig");
pub const predictor = @import("jxl/predictor.zig");
pub const quant_tables = @import("jxl/quant_tables.zig");
pub const render = @import("jxl/render.zig");
pub const transform = @import("jxl/transform.zig");
pub const vardct = @import("jxl/vardct.zig");
pub const headers = @import("jxl/headers.zig");
pub const icc = @import("jxl/icc.zig");
pub const tables = @import("jxl/tables.zig");

pub const Error = Image.ReadError;

/// First two bytes of a bare codestream.
pub const CODESTREAM_SIGNATURE = [_]u8{ 0xff, 0x0a };
/// The signature box that starts a container file.
pub const CONTAINER_SIGNATURE = [_]u8{ 0x00, 0x00, 0x00, 0x0c, 'J', 'X', 'L', ' ', 0x0d, 0x0a, 0x87, 0x0a };

const BOX_HEADER_SIZE = 8;
const EXTENDED_BOX_HEADER_SIZE = 16;
const MAX_IMAGE_AREA = 1 << 32;

pub const BoxType = enum {
    /// Signature box, "JXL ".
    signature,
    /// File type box, "ftyp".
    file_type,
    /// Level box, "jxll".
    level,
    /// Complete codestream, "jxlc".
    codestream,
    /// Partial codestream, "jxlp".
    partial_codestream,
    /// Frame index, "jxli".
    frame_index,
    /// JPEG reconstruction data, "jbrd".
    jpeg_reconstruction,
    /// Exif metadata, "Exif".
    exif,
    /// XML metadata (XMP), "xml ".
    xml,
    /// JUMBF metadata, "jumb".
    jumbf,
    /// Brotli-compressed box, "brob".
    brotli,
    unknown,

    fn fromFourCC(fourcc: *const [4]u8) BoxType {
        const map = std.StaticStringMap(BoxType).initComptime(.{
            .{ "JXL ", .signature },
            .{ "ftyp", .file_type },
            .{ "jxll", .level },
            .{ "jxlc", .codestream },
            .{ "jxlp", .partial_codestream },
            .{ "jxli", .frame_index },
            .{ "jbrd", .jpeg_reconstruction },
            .{ "Exif", .exif },
            .{ "xml ", .xml },
            .{ "jumb", .jumbf },
            .{ "brob", .brotli },
        });
        return map.get(fourcc) orelse .unknown;
    }
};

const Box = struct {
    type: BoxType,
    payload: []const u8,
};

/// Iterates over the boxes of a container file.
const BoxIterator = struct {
    data: []const u8,
    pos: usize = 0,

    fn next(self: *BoxIterator) Error!?Box {
        if (self.pos >= self.data.len) return null;
        const remaining = self.data[self.pos..];
        if (remaining.len < BOX_HEADER_SIZE) return Error.InvalidData;

        var header_size: usize = BOX_HEADER_SIZE;
        var box_size: u64 = std.mem.readInt(u32, remaining[0..4], .big);
        if (box_size == 1) {
            // Extended size.
            if (remaining.len < EXTENDED_BOX_HEADER_SIZE) return Error.InvalidData;
            box_size = std.mem.readInt(u64, remaining[8..16], .big);
            header_size = EXTENDED_BOX_HEADER_SIZE;
        } else if (box_size == 0) {
            // The box extends to the end of the file.
            box_size = remaining.len;
        }
        if (box_size < header_size or box_size > remaining.len) return Error.InvalidData;

        const payload = remaining[header_size..@intCast(box_size)];
        self.pos += @intCast(box_size);
        return Box{ .type = BoxType.fromFourCC(remaining[4..8]), .payload = payload };
    }
};

/// The parts of a file that matter to the decoder: the codestream and the
/// metadata boxes around it.
pub const Container = struct {
    /// The complete codestream.
    codestream: []const u8,
    /// Whether `codestream` was assembled from partial codestream boxes and
    /// is owned by the container.
    owns_codestream: bool = false,
    /// Payload of the Exif box without its 4-byte TIFF header offset field.
    exif: ?[]const u8 = null,
    /// Payload of the XML box, usually XMP.
    xml: ?[]const u8 = null,
    /// A JPEG reconstruction box is present (its content is not used).
    has_jpeg_reconstruction: bool = false,

    pub fn parse(allocator: std.mem.Allocator, data: []const u8) Error!Container {
        if (std.mem.startsWith(u8, data, &CODESTREAM_SIGNATURE)) {
            return .{ .codestream = data };
        }
        if (!std.mem.startsWith(u8, data, &CONTAINER_SIGNATURE)) return Error.InvalidData;

        var container = Container{ .codestream = &.{} };
        var partial: std.ArrayList(u8) = .empty;
        defer partial.deinit(allocator);
        var next_partial_index: u32 = 0;
        var partial_finished = false;
        var have_codestream = false;

        var boxes = BoxIterator{ .data = data, .pos = CONTAINER_SIGNATURE.len };
        while (try boxes.next()) |box| {
            switch (box.type) {
                .codestream => {
                    if (have_codestream or next_partial_index != 0) return Error.InvalidData;
                    container.codestream = box.payload;
                    have_codestream = true;
                },
                .partial_codestream => {
                    if (have_codestream or partial_finished or box.payload.len < 4) return Error.InvalidData;
                    const index = std.mem.readInt(u32, box.payload[0..4], .big);
                    if ((index & 0x7fff_ffff) != next_partial_index) return Error.InvalidData;
                    next_partial_index += 1;
                    partial_finished = (index & 0x8000_0000) != 0;
                    try partial.appendSlice(allocator, box.payload[4..]);
                },
                .exif => {
                    // The payload starts with the offset of the TIFF header.
                    if (box.payload.len < 4) return Error.InvalidData;
                    const offset = std.mem.readInt(u32, box.payload[0..4], .big);
                    if (offset > box.payload.len - 4) return Error.InvalidData;
                    container.exif = box.payload[4 + offset ..];
                },
                .xml => container.xml = box.payload,
                .jpeg_reconstruction => container.has_jpeg_reconstruction = true,
                // Brotli-compressed metadata boxes and everything else are skipped.
                else => {},
            }
        }

        if (!have_codestream) {
            if (next_partial_index == 0) return Error.InvalidData;
            container.codestream = try partial.toOwnedSlice(allocator);
            container.owns_codestream = true;
        }
        return container;
    }

    pub fn deinit(self: *Container, allocator: std.mem.Allocator) void {
        if (self.owns_codestream) allocator.free(self.codestream);
        self.* = .{ .codestream = &.{} };
    }
};

//------------------------------------------------------------------------------
// Public API

pub const XybOutput = enum {
    /// Follow the colour encoding signalled in the image header, like djxl.
    signalled,
    srgb,
    linear_srgb,
};

pub const Options = struct {
    /// When set, groups are decoded concurrently on this I/O implementation.
    io: ?std.Io = null,
    /// Apply the EXIF orientation of the image header.
    apply_orientation: bool = true,
    /// Colour encoding of the output for XYB-encoded images.
    xyb_output: XybOutput = .signalled,
    /// Upper bound on concurrent tasks, defaults to the CPU count.
    max_threads: ?usize = null,
};

/// Options used when decoding through the `Image` API.
pub var default_options: Options = .{};

/// Lower-level decoder that gives access to the image header and metadata
/// boxes in addition to the pixels.
pub const Decoder = struct {
    allocator: std.mem.Allocator,
    options: Options,
    container: Container,
    header: headers.ImageHeader,
    /// The embedded ICC profile, when the colour encoding is given by one.
    icc_profile: ?[]u8,
    /// Byte offset of the first frame in the codestream.
    frames_offset: usize,

    pub fn init(allocator: std.mem.Allocator, data: []const u8, options: Options) Error!Decoder {
        var container = try Container.parse(allocator, data);
        errdefer container.deinit(allocator);

        var br = bit_reader.BitReader.init(container.codestream);
        var header = try headers.ImageHeader.read(allocator, &br);
        errdefer header.deinit(allocator);
        if (@as(u64, header.size.width) * header.size.height >= MAX_IMAGE_AREA) return Error.InvalidData;

        var icc_profile: ?[]u8 = null;
        errdefer if (icc_profile) |p| allocator.free(p);
        if (header.metadata.color_encoding.want_icc) {
            icc_profile = try icc.readProfile(allocator, &br);
        }
        try br.zeroPadToByte();

        // The preview frame is not decoded.
        if (header.metadata.preview != null) {
            var preview = try frame.Frame.read(allocator, &br, &header);
            preview.deinit(allocator);
        }

        return .{
            .allocator = allocator,
            .options = options,
            .container = container,
            .header = header,
            .icc_profile = icc_profile,
            .frames_offset = br.bytePosition(),
        };
    }

    pub fn deinit(self: *Decoder) void {
        if (self.icc_profile) |p| self.allocator.free(p);
        self.header.deinit(self.allocator);
        self.container.deinit(self.allocator);
        self.* = undefined;
    }

    /// The ICC profile embedded in the codestream, if any.
    pub fn iccProfile(self: *const Decoder) ?[]const u8 {
        return self.icc_profile;
    }

    pub fn metadata(self: *const Decoder) *const headers.ImageMetadata {
        return &self.header.metadata;
    }

    /// Width of the decoded image, with the orientation applied when enabled.
    pub fn width(self: *const Decoder) u32 {
        return self.orientedSize()[0];
    }

    /// Height of the decoded image, with the orientation applied when enabled.
    pub fn height(self: *const Decoder) u32 {
        return self.orientedSize()[1];
    }

    fn orientedSize(self: *const Decoder) [2]u32 {
        const size = self.header.size;
        if (!self.options.apply_orientation) return .{ size.width, size.height };
        return self.header.metadata.orientedSize(size.width, size.height);
    }

    pub fn exif(self: *const Decoder) ?[]const u8 {
        return self.container.exif;
    }

    pub fn xmp(self: *const Decoder) ?[]const u8 {
        return self.container.xml;
    }

    /// Decodes the image into float channels, one `FrameImage` per displayed
    /// frame, without applying the orientation. Colour channels come first,
    /// then every extra channel of the image header.
    pub fn decodeFrames(self: *Decoder) Error![]render.FrameImage {
        const allocator = self.allocator;
        const meta = &self.header.metadata;
        var br = bit_reader.BitReader.init(self.container.codestream);
        try br.skipBits(self.frames_offset * 8);

        var current = try frame.Frame.read(allocator, &br, &self.header);
        defer current.deinit(allocator);
        const header = &current.header;

        // Only single, full-size frames so far.
        if (!header.is_last or header.frame_type != .regular or header.have_crop) return Image.Error.Unsupported;
        if (header.width != self.header.size.width or header.height != self.header.size.height) return Image.Error.Unsupported;

        const frames = try allocator.alloc(render.FrameImage, 1);
        errdefer allocator.free(frames);
        if (header.encoding == .modular) {
            if (header.do_ycbcr) return Image.Error.Unsupported;
            var decoded = try frame.decodeModular(&current, allocator, &self.header);
            defer decoded.deinit(allocator);
            const channels = decoded.image.image_channels;
            const num_color = header.encoded_color_channels;
            const colour_planes = try render.modularColourToFloat(allocator, &self.header, num_color, channels, meta.xyb_encoded, decoded.lf_dequant);
            frames[0] = try render.buildFrameImage(allocator, &self.header, header, colour_planes, channels[num_color..], meta.xyb_encoded, .{});
        } else {
            var decoded = try frame.decodeVarDct(&current, allocator, &self.header);
            defer decoded.deinit(allocator);
            const colour_planes = try allocator.alloc(render.FloatPlane, 3);
            for (colour_planes, &decoded.planes) |*dst, *src| {
                dst.* = src.*;
                src.* = render.FloatPlane.empty;
            }
            const sigma_grids = try allocator.alloc(?*const render.FloatPlane, decoded.lf_groups.len);
            defer allocator.free(sigma_grids);
            for (sigma_grids, decoded.lf_groups) |*g, *lf_group| g.* = if (lf_group.hf_meta) |*m| &m.epf_sigma else null;
            frames[0] = try render.buildFrameImage(allocator, &self.header, header, colour_planes, decoded.extra.image.image_channels, meta.xyb_encoded, .{
                .sigma_grids = sigma_grids,
                .lf_groups_per_row = header.lfGroupsPerRow(),
            });
        }
        return frames;
    }

    pub fn freeFrames(self: *Decoder, frames: []render.FrameImage) void {
        for (frames) |*f| f.deinit(self.allocator);
        self.allocator.free(frames);
    }

    /// Decodes every frame of the image into zigimg pixels.
    pub fn decode(self: *Decoder) Error!Image {
        const frames = try self.decodeFrames();
        defer self.freeFrames(frames);
        return render.frameToImage(self.allocator, &self.header, &frames[0], self.options.apply_orientation);
    }
};

pub const JXL = struct {
    /// Writing JPEG XL files is not supported.
    pub const EncoderOptions = struct {};

    pub fn formatInterface() FormatInterface {
        return FormatInterface{
            .formatDetect = formatDetect,
            .readImage = readImage,
            .writeImage = writeImage,
        };
    }

    pub fn formatDetect(read_stream: *io.ReadStream) Image.ReadError!bool {
        const reader = read_stream.reader();
        const head = reader.peek(CODESTREAM_SIGNATURE.len) catch return false;
        if (std.mem.eql(u8, head, &CODESTREAM_SIGNATURE)) return true;
        const signature = reader.peek(CONTAINER_SIGNATURE.len) catch return false;
        return std.mem.eql(u8, signature, &CONTAINER_SIGNATURE);
    }

    pub fn readImage(allocator: std.mem.Allocator, read_stream: *io.ReadStream) Image.ReadError!Image {
        const reader = read_stream.reader();

        // Read the whole file: the codestream is decoded from memory.
        const remaining_in_stream = (read_stream.getEndPos() catch return Image.ReadError.InvalidData) -| read_stream.getPos();
        const data = try reader.readAlloc(allocator, @intCast(remaining_in_stream));
        defer allocator.free(data);

        var decoder = try Decoder.init(allocator, data, default_options);
        defer decoder.deinit();
        return decoder.decode();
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

test "container with partial codestream boxes" {
    const data = CONTAINER_SIGNATURE ++
        [_]u8{ 0, 0, 0, 20, 'f', 't', 'y', 'p', 'j', 'x', 'l', ' ', 0, 0, 0, 0, 'j', 'x', 'l', ' ' } ++
        [_]u8{ 0, 0, 0, 14, 'j', 'x', 'l', 'p', 0, 0, 0, 0, 0xff, 0x0a } ++
        [_]u8{ 0, 0, 0, 16, 'E', 'x', 'i', 'f', 0, 0, 0, 0, 'I', 'I', 42, 0 } ++
        [_]u8{ 0, 0, 0, 0, 'j', 'x', 'l', 'p', 0x80, 0, 0, 1, 1, 2, 3 };
    var container = try Container.parse(std.testing.allocator, &data);
    defer container.deinit(std.testing.allocator);
    try std.testing.expect(container.owns_codestream);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0xff, 0x0a, 1, 2, 3 }, container.codestream);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 'I', 'I', 42, 0 }, container.exif.?);
    try std.testing.expect(container.xml == null);
}

test "container rejects out-of-order partial codestreams" {
    const data = CONTAINER_SIGNATURE ++
        [_]u8{ 0, 0, 0, 14, 'j', 'x', 'l', 'p', 0x80, 0, 0, 1, 0xff, 0x0a };
    try std.testing.expectError(Error.InvalidData, Container.parse(std.testing.allocator, &data));
}

test {
    std.testing.refAllDecls(@This());
    _ = bit_reader;
    _ = colour;
    _ = dct;
    _ = entropy;
    _ = filters;
    _ = frame;
    _ = grid;
    _ = modular;
    _ = predictor;
    _ = quant_tables;
    _ = render;
    _ = transform;
    _ = vardct;
    _ = headers;
    _ = icc;
    _ = tables;
}
