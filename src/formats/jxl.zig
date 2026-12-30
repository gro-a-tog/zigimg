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
pub const features = @import("jxl/features.zig");
pub const filters = @import("jxl/filters.zig");
pub const frame = @import("jxl/frame.zig");
pub const grid = @import("jxl/grid.zig");
pub const modular = @import("jxl/modular.zig");
pub const parallel = @import("jxl/parallel.zig");
pub const predictor = @import("jxl/predictor.zig");
pub const quant_tables = @import("jxl/quant_tables.zig");
pub const render = @import("jxl/render.zig");
pub const simd = @import("jxl/simd.zig");
pub const transform = @import("jxl/transform.zig");
pub const vardct = @import("jxl/vardct.zig");
pub const headers = @import("jxl/headers.zig");
pub const icc = @import("jxl/icc.zig");
pub const tables = @import("jxl/tables.zig");

/// First two bytes of a bare codestream.
pub const CODESTREAM_SIGNATURE = [_]u8{ 0xff, 0x0a };
/// The signature box that starts a container file.
pub const CONTAINER_SIGNATURE = [_]u8{ 0x00, 0x00, 0x00, 0x0c, 'J', 'X', 'L', ' ', 0x0d, 0x0a, 0x87, 0x0a };

const BOX_HEADER_SIZE = 8;
const EXTENDED_BOX_HEADER_SIZE = 16;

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

    fn next(self: *BoxIterator) !?Box {
        if (self.pos >= self.data.len) return null;
        const remaining = self.data[self.pos..];
        if (remaining.len < BOX_HEADER_SIZE) return error.InvalidData;

        var header_size: usize = BOX_HEADER_SIZE;
        var box_size: u64 = std.mem.readInt(u32, remaining[0..4], .big);
        if (box_size == 1) {
            // Extended size.
            if (remaining.len < EXTENDED_BOX_HEADER_SIZE) return error.InvalidData;
            box_size = std.mem.readInt(u64, remaining[8..16], .big);
            header_size = EXTENDED_BOX_HEADER_SIZE;
        } else if (box_size == 0) {
            // The box extends to the end of the file.
            box_size = remaining.len;
        }
        if (box_size < header_size or box_size > remaining.len) return error.InvalidData;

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

    pub fn parse(allocator: std.mem.Allocator, data: []const u8) Image.ReadError!Container {
        if (std.mem.startsWith(u8, data, &CODESTREAM_SIGNATURE)) {
            return .{ .codestream = data };
        }
        if (!std.mem.startsWith(u8, data, &CONTAINER_SIGNATURE)) return error.InvalidData;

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
                    if (have_codestream or next_partial_index != 0) return error.InvalidData;
                    container.codestream = box.payload;
                    have_codestream = true;
                },
                .partial_codestream => {
                    if (have_codestream or partial_finished or box.payload.len < 4) return error.InvalidData;
                    const index = std.mem.readInt(u32, box.payload[0..4], .big);
                    if ((index & 0x7fff_ffff) != next_partial_index) return error.InvalidData;
                    next_partial_index += 1;
                    partial_finished = (index & 0x8000_0000) != 0;
                    try partial.appendSlice(allocator, box.payload[4..]);
                },
                .exif => {
                    // The payload starts with the offset of the TIFF header.
                    if (box.payload.len < 4) return error.InvalidData;
                    const offset = std.mem.readInt(u32, box.payload[0..4], .big);
                    if (offset > box.payload.len - 4) return error.InvalidData;
                    container.exif = box.payload[4 + offset ..];
                },
                .xml => container.xml = box.payload,
                .jpeg_reconstruction => container.has_jpeg_reconstruction = true,
                // Brotli-compressed metadata boxes and everything else are skipped.
                else => {},
            }
        }

        if (!have_codestream) {
            if (next_partial_index == 0) return error.InvalidData;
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

pub const Options = struct {
    /// When set, groups, filter rows and colour conversion run concurrently
    /// on this I/O implementation; the allocator must then be thread-safe.
    io: ?std.Io = null,
    /// Apply the EXIF orientation of the image header.
    apply_orientation: bool = true,
    /// Colour encoding XYB-encoded images are converted to. Null follows the
    /// image like djxl: its signalled encoding, or linear sRGB (linear gray
    /// for grayscale images) when the encoding is only given by an ICC
    /// profile that does not describe a signalled encoding.
    xyb_output: ?headers.ColorEncoding = null,
    /// How many frames `Decoder.decode` reads, one or more.
    max_frames: usize = std.math.maxInt(usize),
    /// Upper bound on concurrent tasks, defaults to the CPU count.
    max_threads: ?usize = null,
    /// Mix spot colour extra channels into the colour channels, like djxl.
    render_spot_colours: bool = true,
    /// The most samples, over all channels, that the frames held at once may
    /// have. A sample takes four bytes while it is decoded, and a file of a few
    /// bytes can announce any size. More is `error.ImageTooBig`.
    max_samples: u64 = Image.max_pixel_bytes / @sizeOf(f32),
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
    /// Colour encoding of the decoded samples; null when it is only known
    /// through an ICC profile that does not describe a signalled encoding.
    output_encoding: ?headers.ColorEncoding,
    par: parallel.Parallel,

    pub fn init(allocator: std.mem.Allocator, data: []const u8, options: Options) Image.ReadError!Decoder {
        var container = try Container.parse(allocator, data);
        errdefer container.deinit(allocator);

        var br = bit_reader.BitReader.init(container.codestream);
        var header = try headers.ImageHeader.read(allocator, &br);
        errdefer header.deinit(allocator);
        const channel_count = header.metadata.colorChannels() + header.metadata.extra_channels.len;
        if (@as(u64, header.size.width) * header.size.height *| channel_count > options.max_samples) return error.ImageTooBig;

        var icc_profile: ?[]u8 = null;
        errdefer if (icc_profile) |p| allocator.free(p);
        if (header.metadata.color_encoding.want_icc) {
            icc_profile = try icc.readProfile(allocator, &br);
        }
        try br.zeroPadToByte();

        // The preview frame is not decoded.
        if (header.metadata.preview != null) {
            var preview = try frame.Frame.read(allocator, &br, &header, options.max_samples);
            preview.deinit(allocator);
        }

        return .{
            .allocator = allocator,
            .options = options,
            .container = container,
            .header = header,
            .icc_profile = icc_profile,
            .frames_offset = br.bytePosition(),
            .output_encoding = resolveOutputEncoding(&header.metadata, icc_profile, options),
            .par = parallel.Parallel.init(options.io, options.max_threads),
        };
    }

    pub fn deinit(self: *Decoder) void {
        if (self.icc_profile) |p| self.allocator.free(p);
        self.header.deinit(self.allocator);
        self.container.deinit(self.allocator);
        self.* = undefined;
    }

    fn resolveOutputEncoding(meta: *const headers.ImageMetadata, icc_profile: ?[]const u8, options: Options) ?headers.ColorEncoding {
        const signalled: ?headers.ColorEncoding = if (meta.color_encoding.want_icc)
            icc.profileToEncoding(icc_profile orelse return null)
        else
            meta.color_encoding;
        if (!meta.xyb_encoded) return signalled;
        if (options.xyb_output) |encoding| return encoding;
        if (signalled) |encoding| {
            if (canOutputTo(encoding)) return encoding;
        }
        const gray = if (meta.color_encoding.want_icc) icc.profileIsGray(icc_profile.?) else meta.color_encoding.color_space == .gray;
        return .{ .color_space = if (gray) .gray else .rgb, .transfer_function = .linear };
    }

    /// Whether XYB samples can be converted to an encoding, as libjxl decides.
    fn canOutputTo(encoding: headers.ColorEncoding) bool {
        if (encoding.transfer_function == .unknown) return false;
        if (encoding.color_space != .rgb and encoding.color_space != .gray) return false;
        if (encoding.color_space == .gray and encoding.white_point != .d65) return false;
        return true;
    }

    /// The ICC profile embedded in the codestream, if any.
    pub fn iccProfile(self: *const Decoder) ?[]const u8 {
        return self.icc_profile;
    }

    pub fn metadata(self: *const Decoder) *const headers.ImageMetadata {
        return &self.header.metadata;
    }

    /// The colour encoding of the decoded samples: the signalled encoding,
    /// the one described by the ICC profile, or the requested XYB output.
    /// Null for non-XYB images whose ICC profile does not describe a
    /// signalled encoding; their samples are passed through untouched.
    pub fn outputEncoding(self: *const Decoder) ?headers.ColorEncoding {
        return self.output_encoding;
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

    /// Duration of a frame in seconds.
    fn frameDuration(self: *const Decoder, ticks: u32) f32 {
        const animation = self.header.metadata.animation orelse return 0;
        return @as(f32, @floatFromInt(ticks)) * @as(f32, @floatFromInt(animation.tps_denominator)) / @as(f32, @floatFromInt(animation.tps_numerator));
    }

    const ReferenceSlots = [4]?render.RenderedFrame;

    fn freeSlots(allocator: std.mem.Allocator, slots: *ReferenceSlots) void {
        for (slots) |*slot| {
            if (slot.*) |*f| f.deinit(allocator);
            slot.* = null;
        }
    }

    fn storeSlot(allocator: std.mem.Allocator, slots: *ReferenceSlots, index: usize, rendered: render.RenderedFrame) void {
        if (slots[index]) |*old| old.deinit(allocator);
        slots[index] = rendered;
    }

    /// Decodes the displayed frames one after the other, keeping the frames
    /// that later ones refer to.
    pub const FrameIterator = struct {
        decoder: *Decoder,
        br: bit_reader.BitReader,
        references: ReferenceSlots = @splat(null),
        lf_frames: ReferenceSlots = @splat(null),
        visible_frames: usize = 0,
        invisible_frames: usize = 0,
        is_finished: bool = false,

        pub fn deinit(self: *FrameIterator) void {
            freeSlots(self.decoder.allocator, &self.references);
            freeSlots(self.decoder.allocator, &self.lf_frames);
            self.* = undefined;
        }

        /// How many samples the kept frames have.
        fn countSamples(self: *const FrameIterator) u64 {
            var count: u64 = 0;
            for (self.references ++ self.lf_frames) |slot| {
                if (slot) |f| count += @as(u64, f.width) * f.height * f.channels.len;
            }
            return count;
        }

        /// Returns the next displayed frame as float channels, or null after
        /// the last one. Caller owns the frame. The orientation is not applied.
        /// Colour channels come first, then every extra channel of the image
        /// header.
        pub fn next(self: *FrameIterator) Image.ReadError!?render.FrameImage {
            const decoder = self.decoder;
            const allocator = decoder.allocator;
            while (!self.is_finished) {
                var current = try frame.Frame.read(allocator, &self.br, &decoder.header, decoder.options.max_samples -| self.countSamples());
                defer current.deinit(allocator);
                const header = &current.header;
                self.is_finished = header.is_last;
                if (header.isKeyframe()) {
                    self.visible_frames += 1;
                    self.invisible_frames = 0;
                } else {
                    self.invisible_frames += 1;
                }

                var rendered = try decoder.renderFrame(&current, &self.references, &self.lf_frames, self.visible_frames, self.invisible_frames);
                var rendered_owned = true;
                defer if (rendered_owned) rendered.deinit(allocator);

                if (header.frame_type == .lf) {
                    storeSlot(allocator, &self.lf_frames, header.lf_level - 1, rendered);
                    rendered_owned = false;
                    continue;
                }
                const can_reference = header.canReference();
                if (can_reference and header.save_before_ct) {
                    storeSlot(allocator, &self.references, header.save_as_reference, try rendered.clone(allocator));
                }
                try render.convertColour(allocator, decoder.par, &decoder.header, header, &rendered, decoder.output_encoding);

                // The frame on the image canvas.
                var canvas: render.RenderedFrame = undefined;
                if (render.needsBlending(header)) {
                    canvas = try render.composite(allocator, &decoder.header, header, &rendered, &self.references);
                } else {
                    canvas = rendered;
                    rendered_owned = false;
                }
                var canvas_owned = true;
                defer if (canvas_owned) canvas.deinit(allocator);

                const keyframe = header.isKeyframe();
                if (can_reference and !header.save_before_ct) {
                    storeSlot(allocator, &self.references, header.save_as_reference, if (keyframe) try canvas.clone(allocator) else canvas);
                    if (!keyframe) canvas_owned = false;
                }
                if (keyframe) {
                    if (decoder.options.render_spot_colours) render.renderSpotColours(&decoder.header, &canvas);
                    canvas_owned = false;
                    return canvas.toFrameImage(decoder.frameDuration(header.duration));
                }
            }
            return null;
        }
    };

    /// Returns an iterator over the displayed frames. The decoder must outlive
    /// it.
    pub fn iterateFrames(self: *Decoder) Image.ReadError!FrameIterator {
        var br = bit_reader.BitReader.init(self.container.codestream);
        try br.skipBits(self.frames_offset * 8);
        return .{ .decoder = self, .br = br };
    }

    /// Decodes the image into float channels, one `FrameImage` per displayed
    /// frame, as `FrameIterator.next` returns them.
    pub fn decodeFrames(self: *Decoder) Image.ReadError![]render.FrameImage {
        const allocator = self.allocator;
        var iterator = try self.iterateFrames();
        defer iterator.deinit();
        var frames: std.ArrayList(render.FrameImage) = .empty;
        errdefer {
            for (frames.items) |*f| f.deinit(allocator);
            frames.deinit(allocator);
        }
        while (try iterator.next()) |frame_image| {
            var owned = frame_image;
            errdefer owned.deinit(allocator);
            try frames.append(allocator, owned);
        }
        if (frames.items.len == 0) return error.InvalidData;
        return frames.toOwnedSlice(allocator);
    }

    /// Decodes the sections of a frame and renders it at its own size.
    fn renderFrame(self: *Decoder, current: *const frame.Frame, references: *const ReferenceSlots, lf_frames: *const ReferenceSlots, visible_frames: usize, invisible_frames: usize) !render.RenderedFrame {
        const allocator = self.allocator;
        const meta = &self.header.metadata;
        const header = &current.header;
        if (header.encoding == .modular) {
            var decoded = try frame.decodeModular(current, allocator, &self.header, self.par);
            defer decoded.deinit(allocator);
            const channels = decoded.image.image_channels;
            const num_color = header.encoded_color_channels;
            const colour_planes = try render.modularColourToFloat(allocator, self.par, &self.header, num_color, channels, meta.xyb_encoded, decoded.lf_dequant);
            return render.renderFrame(allocator, &self.header, header, .{
                .colour_planes = colour_planes,
                .extra_channels = channels[num_color..],
                .features = &decoded.features,
                .references = references,
                .visible_frames = visible_frames,
                .invisible_frames = invisible_frames,
                .par = self.par,
            });
        }

        var lf_views: ?[3]grid.View(f32) = null;
        if (header.flags.use_lf_frame) {
            const lf_frame: *const render.RenderedFrame = if (lf_frames[header.lf_level]) |*f| f else return error.InvalidData;
            if (lf_frame.num_color != 3 or lf_frame.ct_done) return error.InvalidData;
            lf_views = .{ lf_frame.channels[0].view(), lf_frame.channels[1].view(), lf_frame.channels[2].view() };
        }
        var decoded = try frame.decodeVarDct(current, allocator, &self.header, lf_views, self.par);
        defer decoded.deinit(allocator);
        const sigma_grids = try allocator.alloc(?*const render.FloatPlane, decoded.lf_groups.len);
        defer allocator.free(sigma_grids);
        for (sigma_grids, decoded.lf_groups) |*g, *lf_group| g.* = if (lf_group.hf_meta) |*m| &m.epf_sigma else null;
        const colour_planes = try allocator.alloc(render.FloatPlane, 3);
        for (colour_planes, &decoded.planes) |*dst, *src| {
            dst.* = src.*;
            src.* = render.FloatPlane.empty;
        }
        const corr = decoded.lf_global.lf_chan_corr;
        return render.renderFrame(allocator, &self.header, header, .{
            .colour_planes = colour_planes,
            .extra_channels = decoded.extra.image.image_channels,
            .features = &decoded.features,
            .references = references,
            .base_correlation = .{ corr.base_correlation_x, corr.base_correlation_b },
            .visible_frames = visible_frames,
            .invisible_frames = invisible_frames,
            .filter_input = .{ .sigma_grids = sigma_grids, .lf_groups_per_row = header.lfGroupsPerRow() },
            .par = self.par,
        });
    }

    pub fn freeFrames(self: *Decoder, frames: []render.FrameImage) void {
        for (frames) |*f| f.deinit(self.allocator);
        self.allocator.free(frames);
    }

    /// Decodes every frame of the image into zigimg pixels. Animations get
    /// one entry per displayed frame, the first one shared with `pixels`.
    pub fn decode(self: *Decoder) Image.ReadError!Image {
        const allocator = self.allocator;
        var iterator = try self.iterateFrames();
        defer iterator.deinit();

        const first = try self.nextImage(&iterator, 0) orelse return error.InvalidData;
        var image = first.image;
        errdefer image.deinit(allocator);
        const animation = self.header.metadata.animation orelse return image;

        image.animation.loop_count = if (animation.num_loops == 0) Image.AnimationLoopInfinite else @intCast(@min(animation.num_loops, std.math.maxInt(i32)));
        try image.animation.frames.append(allocator, .{ .pixels = image.pixels, .duration = first.duration });
        while (image.animation.frames.items.len < self.options.max_frames) {
            const next = try self.nextImage(&iterator, image.animation.frames.items.len) orelse break;
            var next_image = next.image;
            errdefer next_image.deinit(allocator);
            try image.animation.frames.append(allocator, .{ .pixels = next_image.pixels, .duration = next.duration });
        }
        return image;
    }

    /// The next displayed frame as pixels, unless they do not fit beside the
    /// `held` frames before it.
    fn nextImage(self: *Decoder, iterator: *FrameIterator, held: usize) Image.ReadError!?struct { image: Image, duration: f32 } {
        var frame_image = try iterator.next() orelse return null;
        defer frame_image.deinit(self.allocator);
        const format = render.pixelFormat(self.metadata(), frame_image.num_color, self.metadata().alphaChannel() != null);
        _ = try Image.countPixels(frame_image.width, frame_image.height, format, held + 1);
        const image = try render.frameToImage(self.allocator, &self.header, &frame_image, self.options.apply_orientation);
        return .{ .image = image, .duration = frame_image.duration };
    }
};

pub const JXL = struct {
    /// Writing JPEG XL files is not supported.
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
        const head = reader.peek(CODESTREAM_SIGNATURE.len) catch return false;
        if (std.mem.eql(u8, head, &CODESTREAM_SIGNATURE)) return true;
        const signature = reader.peek(CONTAINER_SIGNATURE.len) catch return false;
        return std.mem.eql(u8, signature, &CONTAINER_SIGNATURE);
    }

    pub fn readImage(allocator: std.mem.Allocator, read_stream: *io.ReadStream) Image.ReadError!Image {
        return readImageOptions(allocator, read_stream, .{});
    }

    pub fn readImageOptions(allocator: std.mem.Allocator, read_stream: *io.ReadStream, options: Image.ReadOptions) Image.ReadError!Image {
        const reader = read_stream.reader();

        // Read the whole file: the codestream is decoded from memory.
        const remaining_in_stream = (read_stream.getEndPos() catch return Image.ReadError.InvalidData) -| read_stream.getPos();
        const data = try reader.readAllocAll(allocator, @intCast(remaining_in_stream));
        defer allocator.free(data);

        var decoder_options = default_options;
        decoder_options.max_frames = options.max_frames;
        var decoder = try Decoder.init(allocator, data, decoder_options);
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
    try std.testing.expectError(error.InvalidData, Container.parse(std.testing.allocator, &data));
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
    _ = simd;
    _ = transform;
    _ = vardct;
    _ = headers;
    _ = icc;
    _ = tables;
}
