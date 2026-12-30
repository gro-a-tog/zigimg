//! Rendering of decoded frames: restoration filters, frame features,
//! upsampling, colour conversion, compositing of frames onto the image
//! canvas and conversion to zigimg pixels.

const std = @import("std");
const color = @import("../../color.zig");
const Image = @import("../../Image.zig");
const PixelFormat = @import("../../pixel_format.zig").PixelFormat;
const colour = @import("colour.zig");
const features = @import("features.zig");
const filters = @import("filters.zig");
const frame = @import("frame.zig");
const grid = @import("grid.zig");
const headers = @import("headers.zig");
const parallel = @import("parallel.zig");
const vardct = @import("vardct.zig");

const Plane = grid.Plane(i32);
pub const FloatPlane = grid.Plane(f32);
const FloatGrid = grid.View(f32);

/// Maps an output position to the position in the decoded frame for an
/// EXIF orientation, given the decoded (unoriented) size.
pub fn sourcePosition(orientation: u8, width: usize, height: usize, ox: usize, oy: usize) [2]usize {
    return switch (orientation) {
        1 => .{ ox, oy },
        2 => .{ width - 1 - ox, oy },
        3 => .{ width - 1 - ox, height - 1 - oy },
        4 => .{ ox, height - 1 - oy },
        5 => .{ oy, ox },
        6 => .{ oy, height - 1 - ox },
        7 => .{ width - 1 - oy, height - 1 - ox },
        8 => .{ width - 1 - oy, ox },
        else => unreachable,
    };
}

/// Converts the bit pattern of a float sample with the given layout to f32.
fn floatSample(bit_depth: headers.BitDepth, sample: i32) f32 {
    const f = bit_depth.float;
    const bits: u32 = @bitCast(sample);
    if (f.bits_per_sample == 32) return @bitCast(bits);
    if (f.bits_per_sample == 16 and f.exp_bits == 5) {
        const h: f16 = @bitCast(@as(u16, @truncate(bits)));
        return @floatCast(h);
    }
    const mantissa_bits: u5 = @intCast(f.bits_per_sample - f.exp_bits - 1);
    const mantissa_mask = (@as(u32, 1) << mantissa_bits) - 1;
    const exp_mask = ((@as(u32, 1) << @intCast(f.bits_per_sample - 1)) - 1) ^ mantissa_mask;
    const sign = (bits >> @intCast(f.bits_per_sample - 1)) & 1;
    var mantissa = bits & mantissa_mask;
    const exp_raw: i32 = @intCast((bits & exp_mask) >> mantissa_bits);
    const exp = exp_raw - ((@as(i32, 1) << @intCast(f.exp_bits - 1)) - 1);
    if (mantissa_bits < 23) {
        mantissa <<= @intCast(23 - mantissa_bits);
    } else if (mantissa_bits > 23) {
        mantissa >>= @intCast(mantissa_bits - 23);
    }
    const out_bits = (sign << 31) | (@as(u32, @intCast(exp + 127)) << 23) | mantissa;
    return @bitCast(out_bits);
}

test "orientation mapping" {
    // 3x2 source, orientation 6 (rotate 90 degrees clockwise) gives a 2x3 output.
    try std.testing.expectEqual([2]usize{ 0, 1 }, sourcePosition(6, 3, 2, 0, 0));
    try std.testing.expectEqual([2]usize{ 2, 0 }, sourcePosition(6, 3, 2, 1, 2));
    try std.testing.expectEqual([2]usize{ 2, 1 }, sourcePosition(3, 3, 2, 0, 0));
}

//------------------------------------------------------------------------------
// Float frames

/// A rendered frame: every channel as floats at the frame's full size, the
/// colour channels first. Colour samples stay XYB, YCbCr or the image's own
/// encoding until `convertColour` has run.
pub const RenderedFrame = struct {
    /// Position of the frame on the image canvas.
    x0: i32 = 0,
    y0: i32 = 0,
    width: usize,
    height: usize,
    num_color: usize,
    channels: []FloatPlane,
    /// Whether the colour channels are in the output colour encoding.
    ct_done: bool = false,

    pub fn deinit(self: *RenderedFrame, allocator: std.mem.Allocator) void {
        for (self.channels) |*p| p.deinit(allocator);
        allocator.free(self.channels);
        self.* = undefined;
    }

    pub fn clone(self: *const RenderedFrame, allocator: std.mem.Allocator) !RenderedFrame {
        const channels = try allocator.alloc(FloatPlane, self.channels.len);
        var built: usize = 0;
        errdefer {
            for (channels[0..built]) |*p| p.deinit(allocator);
            allocator.free(channels);
        }
        for (channels, self.channels) |*dst, *src| {
            dst.* = try FloatPlane.initUndefined(allocator, src.width, src.height);
            @memcpy(dst.data, src.data);
            built += 1;
        }
        var copy = self.*;
        copy.channels = channels;
        return copy;
    }

    /// Moves the channels into a `FrameImage`.
    pub fn toFrameImage(self: *RenderedFrame, duration: f32) FrameImage {
        const image = FrameImage{ .width = self.width, .height = self.height, .num_color = self.num_color, .channels = self.channels, .duration = duration };
        self.* = undefined;
        return image;
    }
};

/// A decoded frame as float channels: the colour channels first, then every
/// extra channel, all at the frame's full resolution. Integer samples are
/// scaled to the nominal 0..1 range.
pub const FrameImage = struct {
    width: usize,
    height: usize,
    num_color: usize,
    channels: []FloatPlane,
    /// Display duration in seconds; 0 for still images.
    duration: f32 = 0,

    pub fn deinit(self: *FrameImage, allocator: std.mem.Allocator) void {
        for (self.channels) |*p| p.deinit(allocator);
        allocator.free(self.channels);
        self.* = undefined;
    }
};

/// Converts an integer channel to floats in the nominal 0..1 range.
fn channelToFloat(allocator: std.mem.Allocator, src: *const Plane, depth: headers.BitDepth) !FloatPlane {
    var dst = try FloatPlane.initUndefined(allocator, src.width, src.height);
    errdefer dst.deinit(allocator);
    if (depth.isFloat()) {
        for (dst.data, src.data) |*d, v| d.* = floatSample(depth, v);
    } else {
        const max_value: f32 = @floatFromInt((@as(u64, 1) << @intCast(@min(depth.bitsPerSample(), 31))) - 1);
        const scale = 1.0 / max_value;
        for (dst.data, src.data) |*d, v| d.* = @as(f32, @floatFromInt(v)) * scale;
    }
    return dst;
}

inline fn toU8(v: f32) u8 {
    return @intFromFloat(std.math.clamp(v * 255.0 + 0.5, 0.0, 255.0));
}

inline fn toU16(v: f32) u16 {
    return @intFromFloat(std.math.clamp(v * 65535.0 + 0.5, 0.0, 65535.0));
}

/// The pixel format that holds the frames of an image, by its bit depth, the
/// number of its colour channels and whether it has an alpha channel.
pub fn pixelFormat(metadata: *const headers.ImageMetadata, num_color: usize, has_alpha: bool) PixelFormat {
    const gray = num_color == 1;
    if (metadata.bit_depth.isFloat()) return .float32;
    if (metadata.bit_depth.bitsPerSample() <= 8) {
        if (gray) return if (has_alpha) .grayscale8Alpha else .grayscale8;
        return if (has_alpha) .rgba32 else .rgb24;
    }
    if (gray) return if (has_alpha) .grayscale16Alpha else .grayscale16;
    return if (has_alpha) .rgba64 else .rgb48;
}

/// Builds the image pixels from a float frame, in `pixelFormat`.
pub fn frameToImage(
    allocator: std.mem.Allocator,
    image_header: *const headers.ImageHeader,
    frame_image: *const FrameImage,
    apply_orientation: bool,
) !Image {
    const metadata = &image_header.metadata;
    const num_color = frame_image.num_color;
    const alpha_index = metadata.alphaChannel();
    const alpha_plane: ?*const FloatPlane = if (alpha_index) |i| &frame_image.channels[num_color + i] else null;
    const gray = num_color == 1;

    const src_width = frame_image.width;
    const src_height = frame_image.height;
    const orientation: u8 = if (apply_orientation) metadata.orientation else 1;
    const oriented = if (orientation >= 5) [2]usize{ src_height, src_width } else [2]usize{ src_width, src_height };
    const out_width = oriented[0];
    const out_height = oriented[1];

    const format = pixelFormat(metadata, num_color, alpha_plane != null);
    var pixels = try color.PixelStorage.init(allocator, format, out_width * out_height);
    errdefer pixels.deinit(allocator);

    const r_plane = &frame_image.channels[0];
    const g_plane = if (gray) r_plane else &frame_image.channels[1];
    const b_plane = if (gray) r_plane else &frame_image.channels[2];

    for (0..out_height) |oy| {
        for (0..out_width) |ox| {
            const pos = sourcePosition(orientation, src_width, src_height, ox, oy);
            const sx = pos[0];
            const sy = pos[1];
            const i = oy * out_width + ox;
            const r = r_plane.row(sy)[sx];
            const g = g_plane.row(sy)[sx];
            const b = b_plane.row(sy)[sx];
            const a: f32 = if (alpha_plane) |p| p.row(sy)[sx] else 1.0;
            switch (pixels) {
                .grayscale8 => |out| out[i] = .{ .value = toU8(r) },
                .grayscale8Alpha => |out| out[i] = .{ .value = toU8(r), .alpha = toU8(a) },
                .rgb24 => |out| out[i] = .{ .r = toU8(r), .g = toU8(g), .b = toU8(b) },
                .rgba32 => |out| out[i] = .{ .r = toU8(r), .g = toU8(g), .b = toU8(b), .a = toU8(a) },
                .grayscale16 => |out| out[i] = .{ .value = toU16(r) },
                .grayscale16Alpha => |out| out[i] = .{ .value = toU16(r), .alpha = toU16(a) },
                .rgb48 => |out| out[i] = .{ .r = toU16(r), .g = toU16(g), .b = toU16(b) },
                .rgba64 => |out| out[i] = .{ .r = toU16(r), .g = toU16(g), .b = toU16(b), .a = toU16(a) },
                .float32 => |out| out[i] = .{ .r = r, .g = g, .b = b, .a = a },
                else => unreachable,
            }
        }
    }

    return Image{ .width = out_width, .height = out_height, .pixels = pixels };
}

//------------------------------------------------------------------------------
// Frame rendering

/// What the restoration filters need from the decoded frame.
pub const FilterInput = struct {
    /// EPF sigma grids per LF group (VarDCT frames), else empty.
    sigma_grids: []const ?*const FloatPlane = &.{},
    lf_groups_per_row: usize = 1,
};

/// The decoded samples of a frame and the state its features need.
pub const RenderInput = struct {
    /// Colour planes at the colour sample size; the renderer takes ownership.
    colour_planes: []FloatPlane,
    extra_channels: []const Plane,
    features: *const frame.FrameFeatures,
    /// The reference frames patches are copied from.
    references: *const [4]?RenderedFrame,
    /// LF chroma correlation base factors (X, B) of VarDCT frames.
    base_correlation: [2]f32 = .{ 0.0, 1.0 },
    /// Frame counts seeding the noise generator: displayed frames so far
    /// and undisplayed frames since the last displayed one.
    visible_frames: usize = 0,
    invisible_frames: usize = 0,
    filter_input: FilterInput = .{},
    par: parallel.Parallel = .serial,
};

/// The 1:3 / 3:1 chroma interpolation of a strip of output rows. When both
/// directions double, the horizontally interpolated rows are kept in a ring
/// of three rows while the vertical pass consumes them.
const ChromaTask = struct {
    src: FloatGrid,
    dst: FloatGrid,
    horizontal: bool,
    vertical: bool,
    allocator: std.mem.Allocator,

    const vec_len = std.simd.suggestVectorLength(f32) orelse 4;

    fn run(t: ChromaTask, start: usize, end: usize) !void {
        if (!t.vertical) {
            for (start..end) |y| horizontalRow(t.src.row(y), t.dst.row(y));
            return;
        }
        const src_height = t.src.height;
        if (!t.horizontal) {
            for (start..end) |oy| {
                const rows = sourceRows(oy, src_height);
                verticalRow(t.src.row(rows[0]), t.src.row(rows[1]), t.dst.row(oy));
            }
            return;
        }
        const width = t.dst.width;
        const ring = try t.allocator.alloc(f32, 3 * width);
        defer t.allocator.free(ring);
        const first = sourceRows(start, src_height);
        var loaded: isize = @as(isize, @intCast(@min(first[0], first[1]))) - 1;
        for (start..end) |oy| {
            const rows = sourceRows(oy, src_height);
            const needed: isize = @intCast(@max(rows[0], rows[1]));
            while (loaded < needed) {
                loaded += 1;
                horizontalRow(t.src.row(@intCast(loaded)), ring[(@as(usize, @intCast(loaded)) % 3) * width ..][0..width]);
            }
            verticalRow(ring[(rows[0] % 3) * width ..][0..width], ring[(rows[1] % 3) * width ..][0..width], t.dst.row(oy));
        }
    }

    /// The source row of output row `oy` and the neighbour it leans on:
    /// even rows use the row above, odd rows the row below.
    fn sourceRows(oy: usize, src_height: usize) [2]usize {
        const y = oy / 2;
        const neighbour = if (oy % 2 == 0) (if (y == 0) 0 else y - 1) else @min(y + 1, src_height - 1);
        return .{ y, neighbour };
    }

    fn horizontalRow(row: []const f32, out: []f32) void {
        const V = @Vector(vec_len, f32);
        const width = out.len;
        var x: usize = 1;
        // Lanes need a sample on each side and a full pair of outputs.
        while (x + vec_len + 1 <= row.len and 2 * (x + vec_len) <= width) : (x += vec_len) {
            const prev: V = row[x - 1 ..][0..vec_len].*;
            const curr: V = row[x..][0..vec_len].*;
            const next: V = row[x + 1 ..][0..vec_len].*;
            const left = @as(V, @splat(0.25)) * prev + @as(V, @splat(0.75)) * curr;
            const right = @as(V, @splat(0.75)) * curr + @as(V, @splat(0.25)) * next;
            out[2 * x ..][0 .. 2 * vec_len].* = std.simd.interlace(.{ left, right });
        }
        var prev = row[if (x == 0) 0 else x - 1];
        while (x < row.len) : (x += 1) {
            const curr = row[x];
            const next = if (x + 1 < row.len) row[x + 1] else curr;
            if (2 * x < width) out[2 * x] = 0.25 * prev + 0.75 * curr;
            if (2 * x + 1 < width) out[2 * x + 1] = 0.75 * curr + 0.25 * next;
            prev = curr;
        }
        if (row.len > 0 and width > 0) out[0] = 0.25 * row[0] + 0.75 * row[0];
        if (row.len > 0 and width > 1) out[1] = 0.75 * row[0] + 0.25 * (if (row.len > 1) row[1] else row[0]);
    }

    fn verticalRow(curr: []const f32, neighbour: []const f32, out: []f32) void {
        const V = @Vector(vec_len, f32);
        var x: usize = 0;
        while (x + vec_len <= out.len) : (x += vec_len) {
            const c: V = curr[x..][0..vec_len].*;
            const n: V = neighbour[x..][0..vec_len].*;
            out[x..][0..vec_len].* = @as(V, @splat(0.75)) * c + @as(V, @splat(0.25)) * n;
        }
        while (x < out.len) : (x += 1) out[x] = 0.75 * curr[x] + 0.25 * neighbour[x];
    }
};

/// Upsamples a chroma-subsampled channel to the full colour sample size
/// with libjxl's 1:3 / 3:1 interpolation.
fn upsampleJpegChannel(allocator: std.mem.Allocator, par: parallel.Parallel, plane: *const FloatPlane, shift: vardct.ChannelShift, width: usize, height: usize) !FloatPlane {
    const vertical = shift.vshift != 0;
    const src_height = @min(plane.height, if (vertical) (height + 1) / 2 else height);
    var out = try FloatPlane.initUndefined(allocator, width, height);
    errdefer out.deinit(allocator);
    const task = ChromaTask{
        .src = plane.view().sub(0, 0, plane.width, src_height),
        .dst = out.view(),
        .horizontal = shift.hshift != 0,
        .vertical = vertical,
        .allocator = allocator,
    };
    try par.forStrips(height, 32, task, ChromaTask.run);
    return out;
}

/// Runs the Gaborish and edge-preserving filters on the colour planes.
/// Grayscale frames are filtered as three identical channels.
fn applyRestorationFilters(allocator: std.mem.Allocator, par: parallel.Parallel, frame_header: *const frame.FrameHeader, planes: *std.ArrayList(FloatPlane), filter_input: FilterInput) !void {
    const filter = &frame_header.restoration_filter;
    if (!filter.gab.enabled and !filter.epf.enabled()) return;
    const original_channels = planes.items.len;
    while (planes.items.len < 3) {
        try planes.ensureUnusedCapacity(allocator, 1);
        const copy = try FloatPlane.initUndefined(allocator, planes.items[0].width, planes.items[0].height);
        @memcpy(copy.data, planes.items[0].data);
        planes.appendAssumeCapacity(copy);
    }
    const sigmas = filters.SigmaSource{
        .grids = filter_input.sigma_grids,
        .lf_groups_per_row = filter_input.lf_groups_per_row,
        .group_dim = frame_header.groupDim(),
        .default_sigma = filter.epf.sigma_for_modular,
    };
    try filters.restore(
        allocator,
        par,
        .{ &planes.items[0], &planes.items[1], &planes.items[2] },
        if (filter.gab.enabled) filter.gab.weights else null,
        if (filter.epf.enabled()) &filter.epf else null,
        sigmas,
    );
    while (planes.items.len > original_channels) {
        var p = planes.pop().?;
        p.deinit(allocator);
    }
}

/// Upsamples a plane by 2^shift in place and crops it to `width` x `height`.
fn upsampleTo(allocator: std.mem.Allocator, plane: *FloatPlane, shift: u32, width: usize, height: usize, metadata: *const headers.ImageMetadata) !void {
    var up = try filters.upsampleByFactor(allocator, plane.view(), shift, metadata);
    defer up.deinit(allocator);
    if (up.width < width or up.height < height) return error.InvalidData;
    var cropped = try FloatPlane.initUndefined(allocator, width, height);
    for (0..height) |y| @memcpy(cropped.row(y), up.row(y)[0..width]);
    plane.deinit(allocator);
    plane.* = cropped;
}

/// Renders a decoded frame: chroma upsampling, restoration filters, patches,
/// splines, upsampling to the frame size and noise. The colour channels are
/// left in their coded colour space.
pub fn renderFrame(allocator: std.mem.Allocator, image_header: *const headers.ImageHeader, frame_header: *const frame.FrameHeader, input: RenderInput) !RenderedFrame {
    const metadata = &image_header.metadata;
    const width: usize = frame_header.colorSampleWidth();
    const height: usize = frame_header.colorSampleHeight();
    const full_width: usize = frame_header.sampleWidth(1);
    const full_height: usize = frame_header.sampleHeight(1);
    var planes: std.ArrayList(FloatPlane) = .empty;
    errdefer {
        for (planes.items) |*p| p.deinit(allocator);
        planes.deinit(allocator);
    }
    planes.appendSlice(allocator, input.colour_planes) catch |err| {
        for (input.colour_planes) |*p| p.deinit(allocator);
        allocator.free(input.colour_planes);
        return err;
    };
    allocator.free(input.colour_planes);

    // Bring every colour plane to the frame's colour sample size.
    for (planes.items, 0..) |*p, c| {
        const shift = vardct.ChannelShift.fromJpegUpsampling(frame_header.jpeg_upsampling, c);
        if (frame_header.do_ycbcr and (shift.hshift != 0 or shift.vshift != 0)) {
            const up = try upsampleJpegChannel(allocator, input.par, p, shift, width, height);
            p.deinit(allocator);
            p.* = up;
        } else if (p.width != width or p.height != height) {
            if (p.width < width or p.height < height) return error.InvalidData;
            var cropped = try FloatPlane.initUndefined(allocator, width, height);
            for (0..height) |y| @memcpy(cropped.row(y), p.row(y)[0..width]);
            p.deinit(allocator);
            p.* = cropped;
        }
    }

    try applyRestorationFilters(allocator, input.par, frame_header, &planes, input.filter_input);
    const num_color = planes.items.len;

    // The extra channels as floats, each at its coded size.
    for (input.extra_channels, metadata.extra_channels) |*src, info| {
        var dst = try channelToFloat(allocator, src, info.bit_depth);
        planes.append(allocator, dst) catch |err| {
            dst.deinit(allocator);
            return err;
        };
    }

    const color_shift = @ctz(frame_header.upsampling);
    if (input.features.patches) |*patches| {
        // Extra channels are upsampled before the patches unless every
        // channel shares the colour upsampling factor.
        var late_ec_upsample = frame_header.upsampling != 1;
        for (frame_header.ec_upsampling, metadata.extra_channels) |ec_upsampling, info| {
            if (@ctz(ec_upsampling) + info.dim_shift != color_shift) late_ec_upsample = false;
        }
        if (!late_ec_upsample) {
            for (planes.items[num_color..], frame_header.ec_upsampling, metadata.extra_channels) |*p, ec_upsampling, info| {
                const shift = @ctz(ec_upsampling) + info.dim_shift;
                if (shift > 0) try upsampleTo(allocator, p, shift, full_width, full_height, metadata);
            }
        }
        try applyPatches(image_header, planes.items, num_color, input.references, patches);
    }
    if (input.features.splines) |*splines| {
        if (num_color == 3) try features.renderSplines(allocator, .{ &planes.items[0], &planes.items[1], &planes.items[2] }, splines, input.base_correlation);
    }

    // Upsampling to the frame size.
    if (color_shift > 0) {
        for (planes.items[0..num_color]) |*p| try upsampleTo(allocator, p, color_shift, full_width, full_height, metadata);
    }
    for (planes.items[num_color..], frame_header.ec_upsampling, metadata.extra_channels) |*p, ec_upsampling, info| {
        if (p.width == full_width and p.height == full_height) continue;
        const shift = @ctz(ec_upsampling) + info.dim_shift;
        if (shift == 0) return error.InvalidData;
        try upsampleTo(allocator, p, shift, full_width, full_height, metadata);
    }

    if (input.features.noise) |*noise| {
        if (num_color == 3) try features.renderNoise(allocator, .{ &planes.items[0], &planes.items[1], &planes.items[2] }, noise, frame_header.groupDim(), input.visible_frames, input.invisible_frames, input.base_correlation);
    }
    for (planes.items) |p| {
        if (p.width != full_width or p.height != full_height) return error.InvalidData;
    }

    return .{
        .x0 = frame_header.x0,
        .y0 = frame_header.y0,
        .width = full_width,
        .height = full_height,
        .num_color = num_color,
        .channels = try planes.toOwnedSlice(allocator),
    };
}

/// Samples handed to one colour conversion task.
const samples_per_task = 1 << 16;

const ColourTask = struct {
    channels: [3][]f32,
    metadata: *const headers.ImageMetadata,
    encoding: ?headers.ColorEncoding,
    ycbcr: bool,
    /// Channels of the output, the same for every chunk.
    num_color: std.atomic.Value(usize) = .init(3),

    fn run(t: *ColourTask, start: usize, end: usize) !void {
        const r = t.channels[0][start..end];
        const g = t.channels[1][start..end];
        const b = t.channels[2][start..end];
        if (t.ycbcr) {
            colour.ycbcrToRgb(r, g, b);
            return;
        }
        const encoding = t.encoding orelse return error.Unsupported;
        colour.xybToLinearSrgb(r, g, b, &t.metadata.opsin_inverse_matrix, t.metadata.tone_mapping.intensity_target);
        t.num_color.store(try colour.linearSrgbToEncoding(r, g, b, encoding, t.metadata.tone_mapping), .monotonic);
    }
};

/// Converts the colour channels of a rendered frame from XYB or YCbCr to
/// the output colour encoding. Grayscale output keeps a single channel.
pub fn convertColour(allocator: std.mem.Allocator, par: parallel.Parallel, image_header: *const headers.ImageHeader, frame_header: *const frame.FrameHeader, rendered: *RenderedFrame, output: ?headers.ColorEncoding) !void {
    if (rendered.ct_done) return;
    const metadata = &image_header.metadata;
    const channels = rendered.channels;
    var num_color = rendered.num_color;
    if (frame_header.do_ycbcr or metadata.xyb_encoded) {
        if (num_color != 3) return error.InvalidData;
        var task = ColourTask{
            .channels = .{ channels[0].data, channels[1].data, channels[2].data },
            .metadata = metadata,
            .encoding = output,
            .ycbcr = frame_header.do_ycbcr,
        };
        try par.forStrips(channels[0].data.len, samples_per_task, &task, ColourTask.run);
        num_color = if (frame_header.do_ycbcr) (if (metadata.isGrayscale()) 1 else 3) else task.num_color.load(.monotonic);
    }
    if (num_color < rendered.num_color) {
        // Drop the unused colour planes and close the gap before the extra channels.
        const kept = try allocator.alloc(FloatPlane, channels.len - (rendered.num_color - num_color));
        @memcpy(kept[0..num_color], channels[0..num_color]);
        @memcpy(kept[num_color..], channels[rendered.num_color..]);
        for (channels[num_color..rendered.num_color]) |*p| p.deinit(allocator);
        allocator.free(channels);
        rendered.channels = kept;
        rendered.num_color = num_color;
    }
    rendered.ct_done = true;
}

/// Mixes the spot colour extra channels into the colour channels.
pub fn renderSpotColours(image_header: *const headers.ImageHeader, rendered: *RenderedFrame) void {
    if (rendered.num_color != 3) return;
    for (image_header.metadata.extra_channels, 0..) |info, i| {
        const spot = switch (info.type) {
            .spot_color => |s| s,
            else => continue,
        };
        const ec = rendered.channels[3 + i];
        for (rendered.channels[0..3], [3]f32{ spot.red, spot.green, spot.blue }) |*plane, c| {
            for (plane.data, ec.data) |*v, s| {
                const mix = s * spot.solidity;
                v.* = mix * c + (1.0 - mix) * v.*;
            }
        }
    }
}

//------------------------------------------------------------------------------
// Blending

const BlendKind = enum { replace, add, mul, blend, mul_add, mix_alpha, skip };

const BlendOp = struct {
    kind: BlendKind,
    clamp: bool = false,
    /// The new samples act as the base and vice versa (`*_below` patches).
    swapped: bool = false,
    premultiplied: bool = false,
};

fn frameBlendOp(info: frame.BlendingInfo, channel: usize, num_color: usize, premultiplied: bool) BlendOp {
    const is_alpha = channel == info.alpha_channel + num_color;
    return switch (info.mode) {
        .replace => .{ .kind = .replace },
        .add => .{ .kind = .add },
        .mul => .{ .kind = .mul, .clamp = info.clamp },
        .blend => if (is_alpha) .{ .kind = .mix_alpha, .clamp = info.clamp } else .{ .kind = .blend, .clamp = info.clamp, .premultiplied = premultiplied },
        .mul_add => if (is_alpha) .{ .kind = .skip } else .{ .kind = .mul_add, .clamp = info.clamp, .premultiplied = premultiplied },
    };
}

fn patchBlendOp(info: features.PatchBlending, channel: usize, num_color: usize, premultiplied: bool) ?BlendOp {
    const is_alpha = channel == info.alpha_channel + num_color;
    return switch (info.mode) {
        .none => null,
        .replace => .{ .kind = .replace },
        .add => .{ .kind = .add },
        .mul => .{ .kind = .mul, .clamp = info.clamp },
        .blend_above, .blend_below => |mode| blk: {
            const swapped = mode == .blend_below;
            break :blk if (is_alpha) .{ .kind = .mix_alpha, .clamp = info.clamp, .swapped = swapped } else .{ .kind = .blend, .clamp = info.clamp, .swapped = swapped, .premultiplied = premultiplied };
        },
        .mul_add_above, .mul_add_below => |mode| blk: {
            const swapped = mode == .mul_add_below;
            if (is_alpha) break :blk if (swapped) .{ .kind = .replace } else .{ .kind = .skip };
            break :blk .{ .kind = .mul_add, .clamp = info.clamp, .swapped = swapped, .premultiplied = premultiplied };
        },
    };
}

/// Blends `new` onto `base` in place. All views have the same size; a
/// missing base alpha counts as fully transparent.
fn blendSingle(base: FloatGrid, new: FloatGrid, base_alpha: ?FloatGrid, new_alpha: ?FloatGrid, op: BlendOp) void {
    const width = base.width;
    for (0..base.height) |y| {
        const base_row = base.row(y);
        const new_row = new.row(y);
        switch (op.kind) {
            .replace => @memcpy(base_row, new_row),
            .add => for (base_row, new_row) |*b, n| {
                b.* += n;
            },
            .mul => for (base_row, new_row) |*b, n| {
                b.* *= if (op.clamp) std.math.clamp(n, 0.0, 1.0) else n;
            },
            .blend => {
                const alpha = new_alpha orelse {
                    @memcpy(base_row, new_row);
                    continue;
                };
                const new_alpha_row = alpha.row(y);
                const base_alpha_row: ?[]const f32 = if (base_alpha) |a| a.row(y) else null;
                for (0..width) |x| {
                    var bs = base_row[x];
                    var ns = new_row[x];
                    var ba: f32 = if (base_alpha_row) |r| r[x] else 0.0;
                    var na = new_alpha_row[x];
                    if (op.swapped) {
                        std.mem.swap(f32, &bs, &ns);
                        std.mem.swap(f32, &ba, &na);
                    }
                    if (op.clamp) na = std.math.clamp(na, 0.0, 1.0);
                    if (op.premultiplied) {
                        base_row[x] = ns + bs * (1.0 - na);
                    } else {
                        const mixed = 1.0 - (1.0 - na) * (1.0 - ba);
                        const recip: f32 = if (mixed > 0.0) 1.0 / mixed else 0.0;
                        base_row[x] = (na * ns + ba * bs * (1.0 - na)) * recip;
                    }
                }
            },
            .mul_add => {
                const alpha = new_alpha orelse {
                    for (base_row, new_row) |*b, n| b.* += n;
                    continue;
                };
                const new_alpha_row = alpha.row(y);
                const base_alpha_row: ?[]const f32 = if (base_alpha) |a| a.row(y) else null;
                for (0..width) |x| {
                    var bs = base_row[x];
                    var ns = new_row[x];
                    var na = new_alpha_row[x];
                    if (op.swapped) {
                        std.mem.swap(f32, &bs, &ns);
                        na = if (base_alpha_row) |r| r[x] else 0.0;
                    }
                    if (op.clamp) na = std.math.clamp(na, 0.0, 1.0);
                    base_row[x] = bs + na * ns;
                }
            },
            .mix_alpha => for (base_row, new_row) |*b, n| {
                var bs = b.*;
                var ns = n;
                if (op.swapped) std.mem.swap(f32, &bs, &ns);
                if (op.clamp) ns = std.math.clamp(ns, 0.0, 1.0);
                b.* = bs + ns * (1.0 - bs);
            },
            .skip => {},
        }
    }
}

/// A rectangle of `width` x `height` at (`x0`, `y0`) clipped to a canvas.
const Clip = struct {
    /// Top-left corner on the canvas.
    dst: [2]usize,
    /// Offset of the clipped part within the rectangle.
    src: [2]usize,
    size: [2]usize,

    fn init(x0: i64, y0: i64, width: usize, height: usize, canvas_width: usize, canvas_height: usize) ?Clip {
        const left = @max(x0, 0);
        const top = @max(y0, 0);
        const right = @min(x0 + @as(i64, @intCast(width)), @as(i64, @intCast(canvas_width)));
        const bottom = @min(y0 + @as(i64, @intCast(height)), @as(i64, @intCast(canvas_height)));
        if (right <= left or bottom <= top) return null;
        return .{
            .dst = .{ @intCast(left), @intCast(top) },
            .src = .{ @intCast(left - x0), @intCast(top - y0) },
            .size = .{ @intCast(right - left), @intCast(bottom - top) },
        };
    }
};

/// Copies a plane positioned at (`x0`, `y0`) onto a zeroed canvas.
fn canvasCopy(allocator: std.mem.Allocator, plane: *const FloatPlane, x0: i32, y0: i32, width: usize, height: usize) !FloatPlane {
    var out = try FloatPlane.init(allocator, width, height);
    if (Clip.init(x0, y0, plane.width, plane.height, width, height)) |clip| {
        for (0..clip.size[1]) |y| {
            @memcpy(out.row(clip.dst[1] + y)[clip.dst[0]..][0..clip.size[0]], plane.row(clip.src[1] + y)[clip.src[0]..][0..clip.size[0]]);
        }
    }
    return out;
}

/// Whether a frame is blended onto a reference rather than replacing the
/// whole canvas.
pub fn needsBlending(header: *const frame.FrameHeader) bool {
    if (!header.frame_type.isNormal()) return false;
    var replace_all = header.blending_info.mode == .replace;
    for (header.ec_blending_info) |info| {
        if (info.mode != .replace) replace_all = false;
    }
    return !(replace_all and !header.have_crop);
}

fn isPremultiplied(metadata: *const headers.ImageMetadata, alpha_idx: usize) bool {
    return switch (metadata.extra_channels[alpha_idx].type) {
        .alpha => |a| a.premultiplied,
        else => false,
    };
}

/// Composites a rendered frame onto the image canvas according to its
/// blending information, starting from the referenced frames.
pub fn composite(allocator: std.mem.Allocator, image_header: *const headers.ImageHeader, frame_header: *const frame.FrameHeader, new: *const RenderedFrame, references: *const [4]?RenderedFrame) !RenderedFrame {
    const metadata = &image_header.metadata;
    const width: usize = image_header.size.width;
    const height: usize = image_header.size.height;
    const num_color = new.num_color;
    const num_extra = metadata.extra_channels.len;
    if (new.channels.len != num_color + num_extra) return error.InvalidData;

    const out = try allocator.alloc(FloatPlane, new.channels.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |*p| p.deinit(allocator);
        allocator.free(out);
    }
    for (out, 0..) |*dst, idx| {
        const info = if (idx < num_color) frame_header.blending_info else frame_header.ec_blending_info[idx - num_color];
        const base: ?*const RenderedFrame = if (references[info.source]) |*r| r else null;
        if (base) |b| {
            if (b.channels.len != new.channels.len) return error.InvalidData;
        }
        dst.* = if (base) |b| try canvasCopy(allocator, &b.channels[idx], b.x0, b.y0, width, height) else try FloatPlane.init(allocator, width, height);
        built += 1;

        const clip = Clip.init(new.x0, new.y0, new.width, new.height, width, height) orelse continue;
        const target = dst.view().sub(clip.dst[0], clip.dst[1], clip.size[0], clip.size[1]);
        const source = new.channels[idx].view().sub(clip.src[0], clip.src[1], clip.size[0], clip.size[1]);

        var base_alpha_plane: ?FloatPlane = null;
        defer if (base_alpha_plane) |*p| p.deinit(allocator);
        var base_alpha: ?FloatGrid = null;
        var new_alpha: ?FloatGrid = null;
        var premultiplied = false;
        if (num_extra > 0 and info.mode.usesAlpha()) {
            const alpha_idx: usize = info.alpha_channel;
            if (alpha_idx >= num_extra) return error.InvalidData;
            if (alpha_idx + num_color != idx) {
                if (base) |b| {
                    base_alpha_plane = try canvasCopy(allocator, &b.channels[num_color + alpha_idx], b.x0, b.y0, width, height);
                    base_alpha = base_alpha_plane.?.view().sub(clip.dst[0], clip.dst[1], clip.size[0], clip.size[1]);
                }
                new_alpha = new.channels[num_color + alpha_idx].view().sub(clip.src[0], clip.src[1], clip.size[0], clip.size[1]);
                premultiplied = isPremultiplied(metadata, alpha_idx);
            }
        }
        blendSingle(target, source, base_alpha, new_alpha, frameBlendOp(info, idx, num_color, premultiplied));
    }
    return .{ .width = width, .height = height, .num_color = num_color, .channels = out, .ct_done = new.ct_done };
}

/// Blends the patches of a frame, copied from the reference frames, onto its
/// channels, which must all have the same size.
fn applyPatches(image_header: *const headers.ImageHeader, planes: []FloatPlane, num_color: usize, references: *const [4]?RenderedFrame, patches: *const features.Patches) !void {
    const metadata = &image_header.metadata;
    const num_extra = metadata.extra_channels.len;
    const width = planes[0].width;
    const height = planes[0].height;
    for (planes) |p| {
        if (p.width != width or p.height != height) return error.InvalidData;
    }
    for (patches.refs) |ref| {
        const source: *const RenderedFrame = if (references[ref.ref_idx]) |*r| r else return error.InvalidData;
        if (source.channels.len != planes.len or source.num_color != num_color) return error.InvalidData;
        for (ref.targets) |target| {
            // Clip the patch to the frame, then to the reference frame.
            const in_frame = Clip.init(target.x, target.y, ref.width, ref.height, width, height) orelse continue;
            const in_ref = Clip.init(@as(i64, ref.x0) + @as(i64, @intCast(in_frame.src[0])), @as(i64, ref.y0) + @as(i64, @intCast(in_frame.src[1])), in_frame.size[0], in_frame.size[1], source.width, source.height) orelse continue;
            const fx = in_frame.dst[0] + in_ref.src[0];
            const fy = in_frame.dst[1] + in_ref.src[1];
            const rx = in_ref.dst[0];
            const ry = in_ref.dst[1];
            const w = in_ref.size[0];
            const h = in_ref.size[1];

            for (planes, source.channels, 0..) |*plane, *ref_plane, idx| {
                const blending = target.blending[if (idx < num_color) 0 else 1 + idx - num_color];
                var base_alpha: ?FloatGrid = null;
                var new_alpha: ?FloatGrid = null;
                var premultiplied = false;
                if (blending.mode.usesAlpha()) {
                    const alpha_idx: usize = blending.alpha_channel;
                    if (alpha_idx >= num_extra) return error.InvalidData;
                    if (alpha_idx + num_color != idx) {
                        base_alpha = planes[num_color + alpha_idx].view().sub(fx, fy, w, h);
                        new_alpha = source.channels[num_color + alpha_idx].view().sub(rx, ry, w, h);
                        premultiplied = isPremultiplied(metadata, alpha_idx);
                    }
                }
                const op = patchBlendOp(blending, idx, num_color, premultiplied) orelse continue;
                blendSingle(plane.view().sub(fx, fy, w, h), ref_plane.view().sub(rx, ry, w, h), base_alpha, new_alpha, op);
            }
        }
    }
}

const ModularColourTask = struct {
    out: []FloatPlane,
    channels: []const Plane,
    depth: headers.BitDepth,
    xyb: bool,
    m: [3]f32,

    fn run(t: ModularColourTask, start: usize, end: usize) !void {
        if (t.xyb) {
            // Channels are stored as Y, X, B; B is coded relative to Y.
            for (t.out[0].data[start..end], t.out[1].data[start..end], t.out[2].data[start..end], t.channels[0].data[start..end], t.channels[1].data[start..end], t.channels[2].data[start..end]) |*x, *y, *b, cy, cx, cb| {
                x.* = @as(f32, @floatFromInt(cx)) * t.m[0];
                y.* = @as(f32, @floatFromInt(cy)) * t.m[1];
                b.* = @as(f32, @floatFromInt(cb +| cy)) * t.m[2];
            }
            return;
        }
        for (t.out, t.channels[0..t.out.len]) |*dst, *src| {
            if (t.depth.isFloat()) {
                for (dst.data[start..end], src.data[start..end]) |*d, v| d.* = floatSample(t.depth, v);
            } else {
                for (dst.data[start..end], src.data[start..end]) |*d, v| d.* = @as(f32, @floatFromInt(v)) * t.m[0];
            }
        }
    }
};

/// Converts the integer colour channels of a Modular frame to float planes:
/// plain bit depth scaling, or the XYB dequantisation when `xyb`.
pub fn modularColourToFloat(allocator: std.mem.Allocator, par: parallel.Parallel, image_header: *const headers.ImageHeader, num_color: usize, channels: []const Plane, xyb: bool, lf_dequant: frame.LfChannelDequant) ![]FloatPlane {
    const metadata = &image_header.metadata;
    if (xyb and num_color != 3) return error.InvalidData;
    const out = try allocator.alloc(FloatPlane, num_color);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |*p| p.deinit(allocator);
        allocator.free(out);
    }
    for (out, channels[0..num_color]) |*dst, *src| {
        dst.* = try FloatPlane.initUndefined(allocator, src.width, src.height);
        built += 1;
    }
    const depth = metadata.bit_depth;
    const max_value: f32 = @floatFromInt((@as(u64, 1) << @intCast(@min(depth.bitsPerSample(), 31))) - 1);
    const task = ModularColourTask{
        .out = out,
        .channels = channels,
        .depth = depth,
        .xyb = xyb,
        .m = if (xyb) .{ lf_dequant.m_x_lf / 128.0, lf_dequant.m_y_lf / 128.0, lf_dequant.m_b_lf / 128.0 } else .{ 1.0 / max_value, 0, 0 },
    };
    try par.forStrips(channels[0].data.len, samples_per_task, task, ModularColourTask.run);
    return out;
}
