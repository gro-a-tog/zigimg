//! Conversion of decoded frames to zigimg pixels: bit depth scaling,
//! orientation and pixel format selection.

const std = @import("std");
const color = @import("../../color.zig");
const Image = @import("../../Image.zig");
const PixelFormat = @import("../../pixel_format.zig").PixelFormat;
const frame = @import("frame.zig");
const grid = @import("grid.zig");
const headers = @import("headers.zig");

pub const Error = Image.ReadError;

const Plane = grid.Plane(i32);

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

/// Integer samples of one channel scaled to an output type.
const IntScale = struct {
    max_value: i32,
    /// Output maximum: 255 or 65535.
    out_max: u32,

    fn init(bit_depth: headers.BitDepth, out_max: u32) IntScale {
        const bits = @min(bit_depth.bitsPerSample(), 31);
        return .{ .max_value = @intCast((@as(u64, 1) << @intCast(bits)) - 1), .out_max = out_max };
    }

    inline fn apply(self: IntScale, sample: i32) u32 {
        const v: u32 = @intCast(std.math.clamp(sample, 0, self.max_value));
        if (@as(u32, @intCast(self.max_value)) == self.out_max) return v;
        return @intCast((@as(u64, v) * self.out_max * 2 + @as(u64, @intCast(self.max_value))) / (2 * @as(u64, @intCast(self.max_value))));
    }
};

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

/// Builds the image pixels from the integer channels of a Modular frame.
pub fn modularToImage(
    allocator: std.mem.Allocator,
    image_header: *const headers.ImageHeader,
    frame_header: *const frame.FrameHeader,
    channels: []const Plane,
    apply_orientation: bool,
) Error!Image {
    const metadata = &image_header.metadata;
    const num_color = frame_header.encoded_color_channels;
    const alpha_index = metadata.alphaChannel();
    const alpha_plane: ?*const Plane = if (alpha_index) |i| &channels[num_color + i] else null;
    const alpha_depth = if (alpha_index) |i| metadata.extra_channels[i].bit_depth else metadata.bit_depth;
    const gray = num_color == 1;

    const src_width = channels[0].width;
    const src_height = channels[0].height;
    const orientation: u8 = if (apply_orientation) metadata.orientation else 1;
    const oriented = if (orientation >= 5) [2]usize{ src_height, src_width } else [2]usize{ src_width, src_height };
    const out_width = oriented[0];
    const out_height = oriented[1];

    const format: PixelFormat = if (metadata.bit_depth.isFloat())
        .float32
    else if (metadata.bit_depth.bitsPerSample() <= 8)
        (if (gray) (if (alpha_plane != null) PixelFormat.grayscale8Alpha else PixelFormat.grayscale8) else (if (alpha_plane != null) PixelFormat.rgba32 else PixelFormat.rgb24))
    else
        (if (gray) (if (alpha_plane != null) PixelFormat.grayscale16Alpha else PixelFormat.grayscale16) else (if (alpha_plane != null) PixelFormat.rgba64 else PixelFormat.rgb48));

    var pixels = try color.PixelStorage.init(allocator, format, out_width * out_height);
    errdefer pixels.deinit(allocator);

    const scale8 = IntScale.init(metadata.bit_depth, 255);
    const scale16 = IntScale.init(metadata.bit_depth, 65535);
    const alpha8 = IntScale.init(alpha_depth, 255);
    const alpha16 = IntScale.init(alpha_depth, 65535);

    for (0..out_height) |oy| {
        for (0..out_width) |ox| {
            const pos = sourcePosition(orientation, src_width, src_height, ox, oy);
            const sx = pos[0];
            const sy = pos[1];
            const i = oy * out_width + ox;
            const r = channels[0].row(sy)[sx];
            const g = if (gray) r else channels[1].row(sy)[sx];
            const b = if (gray) r else channels[2].row(sy)[sx];
            const a: ?i32 = if (alpha_plane) |p| p.row(sy)[sx] else null;
            switch (pixels) {
                .grayscale8 => |out| out[i] = .{ .value = @intCast(scale8.apply(r)) },
                .grayscale8Alpha => |out| out[i] = .{ .value = @intCast(scale8.apply(r)), .alpha = @intCast(alpha8.apply(a.?)) },
                .rgb24 => |out| out[i] = .{ .r = @intCast(scale8.apply(r)), .g = @intCast(scale8.apply(g)), .b = @intCast(scale8.apply(b)) },
                .rgba32 => |out| out[i] = .{ .r = @intCast(scale8.apply(r)), .g = @intCast(scale8.apply(g)), .b = @intCast(scale8.apply(b)), .a = @intCast(alpha8.apply(a.?)) },
                .grayscale16 => |out| out[i] = .{ .value = @intCast(scale16.apply(r)) },
                .grayscale16Alpha => |out| out[i] = .{ .value = @intCast(scale16.apply(r)), .alpha = @intCast(alpha16.apply(a.?)) },
                .rgb48 => |out| out[i] = .{ .r = @intCast(scale16.apply(r)), .g = @intCast(scale16.apply(g)), .b = @intCast(scale16.apply(b)) },
                .rgba64 => |out| out[i] = .{ .r = @intCast(scale16.apply(r)), .g = @intCast(scale16.apply(g)), .b = @intCast(scale16.apply(b)), .a = @intCast(alpha16.apply(a.?)) },
                .float32 => |out| {
                    const alpha: f32 = if (a) |av| (if (alpha_depth.isFloat()) floatSample(alpha_depth, av) else @as(f32, @floatFromInt(alpha16.apply(av))) / 65535.0) else 1.0;
                    out[i] = .{ .r = floatSample(metadata.bit_depth, r), .g = floatSample(metadata.bit_depth, g), .b = floatSample(metadata.bit_depth, b), .a = alpha };
                },
                else => unreachable,
            }
        }
    }

    return Image{ .width = out_width, .height = out_height, .pixels = pixels };
}

test "orientation mapping" {
    // 3x2 source, orientation 6 (rotate 90 degrees clockwise) gives a 2x3 output.
    try std.testing.expectEqual([2]usize{ 0, 1 }, sourcePosition(6, 3, 2, 0, 0));
    try std.testing.expectEqual([2]usize{ 2, 0 }, sourcePosition(6, 3, 2, 1, 2));
    try std.testing.expectEqual([2]usize{ 2, 1 }, sourcePosition(3, 3, 2, 0, 0));
}

test "integer sample scaling" {
    const s4 = IntScale.init(.{ .integer = 4 }, 255);
    try std.testing.expectEqual(@as(u32, 255), s4.apply(15));
    try std.testing.expectEqual(@as(u32, 17), s4.apply(1));
    try std.testing.expectEqual(@as(u32, 0), s4.apply(-3));
    const s12 = IntScale.init(.{ .integer = 12 }, 65535);
    try std.testing.expectEqual(@as(u32, 65535), s12.apply(4095));
    try std.testing.expectEqual(@as(u32, 16), s12.apply(1));
}

//------------------------------------------------------------------------------
// Float frames

pub const FloatPlane = grid.Plane(f32);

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

/// Converts the integer channels of a Modular frame to float channels.
pub fn modularToFloat(
    allocator: std.mem.Allocator,
    image_header: *const headers.ImageHeader,
    frame_header: *const frame.FrameHeader,
    channels: []const Plane,
) Error!FrameImage {
    const metadata = &image_header.metadata;
    const num_color = frame_header.encoded_color_channels;
    if (channels.len != num_color + metadata.extra_channels.len) return Error.InvalidData;

    const out = try allocator.alloc(FloatPlane, channels.len);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |*p| p.deinit(allocator);
        allocator.free(out);
    }
    for (out, channels, 0..) |*dst, *src, i| {
        const depth = if (i < num_color) metadata.bit_depth else metadata.extra_channels[i - num_color].bit_depth;
        dst.* = try FloatPlane.init(allocator, src.width, src.height);
        built += 1;
        if (depth.isFloat()) {
            for (dst.data, src.data) |*d, s| d.* = floatSample(depth, s);
        } else {
            const max_value: f32 = @floatFromInt((@as(u64, 1) << @intCast(@min(depth.bitsPerSample(), 31))) - 1);
            const scale = 1.0 / max_value;
            for (dst.data, src.data) |*d, s| d.* = @as(f32, @floatFromInt(s)) * scale;
        }
    }
    return .{ .width = channels[0].width, .height = channels[0].height, .num_color = num_color, .channels = out };
}

inline fn toU8(v: f32) u8 {
    return @intFromFloat(std.math.clamp(v * 255.0 + 0.5, 0.0, 255.0));
}

inline fn toU16(v: f32) u16 {
    return @intFromFloat(std.math.clamp(v * 65535.0 + 0.5, 0.0, 65535.0));
}

/// Builds the image pixels from a float frame, choosing the pixel format
/// from the image bit depth and the presence of an alpha channel.
pub fn frameToImage(
    allocator: std.mem.Allocator,
    image_header: *const headers.ImageHeader,
    frame_image: *const FrameImage,
    apply_orientation: bool,
) Error!Image {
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

    const format: PixelFormat = if (metadata.bit_depth.isFloat())
        .float32
    else if (metadata.bit_depth.bitsPerSample() <= 8)
        (if (gray) (if (alpha_plane != null) PixelFormat.grayscale8Alpha else PixelFormat.grayscale8) else (if (alpha_plane != null) PixelFormat.rgba32 else PixelFormat.rgb24))
    else
        (if (gray) (if (alpha_plane != null) PixelFormat.grayscale16Alpha else PixelFormat.grayscale16) else (if (alpha_plane != null) PixelFormat.rgba64 else PixelFormat.rgb48));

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
// Colour conversion of decoded frames

const colour = @import("colour.zig");
const filters = @import("filters.zig");
const vardct = @import("vardct.zig");

/// What the restoration filters need from the decoded frame.
pub const FilterInput = struct {
    /// EPF sigma grids per LF group (VarDCT frames), else empty.
    sigma_grids: []const ?*const FloatPlane = &.{},
    lf_groups_per_row: usize = 1,
};

/// Upsamples a chroma-subsampled channel to the full colour sample size
/// with libjxl's 1:3 / 3:1 interpolation.
fn upsampleJpegChannel(allocator: std.mem.Allocator, plane: *const FloatPlane, shift: vardct.ChannelShift, width: usize, height: usize) Error!FloatPlane {
    var out = try FloatPlane.init(allocator, width, height);
    errdefer out.deinit(allocator);
    const h_up = shift.hshift == 0;
    const v_up = shift.vshift == 0;
    const src_height = @min(plane.height, if (v_up) height else (height + 1) / 2);

    for (0..src_height) |y| {
        const row = plane.row(y);
        const out_row = out.row(y);
        if (h_up) {
            @memcpy(out_row, row[0..width]);
            continue;
        }
        var prev = row[0];
        for (0..row.len) |x| {
            const curr = row[x];
            const next = if (x + 1 < row.len) row[x + 1] else curr;
            const left = 0.25 * prev + 0.75 * curr;
            const right = 0.75 * curr + 0.25 * next;
            if (2 * x < width) out_row[2 * x] = left;
            if (2 * x + 1 < width) out_row[2 * x + 1] = right;
            prev = curr;
        }
    }
    if (!v_up) {
        const prev_row = try allocator.alloc(f32, width);
        defer allocator.free(prev_row);
        @memcpy(prev_row, out.row(src_height - 1));
        var y = src_height;
        while (y > 0) {
            y -= 1;
            const curr = out.row(y);
            const top_row = out.row(if (y == 0) 0 else y - 1);
            for (0..width) |x| {
                const c = curr[x];
                const bottom = 0.25 * prev_row[x] + 0.75 * c;
                const top = 0.75 * c + 0.25 * top_row[x];
                prev_row[x] = c;
                out.row(2 * y)[x] = top;
                if (2 * y + 1 < height) out.row(2 * y + 1)[x] = bottom;
            }
        }
    }
    return out;
}

/// Runs the Gaborish and edge-preserving filters on the colour planes.
/// Grayscale frames are filtered as three identical channels.
fn applyRestorationFilters(allocator: std.mem.Allocator, frame_header: *const frame.FrameHeader, planes: *std.ArrayList(FloatPlane), filter_input: FilterInput) Error!void {
    const filter = &frame_header.restoration_filter;
    if (!filter.gab.enabled and !filter.epf.enabled()) return;
    const original_channels = planes.items.len;
    while (planes.items.len < 3) {
        const copy = try FloatPlane.init(allocator, planes.items[0].width, planes.items[0].height);
        @memcpy(copy.data, planes.items[0].data);
        try planes.append(allocator, copy);
    }
    var scratch: [3]FloatPlane = @splat(FloatPlane.empty);
    defer for (&scratch) |*p| p.deinit(allocator);
    for (&scratch) |*p| p.* = try FloatPlane.init(allocator, planes.items[0].width, planes.items[0].height);

    if (filter.gab.enabled) {
        for (planes.items[0..3], &scratch, filter.gab.weights) |*p, *s, weights| {
            filters.gaborish(p.view(), s.view(), weights);
            std.mem.swap(FloatPlane, p, s);
        }
    }
    if (filter.epf.enabled()) {
        const sigmas = filters.SigmaSource{
            .grids = filter_input.sigma_grids,
            .lf_groups_per_row = filter_input.lf_groups_per_row,
            .group_dim = frame_header.groupDim(),
            .default_sigma = filter.epf.sigma_for_modular,
        };
        try filters.edgePreserving(allocator, .{ &planes.items[0], &planes.items[1], &planes.items[2] }, .{ &scratch[0], &scratch[1], &scratch[2] }, sigmas, &filter.epf);
    }
    while (planes.items.len > original_channels) {
        var p = planes.pop().?;
        p.deinit(allocator);
    }
}

/// Assembles a frame from decoded colour planes and the integer extra
/// channels, converting XYB or YCbCr colour to the image's colour encoding.
/// Takes ownership of `colour_planes`.
pub fn buildFrameImage(
    allocator: std.mem.Allocator,
    image_header: *const headers.ImageHeader,
    frame_header: *const frame.FrameHeader,
    colour_planes: []FloatPlane,
    extra_channels: []const Plane,
    xyb: bool,
    filter_input: FilterInput,
) Error!FrameImage {
    const metadata = &image_header.metadata;
    const width: usize = frame_header.colorSampleWidth();
    const height: usize = frame_header.colorSampleHeight();
    var planes: std.ArrayList(FloatPlane) = .empty;
    errdefer {
        for (planes.items) |*p| p.deinit(allocator);
        planes.deinit(allocator);
    }
    planes.appendSlice(allocator, colour_planes) catch |err| {
        for (colour_planes) |*p| p.deinit(allocator);
        allocator.free(colour_planes);
        return err;
    };
    allocator.free(colour_planes);

    // Bring every colour plane to the frame's colour sample size.
    for (planes.items, 0..) |*p, c| {
        const shift = vardct.ChannelShift.fromJpegUpsampling(frame_header.jpeg_upsampling, c);
        if (frame_header.do_ycbcr and (shift.hshift != 0 or shift.vshift != 0)) {
            var up = try upsampleJpegChannel(allocator, p, shift, width, height);
            p.deinit(allocator);
            p.* = up;
            _ = &up;
        } else if (p.width != width or p.height != height) {
            var cropped = try FloatPlane.init(allocator, width, height);
            for (0..height) |y| @memcpy(cropped.row(y), p.row(y)[0..width]);
            p.deinit(allocator);
            p.* = cropped;
        }
    }

    try applyRestorationFilters(allocator, frame_header, &planes, filter_input);

    // Upsampling of the colour channels to the frame size.
    const color_shift = @ctz(frame_header.upsampling);
    if (color_shift > 0) {
        const full_width: usize = frame_header.width;
        const full_height: usize = frame_header.height;
        for (planes.items) |*p| {
            var up = try filters.upsampleByFactor(allocator, p.view(), color_shift, metadata);
            defer up.deinit(allocator);
            var cropped = try FloatPlane.init(allocator, full_width, full_height);
            for (0..full_height) |y| @memcpy(cropped.row(y), up.row(y)[0..full_width]);
            p.deinit(allocator);
            p.* = cropped;
        }
    }

    var num_color: usize = planes.items.len;
    if (frame_header.do_ycbcr) {
        colour.ycbcrToRgb(planes.items[0].data, planes.items[1].data, planes.items[2].data);
        if (metadata.isGrayscale()) num_color = 1;
    } else if (xyb) {
        colour.xybToLinearSrgb(planes.items[0].data, planes.items[1].data, planes.items[2].data, &metadata.opsin_inverse_matrix, metadata.tone_mapping.intensity_target);
        num_color = try colour.linearSrgbToEncoding(planes.items[0].data, planes.items[1].data, planes.items[2].data, metadata.color_encoding, metadata.tone_mapping);
    }
    while (planes.items.len > num_color) {
        var p = planes.pop().?;
        p.deinit(allocator);
    }

    const full_width: usize = frame_header.width;
    const full_height: usize = frame_header.height;
    for (extra_channels, metadata.extra_channels, frame_header.ec_upsampling) |*src, info, ec_upsampling| {
        var dst = try FloatPlane.init(allocator, src.width, src.height);
        errdefer dst.deinit(allocator);
        const depth = info.bit_depth;
        if (depth.isFloat()) {
            for (dst.data, src.data) |*d, s| d.* = floatSample(depth, s);
        } else {
            const max_value: f32 = @floatFromInt((@as(u64, 1) << @intCast(@min(depth.bitsPerSample(), 31))) - 1);
            const scale = 1.0 / max_value;
            for (dst.data, src.data) |*d, s| d.* = @as(f32, @floatFromInt(s)) * scale;
        }
        // Extra channels carry their own upsampling on top of the dim_shift.
        const ec_shift = @ctz(ec_upsampling) + info.dim_shift;
        if (ec_shift > 0) {
            var up = try filters.upsampleByFactor(allocator, dst.view(), ec_shift, metadata);
            defer up.deinit(allocator);
            var cropped = try FloatPlane.init(allocator, full_width, full_height);
            for (0..full_height) |y| @memcpy(cropped.row(y), up.row(y)[0..full_width]);
            dst.deinit(allocator);
            dst = cropped;
        }
        try planes.append(allocator, dst);
    }

    return .{ .width = full_width, .height = full_height, .num_color = num_color, .channels = try planes.toOwnedSlice(allocator) };
}

/// Converts the integer colour channels of a Modular frame to float planes:
/// plain bit depth scaling, or the XYB dequantisation when `xyb`.
pub fn modularColourToFloat(allocator: std.mem.Allocator, image_header: *const headers.ImageHeader, num_color: usize, channels: []const Plane, xyb: bool, lf_dequant: frame.LfChannelDequant) Error![]FloatPlane {
    const metadata = &image_header.metadata;
    const out = try allocator.alloc(FloatPlane, num_color);
    var built: usize = 0;
    errdefer {
        for (out[0..built]) |*p| p.deinit(allocator);
        allocator.free(out);
    }
    for (out, channels[0..num_color]) |*dst, *src| {
        dst.* = try FloatPlane.init(allocator, src.width, src.height);
        built += 1;
    }
    if (xyb) {
        if (num_color != 3) return Error.InvalidData;
        const m_x = lf_dequant.m_x_lf / 128.0;
        const m_y = lf_dequant.m_y_lf / 128.0;
        const m_b = lf_dequant.m_b_lf / 128.0;
        // Channels are stored as Y, X, B; B is coded relative to Y.
        for (out[0].data, out[1].data, out[2].data, channels[0].data, channels[1].data, channels[2].data) |*x, *y, *b, cy, cx, cb| {
            x.* = @as(f32, @floatFromInt(cx)) * m_x;
            y.* = @as(f32, @floatFromInt(cy)) * m_y;
            b.* = @as(f32, @floatFromInt(cb +| cy)) * m_b;
        }
    } else {
        const depth = metadata.bit_depth;
        for (out, channels[0..num_color]) |*dst, *src| {
            if (depth.isFloat()) {
                for (dst.data, src.data) |*d, s| d.* = floatSample(depth, s);
            } else {
                const max_value: f32 = @floatFromInt((@as(u64, 1) << @intCast(@min(depth.bitsPerSample(), 31))) - 1);
                const scale = 1.0 / max_value;
                for (dst.data, src.data) |*d, s| d.* = @as(f32, @floatFromInt(s)) * scale;
            }
        }
    }
    return out;
}
