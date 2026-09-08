//! JPEG XL frames (ISO/IEC 18181-1, clause C): the frame header, the table
//! of contents and the byte ranges of the sections that make up a frame
//! (LfGlobal, LfGroups, HfGlobal and the pass groups).

const std = @import("std");
const Image = @import("../../Image.zig");
const bit_reader = @import("bit_reader.zig");
const entropy = @import("entropy.zig");
const headers = @import("headers.zig");

const BitReader = bit_reader.BitReader;
const U32 = bit_reader.U32;

pub const Error = Image.ReadError;

pub const MAX_PASSES = 11;
pub const MAX_DOWNSAMPLING_PASSES = 4;
const MAX_TOC_ENTRIES = 65536;
const MAX_FRAME_DIMENSION = 1 << 30;

pub const FrameType = enum(u2) {
    regular = 0,
    lf = 1,
    reference_only = 2,
    skip_progressive = 3,

    pub fn isNormal(self: FrameType) bool {
        return self == .regular or self == .skip_progressive;
    }
};

pub const Encoding = enum(u1) {
    vardct = 0,
    modular = 1,
};

pub const Flags = struct {
    noise: bool = false,
    patches: bool = false,
    splines: bool = false,
    use_lf_frame: bool = false,
    skip_adaptive_lf_smoothing: bool = false,

    fn fromBits(bits: u64) Flags {
        return .{
            .noise = bits & 0x1 != 0,
            .patches = bits & 0x2 != 0,
            .splines = bits & 0x10 != 0,
            .use_lf_frame = bits & 0x20 != 0,
            .skip_adaptive_lf_smoothing = bits & 0x80 != 0,
        };
    }
};

pub const BlendMode = enum(u8) {
    replace = 0,
    add = 1,
    blend = 2,
    mul_add = 3,
    mul = 4,

    pub fn usesAlpha(self: BlendMode) bool {
        return self == .blend or self == .mul_add;
    }
};

pub const BlendingInfo = struct {
    mode: BlendMode = .replace,
    alpha_channel: u32 = 0,
    clamp: bool = false,
    source: u32 = 0,

    fn read(br: *BitReader, have_extra: bool, resets_canvas_mode: ?BlendMode, crop: CropInfo, size: headers.SizeHeader) Error!BlendingInfo {
        const mode_value = try br.readU32(.{ U32.constant(0), U32.constant(1), U32.constant(2), U32.bitsOffset(3, 2) });
        const mode = std.enums.fromInt(BlendMode, mode_value) orelse return Error.InvalidData;
        var info = BlendingInfo{ .mode = mode };
        if (have_extra and mode.usesAlpha()) {
            info.alpha_channel = try br.readU32(.{ U32.constant(0), U32.constant(1), U32.constant(2), U32.bitsOffset(3, 3) });
        }
        if ((have_extra and mode.usesAlpha()) or mode == .mul) {
            info.clamp = try br.readBool();
        }
        if (!resetsCanvas(resets_canvas_mode orelse mode, crop, size)) {
            info.source = try br.readBits(2);
        }
        return info;
    }
};

const CropInfo = struct {
    have_crop: bool,
    x0: i32,
    y0: i32,
    width: u32,
    height: u32,
};

fn coversFullImage(crop: CropInfo, size: headers.SizeHeader) bool {
    if (crop.x0 > 0 or crop.y0 > 0) return false;
    const right = @as(i64, crop.x0) + crop.width;
    const bottom = @as(i64, crop.y0) + crop.height;
    return right >= size.width and bottom >= size.height;
}

fn resetsCanvas(mode: BlendMode, crop: CropInfo, size: headers.SizeHeader) bool {
    return mode == .replace and (!crop.have_crop or coversFullImage(crop, size));
}

pub const Passes = struct {
    num_passes: u32 = 1,
    num_ds: u32 = 0,
    shift: [MAX_PASSES - 1]u32 = @splat(0),
    downsample: [MAX_DOWNSAMPLING_PASSES]u32 = @splat(1),
    last_pass: [MAX_DOWNSAMPLING_PASSES]u32 = @splat(0),

    fn read(br: *BitReader) Error!Passes {
        var passes = Passes{ .num_passes = try br.readU32(.{ U32.constant(1), U32.constant(2), U32.constant(3), U32.bitsOffset(4, 3) }) };
        if (passes.num_passes != 1) {
            passes.num_ds = try br.readU32(.{ U32.constant(0), U32.constant(1), U32.constant(2), U32.bitsOffset(3, 1) });
            if (passes.num_ds >= passes.num_passes) return Error.InvalidData;
            for (passes.shift[0 .. passes.num_passes - 1]) |*s| s.* = try br.readBits(2);
            for (passes.downsample[0..passes.num_ds]) |*d| d.* = try br.readU32(.{ U32.constant(1), U32.constant(2), U32.constant(4), U32.constant(8) });
            for (passes.last_pass[0..passes.num_ds]) |*l| {
                l.* = try br.readU32(.{ U32.constant(0), U32.constant(1), U32.constant(2), U32.bitsOffset(0, 3) });
                if (l.* >= passes.num_passes) return Error.InvalidData;
            }
        }
        return passes;
    }
};

pub const Gabor = struct {
    enabled: bool = true,
    weights: [3][2]f32 = @splat(.{ 0.115169525, 0.061248592 }),

    fn read(br: *BitReader) Error!Gabor {
        if (!try br.readBool()) return .{ .enabled = false };
        if (!try br.readBool()) return .{};
        var gabor = Gabor{};
        for (&gabor.weights) |*channel| {
            for (channel) |*weight| weight.* = try br.readF16();
            if (@abs(1.0 + (channel[0] + channel[1]) * 4.0) < std.math.floatEps(f32)) return Error.InvalidData;
        }
        return gabor;
    }
};

pub const EpfSigma = struct {
    quant_mul: f32 = 0.46,
    pass0_sigma_scale: f32 = 0.9,
    pass2_sigma_scale: f32 = 6.5,
    border_sad_mul: f32 = 2.0 / 3.0,
};

pub const Epf = struct {
    /// 0 disables the filter.
    iters: u32 = 2,
    sharp_lut: [8]f32 = .{ 0.0, 1.0 / 7.0, 2.0 / 7.0, 3.0 / 7.0, 4.0 / 7.0, 5.0 / 7.0, 6.0 / 7.0, 1.0 },
    channel_scale: [3]f32 = .{ 40.0, 5.0, 3.5 },
    sigma: EpfSigma = .{},
    sigma_for_modular: f32 = 1.0,

    pub fn enabled(self: Epf) bool {
        return self.iters > 0;
    }

    fn read(br: *BitReader, encoding: Encoding) Error!Epf {
        var epf = Epf{ .iters = try br.readBits(2) };
        if (epf.iters == 0) return epf;

        const sharp_custom = if (encoding == .vardct) try br.readBool() else false;
        if (sharp_custom) {
            for (&epf.sharp_lut) |*v| v.* = try br.readF16();
        }
        if (try br.readBool()) {
            for (&epf.channel_scale) |*v| v.* = try br.readF16();
            _ = try br.readBits(32);
        }
        if (try br.readBool()) {
            if (encoding == .vardct) epf.sigma.quant_mul = try br.readF16();
            epf.sigma.pass0_sigma_scale = try br.readF16();
            epf.sigma.pass2_sigma_scale = try br.readF16();
            epf.sigma.border_sad_mul = try br.readF16();
        }
        if (encoding == .modular) epf.sigma_for_modular = try br.readF16();
        return epf;
    }
};

pub const RestorationFilter = struct {
    gab: Gabor = .{},
    epf: Epf = .{},

    fn read(br: *BitReader, encoding: Encoding) Error!RestorationFilter {
        if (try br.readBool()) return .{};
        const filter = RestorationFilter{
            .gab = try Gabor.read(br),
            .epf = try Epf.read(br, encoding),
        };
        try headers.skipExtensions(br);
        return filter;
    }
};

pub const FrameHeader = struct {
    frame_type: FrameType = .regular,
    encoding: Encoding = .vardct,
    flags: Flags = .{},
    do_ycbcr: bool = false,
    /// Number of colour channels stored in the frame: 1 or 3.
    encoded_color_channels: u32 = 3,
    jpeg_upsampling: [3]u32 = @splat(0),
    upsampling: u32 = 1,
    /// Owned, one per extra channel.
    ec_upsampling: []u32 = &.{},
    group_size_shift: u32 = 1,
    x_qm_scale: u32 = 3,
    b_qm_scale: u32 = 2,
    passes: Passes = .{},
    lf_level: u32 = 0,
    have_crop: bool = false,
    x0: i32 = 0,
    y0: i32 = 0,
    width: u32,
    height: u32,
    blending_info: BlendingInfo = .{},
    /// Owned, one per extra channel.
    ec_blending_info: []BlendingInfo = &.{},
    duration: u32 = 0,
    timecode: u32 = 0,
    is_last: bool = true,
    save_as_reference: u32 = 0,
    resets_canvas: bool = true,
    save_before_ct: bool = false,
    /// Owned.
    name: []const u8 = "",
    restoration_filter: RestorationFilter = .{},
    bit_depth: headers.BitDepth,

    pub fn read(allocator: std.mem.Allocator, br: *BitReader, image: *const headers.ImageHeader) Error!FrameHeader {
        const metadata = &image.metadata;
        const num_extra = metadata.extra_channels.len;
        var header = FrameHeader{ .width = image.size.width, .height = image.size.height, .bit_depth = metadata.bit_depth };
        header.ec_upsampling = try allocator.alloc(u32, num_extra);
        errdefer allocator.free(header.ec_upsampling);
        @memset(header.ec_upsampling, 1);
        header.ec_blending_info = try allocator.alloc(BlendingInfo, num_extra);
        errdefer allocator.free(header.ec_blending_info);
        @memset(header.ec_blending_info, .{});
        if (!metadata.xyb_encoded) header.x_qm_scale = 2;

        const all_default = try br.readBool();
        if (all_default) {
            header.encoded_color_channels = defaultColorChannels(header.encoding, header.do_ycbcr, metadata);
            return header;
        }

        header.frame_type = @fromBackingInt(@as(u2, @intCast(try br.readBits(2))));
        header.encoding = @fromBackingInt(@as(u1, @intCast(try br.readBits(1))));
        header.flags = Flags.fromBits(try br.readU64());
        if (!metadata.xyb_encoded) header.do_ycbcr = try br.readBool();
        header.encoded_color_channels = defaultColorChannels(header.encoding, header.do_ycbcr, metadata);
        if (header.do_ycbcr and !header.flags.use_lf_frame) {
            for (&header.jpeg_upsampling) |*u| u.* = try br.readBits(2);
        }
        if (!header.flags.use_lf_frame) {
            header.upsampling = try br.readU32(.{ U32.constant(1), U32.constant(2), U32.constant(4), U32.constant(8) });
            for (header.ec_upsampling) |*u| u.* = try br.readU32(.{ U32.constant(1), U32.constant(2), U32.constant(4), U32.constant(8) });
        }
        if (header.encoding == .modular) header.group_size_shift = try br.readBits(2);
        if (metadata.xyb_encoded and header.encoding == .vardct) {
            header.x_qm_scale = try br.readBits(3);
            header.b_qm_scale = try br.readBits(3);
        }
        if (header.frame_type != .reference_only) header.passes = try Passes.read(br);
        if (header.frame_type == .lf) header.lf_level = 1 + try br.readBits(2);
        if (header.frame_type != .lf) header.have_crop = try br.readBool();
        if (header.have_crop) {
            const spec = comptime [4]U32{ U32.bitsOffset(0, 8), U32.bitsOffset(256, 11), U32.bitsOffset(2304, 14), U32.bitsOffset(18688, 30) };
            if (header.frame_type != .reference_only) {
                header.x0 = bit_reader.unpackSigned(try br.readU32(spec));
                header.y0 = bit_reader.unpackSigned(try br.readU32(spec));
            }
            header.width = try br.readU32(spec);
            header.height = try br.readU32(spec);
        }
        if (header.width == 0 or header.height == 0) return Error.InvalidData;
        if (header.width > MAX_FRAME_DIMENSION or header.height > MAX_FRAME_DIMENSION) return Error.InvalidData;

        const crop = CropInfo{ .have_crop = header.have_crop, .x0 = header.x0, .y0 = header.y0, .width = header.width, .height = header.height };
        const normal = header.frame_type.isNormal();
        if (normal) {
            header.blending_info = try BlendingInfo.read(br, num_extra > 0, null, crop, image.size);
            for (header.ec_blending_info) |*info| {
                info.* = try BlendingInfo.read(br, num_extra > 0, header.blending_info.mode, crop, image.size);
            }
            if (metadata.animation) |animation| {
                header.duration = try br.readU32(.{ U32.constant(0), U32.constant(1), U32.bitsOffset(0, 8), U32.bitsOffset(0, 32) });
                if (animation.have_timecodes) header.timecode = try br.readBits(32);
            }
            header.is_last = try br.readBool();
        } else {
            header.is_last = false;
        }
        if (header.frame_type != .lf and !header.is_last) header.save_as_reference = try br.readBits(2);
        header.resets_canvas = resetsCanvas(header.blending_info.mode, crop, image.size);

        header.save_before_ct = !normal;
        if (header.frame_type == .reference_only or
            (header.resets_canvas and !header.is_last and (header.duration == 0 or header.save_as_reference != 0) and header.frame_type != .lf))
        {
            header.save_before_ct = try br.readBool();
        }

        header.name = try readName(allocator, br);
        errdefer allocator.free(header.name);
        header.restoration_filter = try RestorationFilter.read(br, header.encoding);
        try headers.skipExtensions(br);

        // Validation of the upsampling factors against the extra channels.
        const color_shift = @ctz(header.upsampling);
        for (header.ec_upsampling, metadata.extra_channels) |ec_upsampling, info| {
            const ec_shift = @ctz(ec_upsampling);
            if (ec_shift + info.dim_shift < color_shift) return Error.InvalidData;
            if (ec_shift + info.dim_shift > 6) return Error.InvalidData;
            if (ec_shift + info.dim_shift - color_shift > 7 + header.group_size_shift) return Error.InvalidData;
        }
        for (header.ec_blending_info) |info| {
            if (info.mode.usesAlpha() and (info.alpha_channel >= num_extra or !metadata.extra_channels[info.alpha_channel].isAlpha())) {
                return Error.InvalidData;
            }
        }
        if (num_extra > 0 and header.blending_info.mode.usesAlpha() and
            (header.blending_info.alpha_channel >= num_extra or !metadata.extra_channels[header.blending_info.alpha_channel].isAlpha()))
        {
            return Error.InvalidData;
        }
        if (header.flags.use_lf_frame and header.lf_level >= 4) return Error.InvalidData;
        return header;
    }

    pub fn deinit(self: *FrameHeader, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        allocator.free(self.ec_blending_info);
        allocator.free(self.ec_upsampling);
        self.* = undefined;
    }

    fn defaultColorChannels(encoding: Encoding, do_ycbcr: bool, metadata: *const headers.ImageMetadata) u32 {
        const grayscale = encoding == .modular and !do_ycbcr and !metadata.xyb_encoded and metadata.isGrayscale();
        return if (grayscale) 1 else 3;
    }

    /// Whether the frame is displayed (as opposed to only referenced).
    pub fn isKeyframe(self: *const FrameHeader) bool {
        return self.frame_type.isNormal() and (self.is_last or self.duration != 0);
    }

    pub fn canReference(self: *const FrameHeader) bool {
        return !self.is_last and (self.duration == 0 or self.save_as_reference != 0) and self.frame_type != .lf;
    }

    /// Size of the colour channels as stored, before upsampling.
    pub fn sampleWidth(self: *const FrameHeader, upsampling: u32) u32 {
        var width = self.width;
        if (upsampling > 1) width = (width + upsampling - 1) / upsampling;
        if (self.lf_level > 0) {
            const shift: u5 = @intCast(3 * self.lf_level);
            width = (width + (@as(u32, 1) << shift) - 1) >> shift;
        }
        return width;
    }

    pub fn sampleHeight(self: *const FrameHeader, upsampling: u32) u32 {
        var height = self.height;
        if (upsampling > 1) height = (height + upsampling - 1) / upsampling;
        if (self.lf_level > 0) {
            const shift: u5 = @intCast(3 * self.lf_level);
            height = (height + (@as(u32, 1) << shift) - 1) >> shift;
        }
        return height;
    }

    pub fn colorSampleWidth(self: *const FrameHeader) u32 {
        return self.sampleWidth(self.upsampling);
    }

    pub fn colorSampleHeight(self: *const FrameHeader) u32 {
        return self.sampleHeight(self.upsampling);
    }

    pub fn groupDim(self: *const FrameHeader) u32 {
        return @as(u32, 128) << @intCast(self.group_size_shift);
    }

    pub fn lfGroupDim(self: *const FrameHeader) u32 {
        return self.groupDim() * 8;
    }

    pub fn groupsPerRow(self: *const FrameHeader) u32 {
        return divCeil(self.colorSampleWidth(), self.groupDim());
    }

    pub fn numGroups(self: *const FrameHeader) u32 {
        return self.groupsPerRow() * divCeil(self.colorSampleHeight(), self.groupDim());
    }

    pub fn lfGroupsPerRow(self: *const FrameHeader) u32 {
        return divCeil(self.colorSampleWidth(), self.lfGroupDim());
    }

    pub fn numLfGroups(self: *const FrameHeader) u32 {
        return self.lfGroupsPerRow() * divCeil(self.colorSampleHeight(), self.lfGroupDim());
    }

    /// Width and height of a group in samples.
    pub fn groupSize(self: *const FrameHeader, group_idx: u32) [2]u32 {
        return self.sizeFor(self.groupDim(), group_idx);
    }

    pub fn lfGroupSize(self: *const FrameHeader, lf_group_idx: u32) [2]u32 {
        return self.sizeFor(self.lfGroupDim(), lf_group_idx);
    }

    fn sizeFor(self: *const FrameHeader, dim: u32, idx: u32) [2]u32 {
        const width = self.colorSampleWidth();
        const height = self.colorSampleHeight();
        const stride = divCeil(width, dim);
        const col = idx % stride;
        const row = idx / stride;
        return .{ @min(dim, width - col * dim), @min(dim, height - row * dim) };
    }

    /// For each downsampling range, the pass that completes it and the
    /// [min, max) channel shift range it covers.
    pub fn passShifts(self: *const FrameHeader, out: *[MAX_DOWNSAMPLING_PASSES + 1]PassShift) []PassShift {
        var count: usize = 0;
        var max_shift: i32 = 3;
        for (self.passes.downsample[0..self.passes.num_ds], self.passes.last_pass[0..self.passes.num_ds]) |downsample, last_pass| {
            const min_shift: i32 = @intCast(@ctz(downsample));
            out[count] = .{ .last_pass = last_pass, .min_shift = min_shift, .max_shift = max_shift };
            count += 1;
            max_shift = min_shift;
        }
        out[count] = .{ .last_pass = self.passes.num_passes - 1, .min_shift = 0, .max_shift = max_shift };
        count += 1;
        return out[0..count];
    }
};

pub const PassShift = struct {
    last_pass: usize,
    min_shift: i32,
    max_shift: i32,
};

fn divCeil(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

fn readName(allocator: std.mem.Allocator, br: *BitReader) Error![]const u8 {
    const len = try br.readU32(.{ U32.constant(0), U32.bitsOffset(0, 4), U32.bitsOffset(16, 5), U32.bitsOffset(48, 10) });
    const name = try allocator.alloc(u8, len);
    errdefer allocator.free(name);
    for (name) |*byte| byte.* = @intCast(try br.readBits(8));
    return name;
}

//------------------------------------------------------------------------------
// Table of contents

pub const SectionKind = union(enum) {
    /// The only section of a single-group, single-pass frame.
    all,
    lf_global,
    lf_group: u32,
    hf_global,
    pass_group: struct { pass: u32, group: u32 },
};

pub const Section = struct {
    data: []const u8,
};

pub const Toc = struct {
    num_lf_groups: u32,
    num_groups: u32,
    num_passes: u32,
    /// Section byte ranges in original (logical) order, offsets relative to
    /// the start of the frame data.
    offsets: []usize,
    sizes: []u32,
    total_size: usize,

    fn read(allocator: std.mem.Allocator, br: *BitReader, header: *const FrameHeader) Error!Toc {
        const num_groups = header.numGroups();
        const num_lf_groups = header.numLfGroups();
        const num_passes = header.passes.num_passes;
        const entry_count: u32 = if (num_groups == 1 and num_passes == 1) 1 else 1 + num_lf_groups + 1 + num_groups * num_passes;
        if (entry_count > MAX_TOC_ENTRIES) return Error.InvalidData;

        var permutation: ?[]u32 = null;
        defer if (permutation) |p| allocator.free(p);
        if (try br.readBool()) {
            var histograms = try entropy.Histograms.read(allocator, br, 8);
            defer histograms.deinit();
            var reader = entropy.SymbolReader.init(&histograms);
            defer reader.deinit(allocator);
            try reader.begin(br);
            permutation = try entropy.readPermutation(allocator, br, &reader, entry_count, 0);
            try reader.finalize();
        }
        try br.zeroPadToByte();

        // Sizes in bitstream order.
        const sizes = try allocator.alloc(u32, entry_count);
        errdefer allocator.free(sizes);
        for (sizes) |*size| size.* = try br.readU32(.{ U32.bitsOffset(0, 10), U32.bitsOffset(1024, 14), U32.bitsOffset(17408, 22), U32.bitsOffset(4211712, 30) });
        try br.zeroPadToByte();

        const offsets = try allocator.alloc(usize, entry_count);
        errdefer allocator.free(offsets);
        var acc: usize = 0;
        for (sizes, 0..) |size, bitstream_idx| {
            // permutation[i] is the logical index of the i-th section in the bitstream.
            const logical = if (permutation) |p| p[bitstream_idx] else bitstream_idx;
            offsets[logical] = acc;
            acc += size;
        }
        if (permutation) |p| {
            const permuted_sizes = try allocator.alloc(u32, entry_count);
            for (sizes, 0..) |size, i| permuted_sizes[p[i]] = size;
            allocator.free(sizes);
            return .{ .num_lf_groups = num_lf_groups, .num_groups = num_groups, .num_passes = num_passes, .offsets = offsets, .sizes = permuted_sizes, .total_size = acc };
        }
        return .{ .num_lf_groups = num_lf_groups, .num_groups = num_groups, .num_passes = num_passes, .offsets = offsets, .sizes = sizes, .total_size = acc };
    }

    fn deinit(self: *Toc, allocator: std.mem.Allocator) void {
        allocator.free(self.offsets);
        allocator.free(self.sizes);
        self.* = undefined;
    }

    pub fn isSingleSection(self: *const Toc) bool {
        return self.sizes.len == 1;
    }

    fn logicalIndex(self: *const Toc, kind: SectionKind) usize {
        return switch (kind) {
            .all => 0,
            .lf_global => 0,
            .lf_group => |idx| 1 + idx,
            .hf_global => 1 + self.num_lf_groups,
            .pass_group => |pg| 1 + self.num_lf_groups + 1 + pg.pass * self.num_groups + pg.group,
        };
    }
};

/// A frame: its header, TOC and the bytes of its sections.
pub const Frame = struct {
    header: FrameHeader,
    toc: Toc,
    /// The bytes of all sections, in bitstream order.
    data: []const u8,
    /// Size of the whole frame in the codestream, from the frame header
    /// (byte aligned) to the end of the last section.
    total_size: usize,

    /// Reads the header and TOC at the current (bit) position of `br`, which
    /// must read the codestream, and slices the section bytes.
    pub fn read(allocator: std.mem.Allocator, br: *BitReader, image: *const headers.ImageHeader) Error!Frame {
        try br.zeroPadToByte();
        const start = br.bytePosition();
        var header = try FrameHeader.read(allocator, br, image);
        errdefer header.deinit(allocator);
        var toc = try Toc.read(allocator, br, &header);
        errdefer toc.deinit(allocator);

        const data_start = br.bytePosition();
        const remaining = br.data[data_start..];
        if (toc.total_size > remaining.len) return Error.EndOfStream;
        // Advance the reader past the frame.
        try br.skipBits(toc.total_size * 8);
        return .{
            .header = header,
            .toc = toc,
            .data = remaining[0..toc.total_size],
            .total_size = data_start - start + toc.total_size,
        };
    }

    pub fn deinit(self: *Frame, allocator: std.mem.Allocator) void {
        self.toc.deinit(allocator);
        self.header.deinit(allocator);
        self.* = undefined;
    }

    /// The bytes of a section. Single-section frames only have `.all`.
    pub fn section(self: *const Frame, kind: SectionKind) []const u8 {
        std.debug.assert(!self.toc.isSingleSection() or kind == .all);
        const idx = self.toc.logicalIndex(kind);
        return self.data[self.toc.offsets[idx]..][0..self.toc.sizes[idx]];
    }
};

//------------------------------------------------------------------------------
// Modular frame decoding

const modular = @import("modular.zig");

/// Dequantisation factors of the LF channels; also the Modular XYB scale.
pub const LfChannelDequant = struct {
    m_x_lf: f32 = 1.0 / 32.0,
    m_y_lf: f32 = 1.0 / 4.0,
    m_b_lf: f32 = 1.0 / 2.0,

    pub fn read(br: *BitReader) Error!LfChannelDequant {
        if (try br.readBool()) return .{};
        const dequant = LfChannelDequant{
            .m_x_lf = try br.readF16(),
            .m_y_lf = try br.readF16(),
            .m_b_lf = try br.readF16(),
        };
        if (dequant.m_x_lf / 128.0 < 1e-8 or dequant.m_y_lf / 128.0 < 1e-8 or dequant.m_b_lf / 128.0 < 1e-8) return Error.InvalidData;
        return dequant;
    }
};

/// The decoded channels of a Modular frame: colour channels first, then the
/// extra channels.
pub const ModularFrame = struct {
    image: modular.ModularImage,
    global_tree: ?*modular.MaTree,
    lf_dequant: LfChannelDequant,

    pub fn deinit(self: *ModularFrame, allocator: std.mem.Allocator) void {
        self.image.deinit(allocator);
        if (self.global_tree) |tree| {
            tree.deinit(allocator);
            allocator.destroy(tree);
        }
        self.* = undefined;
    }
};

/// Reads the global MA tree and Modular image header of the LfGlobal section
/// and decodes the globally coded channels.
fn readGlobalModular(allocator: std.mem.Allocator, br: *BitReader, header: *const FrameHeader, image: *const headers.ImageHeader) Error!ModularFrame {
    const metadata = &image.metadata;
    var global_tree: ?*modular.MaTree = null;
    errdefer if (global_tree) |tree| {
        tree.deinit(allocator);
        allocator.destroy(tree);
    };
    if (try br.readBool()) {
        const num_channels: u64 = header.encoded_color_channels + metadata.extra_channels.len;
        const node_limit: usize = @intCast(@min(1 << 22, 1024 + @as(u64, header.width) * header.height * num_channels / 16));
        const tree = try allocator.create(modular.MaTree);
        errdefer allocator.destroy(tree);
        tree.* = try modular.MaTree.read(allocator, br, node_limit);
        global_tree = tree;
    }

    const color_width = header.colorSampleWidth();
    const color_height = header.colorSampleHeight();
    var channels: std.ArrayList(modular.ChannelParams) = .empty;
    defer channels.deinit(allocator);
    if (header.encoding == .modular) {
        if (header.do_ycbcr) return Error.Unsupported;
        for (0..header.encoded_color_channels) |_| {
            try channels.append(allocator, .{ .width = color_width, .height = color_height });
        }
    }
    const color_shift = @ctz(header.upsampling);
    for (header.ec_upsampling, metadata.extra_channels) |ec_upsampling, info| {
        const shift = @ctz(ec_upsampling) + info.dim_shift - color_shift;
        try channels.append(allocator, .{ .width = color_width, .height = color_height, .hshift = shift, .vshift = shift });
    }

    var modular_image = try modular.ModularImage.read(allocator, br, .{
        .group_dim = header.groupDim(),
        .bit_depth = metadata.bit_depth.bitsPerSample(),
        .channels = channels.items,
        .global_tree = global_tree,
    });
    errdefer modular_image.deinit(allocator);
    modular_image.bindTree(global_tree);

    if (channels.items.len > 0) {
        var gmodular = try modular_image.prepareGmodular(allocator);
        defer gmodular.deinit(allocator);
        try gmodular.decode(allocator, br, 0);
    }

    return .{ .image = modular_image, .global_tree = global_tree, .lf_dequant = .{} };
}

/// Decodes every section of a Modular frame.
pub fn decodeModular(self: *const Frame, allocator: std.mem.Allocator, image: *const headers.ImageHeader) Error!ModularFrame {
    const header = &self.header;
    if (header.encoding != .modular) return Error.Unsupported;
    if (header.flags.patches or header.flags.splines or header.flags.noise) return Error.Unsupported;

    const single = self.toc.isSingleSection();
    var all_reader = BitReader.init(if (single) self.section(.all) else &.{});
    var section_reader: BitReader = undefined;

    // LfGlobal.
    var br: *BitReader = &all_reader;
    if (!single) {
        section_reader = BitReader.init(self.section(.lf_global));
        br = &section_reader;
    }
    const lf_dequant = try LfChannelDequant.read(br);
    var result = try readGlobalModular(allocator, br, header, image);
    errdefer result.deinit(allocator);
    result.lf_dequant = lf_dequant;

    const num_lf_groups = header.numLfGroups();
    const num_groups = header.numGroups();
    var shifts_buf: [MAX_DOWNSAMPLING_PASSES + 1]PassShift = undefined;
    const pass_shifts = header.passShifts(&shifts_buf);
    const modular_shifts = try allocator.alloc(modular.PassShift, pass_shifts.len);
    defer allocator.free(modular_shifts);
    for (modular_shifts, pass_shifts) |*m, p| m.* = .{ .last_pass = p.last_pass, .min_shift = p.min_shift, .max_shift = p.max_shift };

    var groups = try result.image.prepareGroups(allocator, modular_shifts, num_lf_groups, num_groups);
    defer groups.deinit(allocator);

    // LfGroups.
    for (groups.lf_groups, 0..) |*group, idx| {
        if (!single) {
            section_reader = BitReader.init(self.section(.{ .lf_group = @intCast(idx) }));
            br = &section_reader;
        }
        try group.decodeGroup(allocator, br, result.global_tree, @intCast(1 + num_lf_groups + idx));
    }

    // HfGlobal is empty for Modular frames. Pass groups follow.
    for (groups.pass_groups, 0..) |pass, pass_idx| {
        for (pass, 0..) |*group, group_idx| {
            if (!single) {
                section_reader = BitReader.init(self.section(.{ .pass_group = .{ .pass = @intCast(pass_idx), .group = @intCast(group_idx) } }));
                br = &section_reader;
            }
            const stream_index: u32 = @intCast(1 + 3 * num_lf_groups + 17 + pass_idx * num_groups + group_idx);
            try group.decodeGroup(allocator, br, result.global_tree, stream_index);
        }
    }

    try result.image.finish(allocator);
    return result;
}
