//! JPEG XL image header: size, metadata, colour encoding and animation
//! information (ISO/IEC 18181-1, clause B and Annex B).
//!
//! Field layouts follow the specification; the structure mirrors jxl-oxide
//! (crates/jxl-image).

const std = @import("std");
const Image = @import("../../Image.zig");
const bit_reader = @import("bit_reader.zig");
const tables = @import("tables.zig");

const BitReader = bit_reader.BitReader;
const U32 = bit_reader.U32;

pub const Error = Image.ReadError;

/// 0xFF0A, read LSB-first as a 16-bit value.
pub const CODESTREAM_SIGNATURE: u16 = 0x0aff;
/// Limit of the specification's highest level.
pub const MAX_EXTRA_CHANNELS = 256;
pub const MAX_NAME_LENGTH = 48 + 1023;

pub const SizeHeader = struct {
    width: u32,
    height: u32,

    pub fn read(br: *BitReader) Error!SizeHeader {
        const div8 = try br.readBool();
        const height: u32 = if (div8)
            8 * (1 + try br.readBits(5))
        else
            try br.readU32(.{ U32.bitsOffset(1, 9), U32.bitsOffset(1, 13), U32.bitsOffset(1, 18), U32.bitsOffset(1, 30) });
        const ratio = try br.readBits(3);
        const width: u32 = if (ratio != 0)
            try widthFromRatio(ratio, height)
        else if (div8)
            8 * (1 + try br.readBits(5))
        else
            try br.readU32(.{ U32.bitsOffset(1, 9), U32.bitsOffset(1, 13), U32.bitsOffset(1, 18), U32.bitsOffset(1, 30) });
        if (width == 0 or height == 0) return Error.InvalidData;
        return .{ .width = width, .height = height };
    }
};

pub const PreviewHeader = struct {
    width: u32,
    height: u32,

    pub fn read(br: *BitReader) Error!PreviewHeader {
        const div8 = try br.readBool();
        const height: u32 = if (div8)
            8 * try br.readU32(.{ U32.constant(16), U32.constant(32), U32.bitsOffset(1, 5), U32.bitsOffset(33, 9) })
        else
            try br.readU32(.{ U32.bitsOffset(1, 6), U32.bitsOffset(65, 8), U32.bitsOffset(321, 10), U32.bitsOffset(1345, 12) });
        const ratio = try br.readBits(3);
        const width: u32 = if (ratio != 0)
            try widthFromRatio(ratio, height)
        else if (div8)
            8 * try br.readU32(.{ U32.constant(16), U32.constant(32), U32.bitsOffset(1, 5), U32.bitsOffset(33, 9) })
        else
            try br.readU32(.{ U32.bitsOffset(1, 6), U32.bitsOffset(65, 8), U32.bitsOffset(321, 10), U32.bitsOffset(1345, 12) });
        if (width == 0 or height == 0) return Error.InvalidData;
        return .{ .width = width, .height = height };
    }
};

fn widthFromRatio(ratio: u32, height: u32) Error!u32 {
    const h: u64 = height;
    const width: u64 = switch (ratio) {
        1 => h,
        2 => h * 12 / 10,
        3 => h * 4 / 3,
        4 => h * 3 / 2,
        5 => h * 16 / 9,
        6 => h * 5 / 4,
        7 => h * 2,
        else => return Error.InvalidData,
    };
    return std.math.cast(u32, width) orelse Error.InvalidData;
}

/// Ticks per second are `tps_numerator / tps_denominator`.
pub const AnimationHeader = struct {
    tps_numerator: u32,
    tps_denominator: u32,
    /// 0 means the animation loops forever.
    num_loops: u32,
    have_timecodes: bool,

    pub fn read(br: *BitReader) Error!AnimationHeader {
        const header = AnimationHeader{
            .tps_numerator = try br.readU32(.{ U32.constant(100), U32.constant(1000), U32.bitsOffset(1, 10), U32.bitsOffset(1, 30) }),
            .tps_denominator = try br.readU32(.{ U32.constant(1), U32.constant(1001), U32.bitsOffset(1, 8), U32.bitsOffset(1, 10) }),
            .num_loops = try br.readU32(.{ U32.constant(0), U32.bitsOffset(0, 3), U32.bitsOffset(0, 16), U32.bitsOffset(0, 32) }),
            .have_timecodes = try br.readBool(),
        };
        if (header.tps_numerator == 0 or header.tps_denominator == 0) return Error.InvalidData;
        return header;
    }
};

pub const BitDepth = union(enum) {
    /// Integer samples with `bits_per_sample` bits, 0 to (1 << bits) - 1 maps to 0.0 to 1.0.
    integer: u32,
    /// Bit patterns of floating point samples with a sign bit, `exp_bits`
    /// exponent bits and the remaining mantissa bits.
    float: struct {
        bits_per_sample: u32,
        exp_bits: u32,
    },

    pub const default = BitDepth{ .integer = 8 };

    pub fn read(br: *BitReader) Error!BitDepth {
        const float_sample = try br.readBool();
        if (float_sample) {
            const bits_per_sample = try br.readU32(.{ U32.constant(32), U32.constant(16), U32.constant(24), U32.bitsOffset(1, 6) });
            const exp_bits = 1 + try br.readBits(4);
            if (exp_bits < 2 or exp_bits > 8) return Error.InvalidData;
            const mantissa_bits = bits_per_sample -% (exp_bits + 1);
            if (mantissa_bits < 2 or mantissa_bits > 23) return Error.InvalidData;
            return .{ .float = .{ .bits_per_sample = bits_per_sample, .exp_bits = exp_bits } };
        }
        const bits_per_sample = try br.readU32(.{ U32.constant(8), U32.constant(10), U32.constant(12), U32.bitsOffset(1, 6) });
        if (bits_per_sample > 31) return Error.InvalidData;
        return .{ .integer = bits_per_sample };
    }

    pub fn bitsPerSample(self: BitDepth) u32 {
        return switch (self) {
            .integer => |bits| bits,
            .float => |f| f.bits_per_sample,
        };
    }

    pub fn isFloat(self: BitDepth) bool {
        return self == .float;
    }
};

pub const ExtraChannelType = union(enum) {
    alpha: struct {
        /// Colour samples are premultiplied by this alpha channel.
        premultiplied: bool,
    },
    depth,
    spot_color: struct {
        red: f32,
        green: f32,
        blue: f32,
        solidity: f32,
    },
    selection_mask,
    black,
    cfa: struct {
        cfa_channel: u32,
    },
    thermal,
    non_optional,
    optional,

    const Raw = enum(u8) {
        alpha = 0,
        depth = 1,
        spot_color = 2,
        selection_mask = 3,
        black = 4,
        cfa = 5,
        thermal = 6,
        non_optional = 15,
        optional = 16,
    };
};

pub const ExtraChannelInfo = struct {
    type: ExtraChannelType = .{ .alpha = .{ .premultiplied = false } },
    bit_depth: BitDepth = BitDepth.default,
    dim_shift: u32 = 0,
    /// Owned by the image header.
    name: []const u8 = "",

    pub fn read(allocator: std.mem.Allocator, br: *BitReader) Error!ExtraChannelInfo {
        const default_alpha = try br.readBool();
        if (default_alpha) return .{};

        const raw_type = try br.readEnum(ExtraChannelType.Raw);
        var info = ExtraChannelInfo{
            .bit_depth = try BitDepth.read(br),
            .dim_shift = try br.readU32(.{ U32.constant(0), U32.constant(3), U32.constant(4), U32.bitsOffset(1, 3) }),
            .name = try readName(allocator, br),
        };
        errdefer allocator.free(info.name);

        info.type = switch (raw_type) {
            .alpha => .{ .alpha = .{ .premultiplied = try br.readBool() } },
            .depth => .depth,
            .spot_color => .{ .spot_color = .{
                .red = try br.readF16(),
                .green = try br.readF16(),
                .blue = try br.readF16(),
                .solidity = try br.readF16(),
            } },
            .selection_mask => .selection_mask,
            .black => .black,
            .cfa => .{ .cfa = .{ .cfa_channel = try br.readU32(.{ U32.constant(1), U32.bitsOffset(0, 2), U32.bitsOffset(3, 4), U32.bitsOffset(19, 8) }) } },
            .thermal => .thermal,
            .non_optional => .non_optional,
            .optional => .optional,
        };
        return info;
    }

    pub fn isAlpha(self: ExtraChannelInfo) bool {
        return self.type == .alpha;
    }
};

/// Reads a Name field: a length followed by that many UTF-8 bytes.
fn readName(allocator: std.mem.Allocator, br: *BitReader) Error![]const u8 {
    const len = try br.readU32(.{ U32.constant(0), U32.bitsOffset(0, 4), U32.bitsOffset(16, 5), U32.bitsOffset(48, 10) });
    const name = try allocator.alloc(u8, len);
    errdefer allocator.free(name);
    for (name) |*byte| byte.* = @intCast(try br.readBits(8));
    if (!std.unicode.utf8ValidateSlice(name)) return Error.InvalidData;
    return name;
}

pub const ColorSpace = enum(u8) {
    /// Tristimulus RGB. CMYK images are RGB with a `black` extra channel and an ICC profile.
    rgb = 0,
    gray = 1,
    xyb = 2,
    unknown = 3,
};

/// xy chromaticity coordinates scaled by 1e6.
pub const CustomXy = struct {
    x: i32,
    y: i32,

    pub fn read(br: *BitReader) Error!CustomXy {
        const spec = comptime [4]U32{ U32.bitsOffset(0, 19), U32.bitsOffset(524288, 19), U32.bitsOffset(1048576, 20), U32.bitsOffset(2097152, 21) };
        return .{
            .x = bit_reader.unpackSigned(try br.readU32(spec)),
            .y = bit_reader.unpackSigned(try br.readU32(spec)),
        };
    }

    pub fn asFloat(self: CustomXy) [2]f32 {
        return .{ @as(f32, @floatFromInt(self.x)) / 1e6, @as(f32, @floatFromInt(self.y)) / 1e6 };
    }
};

pub const WhitePoint = union(enum) {
    d65,
    custom: CustomXy,
    e,
    dci,

    const Raw = enum(u8) { d65 = 1, custom = 2, e = 10, dci = 11 };

    pub fn read(br: *BitReader) Error!WhitePoint {
        return switch (try br.readEnum(Raw)) {
            .d65 => .d65,
            .custom => .{ .custom = try CustomXy.read(br) },
            .e => .e,
            .dci => .dci,
        };
    }
};

pub const Primaries = union(enum) {
    /// sRGB / BT.709 primaries.
    srgb,
    custom: struct {
        red: CustomXy,
        green: CustomXy,
        blue: CustomXy,
    },
    /// BT.2100 / BT.2020 primaries.
    bt2100,
    p3,

    const Raw = enum(u8) { srgb = 1, custom = 2, bt2100 = 9, p3 = 11 };

    pub fn read(br: *BitReader) Error!Primaries {
        return switch (try br.readEnum(Raw)) {
            .srgb => .srgb,
            .custom => .{ .custom = .{
                .red = try CustomXy.read(br),
                .green = try CustomXy.read(br),
                .blue = try CustomXy.read(br),
            } },
            .bt2100 => .bt2100,
            .p3 => .p3,
        };
    }
};

pub const TransferFunction = union(enum) {
    /// Pure power law: `linear = pow(encoded, 1 / gamma)`, gamma scaled by 1e7.
    gamma: u32,
    bt709,
    unknown,
    linear,
    srgb,
    pq,
    /// DCI, a pure gamma of 2.6.
    dci,
    hlg,

    const Raw = enum(u8) { bt709 = 1, unknown = 2, linear = 8, srgb = 13, pq = 16, dci = 17, hlg = 18 };

    pub fn read(br: *BitReader) Error!TransferFunction {
        const have_gamma = try br.readBool();
        if (have_gamma) {
            const gamma = try br.readBits(24);
            if (gamma == 0 or gamma > 10_000_000) return Error.InvalidData;
            return .{ .gamma = gamma };
        }
        return switch (try br.readEnum(Raw)) {
            .bt709 => .bt709,
            .unknown => .unknown,
            .linear => .linear,
            .srgb => .srgb,
            .pq => .pq,
            .dci => .dci,
            .hlg => .hlg,
        };
    }

    pub fn isHdr(self: TransferFunction) bool {
        return self == .pq or self == .hlg;
    }
};

pub const RenderingIntent = enum(u8) {
    perceptual = 0,
    relative = 1,
    saturation = 2,
    absolute = 3,
};

pub const ColorEncoding = struct {
    /// The colour space is described by an ICC profile embedded in the
    /// codestream; only `color_space` is meaningful then.
    want_icc: bool = false,
    color_space: ColorSpace = .rgb,
    white_point: WhitePoint = .d65,
    primaries: Primaries = .srgb,
    transfer_function: TransferFunction = .srgb,
    rendering_intent: RenderingIntent = .relative,

    pub fn read(br: *BitReader) Error!ColorEncoding {
        const all_default = try br.readBool();
        if (all_default) return .{};

        var encoding = ColorEncoding{
            .want_icc = try br.readBool(),
            .color_space = try br.readEnum(ColorSpace),
        };
        if (encoding.want_icc) return encoding;

        if (encoding.color_space != .xyb) {
            encoding.white_point = try WhitePoint.read(br);
        }
        if (encoding.color_space != .xyb and encoding.color_space != .gray) {
            encoding.primaries = try Primaries.read(br);
        }
        encoding.transfer_function = try TransferFunction.read(br);
        encoding.rendering_intent = try br.readEnum(RenderingIntent);
        return encoding;
    }

    pub fn isSrgb(self: ColorEncoding) bool {
        return !self.want_icc and self.color_space == .rgb and self.white_point == .d65 and
            self.primaries == .srgb and self.transfer_function == .srgb;
    }

    pub fn isGray(self: ColorEncoding) bool {
        return self.color_space == .gray;
    }
};

pub const ToneMapping = struct {
    intensity_target: f32 = 255.0,
    min_nits: f32 = 0.0,
    relative_to_max_display: bool = false,
    linear_below: f32 = 0.0,

    pub fn read(br: *BitReader) Error!ToneMapping {
        const all_default = try br.readBool();
        if (all_default) return .{};
        const tone_mapping = ToneMapping{
            .intensity_target = try br.readF16(),
            .min_nits = try br.readF16(),
            .relative_to_max_display = try br.readBool(),
            .linear_below = try br.readF16(),
        };
        if (tone_mapping.intensity_target <= 0.0) return Error.InvalidData;
        if (tone_mapping.min_nits < 0.0 or tone_mapping.min_nits > tone_mapping.intensity_target) return Error.InvalidData;
        if (tone_mapping.linear_below < 0.0 or (tone_mapping.relative_to_max_display and tone_mapping.linear_below > 1.0)) return Error.InvalidData;
        return tone_mapping;
    }
};

pub const OpsinInverseMatrix = struct {
    inv_mat: [3][3]f32 = .{
        .{ 11.031566901960783, -9.866943921568629, -0.16462299647058826 },
        .{ -3.254147380392157, 4.418770392156863, -0.16462299647058826 },
        .{ -3.6588512862745097, 2.7129230470588235, 1.9459282392156863 },
    },
    opsin_bias: [3]f32 = @splat(-0.0037930732552754493),
    quant_bias: [3]f32 = .{
        1.0 - 0.05465007330715401,
        1.0 - 0.07005449891748593,
        1.0 - 0.049935103337343655,
    },
    quant_bias_numerator: f32 = 0.145,

    pub fn read(br: *BitReader) Error!OpsinInverseMatrix {
        const all_default = try br.readBool();
        if (all_default) return .{};
        var matrix: OpsinInverseMatrix = undefined;
        for (&matrix.inv_mat) |*row| {
            for (row) |*value| value.* = try br.readF16();
        }
        for (&matrix.opsin_bias) |*value| value.* = try br.readF16();
        for (&matrix.quant_bias) |*value| value.* = try br.readF16();
        matrix.quant_bias_numerator = try br.readF16();
        return matrix;
    }
};

/// Extensions: a bit set of unknown extensions, each followed by its
/// payload length. The payloads are skipped.
pub fn skipExtensions(br: *BitReader) Error!void {
    const extension_bits = try br.readU64();
    var total_bits: u64 = 0;
    var bits = extension_bits;
    while (bits != 0) : (bits >>= 1) {
        if (bits & 1 != 0) {
            total_bits = std.math.add(u64, total_bits, try br.readU64()) catch return Error.InvalidData;
        }
    }
    const to_skip = std.math.cast(usize, total_bits) orelse return Error.InvalidData;
    try br.skipBits(to_skip);
}

pub const ImageMetadata = struct {
    /// EXIF orientation, 1 to 8.
    orientation: u8 = 1,
    intrinsic_size: ?SizeHeader = null,
    preview: ?PreviewHeader = null,
    animation: ?AnimationHeader = null,
    bit_depth: BitDepth = BitDepth.default,
    modular_16bit_buffers: bool = true,
    /// Owned by the metadata.
    extra_channels: []ExtraChannelInfo = &.{},
    xyb_encoded: bool = true,
    /// For XYB images this is the suggested colour encoding of the output;
    /// otherwise it describes the decoded samples.
    color_encoding: ColorEncoding = .{},
    tone_mapping: ToneMapping = .{},
    opsin_inverse_matrix: OpsinInverseMatrix = .{},
    up2_weights: [15]f32 = tables.default_up2_weights,
    up4_weights: [55]f32 = tables.default_up4_weights,
    up8_weights: [210]f32 = tables.default_up8_weights,

    pub fn read(allocator: std.mem.Allocator, br: *BitReader) Error!ImageMetadata {
        var metadata = ImageMetadata{};
        errdefer metadata.deinit(allocator);

        const all_default = try br.readBool();
        if (!all_default) {
            const extra_fields = try br.readBool();
            if (extra_fields) {
                metadata.orientation = @intCast(1 + try br.readBits(3));
                if (try br.readBool()) metadata.intrinsic_size = try SizeHeader.read(br);
                if (try br.readBool()) metadata.preview = try PreviewHeader.read(br);
                if (try br.readBool()) metadata.animation = try AnimationHeader.read(br);
            }
            metadata.bit_depth = try BitDepth.read(br);
            metadata.modular_16bit_buffers = try br.readBool();

            const num_extra = try br.readU32(.{ U32.constant(0), U32.constant(1), U32.bitsOffset(2, 4), U32.bitsOffset(1, 12) });
            if (num_extra > MAX_EXTRA_CHANNELS) return Error.InvalidData;
            const extra_channels = try allocator.alloc(ExtraChannelInfo, num_extra);
            // Make partially filled arrays safe to free.
            @memset(extra_channels, .{});
            metadata.extra_channels = extra_channels;
            for (extra_channels) |*info| info.* = try ExtraChannelInfo.read(allocator, br);

            metadata.xyb_encoded = try br.readBool();
            metadata.color_encoding = try ColorEncoding.read(br);
            if (extra_fields) metadata.tone_mapping = try ToneMapping.read(br);
            try skipExtensions(br);
        }

        const default_m = try br.readBool();
        if (!default_m) {
            if (metadata.xyb_encoded) metadata.opsin_inverse_matrix = try OpsinInverseMatrix.read(br);
            const cw_mask = try br.readBits(3);
            if (cw_mask & 1 != 0) {
                for (&metadata.up2_weights) |*weight| weight.* = try br.readF16();
            }
            if (cw_mask & 2 != 0) {
                for (&metadata.up4_weights) |*weight| weight.* = try br.readF16();
            }
            if (cw_mask & 4 != 0) {
                for (&metadata.up8_weights) |*weight| weight.* = try br.readF16();
            }
        }
        return metadata;
    }

    pub fn deinit(self: *ImageMetadata, allocator: std.mem.Allocator) void {
        for (self.extra_channels) |info| allocator.free(info.name);
        allocator.free(self.extra_channels);
        self.* = .{};
    }

    /// Index of the first alpha channel among the extra channels.
    pub fn alphaChannel(self: ImageMetadata) ?usize {
        for (self.extra_channels, 0..) |info, i| {
            if (info.isAlpha()) return i;
        }
        return null;
    }

    pub fn isGrayscale(self: ImageMetadata) bool {
        return self.color_encoding.color_space == .gray;
    }

    /// Number of colour channels of the decoded image (1 or 3).
    pub fn colorChannels(self: ImageMetadata) usize {
        return if (self.isGrayscale()) 1 else 3;
    }

    /// Dimensions after the orientation has been applied.
    pub fn orientedSize(self: ImageMetadata, width: u32, height: u32) [2]u32 {
        return if (self.orientation >= 5) .{ height, width } else .{ width, height };
    }
};

pub const ImageHeader = struct {
    size: SizeHeader,
    metadata: ImageMetadata,

    pub fn read(allocator: std.mem.Allocator, br: *BitReader) Error!ImageHeader {
        if (try br.readBits(16) != CODESTREAM_SIGNATURE) return Error.InvalidData;
        const size = try SizeHeader.read(br);
        const metadata = try ImageMetadata.read(allocator, br);
        return .{ .size = size, .metadata = metadata };
    }

    pub fn deinit(self: *ImageHeader, allocator: std.mem.Allocator) void {
        self.metadata.deinit(allocator);
    }
};

test "size header with ratio" {
    // div8 = 0, height selector 0 (9 bits): 1 + 99 = 100, ratio = 3 (4:3)
    var bits: u32 = 0;
    bits |= 0 << 0; // div8
    bits |= 0 << 1; // selector
    bits |= 99 << 3; // height - 1
    bits |= 3 << 12; // ratio
    const bytes = std.mem.toBytes(std.mem.nativeToLittle(u32, bits));
    var br = BitReader.init(&bytes);
    const size = try SizeHeader.read(&br);
    try std.testing.expectEqual(@as(u32, 100), size.height);
    try std.testing.expectEqual(@as(u32, 133), size.width);
}

test "all-default image header" {
    // signature, div8 = 1, h_div8 = 3 (32), ratio = 1, all_default = 1, default_m = 1
    var bits: u64 = 0xaff;
    bits |= 1 << 16; // div8
    bits |= 3 << 17; // h_div8 - 1
    bits |= 1 << 22; // ratio
    bits |= 1 << 25; // all_default
    bits |= 1 << 26; // default_m
    const bytes = std.mem.toBytes(std.mem.nativeToLittle(u64, bits));
    var br = BitReader.init(&bytes);
    var header = try ImageHeader.read(std.testing.allocator, &br);
    defer header.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(u32, 32), header.size.width);
    try std.testing.expectEqual(@as(u32, 32), header.size.height);
    try std.testing.expectEqual(@as(usize, 27), br.bitPosition());
    try std.testing.expect(header.metadata.xyb_encoded);
    try std.testing.expect(header.metadata.color_encoding.isSrgb());
    try std.testing.expectEqual(@as(u32, 8), header.metadata.bit_depth.bitsPerSample());
    try std.testing.expectEqual(@as(?usize, null), header.metadata.alphaChannel());
}
