//! WebP format type definitions
//! Based on: https://developers.google.com/speed/webp/docs/riff_container

const std = @import("std");

// Magic constants
pub const RIFF_MAGIC = "RIFF";
pub const WEBP_MAGIC = "WEBP";
pub const VP8L_SIGNATURE: u8 = 0x2F;

/// Chunk FourCCs (as little-endian u32 for direct comparison)
pub const ChunkType = enum(u32) {
    VP8 = fourcc("VP8 "),
    VP8L = fourcc("VP8L"),
    VP8X = fourcc("VP8X"),
    ANIM = fourcc("ANIM"),
    ANMF = fourcc("ANMF"),
    ALPH = fourcc("ALPH"),
    ICCP = fourcc("ICCP"),
    EXIF = fourcc("EXIF"),
    XMP = fourcc("XMP "),
    _,

    pub fn fromU32(value: u32) ChunkType {
        return @fromBackingInt(@intCast(value));
    }
};

/// Convert a 4-byte string to little-endian u32 for chunk comparison
pub fn fourcc(comptime s: *const [4]u8) u32 {
    return std.mem.readInt(u32, s, .little);
}

/// RIFF file header (12 bytes)
pub const RiffHeader = extern struct {
    magic: [4]u8 align(1),
    file_size: u32 align(1),
    webp_magic: [4]u8 align(1),

    pub fn validate(self: *const RiffHeader) bool {
        return std.mem.eql(u8, &self.magic, RIFF_MAGIC) and
            std.mem.eql(u8, &self.webp_magic, WEBP_MAGIC);
    }
};

/// Generic chunk header (8 bytes)
pub const ChunkHeader = extern struct {
    fourcc: u32 align(1),
    size: u32 align(1),

    /// Get chunk type enum
    pub fn chunkType(self: *const ChunkHeader) ChunkType {
        return ChunkType.fromU32(self.fourcc);
    }

    /// Get padded size (chunks are padded to even byte boundaries)
    pub fn paddedSize(self: *const ChunkHeader) u32 {
        return self.size + (self.size & 1);
    }
};

/// VP8X extended file format flags
pub const VP8XFlags = packed struct(u8) {
    reserved1: u1 = 0,
    animation: bool = false,
    xmp: bool = false,
    exif: bool = false,
    alpha: bool = false,
    icc: bool = false,
    reserved2: u2 = 0,
};

/// VP8X header (10 bytes payload)
/// Canvas dimensions are stored as (value - 1), so actual = stored + 1
pub const VP8XHeader = extern struct {
    flags: VP8XFlags align(1),
    reserved: [3]u8 align(1),
    // Canvas width/height stored as 24-bit little-endian (value - 1)
    canvas_width_minus_one_lo: u16 align(1),
    canvas_width_minus_one_hi: u8 align(1),
    canvas_height_minus_one_lo: u16 align(1),
    canvas_height_minus_one_hi: u8 align(1),

    pub fn canvasWidth(self: *const VP8XHeader) u32 {
        return @as(u32, self.canvas_width_minus_one_lo) |
            (@as(u32, self.canvas_width_minus_one_hi) << 16) + 1;
    }

    pub fn canvasHeight(self: *const VP8XHeader) u32 {
        return @as(u32, self.canvas_height_minus_one_lo) |
            (@as(u32, self.canvas_height_minus_one_hi) << 16) + 1;
    }
};

/// BGRA color struct
pub const BgraColor = struct {
    b: u8,
    g: u8,
    r: u8,
    a: u8,
};

/// ANIM chunk header (6 bytes)
pub const AnimHeader = extern struct {
    background_color: u32 align(1), // BGRA format
    loop_count: u16 align(1), // 0 = infinite

    pub fn bgColor(self: *const AnimHeader) BgraColor {
        return .{
            .b = @truncate(self.background_color),
            .g = @truncate(self.background_color >> 8),
            .r = @truncate(self.background_color >> 16),
            .a = @truncate(self.background_color >> 24),
        };
    }
};

/// ANMF frame flags
pub const FrameFlags = packed struct(u8) {
    reserved: u6 = 0,
    blending: bool = false, // false = alpha-blend, true = do not blend (replace)
    disposal: bool = false, // false = do not dispose, true = dispose to background
};

/// ANMF frame header (16 bytes)
/// Frame position is stored as value * 2
/// Frame dimensions are stored as (value - 1)
pub const FrameHeader = extern struct {
    // Frame X position (actual = stored * 2)
    frame_x_lo: u16 align(1),
    frame_x_hi: u8 align(1),
    // Frame Y position (actual = stored * 2)
    frame_y_lo: u16 align(1),
    frame_y_hi: u8 align(1),
    // Frame width (actual = stored + 1)
    frame_width_minus_one_lo: u16 align(1),
    frame_width_minus_one_hi: u8 align(1),
    // Frame height (actual = stored + 1)
    frame_height_minus_one_lo: u16 align(1),
    frame_height_minus_one_hi: u8 align(1),
    // Duration in milliseconds
    duration_lo: u16 align(1),
    duration_hi: u8 align(1),
    flags: FrameFlags align(1),

    pub fn frameX(self: *const FrameHeader) u32 {
        const stored = @as(u32, self.frame_x_lo) | (@as(u32, self.frame_x_hi) << 16);
        return stored * 2;
    }

    pub fn frameY(self: *const FrameHeader) u32 {
        const stored = @as(u32, self.frame_y_lo) | (@as(u32, self.frame_y_hi) << 16);
        return stored * 2;
    }

    pub fn frameWidth(self: *const FrameHeader) u32 {
        return @as(u32, self.frame_width_minus_one_lo) |
            (@as(u32, self.frame_width_minus_one_hi) << 16) + 1;
    }

    pub fn frameHeight(self: *const FrameHeader) u32 {
        return @as(u32, self.frame_height_minus_one_lo) |
            (@as(u32, self.frame_height_minus_one_hi) << 16) + 1;
    }

    pub fn duration(self: *const FrameHeader) u32 {
        return @as(u32, self.duration_lo) | (@as(u32, self.duration_hi) << 16);
    }
};

/// ALPH chunk flags (1 byte)
pub const AlphaFlags = packed struct(u8) {
    compression: u2 = 0, // 0 = no compression, 1 = WebP lossless
    filtering: u2 = 0, // 0 = none, 1 = horizontal, 2 = vertical, 3 = gradient
    preprocessing: u2 = 0, // 0 = no preprocessing, 1 = level reduction
    reserved: u2 = 0,
};

/// Alpha filtering methods
pub const AlphaFilter = enum(u2) {
    none = 0,
    horizontal = 1,
    vertical = 2,
    gradient = 3,
};

/// Alpha compression methods
pub const AlphaCompression = enum(u2) {
    uncompressed = 0,
    lossless = 1,
    _,
};

/// VP8 frame header (simple lossy format)
/// First 3 bytes contain frame tag
pub const VP8FrameTag = packed struct(u24) {
    frame_type: u1, // 0 = keyframe, 1 = interframe
    version: u3,
    show_frame: u1,
    partition0_size: u19, // size of first data partition

    pub fn isKeyframe(self: VP8FrameTag) bool {
        return self.frame_type == 0;
    }
};

/// VP8 keyframe header (after frame tag, 7 bytes for keyframes)
pub const VP8KeyframeHeader = extern struct {
    start_code: [3]u8 align(1), // Should be 0x9D 0x01 0x2A
    width_and_scale: u16 align(1), // bits 0-13: width, 14-15: horizontal scale
    height_and_scale: u16 align(1), // bits 0-13: height, 14-15: vertical scale

    pub const START_CODE = [3]u8{ 0x9D, 0x01, 0x2A };

    pub fn validate(self: *const VP8KeyframeHeader) bool {
        return std.mem.eql(u8, &self.start_code, &START_CODE);
    }

    pub fn width(self: *const VP8KeyframeHeader) u16 {
        return self.width_and_scale & 0x3FFF;
    }

    pub fn height(self: *const VP8KeyframeHeader) u16 {
        return self.height_and_scale & 0x3FFF;
    }

    pub fn horizontalScale(self: *const VP8KeyframeHeader) u2 {
        return @truncate(self.width_and_scale >> 14);
    }

    pub fn verticalScale(self: *const VP8KeyframeHeader) u2 {
        return @truncate(self.height_and_scale >> 14);
    }
};

/// VP8L image header (after signature byte)
pub const VP8LHeader = packed struct(u32) {
    width_minus_one: u14, // actual width = stored + 1
    height_minus_one: u14, // actual height = stored + 1
    alpha_is_used: u1,
    version: u3, // must be 0

    pub fn width(self: VP8LHeader) u32 {
        return @as(u32, self.width_minus_one) + 1;
    }

    pub fn height(self: VP8LHeader) u32 {
        return @as(u32, self.height_minus_one) + 1;
    }

    pub fn hasAlpha(self: VP8LHeader) bool {
        return self.alpha_is_used == 1;
    }

    pub fn isValid(self: VP8LHeader) bool {
        return self.version == 0;
    }
};

// Compile-time size assertions
comptime {
    std.debug.assert(@sizeOf(RiffHeader) == 12);
    std.debug.assert(@sizeOf(ChunkHeader) == 8);
    std.debug.assert(@sizeOf(VP8XHeader) == 10);
    std.debug.assert(@sizeOf(AnimHeader) == 6);
    std.debug.assert(@sizeOf(FrameHeader) == 16);
    std.debug.assert(@sizeOf(VP8KeyframeHeader) == 7);
}

test "fourcc conversion" {
    try std.testing.expectEqual(@as(u32, 0x20385056), fourcc("VP8 "));
    try std.testing.expectEqual(@as(u32, 0x4C385056), fourcc("VP8L"));
    try std.testing.expectEqual(@as(u32, 0x58385056), fourcc("VP8X"));
}

test "chunk type from fourcc" {
    try std.testing.expectEqual(ChunkType.VP8, ChunkType.fromU32(fourcc("VP8 ")));
    try std.testing.expectEqual(ChunkType.VP8L, ChunkType.fromU32(fourcc("VP8L")));
    try std.testing.expectEqual(ChunkType.VP8X, ChunkType.fromU32(fourcc("VP8X")));
}
