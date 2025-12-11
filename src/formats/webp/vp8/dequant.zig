//! VP8 dequantization tables and functions
//! RFC 6386 Section 14.1

const std = @import("std");

/// DC quantization table (RFC 6386 Section 14.1)
pub const dc_table = [128]u8{
    4,   5,   6,   7,   8,   9,   10,  10,
    11,  12,  13,  14,  15,  16,  17,  17,
    18,  19,  20,  20,  21,  21,  22,  22,
    23,  23,  24,  25,  25,  26,  27,  28,
    29,  30,  31,  32,  33,  34,  35,  36,
    37,  37,  38,  39,  40,  41,  42,  43,
    44,  45,  46,  46,  47,  48,  49,  50,
    51,  52,  53,  54,  55,  56,  57,  58,
    59,  60,  61,  62,  63,  64,  65,  66,
    67,  68,  69,  70,  71,  72,  73,  74,
    75,  76,  76,  77,  78,  79,  80,  81,
    82,  83,  84,  85,  86,  87,  88,  89,
    91,  93,  95,  96,  98,  100, 101, 102,
    104, 106, 108, 110, 112, 114, 116, 118,
    122, 124, 126, 128, 130, 132, 134, 136,
    138, 140, 143, 145, 148, 151, 154, 157,
};

/// AC quantization table (RFC 6386 Section 14.1)
pub const ac_table = [128]u16{
    4,   5,   6,   7,   8,   9,   10,  11,
    12,  13,  14,  15,  16,  17,  18,  19,
    20,  21,  22,  23,  24,  25,  26,  27,
    28,  29,  30,  31,  32,  33,  34,  35,
    36,  37,  38,  39,  40,  41,  42,  43,
    44,  45,  46,  47,  48,  49,  50,  51,
    52,  53,  54,  55,  56,  57,  58,  60,
    62,  64,  66,  68,  70,  72,  74,  76,
    78,  80,  82,  84,  86,  88,  90,  92,
    94,  96,  98,  100, 102, 104, 106, 108,
    110, 112, 114, 116, 119, 122, 125, 128,
    131, 134, 137, 140, 143, 146, 149, 152,
    155, 158, 161, 164, 167, 170, 173, 177,
    181, 185, 189, 193, 197, 201, 205, 209,
    213, 217, 221, 225, 229, 234, 239, 245,
    249, 254, 259, 264, 269, 274, 279, 284,
};

/// Dequantization matrix for one segment
/// Contains [DC, AC] pairs for Y1, Y2, and UV
pub const QuantMatrix = struct {
    y1: [2]i16, // [DC, AC] for Y (luma AC)
    y2: [2]i16, // [DC, AC] for Y2 (luma DC from WHT)
    uv: [2]i16, // [DC, AC] for UV (chroma)

    /// Clip value to [0, max] range
    fn clip(v: i32, max: i32) u7 {
        if (v < 0) return 0;
        if (v > max) return @intCast(max);
        return @intCast(v);
    }

    /// Build dequantization matrices from quantization parameters
    /// segment_id is used if segmentation is enabled
    pub fn build(
        y_ac_qi: u7,
        y_dc_delta: i8,
        y2_dc_delta: i8,
        y2_ac_delta: i8,
        uv_dc_delta: i8,
        uv_ac_delta: i8,
        segment_quantizer: i8,
        segment_enabled: bool,
        segment_absolute: bool,
    ) QuantMatrix {
        // Calculate base quantizer
        var q = @as(i32, y_ac_qi);
        if (segment_enabled) {
            if (segment_absolute) {
                q = segment_quantizer;
            } else {
                q += segment_quantizer;
            }
        }

        // Y1 matrix (luma AC)
        const y1_dc_q = clip(q + y_dc_delta, 127);
        const y1_ac_q = clip(q, 127);

        // Y2 matrix (luma DC from WHT)
        // Y2 DC is doubled, Y2 AC is multiplied by 155/100 (approximated as *101581 >> 16)
        const y2_dc_q = clip(q + y2_dc_delta, 127);
        const y2_ac_q = clip(q + y2_ac_delta, 127);

        const y2_dc = @as(i16, @intCast(dc_table[y2_dc_q])) * 2;
        var y2_ac = @as(i16, @intCast((@as(i32, ac_table[y2_ac_q]) * 101581) >> 16));
        if (y2_ac < 8) y2_ac = 8;

        // UV matrix (chroma)
        const uv_dc_q = clip(q + uv_dc_delta, 117); // Note: UV DC is clamped at 117
        const uv_ac_q = clip(q + uv_ac_delta, 127);

        return QuantMatrix{
            .y1 = .{
                @intCast(dc_table[y1_dc_q]),
                @intCast(ac_table[y1_ac_q]),
            },
            .y2 = .{ y2_dc, y2_ac },
            .uv = .{
                @intCast(dc_table[uv_dc_q]),
                @intCast(ac_table[uv_ac_q]),
            },
        };
    }

    /// Dequantize a 4x4 block of coefficients
    /// block_type: 0=Y2, 1=Y1, 2=UV, 3=Y1_no_DC
    pub fn dequantize(self: *const QuantMatrix, coeffs: *[16]i16, block_type: u2) void {
        const matrix = switch (block_type) {
            0 => self.y2, // Y2 (WHT)
            1, 3 => self.y1, // Y1 (luma AC)
            2 => self.uv, // UV (chroma)
        };

        // DC coefficient
        coeffs[0] = coeffs[0] *% matrix[0];

        // AC coefficients
        for (1..16) |i| {
            coeffs[i] = coeffs[i] *% matrix[1];
        }
    }
};

test "quantization tables" {
    try std.testing.expectEqual(4, dc_table[0]);
    try std.testing.expectEqual(157, dc_table[127]);
    try std.testing.expectEqual(4, ac_table[0]);
    try std.testing.expectEqual(284, ac_table[127]);
}

test "build quant matrix" {
    const matrix = QuantMatrix.build(26, 0, 0, 0, 0, 0, 0, false, false);
    // Check that the quantization tables are being used correctly
    try std.testing.expectEqual(24, matrix.y1[0]); // dc_table[26] = 24 (0-indexed)
    try std.testing.expectEqual(30, matrix.y1[1]); // ac_table[26] = 30 (0-indexed)
}
