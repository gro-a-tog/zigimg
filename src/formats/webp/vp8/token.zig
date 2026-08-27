//! VP8 coefficient token decoder
//! Based on RFC 6386 Section 13

const std = @import("std");
const Image = @import("../../../Image.zig");
const probs = @import("probs.zig");

/// Zigzag scan order for 4x4 blocks (RFC 6386)
pub const zigzag = [16]u8{
    0, 1,  4,  8,  5, 2,  3,  6,
    9, 12, 13, 10, 7, 11, 14, 15,
};

/// Coefficient to band mapping (RFC 6386 Section 13.1)
/// Maps coefficient index (0-15) to frequency band (0-7)
const coeff_to_band = [17]u8{
    0, 1, 2, 3, 6, 4, 5, 6, 6, 6, 6, 6, 6, 6, 6, 7,
    0, // Extra entry for n+1 when n=15 (for context lookup)
};

/// Probabilities for large coefficient values (Category 3-6)
const cat3_probs = [_]u8{ 173, 148, 140 };
const cat4_probs = [_]u8{ 176, 155, 140, 135 };
const cat5_probs = [_]u8{ 180, 157, 141, 134, 130 };
const cat6_probs = [_]u8{ 254, 254, 243, 230, 196, 177, 153, 140, 133, 130, 129 };

/// Decode a large coefficient value (> 4)
/// Based on RFC 6386 Section 13.2
fn getLargeValue(decoder: anytype, p: *const [11]u8) !i32 {
    var v: i32 = undefined;

    // First level: determine range
    if (!try decoder.readBool(p[3])) {
        if (!try decoder.readBool(p[4])) {
            v = 2;
        } else {
            v = 3 + @as(i32, @intFromBool(try decoder.readBool(p[5])));
        }
    } else {
        if (!try decoder.readBool(p[6])) {
            if (!try decoder.readBool(p[7])) {
                v = 5 + @as(i32, @intFromBool(try decoder.readBool(159)));
            } else {
                v = 7 + 2 * @as(i32, @intFromBool(try decoder.readBool(165)));
                v += @as(i32, @intFromBool(try decoder.readBool(145)));
            }
        } else {
            // Categories 3-6 (larger values)
            const bit1 = try decoder.readBool(p[8]);
            const bit0 = try decoder.readBool(p[9 + @as(usize, @intFromBool(bit1))]);
            const cat = @as(u2, @intFromBool(bit1)) * 2 + @intFromBool(bit0);

            const tab = switch (cat) {
                0 => &cat3_probs,
                1 => &cat4_probs,
                2 => &cat5_probs,
                3 => &cat6_probs,
            };

            v = 0;
            for (tab) |prob| {
                v = (v << 1) + @as(i32, @intFromBool(try decoder.readBool(prob)));
            }
            v += 3 + (@as(i32, 8) << @as(u5, cat));
        }
    }

    return v;
}

/// Decode DCT coefficients for a 4x4 block
/// Returns the number of non-zero coefficients decoded
/// decoder: BoolDecoder for reading bits
/// band_probs: Probability bands for this block type
/// ctx: Initial context (0-2)
/// dequant: Dequantization matrix [DC, AC]
/// first_coeff: Starting coefficient index (0 for DC, 1 for AC-only)
/// out: Output coefficient buffer (16 coefficients in natural order)
pub fn decodeCoeffs(
    decoder: anytype,
    band_probs: []const probs.BandProbs,
    ctx: u2,
    dequant: [2]i16,
    first_coeff: u4,
    out: *[16]i16,
) !u5 {
    var n: u5 = first_coeff;
    var current_ctx: u2 = ctx;
    var p = band_probs[coeff_to_band[n]].probs[current_ctx];

    while (n < 16) : (n += 1) {
        // Check if there are more non-zero coeffs (EOB token)
        if (!try decoder.readBool(p[0])) {
            return n; // End of block, return count of non-zero coeffs
        }

        // Read run of zeros
        while (!try decoder.readBool(p[1])) {
            n += 1;
            if (n == 16) return 16;
            p = band_probs[coeff_to_band[n]].probs[0]; // Context 0 for zero run
        }

        // Decode non-zero coefficient
        const p_ctx = band_probs[coeff_to_band[n + 1]].probs;
        var v: i32 = undefined;

        if (!try decoder.readBool(p[2])) {
            // Small value: 1
            v = 1;
            current_ctx = 1;
        } else {
            // Large value: 2+
            v = try getLargeValue(decoder, &p);
            current_ctx = 2;
        }

        // Get sign
        const sign = try decoder.readBool(128);
        if (sign) {
            v = -v;
        }

        // Dequantize and store in zigzag order
        const dq = dequant[if (n > 0) 1 else 0];
        out[zigzag[n]] = @intCast(v * dq);

        // Update probabilities for next coefficient
        if (n < 15) {
            p = p_ctx[current_ctx];
        }
    }

    return 16;
}

test "zigzag order" {
    try std.testing.expectEqual(0, zigzag[0]);
    try std.testing.expectEqual(1, zigzag[1]);
    try std.testing.expectEqual(4, zigzag[2]);
    try std.testing.expectEqual(15, zigzag[15]);
}
