//! Compressed ICC profiles (ISO/IEC 18181-1, Annex F). The profile bytes
//! are entropy coded with a context depending on the previous two bytes,
//! and the decoded stream is a command list that rebuilds the profile from
//! predicted header bytes, a compact tag table and shuffled data.
//!
//! Port of jxl-oxide (crates/jxl-color/src/icc/decode.rs).

const std = @import("std");
const Image = @import("../../Image.zig");
const bit_reader = @import("bit_reader.zig");
const entropy = @import("entropy.zig");

const BitReader = bit_reader.BitReader;

const MAX_ICC_SIZE = 1 << 28;
const NUM_ICC_CONTEXTS = 41;

/// Reads the encoded ICC stream from the codestream and decodes it into a
/// complete ICC profile.
pub fn readProfile(allocator: std.mem.Allocator, br: *BitReader) ![]u8 {
    const encoded = try readEncoded(allocator, br);
    defer allocator.free(encoded);
    return decodeStream(allocator, encoded);
}

/// Reads the entropy coded bytes of the ICC stream.
pub fn readEncoded(allocator: std.mem.Allocator, br: *BitReader) ![]u8 {
    const enc_size = try br.readU64();
    if (enc_size > MAX_ICC_SIZE) return error.InvalidData;

    var histograms = try entropy.Histograms.read(allocator, br, NUM_ICC_CONTEXTS);
    defer histograms.deinit();
    var reader = entropy.SymbolReader.init(&histograms);
    defer reader.deinit(allocator);
    try reader.begin(br);

    const encoded = try allocator.alloc(u8, @intCast(enc_size));
    errdefer allocator.free(encoded);
    var b1: u8 = 0;
    var b2: u8 = 0;
    for (encoded, 0..) |*byte, idx| {
        const sym = try reader.read(allocator, br, context(idx, b1, b2));
        if (sym >= 256) return error.InvalidData;
        byte.* = @intCast(sym);
        b2 = b1;
        b1 = byte.*;

        // Early validation once the sizes are known.
        if (idx == 17 or (idx + 1 == encoded.len and idx < 17)) {
            var cursor = Cursor{ .data = encoded[0 .. idx + 1] };
            const output_size = try cursor.varint();
            const commands_size = try cursor.varint();
            if (cursor.pos + commands_size > enc_size) return error.InvalidData;
            if (output_size > MAX_ICC_SIZE) return error.InvalidData;
            if (output_size + 65536 < enc_size) return error.InvalidData;
        }
    }
    try reader.finalize();
    return encoded;
}

fn context(idx: usize, b1: u8, b2: u8) u32 {
    if (idx <= 128) return 0;
    const p1: u32 = switch (b1) {
        'a'...'z', 'A'...'Z' => 0,
        '0'...'9', '.', ',' => 1,
        0...1 => 2 + @as(u32, b1),
        2...15 => 4,
        241...254 => 5,
        255 => 6,
        else => 7,
    };
    const p2: u32 = switch (b2) {
        'a'...'z', 'A'...'Z' => 0,
        '0'...'9', '.', ',' => 1,
        0...15 => 2,
        241...255 => 3,
        else => 4,
    };
    return 1 + p1 + 8 * p2;
}

const Cursor = struct {
    data: []const u8,
    pos: usize = 0,

    fn byte(self: *Cursor) ?u8 {
        if (self.pos >= self.data.len) return null;
        const b = self.data[self.pos];
        self.pos += 1;
        return b;
    }

    fn varint(self: *Cursor) !u64 {
        var value: u64 = 0;
        var shift: u6 = 0;
        while (shift < 63) : (shift += 7) {
            const b = self.byte() orelse return error.InvalidData;
            value |= @as(u64, b & 0x7f) << shift;
            if (b & 0x80 == 0) break;
        }
        return value;
    }

    /// A `varint` that must fit in `T`.
    fn varintCast(self: *Cursor, comptime T: type) !T {
        return std.math.cast(T, try self.varint()) orelse error.InvalidData;
    }

    fn take(self: *Cursor, n: usize) ![]const u8 {
        if (n > self.data.len - self.pos) return error.InvalidData;
        const out = self.data[self.pos..][0..n];
        self.pos += n;
        return out;
    }
};

fn predictHeader(idx: usize, output_size: u32, header: []const u8) u8 {
    return switch (idx) {
        0...3 => @truncate(output_size >> @intCast(8 * (3 - idx))),
        8 => 4,
        12...23 => "mntrRGB XYZ "[idx - 12],
        36...39 => "acsp"[idx - 36],
        41, 42 => if (header[40] == 'A') 'P' else if (idx == 41 and header[40] == 'M') 'S' else if (idx == 42 and header[40] == 'M') 'F' else if (idx == 42 and header[40] == 'S' and header[41] == 'G') 'I' else if (idx == 42 and header[40] == 'S' and header[41] == 'U') 'N' else 0,
        43 => if (header[40] == 'A') 'L' else if (header[40] == 'M') 'T' else if (header[40] == 'S' and header[41] == 'G') ' ' else if (header[40] == 'S' and header[41] == 'U') 'W' else 0,
        70 => 246,
        71 => 214,
        73 => 1,
        78 => 211,
        79 => 45,
        80...83 => header[4 + idx - 80],
        else => 0,
    };
}

fn shuffle(allocator: std.mem.Allocator, bytes: []const u8, width: usize) ![]u8 {
    const out = try allocator.alloc(u8, bytes.len);
    if (width == 2) {
        const height = bytes.len / 2;
        const odd = bytes.len % 2;
        for (0..height) |idx| {
            out[2 * idx] = bytes[idx];
            out[2 * idx + 1] = bytes[idx + height + odd];
        }
        if (odd != 0) out[bytes.len - 1] = bytes[height];
    } else {
        const step = bytes.len / 4;
        const wide_count = bytes.len % 4;
        var pos: usize = 0;
        for (0..step) |idx| {
            var base = idx;
            for (0..wide_count) |_| {
                out[pos] = bytes[base];
                pos += 1;
                base += step + 1;
            }
            for (wide_count..4) |_| {
                out[pos] = bytes[base];
                pos += 1;
                base += step;
            }
        }
        for (1..wide_count + 1) |idx| {
            out[pos] = bytes[(step + 1) * idx - 1];
            pos += 1;
        }
    }
    return out;
}

/// Rebuilds the ICC profile from the decoded command stream.
pub fn decodeStream(allocator: std.mem.Allocator, stream: []const u8) ![]u8 {
    const common_tags = [19][]const u8{
        "rTRC", "rXYZ", "cprt", "wtpt", "bkpt", "rXYZ", "gXYZ", "bXYZ", "kXYZ", "rTRC",
        "gTRC", "bTRC", "kTRC", "chad", "desc", "chrm", "dmnd", "dmdd", "lumi",
    };
    const common_data = [8][]const u8{ "XYZ ", "desc", "text", "mluc", "para", "curv", "sf32", "gbd " };

    var head = Cursor{ .data = stream };
    const output_size = try head.varint();
    const commands_size = try head.varint();
    if (head.pos + commands_size > stream.len) return error.InvalidData;
    if (output_size > MAX_ICC_SIZE) return error.InvalidData;

    var commands = Cursor{ .data = stream[head.pos..][0..@intCast(commands_size)] };
    var data = Cursor{ .data = stream[head.pos + @as(usize, @intCast(commands_size)) ..] };
    const header_size: usize = @intCast(@min(output_size, 128));
    const header_data = try data.take(header_size);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, @intCast(output_size));

    for (header_data, 0..) |e, idx| {
        out.appendAssumeCapacity(predictHeader(idx, @intCast(output_size), header_data) +% e);
    }
    if (output_size <= 128) return out.toOwnedSlice(allocator);

    // Tag table.
    const v = try commands.varint();
    if (v > 0) {
        const num_tags = v - 1;
        if ((output_size - 128) / 12 < num_tags) return error.InvalidData;
        try appendBe32(allocator, &out, @intCast(num_tags));

        var prev_tagstart: u32 = @intCast(num_tags * 12 + 128);
        var prev_tagsize: u32 = 0;
        while (commands.byte()) |command| {
            const tagcode = command & 63;
            const tag: []const u8 = switch (tagcode) {
                0 => break,
                1 => try data.take(4),
                2...20 => common_tags[tagcode - 2],
                else => return error.InvalidData,
            };
            const tagstart: u32 = if (command & 64 == 0) prev_tagstart + prev_tagsize else try commands.varintCast(u32);
            var tagsize: u32 = prev_tagsize;
            if (command & 128 != 0) {
                tagsize = try commands.varintCast(u32);
            } else if (std.mem.eql(u8, tag, "rXYZ") or std.mem.eql(u8, tag, "gXYZ") or std.mem.eql(u8, tag, "bXYZ") or
                std.mem.eql(u8, tag, "kXYZ") or std.mem.eql(u8, tag, "wtpt") or std.mem.eql(u8, tag, "bkpt") or std.mem.eql(u8, tag, "lumi"))
            {
                tagsize = 20;
            }
            if (@as(u64, tagstart) + tagsize > output_size or out.items.len > output_size) return error.InvalidData;
            prev_tagstart = tagstart;
            prev_tagsize = tagsize;

            try out.appendSlice(allocator, tag);
            try appendBe32(allocator, &out, tagstart);
            try appendBe32(allocator, &out, tagsize);
            if (tagcode == 2) {
                try out.appendSlice(allocator, "gTRC");
                try appendBe32(allocator, &out, tagstart);
                try appendBe32(allocator, &out, tagsize);
                try out.appendSlice(allocator, "bTRC");
                try appendBe32(allocator, &out, tagstart);
                try appendBe32(allocator, &out, tagsize);
            } else if (tagcode == 3) {
                try out.appendSlice(allocator, "gXYZ");
                try appendBe32(allocator, &out, tagstart + tagsize);
                try appendBe32(allocator, &out, tagsize);
                try out.appendSlice(allocator, "bXYZ");
                try appendBe32(allocator, &out, tagstart + tagsize * 2);
                try appendBe32(allocator, &out, tagsize);
            }
        }
    }

    // Main data.
    while (commands.byte()) |command| {
        if (out.items.len > output_size) return error.InvalidData;
        switch (command) {
            1 => {
                const num = try commands.varintCast(usize);
                try out.appendSlice(allocator, try data.take(num));
            },
            2, 3 => {
                const num = try commands.varintCast(usize);
                const shuffled = try shuffle(allocator, try data.take(num), if (command == 2) 2 else 4);
                defer allocator.free(shuffled);
                try out.appendSlice(allocator, shuffled);
            },
            4 => {
                const flags = commands.byte() orelse return error.InvalidData;
                const width: usize = (flags & 3) + 1;
                const order = (flags >> 2) & 3;
                if (width == 3 or order == 3) return error.InvalidData;
                var stride: usize = width;
                if (flags & 16 != 0) {
                    stride = try commands.varintCast(usize);
                    if (stride < width) return error.InvalidData;
                }
                if (stride *| 4 >= out.items.len) return error.InvalidData;

                const num = try commands.varintCast(usize);
                const raw = try data.take(num);
                const bytes = if (width == 1) raw else try shuffle(allocator, raw, width);
                defer if (width != 1) allocator.free(bytes);

                var i: usize = 0;
                while (i < num) : (i += width) {
                    var prev: [3]u32 = @splat(0);
                    for (prev[0 .. @as(usize, order) + 1], 0..) |*p, j| {
                        const offset = out.items.len - stride * (j + 1);
                        var be: [4]u8 = @splat(0);
                        @memcpy(be[4 - width ..], out.items[offset..][0..width]);
                        p.* = std.mem.readInt(u32, &be, .big);
                    }
                    const p: u32 = switch (order) {
                        0 => prev[0],
                        1 => 2 *% prev[0] -% prev[1],
                        2 => 3 *% (prev[0] -% prev[1]) +% prev[2],
                        else => unreachable,
                    };
                    for (0..@min(width, num - i)) |j| {
                        const value = @as(u32, bytes[i + j]) +% (p >> @intCast(8 * (width - 1 - j)));
                        try out.append(allocator, @truncate(value));
                    }
                }
            },
            10 => {
                try out.appendSlice(allocator, &[_]u8{ 'X', 'Y', 'Z', ' ', 0, 0, 0, 0 });
                try out.appendSlice(allocator, try data.take(12));
            },
            16...23 => {
                try out.appendSlice(allocator, common_data[command - 16]);
                try out.appendSlice(allocator, &[_]u8{ 0, 0, 0, 0 });
            },
            else => return error.InvalidData,
        }
    }
    if (out.items.len != output_size) return error.InvalidData;
    return out.toOwnedSlice(allocator);
}

fn appendBe32(allocator: std.mem.Allocator, out: *std.ArrayList(u8), value: u32) !void {
    var be: [4]u8 = undefined;
    std.mem.writeInt(u32, &be, value, .big);
    try out.appendSlice(allocator, &be);
}

test "icc shuffle" {
    const in2 = [_]u8{ 1, 2, 3, 4, 5 };
    const out2 = try shuffle(std.testing.allocator, &in2, 2);
    defer std.testing.allocator.free(out2);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 1, 4, 2, 5, 3 }, out2);

    const in4 = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const out4 = try shuffle(std.testing.allocator, &in4, 4);
    defer std.testing.allocator.free(out4);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 1, 3, 5, 7, 2, 4, 6, 8 }, out4);
}

//------------------------------------------------------------------------------
// Profile interpretation

const headers = @import("headers.zig");
const colour = @import("colour.zig");

fn nearXy(a: [2]f32, b: [2]f32) bool {
    return @abs(a[0] - b[0]) < 1e-4 and @abs(a[1] - b[1]) < 1e-4;
}

/// Null when the codestream could not signal the coordinates.
fn customXy(xy: [2]f32) ?headers.CustomXy {
    for (xy) |v| if (!(@abs(v) < 2)) return null;
    return .{ .x = @intFromFloat(@round(xy[0] * 1e6)), .y = @intFromFloat(@round(xy[1] * 1e6)) };
}

fn readBe32(bytes: []const u8) i32 {
    return @bitCast(std.mem.readInt(u32, bytes[0..4], .big));
}

fn s15Fixed16(bytes: []const u8) f32 {
    return @as(f32, @floatFromInt(readBe32(bytes))) / 65536.0;
}

/// The codestream gamma field for an ICC gamma (u16.16): the exponent that
/// encodes linear samples, scaled by 1e7.
fn gammaField(icc_gamma_fixed: i32) ?headers.TransferFunction {
    if (icc_gamma_fixed <= 0) return null;
    if (icc_gamma_fixed == 65536) return .linear;
    const field: u64 = (10_000_000 * 65536 + @as(u64, @intCast(icc_gamma_fixed)) / 2) / @as(u64, @intCast(icc_gamma_fixed));
    if (field == 0 or field > 10_000_000) return null;
    return .{ .gamma = @intCast(field) };
}

/// The transfer function of an ICC tone curve tag, when it is one the
/// codestream can signal.
fn curveTransferFunction(data: []const u8) ?headers.TransferFunction {
    if (std.mem.eql(u8, data[0..4], "para")) {
        if (data.len < 12) return null;
        const curve_type = std.mem.readInt(u16, data[8..10], .big);
        const num_params = (data.len - 12) / 4;
        if (curve_type == 0 and num_params >= 1) return gammaField(readBe32(data[12..16]));
        if (curve_type == 3 and num_params >= 5) {
            var raw: [5]i32 = undefined;
            for (&raw, 0..) |*v, k| v.* = readBe32(data[12 + 4 * k ..]);
            const bt709 = [5]i32{ (65536 * 20 + 4) / 9, (65536 * 1000 + 549) / 1099, (65536 * 99 + 549) / 1099, (65536 * 10 + 22) / 45, (65536 * 81 + 500) / 1000 };
            const srgb = [5]i32{ (65536 * 24 + 5) / 10, (65536 * 1000 + 527) / 1055, (65536 * 55 + 527) / 1055, (65536 * 100 + 646) / 1292, (65536 * 4045 + 50000) / 100000 };
            if (std.mem.eql(i32, &raw, &bt709)) return .bt709;
            if (std.mem.eql(i32, &raw, &srgb)) return .srgb;
            if (raw[1] == 65536 and raw[2] == 0 and raw[3] == 65536 and raw[4] == 0) return gammaField(raw[0]);
        }
        return null;
    }
    if (std.mem.eql(u8, data[0..4], "curv")) {
        if (data.len < 12) return null;
        const count = std.mem.readInt(u32, data[8..12], .big);
        if (count == 0) return .linear;
        // A single u8.8 entry is a gamma; sampled curves are not identified.
        if (count == 1 and data.len >= 14) return gammaField(@as(i32, std.mem.readInt(u16, data[12..14], .big)) << 8);
    }
    return null;
}

/// Whether an ICC profile describes a grayscale colour space.
pub fn profileIsGray(profile: []const u8) bool {
    return profile.len >= 0x14 and std.mem.eql(u8, profile[0x10..0x14], "GRAY");
}

/// The colour encoding described by an ICC profile, when it is a matrix/TRC
/// RGB profile or a gray profile whose tone curve is a transfer function the
/// codestream can signal. Returns null for any other profile.
pub fn profileToEncoding(profile: []const u8) ?headers.ColorEncoding {
    if (profile.len < 132) return null;
    const size = std.mem.readInt(u32, profile[0..4], .big);
    if (size != profile.len) return null;
    const gray = profileIsGray(profile);
    if (!gray and !std.mem.eql(u8, profile[0x10..0x14], "RGB ")) return null;
    const intent = std.enums.fromInt(headers.RenderingIntent, profile[0x43]) orelse return null;
    const tag_count = std.mem.readInt(u32, profile[0x80..0x84], .big);
    if (profile.len < 0x84 + 12 * @as(usize, tag_count)) return null;

    var wtpt = [3]f32{ 0.9642, 1.0, 0.8249 };
    var chad: colour.Mat3 = .{ 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    var curves: [4]?headers.TransferFunction = .{ null, null, null, null };
    var xyzs: [3]?[3]f32 = .{ null, null, null };
    var cicp: ?[4]u8 = null;

    for (0..tag_count) |i| {
        const entry = profile[0x84 + 12 * i ..][0..12];
        const tag = entry[0..4];
        const offset = std.mem.readInt(u32, entry[4..8], .big);
        const tag_size = std.mem.readInt(u32, entry[8..12], .big);
        if (@as(u64, offset) + tag_size > profile.len) return null;
        const data = profile[offset..][0..tag_size];
        if (data.len < 4) continue;

        if (tag[1] == 'T' and tag[2] == 'R' and tag[3] == 'C') {
            const index: usize = switch (tag[0]) {
                'r' => 0,
                'g' => 1,
                'b' => 2,
                'k' => 3,
                else => continue,
            };
            curves[index] = curveTransferFunction(data);
        } else if (tag[1] == 'X' and tag[2] == 'Y' and tag[3] == 'Z') {
            const index: usize = switch (tag[0]) {
                'r' => 0,
                'g' => 1,
                'b' => 2,
                else => continue,
            };
            if (!std.mem.eql(u8, data[0..4], "XYZ ") or data.len < 20) return null;
            xyzs[index] = .{ s15Fixed16(data[8..12]), s15Fixed16(data[12..16]), s15Fixed16(data[16..20]) };
        } else if (std.mem.eql(u8, tag, "chad")) {
            if (!std.mem.eql(u8, data[0..4], "sf32") or data.len < 44) return null;
            for (&chad, 0..) |*v, k| v.* = s15Fixed16(data[8 + 4 * k ..]);
        } else if (std.mem.eql(u8, tag, "wtpt")) {
            if (!std.mem.eql(u8, data[0..4], "XYZ ") or data.len < 20) return null;
            wtpt = .{ s15Fixed16(data[8..12]), s15Fixed16(data[12..16]), s15Fixed16(data[16..20]) };
        } else if (std.mem.eql(u8, tag, "cicp")) {
            cicp = data[0..4].*;
        } else if ((tag[0] == 'A' or tag[0] == 'D') and tag[1] == '2' and tag[2] == 'B') {
            // Lookup-table based profiles are not interpreted.
            return null;
        } else if (tag[0] == 'B' and tag[1] == '2' and (tag[2] == 'A' or tag[2] == 'D')) {
            return null;
        }
    }

    var tf: headers.TransferFunction = undefined;
    if (cicp != null and cicp.?[1] == 16) {
        tf = .pq;
    } else if (cicp != null and cicp.?[1] == 18) {
        tf = .hlg;
    } else if (gray) {
        tf = curves[3] orelse return null;
    } else {
        tf = curves[0] orelse return null;
        for (curves[1..3]) |curve| {
            if (!std.meta.eql(curve orelse return null, tf)) return null;
        }
    }

    // The illuminant is the media white point adapted back with the chad.
    const chad_inv = colour.matinv(chad);
    const illuminant = colour.matmul3vec(chad_inv, wtpt);
    const ill_sum = illuminant[0] + illuminant[1] + illuminant[2];
    if (ill_sum <= 0.0) return null;
    const white_xy = [2]f32{ illuminant[0] / ill_sum, illuminant[1] / ill_sum };
    const white_point: headers.WhitePoint = if (nearXy(white_xy, colour.illuminant_d65))
        .d65
    else if (nearXy(white_xy, colour.illuminant_dci))
        .dci
    else if (nearXy(white_xy, colour.illuminant_e))
        .e
    else
        .{ .custom = customXy(white_xy) orelse return null };

    var primaries: headers.Primaries = .srgb;
    if (!gray) {
        var to_xyz: colour.Mat3 = undefined;
        for (0..3) |c| {
            const xyz = xyzs[c] orelse return null;
            to_xyz[c] = xyz[0];
            to_xyz[3 + c] = xyz[1];
            to_xyz[6 + c] = xyz[2];
        }
        const adapted = colour.matmul3(chad_inv, to_xyz);
        var p: [3][2]f32 = undefined;
        for (0..3) |c| {
            const sum = adapted[c] + adapted[3 + c] + adapted[6 + c];
            if (sum <= 0.0) return null;
            p[c] = .{ adapted[c] / sum, adapted[3 + c] / sum };
        }
        primaries = if (nearXy(p[0], colour.primaries_srgb[0]) and nearXy(p[1], colour.primaries_srgb[1]) and nearXy(p[2], colour.primaries_srgb[2]))
            .srgb
        else if (nearXy(p[0], colour.primaries_p3[0]) and nearXy(p[1], colour.primaries_p3[1]) and nearXy(p[2], colour.primaries_p3[2]))
            .p3
        else if (nearXy(p[0], colour.primaries_bt2100[0]) and nearXy(p[1], colour.primaries_bt2100[1]) and nearXy(p[2], colour.primaries_bt2100[2]))
            .bt2100
        else
            .{ .custom = .{
                .red = customXy(p[0]) orelse return null,
                .green = customXy(p[1]) orelse return null,
                .blue = customXy(p[2]) orelse return null,
            } };
    }
    return .{
        .color_space = if (gray) .gray else .rgb,
        .white_point = white_point,
        .primaries = primaries,
        .transfer_function = tf,
        .rendering_intent = intent,
    };
}

test "ICC gamma to the codestream gamma field" {
    try std.testing.expectEqual(headers.TransferFunction.linear, gammaField(65536).?);
    // ICC gamma 2.2 (u16.16: 144179) encodes with the exponent 1 / 2.2.
    try std.testing.expectEqual(@as(u32, 4545461), gammaField(144179).?.gamma);
    try std.testing.expectEqual(headers.TransferFunction.linear, curveTransferFunction("curv" ++ @as([8]u8, @splat(0))).?);
}
