//! Frame features (ISO/IEC 18181-1, clause K): patches copied from
//! reference frames, splines and noise synthesis. Rendering happens on the
//! float colour planes of a frame before upsampling and colour conversion.
//!
//! Port of jxl-oxide (crates/jxl-frame/src/data and jxl-render/src/features).

const std = @import("std");
const Image = @import("../../Image.zig");
const bit_reader = @import("bit_reader.zig");
const entropy = @import("entropy.zig");
const grid = @import("grid.zig");
const headers = @import("headers.zig");

const BitReader = bit_reader.BitReader;
const FloatPlane = grid.Plane(f32);

//------------------------------------------------------------------------------
// Patches

pub const PatchBlendMode = enum(u8) {
    none = 0,
    replace = 1,
    add = 2,
    mul = 3,
    blend_above = 4,
    blend_below = 5,
    mul_add_above = 6,
    mul_add_below = 7,

    pub fn usesAlpha(self: PatchBlendMode) bool {
        return switch (self) {
            .blend_above, .blend_below, .mul_add_above, .mul_add_below => true,
            else => false,
        };
    }
};

pub const PatchBlending = struct {
    mode: PatchBlendMode,
    alpha_channel: u32,
    clamp: bool,
};

pub const PatchTarget = struct {
    x: i32,
    y: i32,
    /// One entry for the colour channels, then one per extra channel.
    blending: []PatchBlending,
};

pub const PatchRef = struct {
    ref_idx: u32,
    x0: u32,
    y0: u32,
    width: u32,
    height: u32,
    targets: []PatchTarget,
};

pub const Patches = struct {
    refs: []PatchRef,

    pub fn read(allocator: std.mem.Allocator, br: *BitReader, image: *const headers.ImageHeader, frame_width: u32, frame_height: u32) !Patches {
        const num_extra = image.metadata.extra_channels.len;
        var alpha_indices: std.ArrayList(u32) = .empty;
        defer alpha_indices.deinit(allocator);
        for (image.metadata.extra_channels, 0..) |info, i| {
            if (info.isAlpha()) try alpha_indices.append(allocator, @intCast(i));
        }

        var histograms = try entropy.Histograms.read(allocator, br, 10);
        defer histograms.deinit();
        var reader = entropy.SymbolReader.init(&histograms);
        defer reader.deinit(allocator);
        try reader.begin(br);

        const max_refs: u32 = @intCast(@min(1 << 24, @as(u64, frame_width) * frame_height / 16));
        const max_patches = max_refs * 4;
        const num_refs = try reader.read(allocator, br, 0);
        if (num_refs > max_refs) return error.InvalidData;

        const refs = try allocator.alloc(PatchRef, num_refs);
        var built: usize = 0;
        errdefer {
            for (refs[0..built]) |ref| freeTargets(allocator, ref.targets);
            allocator.free(refs);
        }
        var total_patches: u32 = 0;
        for (refs) |*ref| {
            const ref_idx = try reader.read(allocator, br, 1);
            if (ref_idx >= 4) return error.InvalidData;
            const x0 = try reader.read(allocator, br, 3);
            const y0 = try reader.read(allocator, br, 3);
            const width = std.math.add(u32, try reader.read(allocator, br, 2), 1) catch return error.InvalidData;
            const height = std.math.add(u32, try reader.read(allocator, br, 2), 1) catch return error.InvalidData;
            const count = std.math.add(u32, try reader.read(allocator, br, 7), 1) catch return error.InvalidData;
            if (count > max_patches - total_patches) return error.InvalidData;
            total_patches += count;
            // The blending of every channel of a patch takes memory too.
            if (@as(u64, total_patches) * (num_extra + 1) > max_patches * 4) return error.InvalidData;

            const targets = try allocator.alloc(PatchTarget, count);
            var targets_built: usize = 0;
            errdefer {
                for (targets[0..targets_built]) |t| allocator.free(t.blending);
                allocator.free(targets);
            }
            var prev: ?[2]i32 = null;
            for (targets) |*target| {
                var x: i32 = undefined;
                var y: i32 = undefined;
                if (prev) |p| {
                    const dx = bit_reader.unpackSigned(try reader.read(allocator, br, 6));
                    const dy = bit_reader.unpackSigned(try reader.read(allocator, br, 6));
                    x = std.math.add(i32, p[0], dx) catch return error.InvalidData;
                    y = std.math.add(i32, p[1], dy) catch return error.InvalidData;
                } else {
                    x = std.math.cast(i32, try reader.read(allocator, br, 4)) orelse return error.InvalidData;
                    y = std.math.cast(i32, try reader.read(allocator, br, 4)) orelse return error.InvalidData;
                }
                prev = .{ x, y };
                const blending = try allocator.alloc(PatchBlending, num_extra + 1);
                errdefer allocator.free(blending);
                for (blending) |*b| {
                    const raw_mode = try reader.read(allocator, br, 5);
                    const mode = std.enums.fromInt(PatchBlendMode, raw_mode) orelse return error.InvalidData;
                    var alpha_channel: u32 = if (alpha_indices.items.len > 0) alpha_indices.items[0] else 0;
                    if (raw_mode >= 4 and alpha_indices.items.len >= 2) {
                        alpha_channel = try reader.read(allocator, br, 8);
                    }
                    const clamp = if (raw_mode >= 3) (try reader.read(allocator, br, 9)) != 0 else false;
                    b.* = .{ .mode = mode, .alpha_channel = alpha_channel, .clamp = clamp };
                }
                target.* = .{ .x = x, .y = y, .blending = blending };
                targets_built += 1;
            }
            ref.* = .{ .ref_idx = ref_idx, .x0 = x0, .y0 = y0, .width = width, .height = height, .targets = targets };
            built += 1;
        }
        const patches = Patches{ .refs = refs };
        try reader.finalize();
        return patches;
    }

    pub fn deinit(self: *Patches, allocator: std.mem.Allocator) void {
        for (self.refs) |ref| freeTargets(allocator, ref.targets);
        allocator.free(self.refs);
        self.* = undefined;
    }
};

fn freeTargets(allocator: std.mem.Allocator, targets: []PatchTarget) void {
    for (targets) |t| allocator.free(t.blending);
    allocator.free(targets);
}

//------------------------------------------------------------------------------
// Splines

const MAX_SPLINES = 1 << 24;
const MAX_CONTROL_POINTS = 1 << 20;

pub const QuantSpline = struct {
    /// Control points, the first one included.
    points: [][2]i64,
    xyb_dct: [3][32]i32,
    sigma_dct: [32]i32,
};

pub const Splines = struct {
    splines: []QuantSpline,
    quant_adjust: i32,

    pub fn read(allocator: std.mem.Allocator, br: *BitReader, frame_width: u32, frame_height: u32) !Splines {
        var histograms = try entropy.Histograms.read(allocator, br, 6);
        defer histograms.deinit();
        var reader = entropy.SymbolReader.init(&histograms);
        defer reader.deinit(allocator);
        try reader.begin(br);

        const num_pixels: usize = @as(usize, frame_width) * frame_height;
        const num_splines_raw: usize = try reader.read(allocator, br, 2);
        if (num_splines_raw >= @min(MAX_SPLINES, num_pixels / 4)) return error.InvalidData;
        const num_splines = num_splines_raw + 1;

        const starts = try allocator.alloc([2]i64, num_splines);
        defer allocator.free(starts);
        var prev = [2]i64{ try reader.read(allocator, br, 1), try reader.read(allocator, br, 1) };
        starts[0] = prev;
        for (starts[1..]) |*s| {
            prev[0] += bit_reader.unpackSigned(try reader.read(allocator, br, 1));
            prev[1] += bit_reader.unpackSigned(try reader.read(allocator, br, 1));
            s.* = prev;
        }
        const quant_adjust = bit_reader.unpackSigned(try reader.read(allocator, br, 0));

        const splines = try allocator.alloc(QuantSpline, num_splines);
        var built: usize = 0;
        errdefer {
            for (splines[0..built]) |s| allocator.free(s.points);
            allocator.free(splines);
        }
        var total_points: usize = 0;
        const max_points = @min(MAX_CONTROL_POINTS, num_pixels / 2);
        for (splines, starts) |*spline, start| {
            const num_points: usize = try reader.read(allocator, br, 3);
            total_points += num_points;
            if (total_points > max_points) return error.InvalidData;
            const points = try allocator.alloc([2]i64, num_points + 1);
            errdefer allocator.free(points);
            points[0] = start;
            var current = start;
            var delta = [2]i64{ 0, 0 };
            for (points[1..]) |*p| {
                delta[0] += bit_reader.unpackSigned(try reader.read(allocator, br, 4));
                delta[1] += bit_reader.unpackSigned(try reader.read(allocator, br, 4));
                const next = [2]i64{ current[0] + delta[0], current[1] + delta[1] };
                if (next[0] == current[0] and next[1] == current[1]) return error.InvalidData;
                current = next;
                p.* = current;
            }
            spline.* = .{ .points = points, .xyb_dct = undefined, .sigma_dct = undefined };
            for (&spline.xyb_dct) |*channel| {
                for (channel) |*v| v.* = bit_reader.unpackSigned(try reader.read(allocator, br, 5));
            }
            for (&spline.sigma_dct) |*v| v.* = bit_reader.unpackSigned(try reader.read(allocator, br, 5));
            built += 1;
        }
        const result = Splines{ .splines = splines, .quant_adjust = quant_adjust };
        try reader.finalize();
        return result;
    }

    pub fn deinit(self: *Splines, allocator: std.mem.Allocator) void {
        for (self.splines) |s| allocator.free(s.points);
        allocator.free(self.splines);
        self.* = undefined;
    }
};

const Point = struct {
    x: f32,
    y: f32,

    fn add(a: Point, b: Point) Point {
        return .{ .x = a.x + b.x, .y = a.y + b.y };
    }

    fn sub(a: Point, b: Point) Point {
        return .{ .x = a.x - b.x, .y = a.y - b.y };
    }

    fn scale(a: Point, s: f32) Point {
        return .{ .x = a.x * s, .y = a.y * s };
    }

    fn normSquared(a: Point) f32 {
        return a.x * a.x + a.y * a.y;
    }

    fn norm(a: Point) f32 {
        return @sqrt(a.normSquared());
    }

    fn mirror(a: Point, center: Point) Point {
        return .{ .x = center.x + center.x - a.x, .y = center.y + center.y - a.y };
    }
};

const SplineArc = struct {
    point: Point,
    length: f32,
};

/// Centripetal Catmull-Rom interpolation of the control points, 16 segments each.
fn upsampledPoints(allocator: std.mem.Allocator, points: []const [2]i64) ![]Point {
    if (points.len == 1) {
        const out = try allocator.alloc(Point, 1);
        out[0] = .{ .x = @floatFromInt(points[0][0]), .y = @floatFromInt(points[0][1]) };
        return out;
    }
    const extended = try allocator.alloc(Point, points.len + 2);
    defer allocator.free(extended);
    for (points, 1..) |p, i| extended[i] = .{ .x = @floatFromInt(p[0]), .y = @floatFromInt(p[1]) };
    extended[0] = extended[2].mirror(extended[1]);
    extended[points.len + 1] = extended[points.len - 1].mirror(extended[points.len]);

    var out: std.ArrayList(Point) = .empty;
    errdefer out.deinit(allocator);
    try out.ensureTotalCapacity(allocator, 16 * (extended.len - 3) + 1);
    for (0..extended.len - 3) |i| {
        const p = extended[i..][0..4];
        out.appendAssumeCapacity(p[1]);
        var t: [4]f32 = .{ 0, 0, 0, 0 };
        for (1..4) |k| t[k] = t[k - 1] + std.math.pow(f32, p[k].sub(p[k - 1]).normSquared(), 0.25);
        for (1..16) |step| {
            const knot = t[1] + (@as(f32, @floatFromInt(step)) / 16.0) * (t[2] - t[1]);
            var a: [3]Point = undefined;
            for (0..3) |k| a[k] = p[k].add(p[k + 1].sub(p[k]).scale((knot - t[k]) / (t[k + 1] - t[k])));
            var b: [2]Point = undefined;
            for (0..2) |k| b[k] = a[k].add(a[k + 1].sub(a[k]).scale((knot - t[k]) / (t[k + 2] - t[k])));
            out.appendAssumeCapacity(b[0].add(b[1].sub(b[0]).scale((knot - t[1]) / (t[2] - t[1]))));
        }
    }
    out.appendAssumeCapacity(extended[points.len]);
    return out.toOwnedSlice(allocator);
}

/// Resamples the curve into arcs of unit length, `max_arcs` at most.
fn splineArcs(allocator: std.mem.Allocator, upsampled: []const Point, max_arcs: usize) ![]SplineArc {
    var out: std.ArrayList(SplineArc) = .empty;
    errdefer out.deinit(allocator);
    var current = upsampled[0];
    var next_idx: usize = 0;
    try out.append(allocator, .{ .point = current, .length = 1.0 });
    while (next_idx < upsampled.len) {
        if (out.items.len > max_arcs) return error.InvalidData;
        var prev = current;
        var arclength: f32 = 0;
        while (true) {
            if (next_idx >= upsampled.len) {
                try out.append(allocator, .{ .point = prev, .length = arclength });
                break;
            }
            const next = upsampled[next_idx];
            const to_next = next.sub(prev).norm();
            if (arclength + to_next >= 1.0) {
                current = prev.add(next.sub(prev).scale((1.0 - arclength) / to_next));
                try out.append(allocator, .{ .point = current, .length = 1.0 });
                break;
            }
            arclength += to_next;
            prev = next;
            next_idx += 1;
        }
    }
    return out.toOwnedSlice(allocator);
}

fn continuousIdct(dct: [32]f32, t: f32) f32 {
    var res = dct[0];
    for (dct[1..], 1..) |v, i| {
        const theta = @as(f32, @floatFromInt(i)) * (std.math.pi / 32.0) * (t + 0.5);
        res += std.math.sqrt2 * v * @cos(theta);
    }
    return res;
}

/// Error function approximation used by libjxl for splines.
fn erf(x: f32) f32 {
    const ax = @abs(x);
    const d1 = ax * 7.77394369e-02 + 2.05260015e-04;
    const d2 = d1 * ax + 2.32120216e-01;
    const d3 = d2 * ax + 2.77820801e-01;
    const d4 = d3 * ax + 1.0;
    const d5 = d4 * d4;
    const inv = 1.0 / d5;
    const result = -inv * inv + 1.0;
    return if (x < 0.0) -result else result;
}

/// The row or column that `position` falls into, kept within `0..len`.
fn clampSample(position: f32, len: usize) usize {
    return @intFromFloat(std.math.clamp(@floor(position), 0.0, @as(f32, @floatFromInt(len))));
}

/// Draws the splines onto the XYB colour planes of the frame.
pub fn renderSplines(allocator: std.mem.Allocator, planes: [3]*FloatPlane, splines: *const Splines, base_correlation: [2]f32) !void {
    const channel_weights = [4]f32{ 0.0042, 0.075, 0.07, 0.3333 };
    const quant_adjust: f32 = @floatFromInt(splines.quant_adjust);
    const inverted_qa: f32 = if (quant_adjust >= 0.0) 1.0 / (1.0 + quant_adjust / 8.0) else 1.0 - quant_adjust / 8.0;
    const width = planes[0].width;
    const height = planes[0].height;

    // The area that level 5 of the specification allows splines to have, as
    // it estimates it: an arc counts for 32 samples or more, and covers up to
    // about seven times its estimate.
    const area_limit = 8 * width * height + (1 << 25);
    var arcs_left = area_limit / 32;
    var samples_left = area_limit * 8;

    for (splines.splines) |*quant| {
        var xyb_dct: [3][32]f32 = undefined;
        for (0..3) |c| {
            for (0..32) |i| xyb_dct[c][i] = @as(f32, @floatFromInt(quant.xyb_dct[c][i])) * channel_weights[c] * inverted_qa;
        }
        for (0..32) |i| {
            xyb_dct[0][i] += base_correlation[0] * xyb_dct[1][i];
            xyb_dct[2][i] += base_correlation[1] * xyb_dct[1][i];
        }
        var sigma_dct: [32]f32 = undefined;
        for (0..32) |i| sigma_dct[i] = @as(f32, @floatFromInt(quant.sigma_dct[i])) * channel_weights[3] * inverted_qa;

        const upsampled = try upsampledPoints(allocator, quant.points);
        defer allocator.free(upsampled);
        const arcs = try splineArcs(allocator, upsampled, arcs_left);
        defer allocator.free(arcs);
        arcs_left -|= arcs.len;

        const arclength = @as(f32, @floatFromInt(arcs.len)) - 2.0 + arcs[arcs.len - 1].length;
        for (arcs, 0..) |arc, i| {
            const from_start = @min(1.0, @as(f32, @floatFromInt(i)) / arclength);
            const t = 31.0 * from_start;
            const sigma = continuousIdct(sigma_dct, t);
            const inv_sigma = 1.0 / sigma;
            const values = [3]f32{
                continuousIdct(xyb_dct[0], t) * arc.length,
                continuousIdct(xyb_dct[1], t) * arc.length,
                continuousIdct(xyb_dct[2], t) * arc.length,
            };
            const max_color = @max(0.01, @max(values[0], @max(values[1], values[2])));
            const max_distance = @sqrt(2.0 * (@log(10.0) * 3.0 + max_color)) * @abs(sigma);

            const xbegin = clampSample(arc.point.x - max_distance + 0.5, width);
            const xend = clampSample(arc.point.x + max_distance + 1.5, width);
            const ybegin = clampSample(arc.point.y - max_distance + 0.5, height);
            const yend = clampSample(arc.point.y + max_distance + 1.5, height);
            if (xbegin >= xend or ybegin >= yend) continue;
            const samples = (xend - xbegin) * (yend - ybegin);
            if (samples > samples_left) return error.InvalidData;
            samples_left -= samples;

            const sqrt_0125: f32 = 0.353_553_38;
            var y = ybegin;
            while (y < yend) : (y += 1) {
                const dy = @as(f32, @floatFromInt(y)) - arc.point.y;
                var x = xbegin;
                while (x < xend) : (x += 1) {
                    const dx = @as(f32, @floatFromInt(x)) - arc.point.x;
                    const distance = @sqrt(dx * dx + dy * dy);
                    const factor = erf((0.5 * distance + sqrt_0125) * inv_sigma) - erf((0.5 * distance - sqrt_0125) * inv_sigma);
                    for (planes, values) |plane, value| {
                        plane.row(y)[x] += 0.25 * value * sigma * factor * factor;
                    }
                }
            }
        }
    }
}

//------------------------------------------------------------------------------
// Noise

pub const NoiseParams = struct {
    lut: [8]f32,

    pub fn read(br: *BitReader) !NoiseParams {
        var params: NoiseParams = undefined;
        for (&params.lut) |*v| v.* = @as(f32, @floatFromInt(try br.readBits(10))) / 1024.0;
        return params;
    }
};

const NOISE_LANES = 8;

/// XorShift128+ with eight independent lanes, as used for noise synthesis.
const XorShift128Plus = struct {
    s0: [NOISE_LANES]u64,
    s1: [NOISE_LANES]u64,

    fn splitMix64(z0: u64) u64 {
        var z = z0;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }

    fn init(seed0: u64, seed1: u64) XorShift128Plus {
        var rng: XorShift128Plus = undefined;
        rng.s0[0] = splitMix64(seed0 +% 0x9E3779B97F4A7C15);
        rng.s1[0] = splitMix64(seed1 +% 0x9E3779B97F4A7C15);
        for (1..NOISE_LANES) |i| {
            rng.s0[i] = splitMix64(rng.s0[i - 1]);
            rng.s1[i] = splitMix64(rng.s1[i - 1]);
        }
        return rng;
    }

    /// Sixteen random floats in [1, 2).
    fn next(self: *XorShift128Plus) [2 * NOISE_LANES]f32 {
        var out: [2 * NOISE_LANES]f32 = undefined;
        for (0..NOISE_LANES) |i| {
            var s1 = self.s0[i];
            const s0 = self.s1[i];
            const ret = s1 +% s0;
            self.s0[i] = s0;
            s1 ^= s1 << 23;
            self.s1[i] = s1 ^ (s0 ^ (s1 >> 18) ^ (s0 >> 5));
            const lo: u32 = @truncate(ret);
            const hi: u32 = @truncate(ret >> 32);
            out[2 * i] = @bitCast((lo >> 9) | 0x3f800000);
            out[2 * i + 1] = @bitCast((hi >> 9) | 0x3f800000);
        }
        return out;
    }
};

/// Generates the three convolved noise planes of a frame.
fn noisePlanes(allocator: std.mem.Allocator, width: usize, height: usize, group_dim: usize, visible_frames: usize, invisible_frames: usize) ![3]FloatPlane {
    const seed0 = (@as(u64, @intCast(visible_frames)) << 32) +% @as(u64, @intCast(invisible_frames));
    var raw: [3]FloatPlane = @splat(FloatPlane.empty);
    defer for (&raw) |*p| p.deinit(allocator);
    for (&raw) |*p| p.* = try FloatPlane.init(allocator, width, height);

    const groups_per_row = (width + group_dim - 1) / group_dim;
    const groups_per_col = (height + group_dim - 1) / group_dim;
    for (0..groups_per_col) |gy| {
        for (0..groups_per_row) |gx| {
            const x0 = gx * group_dim;
            const y0 = gy * group_dim;
            const gw = @min(group_dim, width - x0);
            const gh = @min(group_dim, height - y0);
            const seed1 = (@as(u64, @intCast(x0)) << 32) +% @as(u64, @intCast(y0));
            var rng = XorShift128Plus.init(seed0, seed1);
            const blocks = (gw + 2 * NOISE_LANES - 1) / (2 * NOISE_LANES);
            for (&raw) |*plane| {
                for (0..gh) |y| {
                    const row = plane.row(y0 + y)[x0 .. x0 + gw];
                    for (0..blocks) |b| {
                        const values = rng.next();
                        const start = b * 2 * NOISE_LANES;
                        const count = @min(2 * NOISE_LANES, gw - start);
                        @memcpy(row[start .. start + count], values[0..count]);
                    }
                }
            }
        }
    }

    // 5x5 box filter minus the centre, with mirrored borders.
    var out: [3]FloatPlane = @splat(FloatPlane.empty);
    errdefer for (&out) |*p| p.deinit(allocator);
    const filters = @import("filters.zig");
    for (&out, &raw) |*dst, *src| {
        dst.* = try FloatPlane.init(allocator, width, height);
        for (0..height) |y| {
            const out_row = dst.row(y);
            var rows: [5][]const f32 = undefined;
            for (0..5) |dy| rows[dy] = src.row(filters.mirror(@as(isize, @intCast(y)) + @as(isize, @intCast(dy)) - 2, height));
            for (0..width) |x| {
                var sum: f32 = 0;
                for (0..5) |dy| {
                    for (0..5) |dx| {
                        const sx = filters.mirror(@as(isize, @intCast(x)) + @as(isize, @intCast(dx)) - 2, width);
                        sum += rows[dy][sx] * 0.16;
                    }
                }
                out_row[x] = sum - rows[2][x] * 4.0;
            }
        }
    }
    return out;
}

/// Adds synthesised noise to the XYB colour planes.
pub fn renderNoise(allocator: std.mem.Allocator, planes: [3]*FloatPlane, params: *const NoiseParams, group_dim: usize, visible_frames: usize, invisible_frames: usize, base_correlation: [2]f32) !void {
    const width = planes[0].width;
    const height = planes[0].height;
    var noise = try noisePlanes(allocator, width, height, group_dim, visible_frames, invisible_frames);
    defer for (&noise) |*p| p.deinit(allocator);

    var lut: [9]f32 = undefined;
    @memcpy(lut[0..8], &params.lut);
    lut[8] = params.lut[7];
    const corr_x = base_correlation[0];
    const corr_b = base_correlation[1];
    for (0..height) |y| {
        const row_x = planes[0].row(y);
        const row_y = planes[1].row(y);
        const row_b = planes[2].row(y);
        const noise_x = noise[0].row(y);
        const noise_y = noise[1].row(y);
        const noise_b = noise[2].row(y);
        for (0..width) |x| {
            const in_x = row_x[x] + row_y[x];
            const in_y = row_y[x] - row_x[x];
            const scaled_x = @max(0.0, in_x * 3.0);
            const scaled_y = @max(0.0, in_y * 3.0);
            const ix: usize = @intFromFloat(@min(scaled_x, 7.0));
            const fx = scaled_x - @as(f32, @floatFromInt(ix));
            const iy: usize = @intFromFloat(@min(scaled_y, 7.0));
            const fy = scaled_y - @as(f32, @floatFromInt(iy));
            const sx = (lut[ix + 1] - lut[ix]) * fx + lut[ix];
            const sy = (lut[iy + 1] - lut[iy]) * fy + lut[iy];
            const nx = 0.22 * sx * (0.0078125 * noise_x[x] + 0.9921875 * noise_b[x]);
            const ny = 0.22 * sy * (0.0078125 * noise_y[x] + 0.9921875 * noise_b[x]);
            row_x[x] += corr_x * (nx + ny) + nx - ny;
            row_y[x] += nx + ny;
            row_b[x] += corr_b * (nx + ny);
        }
    }
}

test "xorshift lanes are deterministic and in range" {
    var rng = XorShift128Plus.init(0, 0);
    const a = rng.next();
    var rng2 = XorShift128Plus.init(0, 0);
    const b = rng2.next();
    try std.testing.expectEqualSlices(f32, &a, &b);
    for (a) |v| try std.testing.expect(v >= 1.0 and v < 2.0);
}

test "spline arcs cover the curve" {
    const points = [_][2]i64{ .{ 0, 0 }, .{ 10, 0 } };
    const up = try upsampledPoints(std.testing.allocator, &points);
    defer std.testing.allocator.free(up);
    try std.testing.expectEqual(@as(usize, 17), up.len);
    const arcs = try splineArcs(std.testing.allocator, up, 100);
    defer std.testing.allocator.free(arcs);
    try std.testing.expect(arcs.len >= 10);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), arcs[arcs.len - 1].point.x, 1e-3);
}
