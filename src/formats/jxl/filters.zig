//! Restoration filters of VarDCT and lossy Modular frames (ISO/IEC 18181-1,
//! clause J): the Gaborish 3x3 convolution and the edge-preserving filter
//! with its up to three stages.
//!
//! Port of jxl-oxide (crates/jxl-render/src/filter); the kernels run on
//! `@Vector` lanes over rows padded with mirrored borders.

const std = @import("std");
const Image = @import("../../Image.zig");
const frame = @import("frame.zig");
const grid = @import("grid.zig");

pub const Error = Image.ReadError;

const FloatPlane = grid.Plane(f32);
const FloatGrid = grid.View(f32);

//------------------------------------------------------------------------------
// Padded planes

const vec_len = std.simd.suggestVectorLength(f32) orelse 4;

/// A copy of a plane with `border` samples of mirrored padding on every
/// side, so that filter taps never have to clamp their coordinates.
const Padded = struct {
    data: []f32,
    stride: usize,
    width: usize,
    height: usize,
    border: usize,

    fn init(allocator: std.mem.Allocator, width: usize, height: usize, border: usize) Error!Padded {
        const stride = width + 2 * border;
        return .{ .data = try allocator.alloc(f32, stride * (height + 2 * border)), .stride = stride, .width = width, .height = height, .border = border };
    }

    fn deinit(self: *Padded, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
        self.* = undefined;
    }

    /// Pointer to sample (0, `y`); `y` may reach into the borders.
    inline fn rowPtr(self: *const Padded, y: isize) [*]f32 {
        const index: usize = @intCast(y + @as(isize, @intCast(self.border)));
        return self.data.ptr + index * self.stride + self.border;
    }

    fn paddedRow(self: *const Padded, y: isize) []f32 {
        return (self.rowPtr(y) - self.border)[0..self.stride];
    }

    /// The samples without the borders.
    fn view(self: *const Padded) FloatGrid {
        return .{ .ptr = self.rowPtr(0), .width = self.width, .height = self.height, .stride = self.stride };
    }

    /// Copies a plane of the same size in and mirrors it into the borders.
    fn fill(self: *Padded, src: FloatGrid) void {
        for (0..self.height) |y| @memcpy(self.rowPtr(@intCast(y))[0..self.width], src.row(y));
        self.mirrorBorders();
    }

    /// Fills the borders by mirroring the samples next to them.
    fn mirrorBorders(self: *Padded) void {
        const width = self.width;
        const height = self.height;
        for (0..height) |y| {
            const row = self.rowPtr(@intCast(y));
            for (0..self.border) |i| {
                (row - (i + 1))[0] = row[mirror(-@as(isize, @intCast(i + 1)), width)];
                row[width + i] = row[mirror(@intCast(width + i), width)];
            }
        }
        for (0..self.border) |i| {
            const above = -@as(isize, @intCast(i + 1));
            const below: isize = @intCast(height + i);
            @memcpy(self.paddedRow(above), self.paddedRow(@intCast(mirror(above, height))));
            @memcpy(self.paddedRow(below), self.paddedRow(@intCast(mirror(below, height))));
        }
    }
};

/// Loads `n` samples at a signed offset from a padded row pointer.
inline fn tap(comptime n: usize, row: [*]const f32, comptime dx: i32) @Vector(n, f32) {
    const p = if (dx >= 0) row + dx else row - @as(usize, -dx);
    return p[0..n].*;
}

/// Mirrors an offset into `0..len`.
pub fn mirror(offset: isize, len: usize) usize {
    var o = offset;
    while (true) {
        if (o < 0) {
            o = -(o + 1);
        } else if (o >= @as(isize, @intCast(len))) {
            o = 2 * @as(isize, @intCast(len)) - o - 1;
        } else {
            return @intCast(o);
        }
    }
}

//------------------------------------------------------------------------------
// Gaborish

inline fn gaborLanes(comptime n: usize, top: [*]const f32, center: [*]const f32, bottom: [*]const f32, out: []f32, weights: [2]f32, global_weight: f32) void {
    const V = @Vector(n, f32);
    const sum_side = tap(n, top, 0) + tap(n, center, -1) + tap(n, center, 1) + tap(n, bottom, 0);
    const sum_diag = tap(n, top, -1) + tap(n, top, 1) + tap(n, bottom, -1) + tap(n, bottom, 1);
    const result = (tap(n, center, 0) + sum_side * @as(V, @splat(weights[0])) + sum_diag * @as(V, @splat(weights[1]))) * @as(V, @splat(global_weight));
    out[0..n].* = result;
}

/// Applies the Gaborish convolution to one channel, from `input` into `output`.
pub fn gaborish(allocator: std.mem.Allocator, input: FloatGrid, output: FloatGrid, weights: [2]f32) Error!void {
    var padded = try Padded.init(allocator, input.width, input.height, 1);
    defer padded.deinit(allocator);
    padded.fill(input);
    const global_weight = 1.0 / (1.0 + weights[0] * 4.0 + weights[1] * 4.0);
    const width = input.width;
    for (0..input.height) |y| {
        const iy: isize = @intCast(y);
        const top = padded.rowPtr(iy - 1);
        const center = padded.rowPtr(iy);
        const bottom = padded.rowPtr(iy + 1);
        const out = output.row(y);
        var x: usize = 0;
        while (x + vec_len <= width) : (x += vec_len) gaborLanes(vec_len, top + x, center + x, bottom + x, out[x..], weights, global_weight);
        while (x < width) : (x += 1) gaborLanes(1, top + x, center + x, bottom + x, out[x..], weights, global_weight);
    }
}

//------------------------------------------------------------------------------
// Edge-preserving filter

const Offset = struct { x: i32, y: i32 };

const epf_kernel_1 = [_]Offset{ .{ .x = 0, .y = -1 }, .{ .x = 0, .y = 1 }, .{ .x = -1, .y = 0 }, .{ .x = 1, .y = 0 } };
const epf_kernel_2 = [_]Offset{
    .{ .x = 0, .y = -2 }, .{ .x = -1, .y = -1 }, .{ .x = 0, .y = -1 }, .{ .x = 1, .y = -1 },
    .{ .x = -2, .y = 0 }, .{ .x = -1, .y = 0 },  .{ .x = 1, .y = 0 },  .{ .x = 2, .y = 0 },
    .{ .x = -1, .y = 1 }, .{ .x = 0, .y = 1 },   .{ .x = 1, .y = 1 },  .{ .x = 0, .y = 2 },
};
const epf_dist_0 = [_]Offset{ .{ .x = 0, .y = -1 }, .{ .x = 1, .y = 0 }, .{ .x = 0, .y = 0 }, .{ .x = -1, .y = 0 }, .{ .x = 0, .y = 1 } };
const epf_dist_1 = [_]Offset{ .{ .x = 0, .y = -1 }, .{ .x = 0, .y = 0 }, .{ .x = 0, .y = 1 }, .{ .x = -1, .y = 0 }, .{ .x = 1, .y = 0 } };
const epf_dist_2 = [_]Offset{.{ .x = 0, .y = 0 }};

/// The farthest tap of any stage: kernel offsets of 2 plus distance offsets of 1.
const epf_border = 3;

/// Sigma of each 8x8 block of the frame, looked up from the LF groups.
pub const SigmaSource = struct {
    /// Per LF group, the sigma grid of its blocks (null when absent).
    grids: []const ?*const FloatPlane,
    lf_groups_per_row: usize,
    group_dim: usize,
    /// Sigma of blocks without metadata (Modular frames).
    default_sigma: f32,

    fn sigma(self: SigmaSource, block_x: usize, block_y: usize) f32 {
        const gx = block_x / self.group_dim;
        const gy = block_y / self.group_dim;
        const idx = gy * self.lf_groups_per_row + gx;
        if (idx < self.grids.len) {
            if (self.grids[idx]) |g| {
                const ix = block_x % self.group_dim;
                const iy = block_y % self.group_dim;
                if (ix < g.width and iy < g.height) return g.row(iy)[ix];
            }
        }
        return self.default_sigma;
    }
};

/// Adds a kernel tap to the running sums with the weight of its distance.
inline fn addTap(comptime n: usize, tap_rows: [3][*]const f32, comptime dx: i32, dist: @Vector(n, f32), mult: @Vector(n, f32), sums: *[3]@Vector(n, f32), sum_weights: *@Vector(n, f32)) void {
    const V = @Vector(n, f32);
    const weight = @max(@mulAdd(V, dist, mult, @splat(1.0)), @as(V, @splat(0.0)));
    sum_weights.* += weight;
    inline for (0..3) |c| sums[c] = @mulAdd(V, weight, tap(n, tap_rows[c], dx), sums[c]);
}

/// Stage 0: twelve taps within a radius of two, each weighted by the
/// distance of the 5-sample crosses around the tap and the centre.
inline fn epf0Lanes(comptime n: usize, rows: *const [3][2 * epf_border + 1][*]const f32, mult: @Vector(n, f32), channel_scale: [3]f32, sums: *[3]@Vector(n, f32), sum_weights: *@Vector(n, f32)) void {
    @setEvalBranchQuota(10_000);
    const V = @Vector(n, f32);
    const kernel = epf_kernel_2;
    const cross = epf_dist_0;
    inline for (kernel) |k| {
        var dist: V = @splat(0.0);
        inline for (0..3) |c| {
            var acc: V = @splat(0.0);
            inline for (cross) |d| {
                acc += @abs(tap(n, rows[c][epf_border + k.y + d.y], k.x + d.x) - tap(n, rows[c][epf_border + d.y], d.x));
            }
            dist = @mulAdd(V, acc, @splat(channel_scale[c]), dist);
        }
        addTap(n, .{ rows[0][epf_border + k.y], rows[1][epf_border + k.y], rows[2][epf_border + k.y] }, k.x, dist, mult, sums, sum_weights);
    }
}

/// Stage 1: the four direct neighbours, each weighted by the distance of the
/// crosses around it and the centre; the absolute differences shared between
/// crosses are computed once (libjxl's formulation).
inline fn epf1Lanes(comptime n: usize, rows: *const [3][2 * epf_border + 1][*]const f32, mult: @Vector(n, f32), channel_scale: [3]f32, sums: *[3]@Vector(n, f32), sum_weights: *@Vector(n, f32)) void {
    const V = @Vector(n, f32);
    var sad0: V = @splat(0.0);
    var sad1: V = @splat(0.0);
    var sad2: V = @splat(0.0);
    var sad3: V = @splat(0.0);
    inline for (0..3) |c| {
        const r = rows[c];
        const p20 = tap(n, r[epf_border - 2], 0);
        const p21 = tap(n, r[epf_border - 1], 0);
        var sad0c = @abs(p20 - p21);
        const p11 = tap(n, r[epf_border - 1], -1);
        var sad1c = @abs(p11 - p21);
        const p31 = tap(n, r[epf_border - 1], 1);
        var sad2c = @abs(p31 - p21);
        const p02 = tap(n, r[epf_border], -2);
        const p12 = tap(n, r[epf_border], -1);
        sad1c += @abs(p02 - p12);
        sad0c += @abs(p11 - p12);
        const p22 = tap(n, r[epf_border], 0);
        var t = @abs(p12 - p22);
        sad1c += t;
        sad2c += t;
        t = @abs(p22 - p21);
        var sad3c = t;
        sad0c += t;
        const p32 = tap(n, r[epf_border], 1);
        sad0c += @abs(p31 - p32);
        t = @abs(p22 - p32);
        sad1c += t;
        sad2c += t;
        const p42 = tap(n, r[epf_border], 2);
        sad2c += @abs(p42 - p32);
        const p13 = tap(n, r[epf_border + 1], -1);
        sad3c += @abs(p13 - p12);
        const p23 = tap(n, r[epf_border + 1], 0);
        t = @abs(p22 - p23);
        sad0c += t;
        sad3c += t;
        sad1c += @abs(p13 - p23);
        const p33 = tap(n, r[epf_border + 1], 1);
        sad2c += @abs(p33 - p23);
        sad3c += @abs(p33 - p32);
        const p24 = tap(n, r[epf_border + 2], 0);
        sad3c += @abs(p24 - p23);
        const scale: V = @splat(channel_scale[c]);
        sad0 = @mulAdd(V, sad0c, scale, sad0);
        sad1 = @mulAdd(V, sad1c, scale, sad1);
        sad2 = @mulAdd(V, sad2c, scale, sad2);
        sad3 = @mulAdd(V, sad3c, scale, sad3);
    }
    addTap(n, .{ rows[0][epf_border - 1], rows[1][epf_border - 1], rows[2][epf_border - 1] }, 0, sad0, mult, sums, sum_weights);
    addTap(n, .{ rows[0][epf_border], rows[1][epf_border], rows[2][epf_border] }, -1, sad1, mult, sums, sum_weights);
    addTap(n, .{ rows[0][epf_border], rows[1][epf_border], rows[2][epf_border] }, 1, sad2, mult, sums, sum_weights);
    addTap(n, .{ rows[0][epf_border + 1], rows[1][epf_border + 1], rows[2][epf_border + 1] }, 0, sad3, mult, sums, sum_weights);
}

/// Stage 2: the four direct neighbours weighted by their own distance to the centre.
inline fn epf2Lanes(comptime n: usize, rows: *const [3][2 * epf_border + 1][*]const f32, mult: @Vector(n, f32), channel_scale: [3]f32, centers: [3]@Vector(n, f32), sums: *[3]@Vector(n, f32), sum_weights: *@Vector(n, f32)) void {
    const V = @Vector(n, f32);
    inline for (epf_kernel_1) |k| {
        const tap_rows = [3][*]const f32{ rows[0][epf_border + k.y], rows[1][epf_border + k.y], rows[2][epf_border + k.y] };
        var dist: V = @splat(0.0);
        inline for (0..3) |c| dist = @mulAdd(V, @abs(tap(n, tap_rows[c], k.x) - centers[c]), @splat(channel_scale[c]), dist);
        addTap(n, tap_rows, k.x, dist, mult, sums, sum_weights);
    }
}

/// Filters `n` samples at (`x`, `y`) of every channel.
inline fn epfLanes(comptime n: usize, comptime step: usize, input: *const [3]Padded, y: usize, x: usize, output: *[3]Padded, sigma_row: []const f32, mult_row: []const f32, channel_scale: [3]f32) void {
    const V = @Vector(n, f32);
    const iy: isize = @intCast(y);
    var rows: [3][2 * epf_border + 1][*]const f32 = undefined;
    inline for (0..3) |c| {
        inline for (0..2 * epf_border + 1) |r| rows[c][r] = input[c].rowPtr(iy + @as(isize, r) - epf_border) + x;
    }
    const sigma: V = sigma_row[x..][0..n].*;
    const mult: V = mult_row[x..][0..n].*;
    const skip = sigma < @as(V, @splat(0.3));

    var centers: [3]V = undefined;
    inline for (0..3) |c| centers[c] = tap(n, rows[c][epf_border], 0);
    var sums = centers;
    var sum_weights: V = @splat(1.0);
    switch (step) {
        0 => epf0Lanes(n, &rows, mult, channel_scale, &sums, &sum_weights),
        1 => epf1Lanes(n, &rows, mult, channel_scale, &sums, &sum_weights),
        else => epf2Lanes(n, &rows, mult, channel_scale, centers, &sums, &sum_weights),
    }
    inline for (0..3) |c| {
        const out = output[c].rowPtr(iy) + x;
        out[0..n].* = @select(f32, skip, centers[c], sums[c] / sum_weights);
    }
}

fn epfStage(comptime step: usize, input: *const [3]Padded, output: *[3]Padded, sigmas: SigmaSource, params: *const frame.Epf, sigma_row: []f32, mult_row: []f32) void {
    const step_multiplier: f32 = if (step == 0) params.sigma.pass0_sigma_scale else if (step == 2) params.sigma.pass2_sigma_scale else 1.0;
    const border_sad_mul = params.sigma.border_sad_mul;
    const neg_inv_sigma_base: f32 = 6.6 * (std.math.sqrt1_2 - 1.0);
    const width = input[0].width;
    for (0..input[0].height) |y| {
        // Sigma of the blocks on this row, with the larger multiplier on block borders.
        const is_y_border = (y + 1) & 0b110 == 0;
        for (sigma_row, mult_row, 0..) |*s, *m, x| {
            const sigma = sigmas.sigma(x / 8, y / 8);
            const border = is_y_border or (x & 7) == 0 or (x & 7) == 7;
            const sm = if (border) step_multiplier * border_sad_mul else step_multiplier;
            s.* = sigma;
            m.* = neg_inv_sigma_base / sigma * sm;
        }
        var x: usize = 0;
        while (x + vec_len <= width) : (x += vec_len) epfLanes(vec_len, step, input, y, x, output, sigma_row, mult_row, params.channel_scale);
        while (x < width) : (x += 1) epfLanes(1, step, input, y, x, output, sigma_row, mult_row, params.channel_scale);
    }
    for (output) |*p| p.mirrorBorders();
}

/// Applies the edge-preserving filter stages to three colour planes in place.
pub fn edgePreserving(allocator: std.mem.Allocator, planes: [3]*FloatPlane, sigmas: SigmaSource, params: *const frame.Epf) Error!void {
    const width = planes[0].width;
    const height = planes[0].height;
    var padded: [2][3]Padded = undefined;
    var built: usize = 0;
    defer for (0..built) |i| padded[i / 3][i % 3].deinit(allocator);
    for (&padded) |*set| {
        for (set) |*p| {
            p.* = try Padded.init(allocator, width, height, epf_border);
            built += 1;
        }
    }
    const sigma_row = try allocator.alloc(f32, width);
    defer allocator.free(sigma_row);
    const mult_row = try allocator.alloc(f32, width);
    defer allocator.free(mult_row);

    for (&padded[0], planes) |*p, src| p.fill(src.view());
    var current: *[3]Padded = &padded[0];
    var next: *[3]Padded = &padded[1];
    const stages = [_]?usize{ if (params.iters == 3) 0 else null, 1, if (params.iters >= 2) 2 else null };
    for (stages) |maybe_stage| {
        const stage = maybe_stage orelse continue;
        switch (stage) {
            0 => epfStage(0, current, next, sigmas, params, sigma_row, mult_row),
            1 => epfStage(1, current, next, sigmas, params, sigma_row, mult_row),
            else => epfStage(2, current, next, sigmas, params, sigma_row, mult_row),
        }
        std.mem.swap(*[3]Padded, &current, &next);
    }
    for (planes, current) |dst, src| {
        for (0..height) |y| @memcpy(dst.row(y), src.view().row(y));
    }
}

test "mirror" {
    try std.testing.expectEqual(@as(usize, 0), mirror(-1, 5));
    try std.testing.expectEqual(@as(usize, 1), mirror(-2, 5));
    try std.testing.expectEqual(@as(usize, 4), mirror(5, 5));
    try std.testing.expectEqual(@as(usize, 3), mirror(6, 5));
    try std.testing.expectEqual(@as(usize, 2), mirror(2, 5));
}

test "padded planes mirror their borders" {
    var plane = try FloatPlane.init(std.testing.allocator, 3, 2);
    defer plane.deinit(std.testing.allocator);
    for (plane.data, 0..) |*v, i| v.* = @floatFromInt(i);
    var padded = try Padded.init(std.testing.allocator, 3, 2, 2);
    defer padded.deinit(std.testing.allocator);
    padded.fill(plane.view());
    // Row 0 is 0 1 2, mirrored to 1 0 | 0 1 2 | 2 1.
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 0, 0, 1, 2, 2, 1 }, padded.paddedRow(0));
    // The row above the top mirrors row 0, two above mirrors row 1.
    try std.testing.expectEqualSlices(f32, padded.paddedRow(0), padded.paddedRow(-1));
    try std.testing.expectEqualSlices(f32, padded.paddedRow(1), padded.paddedRow(-2));
    try std.testing.expectEqualSlices(f32, padded.paddedRow(1), padded.paddedRow(2));
}

test "gaborish keeps flat areas flat" {
    var input = try FloatPlane.init(std.testing.allocator, 5, 4);
    defer input.deinit(std.testing.allocator);
    var output = try FloatPlane.init(std.testing.allocator, 5, 4);
    defer output.deinit(std.testing.allocator);
    @memset(input.data, 0.25);
    try gaborish(std.testing.allocator, input.view(), output.view(), .{ 0.115169525, 0.061248592 });
    for (output.data) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.25), v, 1e-6);
}

//------------------------------------------------------------------------------
// Upsampling

/// Upsamples a plane by 2, 4 or 8 with the non-separable 5x5 kernels of the
/// image header (`weights` are the 15, 55 or 210 unique weights).
pub fn upsample(allocator: std.mem.Allocator, input: FloatGrid, comptime k: usize, weights: []const f32) Error!FloatPlane {
    const mat_n = k / 2;
    const padding = 2;
    const src_width = input.width;
    const src_height = input.height;
    const padded_width = src_width + 2 * padding;
    const padded_height = src_height + 2 * padding;

    const padded = try allocator.alloc(f32, padded_width * padded_height);
    defer allocator.free(padded);
    for (0..padded_height) |py| {
        const sy = mirror(@as(isize, @intCast(py)) - padding, src_height);
        const row = input.row(sy);
        for (0..padded_width) |px| {
            const sx = mirror(@as(isize, @intCast(px)) - padding, src_width);
            padded[py * padded_width + px] = row[sx];
        }
    }

    // The unique weights fill the upper triangle of a symmetric matrix of
    // (mat_n * 5)^2 entries, one 5x5 kernel per output sub-position.
    var kernels: [k * k / 4][25]f32 = undefined;
    for (&kernels) |*kernel| kernel.* = @splat(0);
    var weight_idx: usize = 0;
    for (0..5 * mat_n) |y| {
        const mat_y = y / 5;
        const ky = y % 5;
        for (y..5 * mat_n) |x| {
            const mat_x = x / 5;
            const kx = x % 5;
            const w = weights[weight_idx];
            weight_idx += 1;
            kernels[mat_y * mat_n + mat_x][ky * 5 + kx] = w;
            kernels[mat_x * mat_n + mat_y][kx * 5 + ky] = w;
        }
    }

    const out_width = src_width * k;
    const out_height = src_height * k;
    var out = try FloatPlane.init(allocator, out_width, out_height);
    errdefer out.deinit(allocator);
    for (0..out_height) |y| {
        const ref_y = y / k;
        const mat_y = @min(y % k, k - y % k - 1);
        const flip_v = y % k >= mat_n;
        const out_row = out.row(y);
        for (0..out_width) |x| {
            const ref_x = x / k;
            const mat_x = @min(x % k, k - x % k - 1);
            const flip_h = x % k >= mat_n;
            const kernel = &kernels[mat_y * mat_n + mat_x];
            var sum: f32 = 0;
            var lo: f32 = std.math.inf(f32);
            var hi: f32 = -std.math.inf(f32);
            for (0..5) |iy| {
                const ky = if (flip_v) 4 - iy else iy;
                const src_row = padded[(ref_y + iy) * padded_width ..];
                for (0..5) |ix| {
                    const kx = if (flip_h) 4 - ix else ix;
                    const sample = src_row[ref_x + ix];
                    sum += kernel[ky * 5 + kx] * sample;
                    lo = @min(lo, sample);
                    hi = @max(hi, sample);
                }
            }
            out_row[x] = if (std.math.isFinite(lo)) std.math.clamp(sum, lo, hi) else std.math.nan(f32);
        }
    }
    return out;
}

/// Upsamples by `factor` (2, 4 or 8), applying the 8x kernel for each
/// factor of 8 and the 2x or 4x kernel for the remainder.
pub fn upsampleByFactor(allocator: std.mem.Allocator, input: FloatGrid, shift: u32, metadata: *const @import("headers.zig").ImageMetadata) Error!FloatPlane {
    std.debug.assert(shift > 0);
    var current: ?FloatPlane = null;
    errdefer if (current) |*c| c.deinit(allocator);
    var view = input;
    var remaining = shift;
    while (remaining >= 3) : (remaining -= 3) {
        const next = try upsample(allocator, view, 8, &metadata.up8_weights);
        if (current) |*c| c.deinit(allocator);
        current = next;
        view = next.view();
    }
    if (remaining == 1) {
        const next = try upsample(allocator, view, 2, &metadata.up2_weights);
        if (current) |*c| c.deinit(allocator);
        current = next;
    } else if (remaining == 2) {
        const next = try upsample(allocator, view, 4, &metadata.up4_weights);
        if (current) |*c| c.deinit(allocator);
        current = next;
    }
    return current.?;
}

test "2x upsampling of a flat plane stays flat" {
    var input = try FloatPlane.init(std.testing.allocator, 3, 2);
    defer input.deinit(std.testing.allocator);
    @memset(input.data, 0.5);
    const headers = @import("headers.zig");
    const meta = headers.ImageMetadata{};
    var out = try upsampleByFactor(std.testing.allocator, input.view(), 1, &meta);
    defer out.deinit(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 6), out.width);
    try std.testing.expectEqual(@as(usize, 4), out.height);
    for (out.data) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.5), v, 1e-5);
}
