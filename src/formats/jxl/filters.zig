//! Restoration filters of VarDCT and lossy Modular frames (ISO/IEC 18181-1,
//! clause J): the Gaborish 3x3 convolution and the edge-preserving filter
//! with its up to three stages.
//!
//! Port of jxl-oxide (crates/jxl-render/src/filter); the kernels run on
//! `@Vector` lanes over rings of rows copied with mirrored borders, and the
//! stages of a strip of rows run in lockstep, filtering the planes in place.

const std = @import("std");
const Image = @import("../../Image.zig");
const frame = @import("frame.zig");
const grid = @import("grid.zig");
const parallel = @import("parallel.zig");

pub const Error = Image.ReadError;

const FloatPlane = grid.Plane(f32);
const FloatGrid = grid.View(f32);

//------------------------------------------------------------------------------
// Row rings

const vec_len = std.simd.suggestVectorLength(f32) orelse 4;

/// The pitch, in samples, of rows that kernels read together: whole cache
/// lines plus one, so that the rows fall into different sets of the L1
/// cache instead of aliasing each other.
fn rowPitch(samples: usize) usize {
    const line = 64 / @sizeOf(f32);
    return (samples + 2 * line - 1) / (2 * line) * (2 * line) + line;
}

/// A ring of copies of plane rows with mirrored borders on the left and
/// right, so that kernels read their taps from plain pointers. Rows are
/// addressed by their row index; rows outside the plane mirror into it.
const RowRing = struct {
    data: []f32,
    stride: usize,
    width: usize,
    height: usize,
    border: usize,
    /// Rows kept at once; a row stays until `capacity` newer rows arrive.
    capacity: usize,

    fn init(allocator: std.mem.Allocator, width: usize, height: usize, border: usize, capacity: usize) Error!RowRing {
        const stride = rowPitch(width + 2 * border);
        return .{ .data = try allocator.alloc(f32, stride * capacity), .stride = stride, .width = width, .height = height, .border = border, .capacity = capacity };
    }

    fn deinit(self: *RowRing, allocator: std.mem.Allocator) void {
        allocator.free(self.data);
        self.* = undefined;
    }

    /// Pointer to sample (0, `y`) of the slot of row `y`.
    inline fn rowPtr(self: *const RowRing, y: isize) [*]f32 {
        const slot: usize = @intCast(@mod(y, @as(isize, @intCast(self.capacity))));
        return self.data.ptr + slot * self.stride + self.border;
    }

    /// Pointer to the row `y` reads as, mirrored into the plane.
    inline fn mirroredRow(self: *const RowRing, y: isize) [*]const f32 {
        return self.rowPtr(@intCast(mirror(y, self.height)));
    }

    /// Fills the left and right borders of the slot of row `y`.
    fn mirrorBorders(self: *RowRing, y: isize) void {
        const row = self.rowPtr(y);
        for (0..self.border) |i| {
            (row - (i + 1))[0] = row[mirror(-@as(isize, @intCast(i + 1)), self.width)];
            row[self.width + i] = row[mirror(@intCast(self.width + i), self.width)];
        }
    }

    /// Copies plane row `y` into its slot.
    fn load(self: *RowRing, src: FloatGrid, y: usize) void {
        @memcpy(self.rowPtr(@intCast(y))[0..self.width], src.row(y));
        self.mirrorBorders(@intCast(y));
    }
};

/// A padded row pointer moved by a compile-time offset.
inline fn offsetPtr(row: anytype, comptime dx: i32) @TypeOf(row) {
    return if (dx >= 0) row + dx else row - @as(usize, -dx);
}

/// Loads `n` samples starting `dx` after sample `x` of a padded row.
inline fn tap(comptime n: usize, row: [*]const f32, x: usize, comptime dx: i32) @Vector(n, f32) {
    return offsetPtr(row + x, dx)[0..n].*;
}

/// Stores `n` samples starting `dx` after sample `x` of a padded row.
inline fn store(comptime n: usize, row: [*]f32, x: usize, comptime dx: i32, samples: @Vector(n, f32)) void {
    offsetPtr(row + x, dx)[0..n].* = samples;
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

inline fn gaborLanes(comptime n: usize, top: [*]const f32, center: [*]const f32, bottom: [*]const f32, out: [*]f32, x: usize, weights: [2]f32, global_weight: f32) void {
    const V = @Vector(n, f32);
    const sum_side = tap(n, top, x, 0) + tap(n, center, x, -1) + tap(n, center, x, 1) + tap(n, bottom, x, 0);
    const sum_diag = tap(n, top, x, -1) + tap(n, top, x, 1) + tap(n, bottom, x, -1) + tap(n, bottom, x, 1);
    const result = (tap(n, center, x, 0) + sum_side * @as(V, @splat(weights[0])) + sum_diag * @as(V, @splat(weights[1]))) * @as(V, @splat(global_weight));
    store(n, out, x, 0, result);
}

/// One output row of the Gaborish convolution from three padded rows.
fn gaborRow(top: [*]const f32, center: [*]const f32, bottom: [*]const f32, out: [*]f32, width: usize, weights: [2]f32) void {
    const global_weight = 1.0 / (1.0 + weights[0] * 4.0 + weights[1] * 4.0);
    var x: usize = 0;
    while (x + vec_len <= width) : (x += vec_len) gaborLanes(vec_len, top, center, bottom, out, x, weights, global_weight);
    while (x < width) : (x += 1) gaborLanes(1, top, center, bottom, out, x, weights, global_weight);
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

/// Half of the stage-0 kernel: every tap of `epf_kernel_2` is one of these
/// directions or its negation.
const epf0_directions = [_]Offset{ .{ .x = 0, .y = 1 }, .{ .x = 1, .y = 1 }, .{ .x = -1, .y = 1 }, .{ .x = 0, .y = 2 }, .{ .x = 1, .y = 0 }, .{ .x = 2, .y = 0 } };

const Direction = struct { index: usize, positive: bool };

/// The direction a stage-0 kernel tap lies in.
fn direction(offset: Offset) Direction {
    for (epf0_directions, 0..) |d, i| {
        if (d.x == offset.x and d.y == offset.y) return .{ .index = i, .positive = true };
        if (d.x == -offset.x and d.y == -offset.y) return .{ .index = i, .positive = false };
    }
    unreachable;
}

/// The farthest tap of any stage: kernel offsets of 2 plus distance offsets of 1.
const epf_border = 3;

/// Columns of mirrored border the row rings keep: the stage-0 differences
/// are computed `epf_border` columns out and reach two further.
const ring_border = epf_border + 2;

/// The padded rows around an output row, per channel.
const EpfRows = [3][2 * epf_border + 1][*]const f32;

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

/// The sigma of the samples of one block row and the multipliers of their
/// distances, computed once per block row of a stage. The multiplier is
/// larger on the border samples of every block: the outer columns of the
/// inner rows, and all of the outer rows.
const SigmaRows = struct {
    block_row: ?usize = null,
    sigma: []f32,
    inner: []f32,
    border: []f32,

    fn init(allocator: std.mem.Allocator, width: usize) Error!SigmaRows {
        const data = try allocator.alloc(f32, 3 * width);
        return .{ .sigma = data[0..width], .inner = data[width .. 2 * width], .border = data[2 * width ..] };
    }

    fn deinit(self: *SigmaRows, allocator: std.mem.Allocator) void {
        allocator.free(self.sigma.ptr[0 .. 3 * self.sigma.len]);
        self.* = undefined;
    }

    /// The multipliers of row `y`, refreshed when it starts a new block row.
    fn update(self: *SigmaRows, y: usize, sigmas: SigmaSource, params: *const frame.Epf, step_multiplier: f32) []const f32 {
        const block_row = y / 8;
        if (self.block_row == null or self.block_row.? != block_row) {
            self.block_row = block_row;
            const neg_inv_sigma_base: f32 = 6.6 * (std.math.sqrt1_2 - 1.0);
            const inner = step_multiplier;
            const border = step_multiplier * params.sigma.border_sad_mul;
            const width = self.sigma.len;
            var bx: usize = 0;
            while (bx * 8 < width) : (bx += 1) {
                const sigma = sigmas.sigma(bx, block_row);
                const inv = neg_inv_sigma_base / sigma;
                const x0 = bx * 8;
                const len = @min(8, width - x0);
                @memset(self.sigma[x0 .. x0 + len], sigma);
                @memset(self.border[x0 .. x0 + len], inv * border);
                const m = self.inner[x0 .. x0 + len];
                @memset(m, inv * inner);
                m[0] = inv * border;
                if (len == 8) m[7] = inv * border;
            }
        }
        return if ((y + 1) & 0b110 == 0) self.border else self.inner;
    }
};

/// Adds the kernel tap at (`dx`, `dy`) to the running sums with the weight
/// of its distance.
inline fn addTap(comptime n: usize, rows: *const EpfRows, comptime dy: i32, comptime dx: i32, x: usize, dist: @Vector(n, f32), mult: @Vector(n, f32), sums: *[3]@Vector(n, f32), sum_weights: *@Vector(n, f32)) void {
    const V = @Vector(n, f32);
    const weight = @max(@mulAdd(V, dist, mult, @splat(1.0)), @as(V, @splat(0.0)));
    sum_weights.* += weight;
    inline for (0..3) |c| sums[c] = @mulAdd(V, weight, tap(n, rows[c][epf_border + dy], x, dx), sums[c]);
}

/// The distances of stage 0, computed incrementally. The distance of a tap
/// is the sum over the 5-sample cross of the channel-weighted absolute
/// differences between the samples at the tap's offset, so the differences
/// of one direction serve every cross they fall in, and the taps in the
/// opposite direction read the same sums shifted back. Per direction, three
/// rows of differences and three rows of cross sums are kept.
const Epf0Distances = struct {
    diffs: []f32,
    crosses: []f32,
    /// Columns computed per row, and the pitch of the rows.
    columns: usize,
    stride: usize,
    /// The next row whose differences are computed.
    next: isize,

    /// Columns computed on each side of the plane: the crosses of the edge
    /// taps reach two columns out, their differences one more.
    const pad = epf_border;

    fn init(allocator: std.mem.Allocator, width: usize) Error!Epf0Distances {
        const columns = width + 2 * pad;
        const stride = rowPitch(columns);
        const diffs = try allocator.alloc(f32, epf0_directions.len * 3 * stride);
        errdefer allocator.free(diffs);
        const crosses = try allocator.alloc(f32, epf0_directions.len * 3 * stride);
        return .{ .diffs = diffs, .crosses = crosses, .columns = columns, .stride = stride, .next = 0 };
    }

    /// Starts over for a strip whose first output row is `first_row`.
    fn reset(self: *Epf0Distances, first_row: isize) void {
        self.next = first_row - epf_border;
    }

    fn deinit(self: *Epf0Distances, allocator: std.mem.Allocator) void {
        allocator.free(self.diffs);
        allocator.free(self.crosses);
        self.* = undefined;
    }

    /// Pointer to the first padded column of row `y` of direction `d`.
    inline fn row(self: *const Epf0Distances, data: []f32, d: usize, y: isize) [*]f32 {
        const slot: usize = @intCast(@mod(y, 3));
        return data.ptr + (d * 3 + slot) * self.stride;
    }

    /// Brings the cross sums up to date for output row `y`, whose padded
    /// input rows are `rows`; rows are produced in order.
    fn advance(self: *Epf0Distances, rows: *const EpfRows, y: isize, channel_scale: [3]f32) void {
        while (self.next <= y + 1) : (self.next += 1) {
            self.differences(rows, @intCast(self.next - y + epf_border), self.next, channel_scale);
            if (self.next - 1 >= y - 2) self.crossSums(self.next - 1);
        }
    }

    /// The differences of row `y`, which is entry `base` of `rows`.
    fn differences(self: *Epf0Distances, rows: *const EpfRows, base: usize, y: isize, channel_scale: [3]f32) void {
        var x: usize = 0;
        while (x + vec_len <= self.columns) : (x += vec_len) self.differenceLanes(vec_len, rows, base, y, x, channel_scale);
        while (x < self.columns) : (x += 1) self.differenceLanes(1, rows, base, y, x, channel_scale);
    }

    inline fn differenceLanes(self: *Epf0Distances, comptime n: usize, rows: *const EpfRows, base: usize, y: isize, x: usize, channel_scale: [3]f32) void {
        const V = @Vector(n, f32);
        // Padded column `x` is plane column `x - pad`.
        var centers: [3]V = undefined;
        inline for (0..3) |c| centers[c] = tap(n, rows[c][base] - pad, x, 0);
        inline for (epf0_directions, 0..) |d, i| {
            var diff: V = @splat(0.0);
            inline for (0..3) |c| {
                const sample = tap(n, rows[c][base + @as(usize, @intCast(d.y))] - pad, x, d.x);
                diff = @mulAdd(V, @abs(sample - centers[c]), @splat(channel_scale[c]), diff);
            }
            store(n, self.row(self.diffs, i, y), x, 0, diff);
        }
    }

    /// The cross sums of row `y` from the differences of it and its neighbours.
    fn crossSums(self: *Epf0Distances, y: isize) void {
        const end = self.columns - 1;
        for (0..epf0_directions.len) |d| {
            const above = self.row(self.diffs, d, y - 1);
            const mid = self.row(self.diffs, d, y);
            const below = self.row(self.diffs, d, y + 1);
            const out = self.row(self.crosses, d, y);
            var x: usize = 1;
            while (x + vec_len <= end) : (x += vec_len) crossLanes(vec_len, above, mid, below, out, x);
            while (x < end) : (x += 1) crossLanes(1, above, mid, below, out, x);
        }
    }

    inline fn crossLanes(comptime n: usize, above: [*]const f32, mid: [*]const f32, below: [*]const f32, out: [*]f32, x: usize) void {
        const sum = tap(n, above, x, 0) + tap(n, mid, x, 1) + tap(n, mid, x, 0) + tap(n, mid, x, -1) + tap(n, below, x, 0);
        store(n, out, x, 0, sum);
    }

    /// The distance rows of the twelve taps of output row `y`, at column 0:
    /// a tap along a direction reads the cross sums of the row, a tap
    /// against it the sums of the row the direction leads to, shifted back.
    fn distanceRows(self: *const Epf0Distances, y: isize) [epf_kernel_2.len][*]const f32 {
        var result: [epf_kernel_2.len][*]const f32 = undefined;
        inline for (epf_kernel_2, 0..) |t, i| {
            const d = comptime direction(t);
            const k = epf0_directions[d.index];
            result[i] = if (d.positive) self.row(self.crosses, d.index, y) + pad else offsetPtr(self.row(self.crosses, d.index, y - k.y) + pad, -k.x);
        }
        return result;
    }
};

/// Stage 0: twelve taps within a radius of two, each weighted by the
/// distance of the 5-sample crosses around the tap and the centre.
inline fn epf0Lanes(comptime n: usize, rows: *const EpfRows, dists: *const [epf_kernel_2.len][*]const f32, x: usize, mult: @Vector(n, f32), sums: *[3]@Vector(n, f32), sum_weights: *@Vector(n, f32)) void {
    inline for (epf_kernel_2, 0..) |k, i| {
        addTap(n, rows, k.y, k.x, x, tap(n, dists[i], x, 0), mult, sums, sum_weights);
    }
}

/// Stage 1: the four direct neighbours, each weighted by the distance of the
/// crosses around it and the centre; the absolute differences shared between
/// crosses are computed once (libjxl's formulation).
inline fn epf1Lanes(comptime n: usize, rows: *const EpfRows, x: usize, mult: @Vector(n, f32), channel_scale: [3]f32, sums: *[3]@Vector(n, f32), sum_weights: *@Vector(n, f32)) void {
    const V = @Vector(n, f32);
    var sad0: V = @splat(0.0);
    var sad1: V = @splat(0.0);
    var sad2: V = @splat(0.0);
    var sad3: V = @splat(0.0);
    inline for (0..3) |c| {
        const r = rows[c];
        const p20 = tap(n, r[epf_border - 2], x, 0);
        const p21 = tap(n, r[epf_border - 1], x, 0);
        var sad0c = @abs(p20 - p21);
        const p11 = tap(n, r[epf_border - 1], x, -1);
        var sad1c = @abs(p11 - p21);
        const p31 = tap(n, r[epf_border - 1], x, 1);
        var sad2c = @abs(p31 - p21);
        const p02 = tap(n, r[epf_border], x, -2);
        const p12 = tap(n, r[epf_border], x, -1);
        sad1c += @abs(p02 - p12);
        sad0c += @abs(p11 - p12);
        const p22 = tap(n, r[epf_border], x, 0);
        var t = @abs(p12 - p22);
        sad1c += t;
        sad2c += t;
        t = @abs(p22 - p21);
        var sad3c = t;
        sad0c += t;
        const p32 = tap(n, r[epf_border], x, 1);
        sad0c += @abs(p31 - p32);
        t = @abs(p22 - p32);
        sad1c += t;
        sad2c += t;
        const p42 = tap(n, r[epf_border], x, 2);
        sad2c += @abs(p42 - p32);
        const p13 = tap(n, r[epf_border + 1], x, -1);
        sad3c += @abs(p13 - p12);
        const p23 = tap(n, r[epf_border + 1], x, 0);
        t = @abs(p22 - p23);
        sad0c += t;
        sad3c += t;
        sad1c += @abs(p13 - p23);
        const p33 = tap(n, r[epf_border + 1], x, 1);
        sad2c += @abs(p33 - p23);
        sad3c += @abs(p33 - p32);
        const p24 = tap(n, r[epf_border + 2], x, 0);
        sad3c += @abs(p24 - p23);
        const scale: V = @splat(channel_scale[c]);
        sad0 = @mulAdd(V, sad0c, scale, sad0);
        sad1 = @mulAdd(V, sad1c, scale, sad1);
        sad2 = @mulAdd(V, sad2c, scale, sad2);
        sad3 = @mulAdd(V, sad3c, scale, sad3);
    }
    addTap(n, rows, -1, 0, x, sad0, mult, sums, sum_weights);
    addTap(n, rows, 0, -1, x, sad1, mult, sums, sum_weights);
    addTap(n, rows, 0, 1, x, sad2, mult, sums, sum_weights);
    addTap(n, rows, 1, 0, x, sad3, mult, sums, sum_weights);
}

/// Stage 2: the four direct neighbours weighted by their own distance to the centre.
inline fn epf2Lanes(comptime n: usize, rows: *const EpfRows, x: usize, mult: @Vector(n, f32), channel_scale: [3]f32, centers: [3]@Vector(n, f32), sums: *[3]@Vector(n, f32), sum_weights: *@Vector(n, f32)) void {
    const V = @Vector(n, f32);
    inline for (epf_kernel_1) |k| {
        var dist: V = @splat(0.0);
        inline for (0..3) |c| dist = @mulAdd(V, @abs(tap(n, rows[c][epf_border + k.y], x, k.x) - centers[c]), @splat(channel_scale[c]), dist);
        addTap(n, rows, k.y, k.x, x, dist, mult, sums, sum_weights);
    }
}

/// The distance rows a stage reads: only stage 0 precomputes them.
fn DistanceRows(comptime step: usize) type {
    return if (step == 0) *const [epf_kernel_2.len][*]const f32 else void;
}

/// Filters `n` samples at `x` of every channel from the seven padded rows
/// around the current one.
inline fn epfLanes(comptime n: usize, comptime step: usize, rows: *const EpfRows, dists: DistanceRows(step), x: usize, out: [3][*]f32, sigma_row: []const f32, mult_row: []const f32, channel_scale: [3]f32) void {
    const V = @Vector(n, f32);
    const sigma: V = sigma_row[x..][0..n].*;
    const mult: V = mult_row[x..][0..n].*;
    const skip = sigma < @as(V, @splat(0.3));

    var centers: [3]V = undefined;
    inline for (0..3) |c| centers[c] = tap(n, rows[c][epf_border], x, 0);
    var sums = centers;
    var sum_weights: V = @splat(1.0);
    switch (step) {
        0 => epf0Lanes(n, rows, dists, x, mult, &sums, &sum_weights),
        1 => epf1Lanes(n, rows, x, mult, channel_scale, &sums, &sum_weights),
        else => epf2Lanes(n, rows, x, mult, channel_scale, centers, &sums, &sum_weights),
    }
    const inv_weights = @as(V, @splat(1.0)) / sum_weights;
    inline for (0..3) |c| store(n, out[c], x, 0, @select(f32, skip, centers[c], sums[c] * inv_weights));
}

/// One output row `y` of an EPF stage from the padded rows around it.
fn epfRow(comptime step: usize, rows: *const EpfRows, dists: DistanceRows(step), out: [3][*]f32, y: usize, width: usize, sigmas: SigmaSource, params: *const frame.Epf, sigma_rows: *SigmaRows) void {
    const step_multiplier: f32 = if (step == 0) params.sigma.pass0_sigma_scale else if (step == 2) params.sigma.pass2_sigma_scale else 1.0;
    const mult_row = sigma_rows.update(y, sigmas, params, step_multiplier);
    var x: usize = 0;
    while (x + vec_len <= width) : (x += vec_len) epfLanes(vec_len, step, rows, dists, x, out, sigma_rows.sigma, mult_row, params.channel_scale);
    while (x < width) : (x += 1) epfLanes(1, step, rows, dists, x, out, sigma_rows.sigma, mult_row, params.channel_scale);
}

const Stage = enum { gabor, epf0, epf1, epf2 };

/// Rows a stage reads above and below the row it produces.
fn stageBorder(stage: Stage) usize {
    return switch (stage) {
        .gabor => 1,
        .epf0 => 3,
        .epf1 => 2,
        .epf2 => 1,
    };
}

const max_stages = 4;

/// The working memory of one task of the filter pipeline, reused across
/// the strips the task runs: the rings and sigma rows of every stage and
/// the stage-0 distances, allocated on the task's first strip.
const FilterScratch = struct {
    rings: [max_stages][3]RowRing = undefined,
    rings_built: usize = 0,
    sigma_rows: [max_stages]SigmaRows = undefined,
    sigma_built: usize = 0,
    distances: ?Epf0Distances = null,
    ready: bool = false,

    fn init(self: *FilterScratch, allocator: std.mem.Allocator, stages: []const Stage, width: usize, height: usize) Error!void {
        // The input ring feeds stage 0; every other stage reads its
        // predecessor's ring, kept as tall as that stage's window.
        for (stages, 0..) |stage, k| {
            const capacity = 2 * stageBorder(stage) + 1;
            for (&self.rings[k]) |*ring| {
                ring.* = try RowRing.init(allocator, width, height, ring_border, capacity);
                self.rings_built += 1;
            }
            self.sigma_rows[k] = try SigmaRows.init(allocator, width);
            self.sigma_built += 1;
            if (stage == .epf0) self.distances = try Epf0Distances.init(allocator, width);
        }
        self.ready = true;
    }

    fn deinit(self: *FilterScratch, allocator: std.mem.Allocator) void {
        for (0..self.rings_built) |i| self.rings[i / 3][i % 3].deinit(allocator);
        for (self.sigma_rows[0..self.sigma_built]) |*rows| rows.deinit(allocator);
        if (self.distances) |*d| d.deinit(allocator);
        self.* = .{};
    }
};

/// The restoration filters of a strip of rows, run in lockstep: every
/// stage produces one row per step from the ring of its predecessor, so
/// the intermediate rows never leave the cache. A stage lags the previous
/// one by its border, and the strip starts early enough to feed the rows
/// above its first output row.
///
/// The planes are filtered in place: a strip copies each input row into
/// the first ring before it overwrites the row, and holds back the output
/// of its first and last `edge` rows, which the neighbouring strips read
/// as input, until every strip is done.
const FilterTask = struct {
    planes: [3]FloatGrid,
    stages: []const Stage,
    gab: [3][2]f32,
    epf: ?*const frame.Epf,
    sigmas: SigmaSource,
    allocator: std.mem.Allocator,
    /// Rows per strip, and the rows at either end of a strip held back.
    strip: usize,
    edge: usize,
    /// Per strip, its held-back rows: `2 * edge` rows of three channels.
    held: []f32,
    /// Per task, its working memory.
    scratch: []FilterScratch,

    /// The index among the held rows of output row `y` of the strip
    /// `start..end`, or null when the row goes straight into the plane.
    fn heldIndex(t: FilterTask, start: usize, end: usize, y: usize) ?usize {
        if (y < start + t.edge) return y - start;
        if (y + t.edge >= end) return t.edge + (y + t.edge - end);
        return null;
    }

    fn heldRow(t: FilterTask, start: usize, index: usize, c: usize) [*]f32 {
        const width = t.planes[0].width;
        return t.held.ptr + (((start / t.strip) * 2 * t.edge + index) * 3 + c) * width;
    }

    fn outputRow(t: FilterTask, start: usize, end: usize, y: usize, c: usize) [*]f32 {
        if (t.heldIndex(start, end, y)) |index| return t.heldRow(start, index, c);
        return t.planes[c].row(y).ptr;
    }

    /// Copies the held-back rows of the strip `start..end` into the planes.
    fn flush(t: FilterTask, start: usize, end: usize) Error!void {
        const width = t.planes[0].width;
        for (start..end) |y| {
            const index = t.heldIndex(start, end, y) orelse continue;
            for (0..3) |c| @memcpy(t.planes[c].row(y), t.heldRow(start, index, c)[0..width]);
        }
    }

    fn run(t: FilterTask, task: usize, start: usize, end: usize) Error!void {
        const width = t.planes[0].width;
        const height = t.planes[0].height;
        const num_stages = t.stages.len;
        const scratch = &t.scratch[task];
        if (!scratch.ready) try scratch.init(t.allocator, t.stages, width, height);
        const rings = &scratch.rings;
        const sigma_rows = &scratch.sigma_rows;
        for (sigma_rows[0..num_stages]) |*rows| rows.block_row = null;

        // Stage k lags by lag[k] rows and must run ahead of the strip by lead[k].
        var lag: [max_stages]usize = undefined;
        var lead: [max_stages]usize = undefined;
        var total: usize = 0;
        for (t.stages[1..]) |stage| total += stageBorder(stage);
        {
            var acc: usize = 0;
            for (t.stages, 0..) |stage, k| {
                if (k > 0) acc += stageBorder(stage);
                lag[k] = acc;
                lead[k] = total - acc;
            }
        }

        for (t.stages, 0..) |stage, k| {
            if (stage == .epf0) {
                const first_row = @max(@as(isize, @intCast(start)) - @as(isize, @intCast(lead[k])), 0);
                scratch.distances.?.reset(first_row);
            }
        }

        const first_tick: isize = @as(isize, @intCast(start)) - @as(isize, @intCast(total));
        const last_tick: isize = @as(isize, @intCast(end)) - 1 + @as(isize, @intCast(total));
        const input_border = stageBorder(t.stages[0]);
        var loaded: isize = @as(isize, @max(first_tick - @as(isize, @intCast(input_border)), 0)) - 1;
        var tick = first_tick;
        while (tick <= last_tick) : (tick += 1) {
            // Bring the input rows the first stage needs into its ring.
            const needed = @min(tick + @as(isize, @intCast(input_border)), @as(isize, @intCast(height)) - 1);
            while (loaded < needed) {
                loaded += 1;
                for (&rings[0], t.planes) |*ring, plane| ring.load(plane, @intCast(loaded));
            }
            for (t.stages, 0..) |stage, k| {
                const y = tick - @as(isize, @intCast(lag[k]));
                if (y < 0 or y >= @as(isize, @intCast(height))) continue;
                if (y < @as(isize, @intCast(start)) - @as(isize, @intCast(lead[k])) or y >= @as(isize, @intCast(end + lead[k]))) continue;
                const last = k + 1 == num_stages;
                var out: [3][*]f32 = undefined;
                for (0..3) |c| out[c] = if (last) t.outputRow(start, end, @intCast(y), c) else rings[k + 1][c].rowPtr(y);
                const source = &rings[k];
                switch (stage) {
                    .gabor => for (0..3) |c| gaborRow(source[c].mirroredRow(y - 1), source[c].mirroredRow(y), source[c].mirroredRow(y + 1), out[c], width, t.gab[c]),
                    .epf0, .epf1, .epf2 => {
                        var rows: EpfRows = undefined;
                        for (0..3) |c| {
                            for (0..2 * epf_border + 1) |r| rows[c][r] = source[c].mirroredRow(y + @as(isize, @intCast(r)) - epf_border);
                        }
                        switch (stage) {
                            .epf0 => {
                                const d = &scratch.distances.?;
                                d.advance(&rows, y, t.epf.?.channel_scale);
                                const dists = d.distanceRows(y);
                                epfRow(0, &rows, &dists, out, @intCast(y), width, t.sigmas, t.epf.?, &sigma_rows[k]);
                            },
                            .epf1 => epfRow(1, &rows, {}, out, @intCast(y), width, t.sigmas, t.epf.?, &sigma_rows[k]),
                            else => epfRow(2, &rows, {}, out, @intCast(y), width, t.sigmas, t.epf.?, &sigma_rows[k]),
                        }
                    },
                }
                if (!last) {
                    for (&rings[k + 1]) |*ring| ring.mirrorBorders(y);
                }
            }
        }
    }
};

/// Rows of filter work handed to one task. A serial decode filters the
/// plane as one strip; concurrent ones use strips tall enough that
/// recomputing the border rows of the intermediate stages stays cheap, but
/// with a few strips per task so that the tasks finish together.
fn rowsPerStrip(height: usize, par: parallel.Parallel) usize {
    if (!par.enabled()) return height;
    return std.math.clamp(height / (4 * par.max_tasks), 16, 64);
}

/// Applies the Gaborish convolution and the edge-preserving filter stages
/// to three colour planes in place.
pub fn restore(allocator: std.mem.Allocator, par: parallel.Parallel, planes: [3]*FloatPlane, gab: ?[3][2]f32, epf: ?*const frame.Epf, sigmas: SigmaSource) Error!void {
    var stages: [max_stages]Stage = undefined;
    var num_stages: usize = 0;
    if (gab != null) {
        stages[num_stages] = .gabor;
        num_stages += 1;
    }
    if (epf) |params| {
        if (params.iters == 3) {
            stages[num_stages] = .epf0;
            num_stages += 1;
        }
        stages[num_stages] = .epf1;
        num_stages += 1;
        if (params.iters >= 2) {
            stages[num_stages] = .epf2;
            num_stages += 1;
        }
    }
    if (num_stages == 0) return;

    const width = planes[0].width;
    const height = planes[0].height;
    // A strip reads this many input rows beyond its own on either side.
    var edge: usize = 0;
    for (stages[0..num_stages]) |stage| edge += stageBorder(stage);
    const strip = rowsPerStrip(height, par);
    const num_strips = (height + strip - 1) / strip;
    const held = try allocator.alloc(f32, num_strips * 2 * edge * 3 * width);
    defer allocator.free(held);
    try parallel.prefault(par, &.{std.mem.sliceAsBytes(held)});
    const scratch = try allocator.alloc(FilterScratch, par.max_tasks);
    defer allocator.free(scratch);
    @memset(scratch, .{});
    defer for (scratch) |*s| s.deinit(allocator);

    const task = FilterTask{
        .planes = .{ planes[0].view(), planes[1].view(), planes[2].view() },
        .stages = stages[0..num_stages],
        .gab = gab orelse @splat(.{ 0, 0 }),
        .epf = epf,
        .sigmas = sigmas,
        .allocator = allocator,
        .strip = strip,
        .edge = edge,
        .held = held,
        .scratch = scratch,
    };
    try par.forStripsTask(height, strip, task, FilterTask.run);
    try par.forStrips(height, strip, task, FilterTask.flush);
}

test "mirror" {
    try std.testing.expectEqual(@as(usize, 0), mirror(-1, 5));
    try std.testing.expectEqual(@as(usize, 1), mirror(-2, 5));
    try std.testing.expectEqual(@as(usize, 4), mirror(5, 5));
    try std.testing.expectEqual(@as(usize, 3), mirror(6, 5));
    try std.testing.expectEqual(@as(usize, 2), mirror(2, 5));
}

test "row rings mirror rows and borders" {
    var plane = try FloatPlane.init(std.testing.allocator, 3, 2);
    defer plane.deinit(std.testing.allocator);
    for (plane.data, 0..) |*v, i| v.* = @floatFromInt(i);
    var ring = try RowRing.init(std.testing.allocator, 3, 2, 2, 3);
    defer ring.deinit(std.testing.allocator);
    ring.load(plane.view(), 0);
    ring.load(plane.view(), 1);
    // Row 0 is 0 1 2, mirrored to 1 0 | 0 1 2 | 2 1.
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 0, 0, 1, 2, 2, 1 }, (ring.rowPtr(0) - 2)[0..7]);
    // Two rows above the top read as row 1.
    try std.testing.expectEqualSlices(f32, &[_]f32{ 4, 3, 3, 4, 5, 5, 4 }, (ring.mirroredRow(-2) - 2)[0..7]);
}

test "gaborish keeps flat areas flat" {
    var planes: [3]FloatPlane = undefined;
    for (&planes) |*p| {
        p.* = try FloatPlane.init(std.testing.allocator, 5, 4);
        @memset(p.data, 0.25);
    }
    defer for (&planes) |*p| p.deinit(std.testing.allocator);
    const weights: [3][2]f32 = @splat(.{ 0.115169525, 0.061248592 });
    const sigmas = SigmaSource{ .grids = &.{}, .lf_groups_per_row = 1, .group_dim = 256, .default_sigma = 1.0 };
    try restore(std.testing.allocator, .serial, .{ &planes[0], &planes[1], &planes[2] }, weights, null, sigmas);
    for (planes) |p| {
        for (p.data) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.25), v, 1e-6);
    }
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
