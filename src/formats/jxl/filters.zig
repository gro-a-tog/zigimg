//! Restoration filters of VarDCT and lossy Modular frames (ISO/IEC 18181-1,
//! clause J): the Gaborish 3x3 convolution and the edge-preserving filter
//! with its up to three stages.
//!
//! Port of jxl-oxide (crates/jxl-render/src/filter), scalar for now.

const std = @import("std");
const Image = @import("../../Image.zig");
const frame = @import("frame.zig");
const grid = @import("grid.zig");

pub const Error = Image.ReadError;

const FloatPlane = grid.Plane(f32);
const FloatGrid = grid.View(f32);

//------------------------------------------------------------------------------
// Gaborish

fn gaborRowEdge(row_c: []const f32, row_a: ?[]const f32, out: []f32, weights: [2]f32) void {
    const width = out.len;
    const w0 = weights[0];
    const w1 = weights[1];
    const global_weight = 1.0 / (1.0 + w0 * 4.0 + w1 * 4.0);

    if (row_a) |a| {
        if (width == 1) {
            out[0] = (row_c[0] * (1.0 + 3.0 * w0 + 2.0 * w1) + a[0] * (w0 + 2.0 * w1)) * global_weight;
            return;
        }
        out[0] = (row_c[0] * (1.0 + 2.0 * w0 + w1) + (a[0] + row_c[1]) * (w0 + w1) + a[1] * w1) * global_weight;
        for (1..width - 1) |x| {
            out[x] = (row_c[x] + (a[x] + row_c[x - 1] + row_c[x] + row_c[x + 1]) * w0 + (a[x - 1] + a[x + 1] + row_c[x - 1] + row_c[x + 1]) * w1) * global_weight;
        }
        out[width - 1] = (row_c[width - 1] * (1.0 + 2.0 * w0 + w1) + (a[width - 1] + row_c[width - 2]) * (w0 + w1) + a[width - 2] * w1) * global_weight;
    } else {
        if (width == 1) {
            out[0] = row_c[0];
            return;
        }
        const merged_w0 = 1.0 + 2.0 + w0;
        const merged_w1 = w0 + 2.0 * w1;
        out[0] = (row_c[0] * (merged_w0 + merged_w1) + row_c[1] * merged_w1) * global_weight;
        for (1..width - 1) |x| out[x] = (row_c[x] * merged_w0 + (row_c[x - 1] + row_c[x + 1]) * merged_w1) * global_weight;
        out[width - 1] = (row_c[width - 1] * (merged_w0 + merged_w1) + row_c[width - 2] * merged_w1) * global_weight;
    }
}

fn gaborRow(top: []const f32, center: []const f32, bottom: []const f32, out: []f32, weights: [2]f32) void {
    const width = out.len;
    const w0 = weights[0];
    const w1 = weights[1];
    const global_weight = 1.0 / (1.0 + w0 * 4.0 + w1 * 4.0);
    if (width == 1) {
        const sum_side = top[0] + 2.0 * center[0] + bottom[0];
        const sum_diag = 2.0 * (top[0] + bottom[0]);
        out[0] = (center[0] + sum_side * w0 + sum_diag * w1) * global_weight;
        return;
    }
    {
        const sum_side = top[0] + center[1] + center[0] + bottom[0];
        const sum_diag = top[1] + top[0] + bottom[1] + bottom[0];
        out[0] = (center[0] + sum_side * w0 + sum_diag * w1) * global_weight;
    }
    for (1..width - 1) |x| {
        const sum_side = top[x] + center[x - 1] + center[x + 1] + bottom[x];
        const sum_diag = top[x - 1] + top[x + 1] + bottom[x - 1] + bottom[x + 1];
        out[x] = (center[x] + sum_side * w0 + sum_diag * w1) * global_weight;
    }
    {
        const x = width - 1;
        const sum_side = top[x] + center[x - 1] + center[x] + bottom[x];
        const sum_diag = top[x - 1] + top[x] + bottom[x - 1] + bottom[x];
        out[x] = (center[x] + sum_side * w0 + sum_diag * w1) * global_weight;
    }
}

/// Applies the Gaborish convolution to one channel, from `input` into `output`.
pub fn gaborish(input: FloatGrid, output: FloatGrid, weights: [2]f32) void {
    const height = input.height;
    if (height == 1) {
        gaborRowEdge(input.row(0), null, output.row(0), weights);
        return;
    }
    gaborRowEdge(input.row(0), input.row(1), output.row(0), weights);
    for (1..height - 1) |y| gaborRow(input.row(y - 1), input.row(y), input.row(y + 1), output.row(y), weights);
    gaborRowEdge(input.row(height - 1), input.row(height - 2), output.row(height - 1), weights);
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

inline fn epfWeight(scaled_distance: f32, sigma: f32, step_multiplier: f32) f32 {
    const neg_inv_sigma = 6.6 * (std.math.sqrt1_2 - 1.0) / sigma * step_multiplier;
    return @max(1.0 + scaled_distance * neg_inv_sigma, 0.0);
}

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

fn epfStep(comptime step: usize, input: [3]FloatGrid, output: [3]FloatGrid, sigmas: SigmaSource, params: *const frame.Epf, sigma_row: []f32) void {
    const kernel: []const Offset = if (step == 0) &epf_kernel_2 else &epf_kernel_1;
    const dist_offsets: []const Offset = if (step == 0) &epf_dist_0 else if (step == 1) &epf_dist_1 else &epf_dist_2;
    const step_multiplier: f32 = if (step == 0) params.sigma.pass0_sigma_scale else if (step == 2) params.sigma.pass2_sigma_scale else 1.0;
    const border_sad_mul = params.sigma.border_sad_mul;
    const channel_scale = params.channel_scale;
    const width = input[0].width;
    const height = input[0].height;

    for (0..height) |y| {
        // Sigma of the blocks on this row.
        for (sigma_row, 0..) |*s, bx| s.* = sigmas.sigma(bx, y / 8);

        const is_y_border = (y + 1) & 0b110 == 0;
        var sm: [8]f32 = @splat(step_multiplier);
        if (is_y_border) {
            sm = @splat(step_multiplier * border_sad_mul);
        } else {
            sm[0] *= border_sad_mul;
            sm[7] *= border_sad_mul;
        }

        for (0..width) |x| {
            const sigma_val = sigma_row[x / 8];
            if (sigma_val < 0.3) {
                for (0..3) |c| output[c].row(y)[x] = input[c].row(y)[x];
                continue;
            }
            var sum_weights: f32 = 1.0;
            var sums: [3]f32 = .{ input[0].row(y)[x], input[1].row(y)[x], input[2].row(y)[x] };
            for (kernel) |k| {
                const kx: isize = @as(isize, @intCast(x)) + k.x;
                const ky: isize = @as(isize, @intCast(y)) + k.y;
                var dist: f32 = 0;
                for (0..3) |c| {
                    var acc: f32 = 0;
                    for (dist_offsets) |d| {
                        const sy = mirror(ky + d.y, height);
                        const sx = mirror(kx + d.x, width);
                        const by = mirror(@as(isize, @intCast(y)) + d.y, height);
                        const bx = mirror(@as(isize, @intCast(x)) + d.x, width);
                        acc += @abs(input[c].row(sy)[sx] - input[c].row(by)[bx]);
                    }
                    dist += channel_scale[c] * acc;
                }
                const weight = epfWeight(dist, sigma_val, sm[x & 7]);
                sum_weights += weight;
                const sy = mirror(ky, height);
                const sx = mirror(kx, width);
                for (0..3) |c| sums[c] += weight * input[c].row(sy)[sx];
            }
            for (0..3) |c| output[c].row(y)[x] = sums[c] / sum_weights;
        }
    }
}

/// Applies the edge-preserving filter stages to three colour planes in
/// place, using `scratch` planes of the same size.
pub fn edgePreserving(allocator: std.mem.Allocator, planes: [3]*FloatPlane, scratch: [3]*FloatPlane, sigmas: SigmaSource, params: *const frame.Epf) Error!void {
    const width = planes[0].width;
    const sigma_row = try allocator.alloc(f32, (width + 7) / 8);
    defer allocator.free(sigma_row);

    var current = planes;
    var next = scratch;
    const views = struct {
        fn of(p: [3]*FloatPlane) [3]FloatGrid {
            return .{ p[0].view(), p[1].view(), p[2].view() };
        }
    };
    if (params.iters == 3) {
        epfStep(0, views.of(current), views.of(next), sigmas, params, sigma_row);
        std.mem.swap([3]*FloatPlane, &current, &next);
    }
    epfStep(1, views.of(current), views.of(next), sigmas, params, sigma_row);
    std.mem.swap([3]*FloatPlane, &current, &next);
    if (params.iters >= 2) {
        epfStep(2, views.of(current), views.of(next), sigmas, params, sigma_row);
        std.mem.swap([3]*FloatPlane, &current, &next);
    }
    // Leave the result in `planes`.
    if (current[0] != planes[0]) {
        for (planes, current) |dst, src| @memcpy(dst.data, src.data);
    }
}

test "mirror" {
    try std.testing.expectEqual(@as(usize, 0), mirror(-1, 5));
    try std.testing.expectEqual(@as(usize, 1), mirror(-2, 5));
    try std.testing.expectEqual(@as(usize, 4), mirror(5, 5));
    try std.testing.expectEqual(@as(usize, 3), mirror(6, 5));
    try std.testing.expectEqual(@as(usize, 2), mirror(2, 5));
}

test "gaborish keeps flat areas flat" {
    var input = try FloatPlane.init(std.testing.allocator, 5, 4);
    defer input.deinit(std.testing.allocator);
    var output = try FloatPlane.init(std.testing.allocator, 5, 4);
    defer output.deinit(std.testing.allocator);
    @memset(input.data, 0.25);
    gaborish(input.view(), output.view(), .{ 0.115169525, 0.061248592 });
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
