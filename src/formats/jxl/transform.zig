//! Modular image transforms (ISO/IEC 18181-1, clause H.6): RCT, palette
//! and squeeze, both the channel bookkeeping done when a transform is
//! declared and the inverse transforms applied after decoding.

const std = @import("std");
const Image = @import("../../Image.zig");
const bit_reader = @import("bit_reader.zig");
const grid = @import("grid.zig");
const modular = @import("modular.zig");
const predictor = @import("predictor.zig");
const parallel = @import("parallel.zig");
const simd = @import("simd.zig");

const BitReader = bit_reader.BitReader;
const U32 = bit_reader.U32;
const Grid = grid.View(i32);
const Plane = grid.Plane(i32);
const ChannelInfo = modular.ChannelInfo;
const Channels = modular.Channels;
const TransformedGrid = modular.TransformedGrid;
const Predictor = predictor.Predictor;
const WpHeader = predictor.WpHeader;

pub const Rct = struct {
    begin_c: u32,
    rct_type: u32,

    fn read(br: *BitReader) !Rct {
        return .{
            .begin_c = try br.readU32(.{ U32.bitsOffset(0, 3), U32.bitsOffset(8, 6), U32.bitsOffset(72, 10), U32.bitsOffset(1096, 13) }),
            .rct_type = try br.readU32(.{ U32.constant(6), U32.bitsOffset(0, 2), U32.bitsOffset(2, 4), U32.bitsOffset(10, 6) }),
        };
    }

    fn checkChannels(self: Rct, channels: *const Channels) !void {
        const begin: usize = self.begin_c;
        if (begin + 3 > channels.info.items.len or self.rct_type >= 42) return error.InvalidData;
        const first = channels.info.items[begin];
        for (channels.info.items[begin + 1 .. begin + 3]) |info| {
            if (info.width != first.width or info.height != first.height) return error.InvalidData;
        }
    }

    fn inverse(self: Rct, grids: []TransformedGrid) void {
        const permutation = self.rct_type / 7;
        const ty = self.rct_type % 7;
        const begin: usize = self.begin_c;
        const a = grids[begin].leader;
        const b = grids[begin + 1].leader;
        const c = grids[begin + 2].leader;
        if (a.isEmpty()) return;

        for (0..a.height) |y| {
            const ra = a.row(y);
            const rb = b.row(y);
            const rc = c.row(y);
            switch (ty) {
                inline 0...6 => |t| inverseRctRow(t, ra, rb, rc),
                else => unreachable,
            }
            inversePermute(permutation, ra, rb, rc);
        }
    }
};

fn inverseRctRow(comptime ty: u32, ra: []i32, rb: []i32, rc: []i32) void {
    for (ra, rb, rc) |*pa, *pb, *pc| {
        const a = pa.*;
        const b = pb.*;
        const c = pc.*;
        var d: i32 = undefined;
        var e: i32 = undefined;
        var f: i32 = undefined;
        if (ty == 6) {
            const tmp = a -% (c >> 1);
            e = c +% tmp;
            f = tmp -% (b >> 1);
            d = f +% b;
        } else {
            d = a;
            f = if (ty & 1 != 0) c +% a else c;
            e = if ((ty >> 1) == 1) b +% a else if ((ty >> 1) == 2) b +% ((a +% f) >> 1) else b;
        }
        pa.* = d;
        pb.* = e;
        pc.* = f;
    }
}

fn inversePermute(permutation: u32, a: []i32, b: []i32, c: []i32) void {
    switch (permutation) {
        1 => {
            swapRows(a, b);
            swapRows(a, c);
        },
        2 => {
            swapRows(a, b);
            swapRows(b, c);
        },
        3 => swapRows(b, c),
        4 => swapRows(a, b),
        5 => swapRows(a, c),
        else => {},
    }
}

fn swapRows(a: []i32, b: []i32) void {
    for (a, b) |*x, *y| std.mem.swap(i32, x, y);
}

pub const Palette = struct {
    begin_c: u32,
    num_c: u32,
    nb_colors: u32,
    nb_deltas: u32,
    d_pred: Predictor,
    wp_header: WpHeader,

    fn read(br: *BitReader, wp_header: *const WpHeader) !Palette {
        return .{
            .begin_c = try br.readU32(.{ U32.bitsOffset(0, 3), U32.bitsOffset(8, 6), U32.bitsOffset(72, 10), U32.bitsOffset(1096, 13) }),
            .num_c = try br.readU32(.{ U32.constant(1), U32.constant(3), U32.constant(4), U32.bitsOffset(1, 13) }),
            .nb_colors = try br.readU32(.{ U32.bitsOffset(0, 8), U32.bitsOffset(256, 10), U32.bitsOffset(1280, 12), U32.bitsOffset(5376, 16) }),
            .nb_deltas = try br.readU32(.{ U32.constant(0), U32.bitsOffset(1, 8), U32.bitsOffset(257, 10), U32.bitsOffset(1281, 16) }),
            .d_pred = try Predictor.fromInt(try br.readBits(4)),
            .wp_header = wp_header.*,
        };
    }

    /// Replaces the `num_c` channels by an index channel and inserts the
    /// palette as meta channel 0. When `grids` is given, the channel views are
    /// rearranged the same way.
    fn transformChannels(self: Palette, allocator: std.mem.Allocator, channels: *Channels, meta_grids: ?*std.ArrayList(Grid), grids: ?*std.ArrayList(TransformedGrid)) !void {
        const begin: usize = self.begin_c;
        const end: usize = begin + self.num_c;
        if (self.num_c == 0 or end > channels.info.items.len) return error.InvalidData;
        if (begin < channels.nb_meta_channels) {
            if (end > channels.nb_meta_channels) return error.InvalidData;
            channels.nb_meta_channels = channels.nb_meta_channels + 2 - self.num_c;
        } else {
            channels.nb_meta_channels += 1;
        }

        const first = channels.info.items[begin];
        for (channels.info.items[begin + 1 .. end]) |info| {
            if (info.width != first.width or info.height != first.height) return error.InvalidData;
        }

        channels.info.replaceRangeAssumeCapacity(begin + 1, end - begin - 1, &.{});
        try channels.info.insert(allocator, 0, ChannelInfo.meta(self.nb_colors, self.num_c));

        if (grids) |g| {
            const members = try allocator.alloc(Grid, end - begin - 1);
            defer allocator.free(members);
            for (members, g.items[begin + 1 .. end]) |*m, tg| m.* = tg.leader;
            for (g.items[begin + 1 .. end]) |*tg| tg.deinit(allocator);
            g.replaceRangeAssumeCapacity(begin + 1, end - begin - 1, &.{});
            try g.items[begin].merge(allocator, members);

            const palette_grid = meta_grids.?.pop() orelse return error.InvalidData;
            try g.insert(allocator, 0, .{ .leader = palette_grid });
        }
    }

    fn inverse(self: Palette, allocator: std.mem.Allocator, grids: *std.ArrayList(TransformedGrid), bit_depth: u32) !void {
        const begin: usize = self.begin_c;
        const num_c: usize = self.num_c;

        var palette_grid = grids.orderedRemove(0);
        defer palette_grid.deinit(allocator);
        const members = try grids.items[begin].unmerge(allocator, num_c - 1);
        defer allocator.free(members);

        const targets = try allocator.alloc(Grid, num_c);
        defer allocator.free(targets);
        targets[0] = grids.items[begin].leader;
        @memcpy(targets[1..], members);

        try self.inverseInner(allocator, palette_grid.leader, targets, bit_depth);

        for (members, 0..) |member, i| {
            try grids.insert(allocator, begin + 1 + i, .{ .leader = member });
        }
    }

    fn inverseInner(self: Palette, allocator: std.mem.Allocator, palette: Grid, targets: []Grid, bit_depth: u32) !void {
        const nb_deltas: i32 = @intCast(self.nb_deltas);
        const nb_colors: i32 = @intCast(self.nb_colors);
        const index_grid = targets[0];
        if (index_grid.isEmpty()) return;
        const width = index_grid.width;
        const height = index_grid.height;
        if (palette.height != targets.len) return error.InvalidData;

        var is_simple = true;
        for (0..height) |y| {
            for (index_grid.row(y)) |index| {
                if (index < 0 or index >= nb_colors) {
                    is_simple = false;
                    break;
                }
            }
            if (!is_simple) break;
        }

        if (is_simple) {
            for (targets[1..], 1..) |target, c| {
                const colors = palette.row(c);
                for (0..height) |y| {
                    for (index_grid.row(y), target.row(y)) |index, *sample| sample.* = colors[@intCast(index)];
                }
            }
            const colors = palette.row(0);
            for (0..height) |y| {
                for (index_grid.row(y)) |*sample| sample.* = colors[@intCast(sample.*)];
            }
            return;
        }

        // Positions whose sample is a delta relative to the prediction.
        var need_delta: std.ArrayList([2]u32) = .empty;
        defer need_delta.deinit(allocator);
        // The implicit colours have at most 24 bits, as in libjxl.
        const color_depth = @min(bit_depth, 24);
        const max_value: i32 = (@as(i32, 1) << @intCast(color_depth)) - 1;
        for (0..height) |y| {
            for (0..width) |x| {
                const index = index_grid.get(x, y);
                if (index < nb_deltas) try need_delta.append(allocator, .{ @intCast(x), @intCast(y) });

                if (index >= 0 and index < nb_colors) {
                    for (targets, 0..) |target, c| target.set(x, y, palette.get(@intCast(index), c));
                } else if (index >= nb_colors) {
                    const idx = index - nb_colors;
                    if (idx < 64) {
                        for (targets, 0..) |target, c| {
                            const shift: u5 = @intCast(2 * @min(c, 15));
                            const value = @divTrunc(@rem(idx >> shift, 4) * max_value, 4) + (@as(i32, 1) << @intCast(color_depth -| 3));
                            target.set(x, y, value);
                        }
                    } else {
                        var i = idx - 64;
                        for (targets) |target| {
                            target.set(x, y, @divTrunc(@rem(i, 5) * max_value, 4));
                            i = @divTrunc(i, 5);
                        }
                    }
                } else {
                    for (targets, 0..) |target, c| {
                        if (c >= 3) {
                            target.set(x, y, 0);
                            continue;
                        }
                        const i: usize = @intCast(@rem(-(index + 1), 143));
                        var value: i32 = delta_palette[(i + 1) >> 1][c];
                        if (i & 1 == 0) value = -value;
                        if (color_depth > 8) value <<= @intCast(color_depth - 8);
                        target.set(x, y, value);
                    }
                }
            }
        }

        if (need_delta.items.len == 0) return;

        const wp: ?*const WpHeader = if (self.d_pred == .self_correcting) &self.wp_header else null;
        var state = predictor.PredictorState{};
        defer state.deinit(allocator);

        for (targets) |target| {
            try state.reset(allocator, @intCast(width), &.{}, wp);
            var idx: usize = 0;
            outer: for (0..height) |y| {
                for (0..width) |x| {
                    const props = state.properties(true);
                    var value = target.get(x, y);
                    if (need_delta.items[idx][0] == x and need_delta.items[idx][1] == y) {
                        value +%= props.predict(self.d_pred);
                        target.set(x, y, value);
                        idx += 1;
                        if (idx >= need_delta.items.len) break :outer;
                    }
                    props.record(value);
                }
            }
        }
    }
};

const delta_palette = [72][3]i16{
    .{ 0, 0, 0 },       .{ 4, 4, 4 },       .{ 11, 0, 0 },      .{ 0, 0, -13 },     .{ 0, -12, 0 },     .{ -10, -10, -10 },
    .{ -18, -18, -18 }, .{ -27, -27, -27 }, .{ -18, -18, 0 },   .{ 0, 0, -32 },     .{ -32, 0, 0 },     .{ -37, -37, -37 },
    .{ 0, -32, -32 },   .{ 24, 24, 45 },    .{ 50, 50, 50 },    .{ -45, -24, -24 }, .{ -24, -45, -45 }, .{ 0, -24, -24 },
    .{ -34, -34, 0 },   .{ -24, 0, -24 },   .{ -45, -45, -24 }, .{ 64, 64, 64 },    .{ -32, 0, -32 },   .{ 0, -32, 0 },
    .{ -32, 0, 32 },    .{ -24, -45, -24 }, .{ 45, 24, 45 },    .{ 24, -24, -45 },  .{ -45, -24, 24 },  .{ 80, 80, 80 },
    .{ 64, 0, 0 },      .{ 0, 0, -64 },     .{ 0, -64, -64 },   .{ -24, -24, 45 },  .{ 96, 96, 96 },    .{ 64, 64, 0 },
    .{ 45, -24, -24 },  .{ 34, -34, 0 },    .{ 112, 112, 112 }, .{ 24, -45, -45 },  .{ 45, 45, -24 },   .{ 0, -32, 32 },
    .{ 24, -24, 45 },   .{ 0, 96, 96 },     .{ 45, -24, 24 },   .{ 24, -45, -24 },  .{ -24, -45, 24 },  .{ 0, -64, 0 },
    .{ 96, 0, 0 },      .{ 128, 128, 128 }, .{ 64, 0, 64 },     .{ 144, 144, 144 }, .{ 96, 96, 0 },     .{ -36, -36, 36 },
    .{ 45, -24, -45 },  .{ 45, -45, -24 },  .{ 0, 0, -96 },     .{ 0, 128, 128 },   .{ 0, 96, 0 },      .{ 45, 24, -45 },
    .{ -128, 0, 0 },    .{ 24, -45, 24 },   .{ -45, 24, -45 },  .{ 64, 0, -64 },    .{ 64, -64, -64 },  .{ 96, 0, 96 },
    .{ 45, -45, 24 },   .{ 24, 45, -45 },   .{ 64, 64, -64 },   .{ 128, 128, 0 },   .{ 0, 0, -128 },    .{ -24, 45, -45 },
};

pub const SqueezeParams = struct {
    horizontal: bool,
    in_place: bool,
    begin_c: u32,
    num_c: u32,

    fn read(br: *BitReader) !SqueezeParams {
        return .{
            .horizontal = try br.readBool(),
            .in_place = try br.readBool(),
            .begin_c = try br.readU32(.{ U32.bitsOffset(0, 3), U32.bitsOffset(8, 6), U32.bitsOffset(72, 10), U32.bitsOffset(1096, 13) }),
            .num_c = try br.readU32(.{ U32.constant(1), U32.constant(2), U32.constant(3), U32.bitsOffset(4, 4) }),
        };
    }

    /// Merges the residual back into the squeezed channel and unsqueezes.
    fn inverse(self: SqueezeParams, allocator: std.mem.Allocator, par: parallel.Parallel, target: *TransformedGrid, residual: Grid) !void {
        var merged = target.leader;
        if (self.horizontal) {
            // The residual is stored right of the squeezed samples.
            std.debug.assert(residual.isEmpty() or (residual.ptr == merged.ptr + merged.width and residual.height == merged.height));
            merged.width += residual.width;
            target.leader = merged;
            if (merged.isEmpty()) return;
            try inverseHorizontal(allocator, par, merged);
        } else {
            std.debug.assert(residual.isEmpty() or (residual.ptr == merged.ptr + merged.height * merged.stride and residual.width == merged.width));
            merged.height += residual.height;
            target.leader = merged;
            if (merged.isEmpty()) return;
            try inverseVertical(allocator, par, merged);
        }
    }
};

/// Rows of an inverse squeeze handed to one task.
const rows_per_task = 32;
/// Columns of a vertical inverse squeeze handed to one task; the strip is
/// copied so that the reconstruction can overwrite the averages in place.
const columns_per_task = 64;

const lanes = std.simd.suggestVectorLength(i32) orelse 4;

/// The smooth tendency of `a`, `b` and `c` (H.6.4.4), branch-free so that
/// it runs on vectors.
fn tendencyLanes(comptime n: usize, a: @Vector(n, i32), b: @Vector(n, i32), c: @Vector(n, i32)) @Vector(n, i32) {
    const V = @Vector(n, i32);
    const one: V = @splat(1);
    const two: V = @splat(2);
    const ab = two *% (a -% b);
    const bc = two *% (b -% c);
    const base = @as(V, @splat(4)) *% a -% @as(V, @splat(3)) *% c -% b;
    const twelve: V = @splat(12);
    // Not increasing: a >= b >= c.
    var down = @divTrunc(base +% @as(V, @splat(6)), twelve);
    down = @select(i32, down -% (down & one) > ab, ab +% one, down);
    down = @select(i32, down +% (down & one) > bc, bc, down);
    // Not decreasing: a <= b <= c.
    var up = @divTrunc(base -% @as(V, @splat(6)), twelve);
    up = @select(i32, up +% (up & one) < ab, ab -% one, up);
    up = @select(i32, up -% (up & one) < bc, bc, up);
    const no: @Vector(n, bool) = @splat(false);
    const not_increasing = @select(bool, a >= b, b >= c, no);
    const not_decreasing = @select(bool, a <= b, b <= c, no);
    return @select(i32, not_increasing, down, @select(i32, not_decreasing, up, @as(V, @splat(0))));
}

fn tendency(a: i32, b: i32, c: i32) i32 {
    return tendencyLanes(1, .{a}, .{b}, .{c})[0];
}

/// Reconstructs a pair of samples from their average, the average after
/// them, the residual and the second sample of the pair before them.
inline fn unsqueezeLanes(comptime n: usize, before: @Vector(n, i32), avg: @Vector(n, i32), next_avg: @Vector(n, i32), residu: @Vector(n, i32)) [2]@Vector(n, i32) {
    const diff = residu +% tendencyLanes(n, before, avg, next_avg);
    const first = avg +% @divTrunc(diff, @as(@Vector(n, i32), @splat(2)));
    return .{ first, first -% diff };
}

const HorizontalTask = struct {
    merged: Grid,
    allocator: std.mem.Allocator,

    fn run(t: HorizontalTask, start: usize, end: usize) !void {
        const width = t.merged.width;
        const avg_width = (width + 1) / 2;
        const residu_width = width - avg_width;
        // Copies of the rows, since the outputs overwrite the averages.
        const scratch = try t.allocator.alloc(i32, lanes * width);
        defer t.allocator.free(scratch);
        var y = start;
        while (y < end) {
            const rows = @min(lanes, end - y);
            for (0..rows) |i| @memcpy(scratch[i * width ..][0..width], t.merged.row(y + i));
            // `lanes` rows at a time, transposed so that a vector holds
            // one column of them.
            var starts: [lanes]i32 = @splat(0);
            for (0..rows) |i| starts[i] = scratch[i * width];
            var before: @Vector(lanes, i32) = starts;
            var x: usize = 0;
            if (rows == lanes) {
                while (x + lanes <= residu_width) : (x += lanes) {
                    var avg: [lanes]@Vector(lanes, i32) = undefined;
                    var residu: [lanes]@Vector(lanes, i32) = undefined;
                    for (0..lanes) |i| {
                        avg[i] = scratch[i * width + x ..][0..lanes].*;
                        residu[i] = scratch[i * width + avg_width + x ..][0..lanes].*;
                    }
                    simd.transpose(i32, lanes, &avg);
                    simd.transpose(i32, lanes, &residu);
                    var afters: [lanes]i32 = undefined;
                    for (0..lanes) |i| afters[i] = scratch[i * width + @min(x + lanes, avg_width - 1)];
                    const after: @Vector(lanes, i32) = afters;
                    var first: [lanes]@Vector(lanes, i32) = undefined;
                    var second: [lanes]@Vector(lanes, i32) = undefined;
                    for (0..lanes) |k| {
                        const next_avg = if (k + 1 < lanes) avg[k + 1] else after;
                        const pair = unsqueezeLanes(lanes, before, avg[k], next_avg, residu[k]);
                        first[k] = pair[0];
                        second[k] = pair[1];
                        before = pair[1];
                    }
                    simd.transpose(i32, lanes, &first);
                    simd.transpose(i32, lanes, &second);
                    for (0..lanes) |i| t.merged.row(y + i)[2 * x ..][0 .. 2 * lanes].* = std.simd.interlace(.{ first[i], second[i] });
                }
            }
            // The remaining columns, and rows too few to fill a vector.
            const befores: [lanes]i32 = before;
            for (0..rows) |i| {
                const row = scratch[i * width ..][0..width];
                const out = t.merged.row(y + i);
                var left = befores[i];
                for (x..residu_width) |rx| {
                    const next_avg = row[@min(rx + 1, avg_width - 1)];
                    const pair = unsqueezeLanes(1, .{left}, .{row[rx]}, .{next_avg}, .{row[avg_width + rx]});
                    out[2 * rx] = pair[0][0];
                    out[2 * rx + 1] = pair[1][0];
                    left = pair[1][0];
                }
                if (width % 2 == 1) out[width - 1] = row[avg_width - 1];
            }
            y += rows;
        }
    }
};

/// Undoes a horizontal squeeze in place: the left half of every row holds
/// the averages, the right half the residuals.
fn inverseHorizontal(allocator: std.mem.Allocator, par: parallel.Parallel, merged: Grid) !void {
    try par.forStrips(merged.height, rows_per_task, HorizontalTask{ .merged = merged, .allocator = allocator }, HorizontalTask.run);
}

const VerticalTask = struct {
    merged: Grid,
    allocator: std.mem.Allocator,

    fn run(t: VerticalTask, x0: usize, x1: usize) !void {
        const height = t.merged.height;
        const cols = x1 - x0;
        // Copy of the strip, row-major, since the outputs overwrite the averages.
        const scratch = try t.allocator.alloc(i32, height * cols);
        defer t.allocator.free(scratch);
        for (0..height) |y| @memcpy(scratch[y * cols ..][0..cols], t.merged.row(y)[x0..x1]);
        const avg_height = (height + 1) / 2;
        // The second sample of the pair above, per column.
        const before = try t.allocator.alloc(i32, cols);
        defer t.allocator.free(before);
        @memcpy(before, scratch[0..cols]);
        for (0..height - avg_height) |y| {
            const avg_row = scratch[y * cols ..][0..cols];
            const next_row = scratch[@min(y + 1, avg_height - 1) * cols ..][0..cols];
            const residu_row = scratch[(avg_height + y) * cols ..][0..cols];
            const out_first = t.merged.row(2 * y)[x0..x1];
            const out_second = t.merged.row(2 * y + 1)[x0..x1];
            var x: usize = 0;
            while (x + lanes <= cols) : (x += lanes) verticalLanes(lanes, before[x..], avg_row[x..], next_row[x..], residu_row[x..], out_first[x..], out_second[x..]);
            while (x < cols) : (x += 1) verticalLanes(1, before[x..], avg_row[x..], next_row[x..], residu_row[x..], out_first[x..], out_second[x..]);
        }
        if (height % 2 == 1) @memcpy(t.merged.row(height - 1)[x0..x1], scratch[(avg_height - 1) * cols ..][0..cols]);
    }
};

inline fn verticalLanes(comptime n: usize, before: []i32, avg: []const i32, next_avg: []const i32, residu: []const i32, first: []i32, second: []i32) void {
    const pair = unsqueezeLanes(n, before[0..n].*, avg[0..n].*, next_avg[0..n].*, residu[0..n].*);
    first[0..n].* = pair[0];
    second[0..n].* = pair[1];
    before[0..n].* = pair[1];
}

/// Undoes a vertical squeeze in place: the top half of the rows holds the
/// averages, the bottom half the residuals.
fn inverseVertical(allocator: std.mem.Allocator, par: parallel.Parallel, merged: Grid) !void {
    try par.forStrips(merged.width, columns_per_task, VerticalTask{ .merged = merged, .allocator = allocator }, VerticalTask.run);
}

pub const Squeeze = struct {
    params: []SqueezeParams,

    fn read(allocator: std.mem.Allocator, br: *BitReader) !Squeeze {
        const num_sq = try br.readU32(.{ U32.constant(0), U32.bitsOffset(1, 4), U32.bitsOffset(9, 6), U32.bitsOffset(41, 8) });
        const params = try allocator.alloc(SqueezeParams, num_sq);
        errdefer allocator.free(params);
        for (params) |*p| p.* = try SqueezeParams.read(br);
        return .{ .params = params };
    }

    /// Fills in the default squeeze steps when none were signalled.
    fn setDefaultParams(self: *Squeeze, allocator: std.mem.Allocator, channels: *const Channels) !void {
        if (self.params.len != 0) return;
        const first = channels.nb_meta_channels;
        if (first >= channels.info.items.len) return error.InvalidData;
        const first_ch = channels.info.items[first];
        var w = first_ch.width;
        var h = first_ch.height;
        const num_channels: u32 = @intCast(channels.info.items.len - first);

        var list: std.ArrayList(SqueezeParams) = .empty;
        errdefer list.deinit(allocator);
        if (num_channels >= 3) {
            const next_ch = channels.info.items[first + 1];
            if (next_ch.width == w and next_ch.height == h) {
                try list.append(allocator, .{ .horizontal = true, .in_place = false, .begin_c = first + 1, .num_c = 2 });
                try list.append(allocator, .{ .horizontal = false, .in_place = false, .begin_c = first + 1, .num_c = 2 });
            }
        }
        if (h >= w and h > 8) {
            try list.append(allocator, .{ .horizontal = false, .in_place = true, .begin_c = first, .num_c = num_channels });
            h = (h + 1) / 2;
        }
        while (w > 8 or h > 8) {
            if (w > 8) {
                try list.append(allocator, .{ .horizontal = true, .in_place = true, .begin_c = first, .num_c = num_channels });
                w = (w + 1) / 2;
            }
            if (h > 8) {
                try list.append(allocator, .{ .horizontal = false, .in_place = true, .begin_c = first, .num_c = num_channels });
                h = (h + 1) / 2;
            }
        }
        allocator.free(self.params);
        self.params = try list.toOwnedSlice(allocator);
    }

    fn transformChannels(self: Squeeze, allocator: std.mem.Allocator, channels: *Channels, grids: ?*std.ArrayList(TransformedGrid)) !void {
        for (self.params) |sp| {
            const begin: usize = sp.begin_c;
            const end: usize = begin + sp.num_c;
            if (end > channels.info.items.len) return error.InvalidData;
            if (begin < channels.nb_meta_channels) {
                if (!sp.in_place or end > channels.nb_meta_channels) return error.InvalidData;
                channels.nb_meta_channels += sp.num_c;
            }

            var residu_channels: std.ArrayList(ChannelInfo) = .empty;
            defer residu_channels.deinit(allocator);
            var residu_grids: std.ArrayList(TransformedGrid) = .empty;
            defer residu_grids.deinit(allocator);

            for (channels.info.items[begin..end], 0..) |*ch, idx| {
                var residu = ch.*;
                if (ch.width == 0 or ch.height == 0) return error.InvalidData;
                if (ch.hshift > 30 or ch.vshift > 30) return error.InvalidData;
                if (sp.horizontal) {
                    const len = ch.width;
                    ch.width = (len + 1) / 2;
                    residu.width = len / 2;
                    if (ch.hshift >= 0) {
                        ch.hshift += 1;
                        residu.hshift += 1;
                    }
                } else {
                    const len = ch.height;
                    ch.height = (len + 1) / 2;
                    residu.height = len / 2;
                    if (ch.vshift >= 0) {
                        ch.vshift += 1;
                        residu.vshift += 1;
                    }
                }
                try residu_channels.append(allocator, residu);

                if (grids) |g| {
                    const tg = &g.items[begin + idx];
                    const parts = if (sp.horizontal)
                        tg.leader.splitHorizontal((tg.leader.width + 1) / 2)
                    else
                        tg.leader.splitVertical((tg.leader.height + 1) / 2);
                    tg.leader = parts[0];
                    try residu_grids.append(allocator, .{ .leader = parts[1] });
                }
            }

            if (sp.in_place) {
                try channels.info.insertSlice(allocator, end, residu_channels.items);
                if (grids) |g| try g.insertSlice(allocator, end, residu_grids.items);
            } else {
                try channels.info.appendSlice(allocator, residu_channels.items);
                if (grids) |g| try g.appendSlice(allocator, residu_grids.items);
            }
            if (channels.info.items.len > modular.max_transformed_channels) return error.InvalidData;
        }
    }

    fn inverse(self: Squeeze, allocator: std.mem.Allocator, par: parallel.Parallel, grids: *std.ArrayList(TransformedGrid)) !void {
        var i = self.params.len;
        while (i > 0) {
            i -= 1;
            const sp = self.params[i];
            const begin: usize = sp.begin_c;
            const count: usize = sp.num_c;
            const end = begin + count;
            const residual_start = if (sp.in_place) end else grids.items.len - count;
            const residuals = try allocator.alloc(Grid, count);
            defer allocator.free(residuals);
            for (residuals, grids.items[residual_start .. residual_start + count]) |*r, tg| r.* = tg.leader;
            grids.replaceRangeAssumeCapacity(residual_start, count, &.{});

            for (grids.items[begin..end], residuals) |*target, residual| {
                try sp.inverse(allocator, par, target, residual);
            }
        }
    }
};

pub const TransformInfo = union(enum) {
    rct: Rct,
    palette: Palette,
    squeeze: Squeeze,

    pub fn read(allocator: std.mem.Allocator, br: *BitReader, wp_header: *const WpHeader) !TransformInfo {
        return switch (try br.readBits(2)) {
            0 => .{ .rct = try Rct.read(br) },
            1 => .{ .palette = try Palette.read(br, wp_header) },
            2 => .{ .squeeze = try Squeeze.read(allocator, br) },
            else => error.InvalidData,
        };
    }

    pub fn deinit(self: *TransformInfo, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .squeeze => |sq| allocator.free(sq.params),
            else => {},
        }
        self.* = undefined;
    }

    /// Validates the transform against the channel list and updates the list
    /// the way the transform changes it. Called when a header is read.
    pub fn prepare(self: *TransformInfo, allocator: std.mem.Allocator, channels: *Channels) !void {
        switch (self.*) {
            .rct => |rct| try rct.checkChannels(channels),
            .palette => |pal| try pal.transformChannels(allocator, channels, null, null),
            .squeeze => |*sq| {
                try sq.setDefaultParams(allocator, channels);
                try sq.transformChannels(allocator, channels, null);
            },
        }
    }

    /// Allocates the meta channels (palettes) a transform introduces.
    pub fn prepareMetaChannels(self: TransformInfo, allocator: std.mem.Allocator, meta_channels: *std.ArrayList(Plane)) !void {
        if (self == .palette) {
            const plane = try Plane.init(allocator, self.palette.nb_colors, self.palette.num_c);
            errdefer {
                var p = plane;
                p.deinit(allocator);
            }
            try meta_channels.insert(allocator, 0, plane);
        }
    }

    /// Applies the transform to the channel list and the channel views.
    pub fn transformChannels(self: TransformInfo, allocator: std.mem.Allocator, channels: *Channels, meta_grids: *std.ArrayList(Grid), grids: *std.ArrayList(TransformedGrid)) !void {
        switch (self) {
            .rct => |rct| try rct.checkChannels(channels),
            .palette => |pal| try pal.transformChannels(allocator, channels, meta_grids, grids),
            .squeeze => |sq| try sq.transformChannels(allocator, channels, grids),
        }
    }

    pub fn inverse(self: TransformInfo, allocator: std.mem.Allocator, par: parallel.Parallel, grids: *std.ArrayList(TransformedGrid), bit_depth: u32) !void {
        switch (self) {
            .rct => |rct| rct.inverse(grids.items),
            .palette => |pal| try pal.inverse(allocator, grids, bit_depth),
            .squeeze => |sq| try sq.inverse(allocator, par, grids),
        }
    }
};

test "inverse squeeze reconstructs a horizontal split" {
    // Original row: 10 12 20 30 -> averages (11, 25) and residuals.
    var plane = try Plane.init(std.testing.allocator, 4, 1);
    defer plane.deinit(std.testing.allocator);
    // Squeezed: avg = (a + b) / 2 rounded down after tendency; use values
    // produced by the forward transform of libjxl: avg 11, 25; residuals
    // computed as diff - tendency.
    const a = [_]i32{ 10, 12, 20, 30 };
    var avg: [2]i32 = undefined;
    var res: [2]i32 = undefined;
    for (0..2) |i| {
        const x0 = a[2 * i];
        const x1 = a[2 * i + 1];
        const diff = x0 -% x1;
        avg[i] = x1 +% @divTrunc(diff, 2);
        res[i] = diff;
    }
    // Forward tendency subtraction.
    res[0] -= tendency(avg[0], avg[0], avg[1]);
    res[1] -= tendency(a[1], avg[1], avg[1]);
    plane.data[0] = avg[0];
    plane.data[1] = avg[1];
    plane.data[2] = res[0];
    plane.data[3] = res[1];
    try inverseHorizontal(std.testing.allocator, .serial, plane.view());
    try std.testing.expectEqualSlices(i32, &a, plane.data);
}
