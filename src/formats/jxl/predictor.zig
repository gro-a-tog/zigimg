//! Modular sample predictors and MA tree properties (ISO/IEC 18181-1,
//! clause H.5 and H.6), including the self-correcting (weighted) predictor.
//!
//! `PredictorState` walks a channel in raster order and keeps the
//! neighbourhood (W, N, NW, NE, NN, WW...) needed to compute predictions and
//! the property values that select MA tree leaves.

const std = @import("std");
const Image = @import("../../Image.zig");
const bit_reader = @import("bit_reader.zig");
const grid = @import("grid.zig");

const BitReader = bit_reader.BitReader;

pub const Error = Image.ReadError;
pub const Grid = grid.View(i32);

/// Number of properties that do not depend on previous channels.
pub const NUM_BASE_PROPERTIES = 16;

/// Parameters of the self-correcting predictor.
pub const WpHeader = struct {
    p1: u32 = 16,
    p2: u32 = 10,
    p3a: u32 = 7,
    p3b: u32 = 7,
    p3c: u32 = 7,
    p3d: u32 = 0,
    p3e: u32 = 0,
    w0: u32 = 13,
    w1: u32 = 12,
    w2: u32 = 12,
    w3: u32 = 12,

    pub fn read(br: *BitReader) Error!WpHeader {
        const default_wp = try br.readBool();
        if (default_wp) return .{};
        return .{
            .p1 = try br.readBits(5),
            .p2 = try br.readBits(5),
            .p3a = try br.readBits(5),
            .p3b = try br.readBits(5),
            .p3c = try br.readBits(5),
            .p3d = try br.readBits(5),
            .p3e = try br.readBits(5),
            .w0 = try br.readBits(4),
            .w1 = try br.readBits(4),
            .w2 = try br.readBits(4),
            .w3 = try br.readBits(4),
        };
    }
};

pub const Predictor = enum(u8) {
    zero = 0,
    west = 1,
    north = 2,
    avg_west_north = 3,
    select = 4,
    gradient = 5,
    self_correcting = 6,
    north_east = 7,
    north_west = 8,
    west_west = 9,
    avg_west_north_west = 10,
    avg_north_north_west = 11,
    avg_north_north_east = 12,
    avg_all = 13,

    pub fn fromInt(value: u32) Error!Predictor {
        if (value > 13) return Error.InvalidData;
        return @fromBackingInt(@as(u8, @intCast(value)));
    }
};

/// Clamped gradient: `n + w - nw` clamped to the range of `n` and `w`.
pub inline fn gradClamped(n: i32, w: i32, nw: i32) i32 {
    const lo = @min(n, w);
    const hi = @max(n, w);
    const g = @as(i64, n) + @as(i64, w) - @as(i64, nw);
    return @intCast(std.math.clamp(g, lo, hi));
}

pub const PredictionResult = struct {
    prediction: i64,
    max_error: i32,
    subpred: [4]i64,
};

const div_lookup = blk: {
    var out: [65]u32 = undefined;
    out[0] = 0;
    for (1..65) |i| out[i] = @intCast((1 << 24) / i);
    break :blk out;
};

pub const SelfCorrecting = struct {
    width: u32,
    x: u32 = 0,
    y: u32 = 0,
    true_err_row: []i32,
    subpred_err_row: [][4]u32,
    wp: WpHeader,
    true_err_w: i32 = 0,
    true_err_nw: i32 = 0,
    true_err_n: i32 = 0,
    true_err_ne: i32 = 0,
    subpred_err_nw_ww: [4]u32 = @splat(0),
    subpred_err_n_w: [4]u32 = @splat(0),
    subpred_err_ne: [4]u32 = @splat(0),

    /// A predictor with its own error rows, for decoders that walk the
    /// samples themselves.
    pub fn init(allocator: std.mem.Allocator, width: u32, wp: WpHeader) Error!SelfCorrecting {
        const true_err_row = try allocator.alloc(i32, width);
        errdefer allocator.free(true_err_row);
        const subpred_err_row = try allocator.alloc([4]u32, width);
        @memset(true_err_row, 0);
        @memset(subpred_err_row, @splat(0));
        return .{ .width = width, .true_err_row = true_err_row, .subpred_err_row = subpred_err_row, .wp = wp };
    }

    pub fn deinit(self: *SelfCorrecting, allocator: std.mem.Allocator) void {
        allocator.free(self.true_err_row);
        allocator.free(self.subpred_err_row);
        self.* = undefined;
    }

    pub fn predict(self: *const SelfCorrecting, n: i32, nw: i32, ne: i32, w: i32, nn: i32) PredictionResult {
        const wp = self.wp;
        const true_err_w: i64 = self.true_err_w;
        const true_err_nw: i64 = self.true_err_nw;
        const true_err_n: i64 = self.true_err_n;
        const true_err_ne: i64 = self.true_err_ne;

        const n3 = @as(i64, n) << 3;
        const nw3 = @as(i64, nw) << 3;
        const ne3 = @as(i64, ne) << 3;
        const w3 = @as(i64, w) << 3;
        const nn3 = @as(i64, nn) << 3;

        const subpred = [4]i64{
            w3 + ne3 - n3,
            n3 - (((true_err_w + true_err_n + true_err_ne) * @as(i64, wp.p1)) >> 5),
            w3 - (((true_err_w + true_err_n + true_err_nw) * @as(i64, wp.p2)) >> 5),
            n3 - ((true_err_nw * @as(i64, wp.p3a) +
                true_err_n * @as(i64, wp.p3b) +
                true_err_ne * @as(i64, wp.p3c) +
                (nn3 - n3) * @as(i64, wp.p3d) +
                (nw3 - w3) * @as(i64, wp.p3e)) >> 5),
        };

        const max_weights = [4]u32{ wp.w0, wp.w1, wp.w2, wp.w3 };
        var weight: [4]u32 = undefined;
        var sum_weights: u32 = 0;
        for (&weight, max_weights, 0..) |*wgt, max_weight, i| {
            const err_sum = self.subpred_err_nw_ww[i] +% self.subpred_err_n_w[i] +% self.subpred_err_ne[i];
            const shifted = (@as(u64, err_sum) + 1) >> 5;
            const shift: u5 = if (shifted == 0) 0 else @intCast(std.math.log2_int(u64, shifted));
            wgt.* = 4 + ((max_weight * div_lookup[(err_sum >> shift) + 1]) >> shift);
            sum_weights += wgt.*;
        }
        const log_weight: u5 = @intCast(std.math.log2_int(u64, @as(u64, sum_weights) >> 4));
        sum_weights = 0;
        for (&weight) |*wgt| {
            wgt.* >>= log_weight;
            sum_weights += wgt.*;
        }
        var s: i64 = (@as(i64, sum_weights) >> 1) - 1;
        for (subpred, weight) |sp, wgt| s += sp * @as(i64, wgt);
        var prediction: i64 = (s * @as(i64, div_lookup[sum_weights])) >> 24;
        if (((true_err_n ^ true_err_w) | (true_err_n ^ true_err_nw)) <= 0) {
            const lo = @min(@min(n3, w3), ne3);
            const hi = @max(@max(n3, w3), ne3);
            prediction = std.math.clamp(prediction, lo, hi);
        }

        var max_error: i64 = true_err_w;
        for ([_]i64{ true_err_n, true_err_nw, true_err_ne }) |err| {
            if (@abs(err) > @abs(max_error)) max_error = err;
        }

        return .{ .prediction = prediction, .max_error = @truncate(max_error), .subpred = subpred };
    }

    pub fn record(self: *SelfCorrecting, pred: PredictionResult, sample: i32) void {
        const sample8 = @as(i64, sample) << 3;
        const true_err = pred.prediction - sample8;
        var subpred_err: [4]u32 = undefined;
        for (&subpred_err, pred.subpred) |*err, sp| {
            err.* = @truncate((@abs(sp - sample8) + 3) >> 3);
        }

        self.true_err_row[self.x] = @truncate(true_err);
        self.subpred_err_row[self.x] = subpred_err;
        self.x += 1;

        if (self.x >= self.width) {
            self.y += 1;
            self.x = 0;
            self.true_err_w = 0;
            self.true_err_n = self.true_err_row[0];
            self.true_err_nw = self.true_err_n;
            self.subpred_err_n_w = self.subpred_err_row[0];
            self.subpred_err_nw_ww = self.subpred_err_n_w;
            if (self.width <= 1) {
                self.true_err_ne = self.true_err_n;
                self.subpred_err_ne = self.subpred_err_n_w;
            } else {
                self.true_err_ne = self.true_err_row[1];
                self.subpred_err_ne = self.subpred_err_row[1];
            }
        } else {
            self.true_err_w = @truncate(true_err);
            self.true_err_nw = self.true_err_n;
            self.true_err_n = self.true_err_ne;
            self.subpred_err_nw_ww = self.subpred_err_n_w;
            self.subpred_err_n_w = self.subpred_err_ne;
            for (&self.subpred_err_n_w, subpred_err) |*w0, w1| w0.* +%= w1;

            if (self.x + 1 >= self.width) {
                self.true_err_ne = self.true_err_n;
                self.subpred_err_ne = self.subpred_err_n_w;
            } else if (self.y != 0) {
                self.true_err_ne = self.true_err_row[self.x + 1];
                self.subpred_err_ne = self.subpred_err_row[self.x + 1];
            }
        }
    }
};

/// Raster-order walk over a channel keeping the neighbourhood of the
/// current sample.
pub const PredictorState = struct {
    width: u32 = 0,
    /// Row above the current one (valid when `y > 0`).
    prev_row: []i32 = &.{},
    /// The current row; holds the row two above until a sample is written.
    curr_row: []i32 = &.{},
    /// Previously decoded channels of the same size, most recent first.
    prev_channels: []const Grid = &.{},
    self_correcting: ?SelfCorrecting = null,
    // Buffers of the self-correcting predictor, reused across channels.
    true_err_buf: []i32 = &.{},
    subpred_err_buf: [][4]u32 = &.{},
    y: u32 = 0,
    x: u32 = 0,
    w: i32 = 0,
    n: i32 = 0,
    nw: i32 = 0,
    prev_grad: i32 = 0,

    pub fn deinit(self: *PredictorState, allocator: std.mem.Allocator) void {
        allocator.free(self.prev_row);
        allocator.free(self.curr_row);
        allocator.free(self.true_err_buf);
        allocator.free(self.subpred_err_buf);
        self.* = .{};
    }

    /// Prepares for a channel of `width` samples.
    pub fn reset(self: *PredictorState, allocator: std.mem.Allocator, width: u32, prev_channels: []const Grid, wp: ?*const WpHeader) Error!void {
        if (self.prev_row.len < width) {
            allocator.free(self.prev_row);
            allocator.free(self.curr_row);
            self.prev_row = &.{};
            self.curr_row = &.{};
            self.prev_row = try allocator.alloc(i32, width);
            self.curr_row = try allocator.alloc(i32, width);
        }
        self.self_correcting = null;
        if (wp) |wp_header| {
            if (self.true_err_buf.len < width) {
                allocator.free(self.true_err_buf);
                allocator.free(self.subpred_err_buf);
                self.true_err_buf = &.{};
                self.subpred_err_buf = &.{};
                self.true_err_buf = try allocator.alloc(i32, width);
                self.subpred_err_buf = try allocator.alloc([4]u32, width);
            }
            @memset(self.true_err_buf[0..width], 0);
            @memset(self.subpred_err_buf[0..width], @splat(0));
            self.self_correcting = .{
                .width = width,
                .true_err_row = self.true_err_buf[0..width],
                .subpred_err_row = self.subpred_err_buf[0..width],
                .wp = wp_header.*,
            };
        }
        self.prev_channels = prev_channels;
        self.width = width;
        self.y = 0;
        self.x = 0;
        self.w = 0;
        self.n = 0;
        self.nw = 0;
        self.prev_grad = 0;
    }

    pub inline fn nn(self: *const PredictorState, comptime edge: bool) i32 {
        if (edge and self.y < 2) return self.n;
        return self.curr_row[self.x];
    }

    pub inline fn ne(self: *const PredictorState, comptime edge: bool) i32 {
        if (edge and (self.y == 0 or self.x + 1 >= self.width)) return self.n;
        return self.prev_row[self.x + 1];
    }

    pub inline fn nee(self: *const PredictorState, comptime edge: bool) i32 {
        if (edge and (self.y == 0 or self.x + 2 >= self.width)) return self.ne(true);
        return self.prev_row[self.x + 2];
    }

    pub inline fn ww(self: *const PredictorState, comptime edge: bool) i32 {
        if (edge and self.x < 2) return self.w;
        return self.curr_row[self.x - 2];
    }

    /// The properties of the current sample. `edge` must be true when the
    /// sample may be within two samples of the channel border.
    pub inline fn properties(self: *PredictorState, comptime edge: bool) Properties(edge) {
        var sc: ?PredictionResult = null;
        if (self.self_correcting) |*wp| {
            sc = wp.predict(self.n, self.nw, self.ne(edge), self.w, self.nn(edge));
        }
        return .{ .state = self, .sc = sc };
    }
};

/// The properties and predictions of the sample being decoded, computed
/// from the predictor state on demand as the MA tree asks for them.
pub fn Properties(comptime edge: bool) type {
    return struct {
        const Self = @This();

        state: *PredictorState,
        sc: ?PredictionResult,

        /// Value of property `property`; 16 and up address previous channels.
        pub inline fn get(self: *const Self, property: u32) i32 {
            const s = self.state;
            return switch (property) {
                0, 1 => 0,
                2 => @intCast(s.y),
                3 => @intCast(s.x),
                4 => @intCast(@abs(s.n)),
                5 => @intCast(@abs(s.w)),
                6 => s.n,
                7 => s.w,
                8 => s.w -% s.prev_grad,
                9 => s.w -% s.nw +% s.n,
                10 => s.w -% s.nw,
                11 => s.nw -% s.n,
                12 => s.n -% s.ne(edge),
                13 => s.n -% s.nn(edge),
                14 => s.w -% s.ww(edge),
                15 => if (self.sc) |p| p.max_error else 0,
                else => self.getExtra(property - NUM_BASE_PROPERTIES),
            };
        }

        fn getExtra(self: *const Self, extra: u32) i32 {
            const channel_idx = extra / 4;
            const prop_idx = extra % 4;
            if (channel_idx >= self.state.prev_channels.len) return 0;
            const prev = self.state.prev_channels[channel_idx];
            const x: usize = self.state.x;
            const y: usize = self.state.y;

            const c = prev.get(x, y);
            if (prop_idx == 0) return @intCast(@abs(c));
            if (prop_idx == 1) return c;

            const g: i32 = if (x == 0 and y == 0)
                0
            else if (x == 0)
                prev.get(0, y - 1)
            else if (y == 0)
                prev.get(x - 1, 0)
            else
                gradClamped(prev.get(x, y - 1), prev.get(x - 1, y), prev.get(x - 1, y - 1));
            if (prop_idx == 2) return @intCast(@abs(@as(i64, c) - g));
            return c -% g;
        }

        /// Prediction of the current sample.
        pub inline fn predict(self: *const Self, predictor: Predictor) i32 {
            const s = self.state;
            return switch (predictor) {
                .zero => 0,
                .west => s.w,
                .north => s.n,
                .avg_west_north => @intCast(@divTrunc(@as(i64, s.w) + s.n, 2)),
                .select => if (@abs(@as(i64, s.n) - s.nw) < @abs(@as(i64, s.w) - s.nw)) s.w else s.n,
                .gradient => gradClamped(s.n, s.w, s.nw),
                .self_correcting => @truncate((self.sc.?.prediction + 3) >> 3),
                .north_east => s.ne(edge),
                .north_west => s.nw,
                .west_west => s.ww(edge),
                .avg_west_north_west => @intCast(@divTrunc(@as(i64, s.w) + s.nw, 2)),
                .avg_north_north_west => @intCast(@divTrunc(@as(i64, s.n) + s.nw, 2)),
                .avg_north_north_east => @intCast(@divTrunc(@as(i64, s.n) + s.ne(edge), 2)),
                .avg_all => blk: {
                    const n: i64 = s.n;
                    const w: i64 = s.w;
                    const nn: i64 = s.nn(edge);
                    const ww: i64 = s.ww(edge);
                    const nee: i64 = s.nee(edge);
                    const ne: i64 = s.ne(edge);
                    break :blk @intCast(@divTrunc(6 * n - 2 * nn + 7 * w + ww + nee + 3 * ne + 8, 16));
                },
            };
        }

        /// Records the decoded sample and advances to the next position.
        pub inline fn record(self: Self, sample: i32) void {
            const s = self.state;
            if (s.self_correcting) |*sc| {
                sc.record(self.sc.?, sample);
            }
            const grad = s.w -% s.nw +% s.n;
            s.curr_row[s.x] = sample;
            s.x += 1;
            if (s.x >= s.width) {
                s.y += 1;
                s.x = 0;
                std.mem.swap([]i32, &s.prev_row, &s.curr_row);
                s.prev_grad = 0;
                const n = s.prev_row[0];
                s.n = n;
                s.w = n;
                s.nw = n;
            } else {
                s.prev_grad = grad;
                s.w = sample;
                if (s.y == 0) {
                    s.nw = sample;
                    s.n = sample;
                } else {
                    s.nw = s.n;
                    s.n = s.prev_row[s.x];
                }
            }
        }
    };
}

test "gradient predictor over a small channel" {
    var state = PredictorState{};
    defer state.deinit(std.testing.allocator);
    try state.reset(std.testing.allocator, 3, &.{}, null);

    // Row 0: samples 10, 20, 30 with no neighbours above.
    const samples = [_]i32{ 10, 20, 30, 15, 25, 35 };
    const expected = [_]i32{ 0, 10, 20, 10, 20, 30 };
    for (samples, expected) |sample, pred| {
        const props = state.properties(true);
        try std.testing.expectEqual(pred, props.predict(.gradient));
        props.record(sample);
    }
    try std.testing.expectEqual(@as(u32, 2), state.y);
}

test "self-correcting predictor stays within the neighbourhood on flat data" {
    var state = PredictorState{};
    defer state.deinit(std.testing.allocator);
    const wp = WpHeader{};
    try state.reset(std.testing.allocator, 4, &.{}, &wp);
    for (0..12) |_| {
        const props = state.properties(true);
        const pred = props.predict(.self_correcting);
        try std.testing.expect(pred >= 0 and pred <= 100);
        props.record(100);
    }
    const props = state.properties(true);
    try std.testing.expectEqual(@as(i32, 100), props.predict(.self_correcting));
    try std.testing.expectEqual(@as(i32, 0), props.get(15));
}
