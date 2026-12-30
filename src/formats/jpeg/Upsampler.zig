//! The samples of one component of a frame, brought to the size of the
//! picture a row at a time.
//!
//! A component with half the samples of the picture across, down or both ways
//! is blended. Each level is then three parts of the nearest sample and one
//! part of the next nearest, in each halved direction, as libjpeg-turbo makes
//! it by default. The samples of any other ratio are repeated.

const std = @import("std");

const Frame = @import("Frame.zig");

const Upsampler = @This();

/// How many levels the loops take at once. The rows of `row` may be read up
/// to the next multiple of it.
pub const lanes = 16;
const Levels = @Vector(lanes, i16);

frame: *const Frame,
component: usize,
/// The sampling factors of the component, and the largest of the frame.
across: usize,
down: usize,
across_max: usize,
down_max: usize,
/// How many samples the picture has, without those that fill the last blocks.
width: usize,
height: usize,
method: Method,
/// The last two rows of samples that `row` took, each in the slot of its
/// lowest bit.
kept: [2][]i16,
kept_rows: [2]?usize = .{ null, null },
sums: []i16,
out: []i16,

const Method = enum { none, blend_across, blend_down, blend_both, repeat };

/// How long the buffer for `init` is for a picture `picture_width` wide.
pub fn bufferLen(picture_width: usize) usize {
    return 4 * rowLen(picture_width);
}

fn rowLen(picture_width: usize) usize {
    // A sample on each side of a row has a neighbor to blend with.
    return lanes + std.mem.alignForward(usize, picture_width, 2 * lanes) + lanes;
}

/// The samples of `frame` have to be through the inverse transform. `buffer`
/// is as long as `bufferLen` says.
pub fn init(frame: *const Frame, component: usize, buffer: []i16) Upsampler {
    const factors = frame.frame_header.components[component];
    const across: usize = factors.horizontal_sampling_factor;
    const down: usize = factors.vertical_sampling_factor;
    const across_max = frame.horizontal_sampling_factor_max;
    const down_max = frame.vertical_sampling_factor_max;
    const width = std.math.divCeil(usize, frame.frame_header.width * across, across_max) catch unreachable;
    const height = std.math.divCeil(usize, frame.frame_header.height * down, down_max) catch unreachable;

    // libjpeg repeats the samples of a row too short to blend.
    const is_halved_across = 2 * across == across_max and width > 2;
    const is_halved_down = 2 * down == down_max;

    const row_len = rowLen(frame.frame_header.width);
    @memset(buffer, 0);
    return .{
        .frame = frame,
        .component = component,
        .across = across,
        .down = down,
        .across_max = across_max,
        .down_max = down_max,
        .width = width,
        .height = height,
        .method = if (across == across_max and down == down_max)
            .none
        else if (is_halved_across and down == down_max)
            .blend_across
        else if (across == across_max and is_halved_down)
            .blend_down
        else if (is_halved_across and is_halved_down)
            .blend_both
        else
            .repeat,
        .kept = .{ buffer[0..row_len], buffer[row_len..][0..row_len] },
        .sums = buffer[2 * row_len ..][0..row_len],
        .out = buffer[3 * row_len ..][0..row_len],
    };
}

/// The levels of row `y` of the picture, less 128. They are valid until the
/// next call.
pub fn row(self: *Upsampler, y: usize) []const i16 {
    switch (self.method) {
        .none => return self.samples(y)[lanes..],
        .blend_across => blendAcross(self.out, self.samples(y), 2, .{ 1, 2 }),
        .blend_down => {
            const nearest = self.samples(y / 2);
            const bias: Levels = @splat(if (y % 2 == 0) 1 else 2);
            sumRows(self.sums, nearest, self.samples(self.nextNearest(y)));
            var x: usize = 0;
            while (x < self.out.len - 2 * lanes) : (x += lanes) {
                const sum: Levels = self.sums[lanes + x ..][0..lanes].*;
                self.out[x..][0..lanes].* = (sum + bias) >> @splat(2);
            }
        },
        .blend_both => {
            const nearest = self.samples(y / 2);
            sumRows(self.sums, nearest, self.samples(self.nextNearest(y)));
            blendAcross(self.out, self.sums, 4, .{ 8, 7 });
        },
        .repeat => {
            const nearest = self.samples(y * self.down / self.down_max)[lanes..];
            var x: usize = 0;
            var part: usize = 0;
            for (self.out[0 .. self.out.len - 2 * lanes]) |*level| {
                level.* = nearest[x];
                part += self.across;
                if (part >= self.across_max) {
                    part -= self.across_max;
                    x += 1;
                }
            }
        },
    }
    return self.out;
}

/// The row of samples on the other side of row `y` of the picture than the
/// nearest one. The first and the last row are their own neighbors.
fn nextNearest(self: *const Upsampler, y: usize) usize {
    return if (y % 2 == 0) y / 2 -| 1 else @min(y / 2 + 1, self.height - 1);
}

/// Row `y` of the samples, from `lanes` on. The first and the last sample
/// stand once more beside it.
fn samples(self: *Upsampler, y: usize) []const i16 {
    const kept = self.kept[y % 2];
    if (self.kept_rows[y % 2] == y) return kept;
    self.kept_rows[y % 2] = y;

    const blocks = self.frame.block_storage[self.frame.blockIndex(self.component, 0, y / 8)..];
    var x: usize = 0;
    var mcu: usize = 0;
    while (x < self.width) : (mcu += self.across_max) {
        for (blocks[mcu..][0..self.across]) |*block| {
            const levels: @Vector(8, i32) = block[self.component][(y % 8) * 8 ..][0..8].*;
            kept[lanes + x ..][0..8].* = @as(@Vector(8, i16), @intCast(levels));
            x += 8;
        }
    }
    kept[lanes - 1] = kept[lanes];
    kept[lanes + self.width] = kept[lanes + self.width - 1];
    return kept;
}

fn sumRows(sums: []i16, nearest: []const i16, next_nearest: []const i16) void {
    var x: usize = 0;
    while (x < sums.len) : (x += lanes) {
        const near: Levels = nearest[x..][0..lanes].*;
        const far: Levels = next_nearest[x..][0..lanes].*;
        sums[x..][0..lanes].* = near * @as(Levels, @splat(3)) + far;
    }
}

/// Blends each value of `in`, from `lanes` on, with the one before it and the
/// one after it. `biases` round the two results before `shift` divides them.
fn blendAcross(out: []i16, in: []const i16, comptime shift: u4, comptime biases: [2]i16) void {
    var x: usize = 0;
    while (2 * x < out.len - 2 * lanes) : (x += lanes) {
        const before: Levels = in[lanes + x - 1 ..][0..lanes].*;
        const nearest: Levels = in[lanes + x ..][0..lanes].*;
        const after: Levels = in[lanes + x + 1 ..][0..lanes].*;
        const parts = nearest * @as(Levels, @splat(3));
        const left = (parts + before + @as(Levels, @splat(biases[0]))) >> @splat(shift);
        const right = (parts + after + @as(Levels, @splat(biases[1]))) >> @splat(shift);
        out[2 * x ..][0 .. 2 * lanes].* = std.simd.interlace(.{ left, right });
    }
}
