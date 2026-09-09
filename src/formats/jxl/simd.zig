//! Vector helpers shared by the kernels.

const std = @import("std");

/// The lanes of the two rows a transpose level pairs: `lower` takes the
/// even blocks of `h` lanes of `a` and the even blocks of `b` beside them,
/// the other row the odd blocks.
fn transposeMask(comptime n: usize, comptime h: usize, comptime lower: bool) @Vector(n, i32) {
    @setEvalBranchQuota(10_000);
    var mask: [n]i32 = undefined;
    const shift: i32 = @intCast(h);
    for (&mask, 0..) |*m, j| {
        const lane: i32 = @intCast(j);
        // Even blocks come from `a`, odd blocks from `b` (complemented indices).
        m.* = if ((j / h) % 2 == 0) (if (lower) lane else lane + shift) else ~(if (lower) lane - shift else lane);
    }
    return mask;
}

/// Transposes `n` rows of `n` lanes in place by swapping the off-diagonal
/// blocks of every level, from halves down to single lanes.
pub inline fn transpose(comptime T: type, comptime n: usize, rows: *[n]@Vector(n, T)) void {
    comptime var h = n / 2;
    inline while (h >= 1) : (h /= 2) {
        comptime var i = 0;
        inline while (i < n) : (i += 2 * h) {
            inline for (0..h) |k| {
                const a = rows[i + k];
                const b = rows[i + k + h];
                rows[i + k] = @shuffle(T, a, b, transposeMask(n, h, true));
                rows[i + k + h] = @shuffle(T, a, b, transposeMask(n, h, false));
            }
        }
    }
}

test "lane transposes" {
    inline for (.{ 2, 4, 8, 16 }) |n| {
        var rows: [n]@Vector(n, i32) = undefined;
        for (&rows, 0..) |*row, y| {
            var values: [n]i32 = undefined;
            for (&values, 0..) |*v, x| v.* = @intCast(y * n + x);
            row.* = values;
        }
        transpose(i32, n, &rows);
        for (rows, 0..) |row, y| {
            const values: [n]i32 = row;
            for (values, 0..) |v, x| try std.testing.expectEqual(@as(i32, @intCast(x * n + y)), v);
        }
    }
}
