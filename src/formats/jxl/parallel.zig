//! Fan-out of independent work items over `std.Io` tasks: groups of a
//! frame, row strips of a filter, chunks of a colour conversion.

const std = @import("std");
const builtin = @import("builtin");
const Image = @import("../../Image.zig");

/// Where and how wide to run parallel work. Without an `io` everything runs
/// on the calling thread.
pub const Parallel = struct {
    io: ?std.Io = null,
    /// Upper bound on the concurrent tasks of one fan-out.
    max_tasks: usize = 1,

    pub const serial = Parallel{};

    pub fn init(io: ?std.Io, max_threads: ?usize) Parallel {
        if (io == null) return serial;
        const threads = max_threads orelse (std.Thread.getCpuCount() catch 1);
        return .{ .io = io, .max_tasks = @max(threads, 1) };
    }

    pub fn enabled(self: Parallel) bool {
        return self.io != null and self.max_tasks > 1;
    }

    /// Calls `func(context, index)` for every index below `count`. The calls
    /// are spread over up to `max_tasks` tasks that pull indices from a
    /// shared counter; the first error stops the fan-out and is returned once
    /// every task has finished. `func` returns `void` or an error union of it.
    pub fn forEach(self: Parallel, count: usize, context: anytype, comptime func: anytype) Result(func) {
        const Untasked = struct {
            fn run(ctx: @TypeOf(context), _: usize, i: usize) Result(func) {
                return func(ctx, i);
            }
        };
        return self.forEachTask(count, context, Untasked.run);
    }

    /// `forEach` with the index of the task making the call (below
    /// `max_tasks`) as the second argument. A task makes its calls one after
    /// the other, so working memory kept per task is reused without
    /// contention.
    pub fn forEachTask(self: Parallel, count: usize, context: anytype, comptime func: anytype) Result(func) {
        const Ret = Result(func);
        if (!self.enabled() or count <= 1) {
            for (0..count) |i| {
                if (Ret == void) func(context, 0, i) else try func(context, 0, i);
            }
            return;
        }
        const Context = @TypeOf(context);
        const Shared = struct {
            context: Context,
            count: usize,
            next: std.atomic.Value(usize) = .init(0),
            /// `@intFromError` of the first failure, 0 while none.
            failure: std.atomic.Value(u16) = .init(0),

            fn worker(shared: *@This(), task: usize) void {
                while (shared.failure.load(.acquire) == 0) {
                    const i = shared.next.fetchAdd(1, .monotonic);
                    if (i >= shared.count) return;
                    if (Ret == void) {
                        func(shared.context, task, i);
                    } else if (comptime !canFail(Ret)) {
                        func(shared.context, task, i) catch unreachable;
                    } else {
                        func(shared.context, task, i) catch |err| {
                            _ = shared.failure.cmpxchgStrong(0, @intFromError(err), .acq_rel, .acquire);
                            return;
                        };
                    }
                }
            }
        };
        var shared = Shared{ .context = context, .count = count };
        const io = self.io.?;
        var group: std.Io.Group = .init;
        for (0..@min(self.max_tasks, count)) |task| group.async(io, Shared.worker, .{ &shared, task });
        // A cancelation still lets every task run to completion.
        group.await(io) catch {};
        if (comptime canFail(Ret)) {
            const failure = shared.failure.load(.acquire);
            if (failure != 0) return @errorCast(@errorFromInt(failure));
        }
    }

    /// Splits `len` rows into strips of about `strip` rows and calls
    /// `func(context, start, end)` for each.
    pub fn forStrips(self: Parallel, len: usize, strip: usize, context: anytype, comptime func: anytype) Result(func) {
        const Untasked = struct {
            fn run(ctx: @TypeOf(context), _: usize, start: usize, end: usize) Result(func) {
                return func(ctx, start, end);
            }
        };
        return self.forStripsTask(len, strip, context, Untasked.run);
    }

    /// `forStrips` with the task index, as `forEachTask`.
    pub fn forStripsTask(self: Parallel, len: usize, strip: usize, context: anytype, comptime func: anytype) Result(func) {
        const Context = @TypeOf(context);
        const Strips = struct {
            context: Context,
            len: usize,
            strip: usize,

            fn run(strips: @This(), task: usize, i: usize) Result(func) {
                const start = i * strips.strip;
                return func(strips.context, task, start, @min(start + strips.strip, strips.len));
            }
        };
        const count = (len + strip - 1) / strip;
        return self.forEachTask(count, Strips{ .context = context, .len = len, .strip = strip }, Strips.run);
    }
};

/// Whether a callback returning `Ret` has any error to report.
fn canFail(comptime Ret: type) bool {
    if (Ret == void) return false;
    const members = @typeInfo(@typeInfo(Ret).error_union.error_set).error_set.error_names orelse return true;
    return members.len > 0;
}

/// What a fan-out returns: the callback's `void` or error union of `void`.
fn Result(comptime func: anytype) type {
    const ret = @typeInfo(@TypeOf(func)).@"fn".return_type.?;
    switch (@typeInfo(ret)) {
        .void => return void,
        .error_union => |eu| if (eu.payload == void) return ret,
        else => {},
    }
    @compileError("fan-out callbacks return void or an error union of void, not " ++ @typeName(ret));
}

/// Fresh pages of large buffers are faulted in on first touch, and the
/// kernel serializes much of that between threads. When decoding
/// concurrently on Linux, the buffers are populated up front instead, in
/// chunks spread over the tasks; where transparent huge pages are enabled
/// they are requested too, which cuts the faults 512-fold. Elsewhere this
/// does nothing.
pub fn prefault(par: Parallel, buffers: []const []u8) !void {
    if (builtin.os.tag != .linux or !par.enabled()) return;
    const page = std.heap.page_size_min;
    var chunks: std.ArrayList([]u8) = .empty;
    defer chunks.deinit(std.heap.page_allocator);
    const chunk_len: usize = 2 << 20;
    for (buffers) |buffer| {
        const first = std.mem.alignBackward(usize, @intFromPtr(buffer.ptr), page);
        const last = std.mem.alignForward(usize, @intFromPtr(buffer.ptr) + buffer.len, page);
        _ = std.os.linux.madvise(@ptrFromInt(first), last - first, std.os.linux.MADV.HUGEPAGE);
        var start: usize = 0;
        while (start < buffer.len) : (start += chunk_len) {
            try chunks.append(std.heap.page_allocator, buffer[start..@min(start + chunk_len, buffer.len)]);
        }
    }
    par.forEach(chunks.items.len, chunks.items, populate);
}

fn populate(chunks: []const []u8, i: usize) void {
    const chunk = chunks[i];
    const page = std.heap.page_size_min;
    const start = std.mem.alignBackward(usize, @intFromPtr(chunk.ptr), page);
    const end = std.mem.alignForward(usize, @intFromPtr(chunk.ptr) + chunk.len, page);
    // MADV_POPULATE_WRITE; unsupported kernels just leave the pages to fault.
    _ = std.os.linux.madvise(@ptrFromInt(start), end - start, 23);
}

test "forEach runs every index and reports the first error" {
    const Counter = struct {
        hits: []u8,
        fn mark(hits: []u8, i: usize) !void {
            hits[i] += 1;
            return if (i == 3) error.InvalidData else {};
        }
    };
    var hits: [8]u8 = @splat(0);
    const serial = Parallel.serial;
    try std.testing.expectError(error.InvalidData, serial.forEach(8, @as([]u8, &hits), Counter.mark));

    var threaded = std.Io.Threaded.init(std.testing.allocator, .{ .async_limit = .limited(3) });
    defer threaded.deinit();
    const par = Parallel{ .io = threaded.io(), .max_tasks = 3 };
    hits = @splat(0);
    try std.testing.expectError(error.InvalidData, par.forEach(8, @as([]u8, &hits), Counter.mark));
    try std.testing.expectEqual(@as(u8, 1), hits[3]);

    const Sum = struct {
        fn add(total: *std.atomic.Value(usize), i: usize) !void {
            _ = total.fetchAdd(i, .monotonic);
        }
    };
    var total = std.atomic.Value(usize).init(0);
    try par.forEach(100, &total, Sum.add);
    try std.testing.expectEqual(@as(usize, 4950), total.load(.acquire));

    const Rows = struct {
        fn fill(rows: []u8, start: usize, end: usize) !void {
            for (rows[start..end]) |*r| r.* += 1;
        }
    };
    var rows: [37]u8 = @splat(0);
    try par.forStrips(rows.len, 5, @as([]u8, &rows), Rows.fill);
    for (rows) |r| try std.testing.expectEqual(@as(u8, 1), r);
}
