//! Times JPEG XL decoding: `zig build bench -Doptimize=ReleaseFast [-Dthreads=N] [-Dreps=N] [-Dfiles=a.jxl,b.jxl]`
//! Reports the decode throughput of every file in megapixels per second,
//! the way `djxl --num_reps` does, so the two can be compared directly.

const std = @import("std");
const zigimg = @import("zigimg");
const jxl = zigimg.formats.jxl;

const default_files = [_][]const u8{
    "tests/fixtures/jxl/lossy_photo_1920x1080.jxl",
    "tests/fixtures/jxl/lossless_photo_300x200.jxl",
};

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var args = init.minimal.args.iterate();
    _ = args.next();
    var threads: usize = 1;
    var reps: usize = 5;
    var files: std.ArrayList([]const u8) = .empty;
    defer files.deinit(gpa);
    while (args.next()) |arg| {
        if (std.mem.eql(u8, arg, "--threads")) {
            threads = try std.fmt.parseInt(usize, args.next() orelse return error.MissingValue, 10);
        } else if (std.mem.eql(u8, arg, "--reps")) {
            reps = try std.fmt.parseInt(usize, args.next() orelse return error.MissingValue, 10);
        } else {
            try files.append(gpa, arg);
        }
    }
    if (files.items.len == 0) try files.appendSlice(gpa, &default_files);

    var threaded = std.Io.Threaded.init(gpa, .{ .async_limit = .limited(threads) });
    defer threaded.deinit();
    const io = threaded.io();
    const options = jxl.Options{ .io = if (threads > 1) io else null, .max_threads = threads };

    var stdout_buffer: [4096]u8 = undefined;
    var stdout = std.Io.File.stdout().writer(io, &stdout_buffer);
    const out = &stdout.interface;
    for (files.items) |path| {
        const data = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited);
        defer gpa.free(data);

        var best_ns: u64 = std.math.maxInt(u64);
        var total_ns: u64 = 0;
        var pixels: u64 = 0;
        var width: u32 = 0;
        var height: u32 = 0;
        for (0..reps) |_| {
            const start = std.Io.Clock.Timestamp.now(io, .awake);
            var decoder = try jxl.Decoder.init(gpa, data, options);
            defer decoder.deinit();
            const frames = try decoder.decodeFrames();
            defer decoder.freeFrames(frames);
            const elapsed: u64 = @intCast(start.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.toNanoseconds());
            best_ns = @min(best_ns, elapsed);
            total_ns += elapsed;
            width = decoder.width();
            height = decoder.height();
            pixels = @as(u64, width) * height * frames.len;
        }
        const mp: f64 = @as(f64, @floatFromInt(pixels)) / 1e6;
        try out.print("{s}: {d}x{d}, best {d:.1} MP/s ({d:.1} ms), mean {d:.1} MP/s, {d} reps, {d} threads\n", .{
            path,
            width,
            height,
            mp / (@as(f64, @floatFromInt(best_ns)) / 1e9),
            @as(f64, @floatFromInt(best_ns)) / 1e6,
            mp / (@as(f64, @floatFromInt(total_ns / reps)) / 1e9),
            reps,
            threads,
        });
    }
    try out.flush();
}
