//! Runs the JPEG XL conformance test suite (https://github.com/libjxl/conformance)
//! when it is checked out next to the repository as ../jxl-conformance with
//! the reference objects downloaded. Every case is decoded to float channels
//! and compared against reference_image.npy with the per-frame RMSE and peak
//! error limits of test.json, the way scripts/conformance.py does.

const std = @import("std");
const zigimg = @import("zigimg");
const helpers = @import("../helpers.zig");

const jxl = zigimg.formats.jxl;

const conformance_path = "../jxl-conformance/testcases/";

const Case = struct {
    name: []const u8,
    /// The decoder is expected to pass this case; a failure or Unsupported
    /// fails the test. Other cases are only reported.
    expected: bool,
};

const cases = [_]Case{
    .{ .name = "alpha_nonpremultiplied", .expected = true },
    .{ .name = "alpha_premultiplied", .expected = false },
    .{ .name = "alpha_triangles", .expected = true },
    .{ .name = "animation_icos4d", .expected = false },
    .{ .name = "animation_icos4d_5", .expected = false },
    .{ .name = "animation_newtons_cradle", .expected = false },
    .{ .name = "animation_spline", .expected = false },
    .{ .name = "animation_spline_5", .expected = false },
    .{ .name = "bench_oriented_brg", .expected = false },
    .{ .name = "bench_oriented_brg_5", .expected = false },
    .{ .name = "bicycles", .expected = false },
    .{ .name = "bike", .expected = false },
    .{ .name = "bike_5", .expected = false },
    .{ .name = "blendmodes", .expected = false },
    .{ .name = "blendmodes_5", .expected = false },
    .{ .name = "cafe", .expected = false },
    .{ .name = "cafe_5", .expected = false },
    .{ .name = "cmyk_layers", .expected = false },
    .{ .name = "delta_palette", .expected = true },
    .{ .name = "grayscale", .expected = false },
    .{ .name = "grayscale_5", .expected = false },
    .{ .name = "grayscale_jpeg", .expected = false },
    .{ .name = "grayscale_jpeg_5", .expected = false },
    .{ .name = "grayscale_public_university", .expected = false },
    .{ .name = "lossless_pfm", .expected = true },
    .{ .name = "lz77_flower", .expected = true },
    .{ .name = "mul_no_extra_channels", .expected = false },
    .{ .name = "noise", .expected = false },
    .{ .name = "noise_5", .expected = false },
    .{ .name = "opsin_inverse", .expected = false },
    .{ .name = "opsin_inverse_5", .expected = false },
    .{ .name = "patches", .expected = false },
    .{ .name = "patches_5", .expected = false },
    .{ .name = "patches_lossless", .expected = false },
    .{ .name = "progressive", .expected = false },
    .{ .name = "progressive_5", .expected = false },
    .{ .name = "spot", .expected = false },
    .{ .name = "sunset_logo", .expected = false },
    .{ .name = "upsampling", .expected = false },
    .{ .name = "upsampling_5", .expected = false },
};

const TestJson = struct {
    frames: []const struct {
        rms_error: f64,
        peak_error: f64,
        duration: f64 = 0,
        name: []const u8 = "",
    },
};

const Npy = struct {
    frames: usize,
    height: usize,
    width: usize,
    channels: usize,
    /// Owned.
    data: []f32,
};

fn parseNpy(allocator: std.mem.Allocator, bytes: []const u8) !Npy {
    if (bytes.len < 12 or !std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) return error.InvalidNpy;
    const major = bytes[6];
    var header_len: usize = undefined;
    var header_start: usize = undefined;
    if (major == 1) {
        header_len = std.mem.readInt(u16, bytes[8..10], .little);
        header_start = 10;
    } else {
        header_len = std.mem.readInt(u32, bytes[8..12], .little);
        header_start = 12;
    }
    const header = bytes[header_start .. header_start + header_len];
    if (std.mem.indexOf(u8, header, "'<f4'") == null) return error.InvalidNpy;
    const shape_start = (std.mem.indexOf(u8, header, "'shape': (") orelse return error.InvalidNpy) + "'shape': (".len;
    const shape_end = std.mem.indexOfPos(u8, header, shape_start, ")") orelse return error.InvalidNpy;
    var dims: [4]usize = undefined;
    var count: usize = 0;
    var it = std.mem.tokenizeAny(u8, header[shape_start..shape_end], ", ");
    while (it.next()) |tok| : (count += 1) {
        if (count == 4) return error.InvalidNpy;
        dims[count] = try std.fmt.parseInt(usize, tok, 10);
    }
    if (count != 4) return error.InvalidNpy;
    const data_start = header_start + header_len;
    const count_samples = dims[0] * dims[1] * dims[2] * dims[3];
    if (bytes.len - data_start != count_samples * 4) return error.InvalidNpy;
    const data = try allocator.alloc(f32, count_samples);
    @memcpy(std.mem.sliceAsBytes(data), bytes[data_start..]);
    return .{ .frames = dims[0], .height = dims[1], .width = dims[2], .channels = dims[3], .data = data };
}

const Outcome = enum { pass, fail, unsupported, missing };

fn runCase(allocator: std.mem.Allocator, io: std.Io, name: []const u8) !Outcome {
    var path_buf: [256]u8 = undefined;
    const input_path = try std.fmt.bufPrint(&path_buf, conformance_path ++ "{s}/input.jxl", .{name});
    const input = std.Io.Dir.cwd().readFileAlloc(io, input_path, allocator, .unlimited) catch |err| switch (err) {
        error.FileNotFound => return .missing,
        else => return err,
    };
    defer allocator.free(input);

    var json_buf: [256]u8 = undefined;
    const json_path = try std.fmt.bufPrint(&json_buf, conformance_path ++ "{s}/test.json", .{name});
    const json_bytes = try std.Io.Dir.cwd().readFileAlloc(io, json_path, allocator, .unlimited);
    defer allocator.free(json_bytes);
    const parsed = try std.json.parseFromSlice(TestJson, allocator, json_bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();

    var npy_buf: [256]u8 = undefined;
    const npy_path = try std.fmt.bufPrint(&npy_buf, conformance_path ++ "{s}/reference_image.npy", .{name});
    const npy_bytes = std.Io.Dir.cwd().readFileAlloc(io, npy_path, allocator, .unlimited) catch |err| switch (err) {
        error.FileNotFound => return .missing,
        else => return err,
    };
    defer allocator.free(npy_bytes);
    const reference = try parseNpy(allocator, npy_bytes);
    defer allocator.free(reference.data);

    var decoder = jxl.Decoder.init(allocator, input, .{}) catch |err| switch (err) {
        error.Unsupported => return .unsupported,
        else => {
            std.debug.print("  {s}: decoder init failed: {s}\n", .{ name, @errorName(err) });
            return .fail;
        },
    };
    defer decoder.deinit();
    const frames = decoder.decodeFrames() catch |err| switch (err) {
        error.Unsupported => return .unsupported,
        else => {
            std.debug.print("  {s}: decoding failed: {s}\n", .{ name, @errorName(err) });
            return .fail;
        },
    };
    defer decoder.freeFrames(frames);

    if (frames.len != reference.frames or frames.len != parsed.value.frames.len) {
        std.debug.print("  {s}: {d} frames decoded, reference has {d}\n", .{ name, frames.len, reference.frames });
        return .fail;
    }

    const orientation = decoder.metadata().orientation;
    var outcome = Outcome.pass;
    for (frames, parsed.value.frames, 0..) |*frame, limits, frame_idx| {
        const oriented = if (orientation >= 5) [2]usize{ frame.height, frame.width } else [2]usize{ frame.width, frame.height };
        if (oriented[0] != reference.width or oriented[1] != reference.height or frame.channels.len != reference.channels) {
            std.debug.print("  {s}: frame {d} is {d}x{d}x{d}, reference {d}x{d}x{d}\n", .{ name, frame_idx, oriented[0], oriented[1], frame.channels.len, reference.width, reference.height, reference.channels });
            return .fail;
        }
        const frame_samples = reference.width * reference.height * reference.channels;
        const ref_frame = reference.data[frame_idx * frame_samples ..][0..frame_samples];

        var peak: f64 = 0;
        var worst_rmse: f64 = 0;
        for (frame.channels, 0..) |*plane, c| {
            var sum_sq: f64 = 0;
            for (0..reference.height) |oy| {
                for (0..reference.width) |ox| {
                    const pos = jxl.render.sourcePosition(orientation, frame.width, frame.height, ox, oy);
                    const ours: f64 = plane.row(pos[1])[pos[0]];
                    const theirs: f64 = ref_frame[(oy * reference.width + ox) * reference.channels + c];
                    const err = @abs(ours - theirs);
                    peak = @max(peak, err);
                    sum_sq += err * err;
                }
            }
            worst_rmse = @max(worst_rmse, @sqrt(sum_sq / @as(f64, @floatFromInt(reference.width * reference.height))));
        }
        if (worst_rmse > limits.rms_error or peak > limits.peak_error) {
            std.debug.print("  {s}: frame {d} rmse {e:.3} (limit {e:.3}), peak {e:.3} (limit {e:.3})\n", .{ name, frame_idx, worst_rmse, limits.rms_error, peak, limits.peak_error });
            outcome = .fail;
        }
    }
    return outcome;
}

test "JPEG XL conformance suite" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var summary: [4]usize = @splat(0);
    var expected_failures: usize = 0;
    var any_present = false;
    var passing: std.ArrayList([]const u8) = .empty;
    defer passing.deinit(allocator);
    for (cases) |case| {
        const outcome = try runCase(allocator, io, case.name);
        summary[@backingInt(outcome)] += 1;
        if (outcome != .missing) any_present = true;
        if (outcome == .pass) try passing.append(allocator, case.name);
        if (case.expected and outcome != .pass) {
            std.debug.print("  {s}: expected to pass, got {s}\n", .{ case.name, @tagName(outcome) });
            expected_failures += 1;
        }
    }
    if (!any_present) return error.SkipZigTest;
    std.debug.print("\nJPEG XL conformance: {d} pass, {d} fail, {d} unsupported, {d} missing\n  passing:", .{ summary[0], summary[1], summary[2], summary[3] });
    for (passing.items) |name| std.debug.print(" {s}", .{name});
    std.debug.print("\n", .{});
    try std.testing.expectEqual(@as(usize, 0), expected_failures);
}
