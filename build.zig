const std = @import("std");
const Build = std.Build;

pub fn build(b: *Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const zigimg_module = b.addModule("zigimg", .{
        .root_source_file = b.path("zigimg.zig"),
        .target = target,
        .optimize = optimize,
    });

    zigimg_module.addImport("zigimg", zigimg_module);

    const test_filters = b.option([]const []const u8, "test-filter", "Skip tests that do not match any filter") orelse &[0][]const u8{};

    const zigimg_build_test = b.addTest(.{
        .name = "zigimgtest",
        .root_module = zigimg_module,
        .filters = test_filters,
        .use_llvm = true,
    });

    b.installArtifact(zigimg_build_test);

    const run_test_cmd = b.addRunArtifact(zigimg_build_test);
    // Force running of the test command even if you don't have changes
    run_test_cmd.has_side_effects = true;
    run_test_cmd.step.dependOn(b.getInstallStep());

    const test_step = b.step("test", "Run library tests");
    test_step.dependOn(&run_test_cmd.step);

    const build_only_test_step = b.step("test_build_only", "Build the tests but does not run it");
    build_only_test_step.dependOn(&zigimg_build_test.step);
    build_only_test_step.dependOn(b.getInstallStep());

    // JPEG XL decoding benchmark: zig build bench -Doptimize=ReleaseFast [-Dthreads=N] [-Dreps=N] [-Dfiles=a.jxl,b.jxl]
    const bench = b.addExecutable(.{
        .name = "jxl-bench",
        .root_module = b.createModule(.{
            .root_source_file = b.path("bench/jxl.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "zigimg", .module = zigimg_module }},
        }),
        .use_llvm = true,
    });
    b.installArtifact(bench);
    const run_bench = b.addRunArtifact(bench);
    run_bench.has_side_effects = true;
    if (b.option([]const u8, "threads", "Decoding threads for the benchmark (default 1)")) |threads| run_bench.addArgs(&.{ "--threads", threads });
    if (b.option([]const u8, "reps", "Repetitions per file for the benchmark (default 5)")) |reps| run_bench.addArgs(&.{ "--reps", reps });
    if (b.option([]const u8, "files", "Comma-separated JPEG XL files for the benchmark")) |files| {
        var it = std.mem.splitScalar(u8, files, ',');
        while (it.next()) |file| run_bench.addArg(file);
    }
    const bench_step = b.step("bench", "Time JPEG XL decoding of the given files");
    bench_step.dependOn(&run_bench.step);
}
