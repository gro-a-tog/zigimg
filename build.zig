const std = @import("std");

pub fn build(b: *std.Build) void {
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

    // Add test image executable
    const test_image_module = b.createModule(.{
        .root_source_file = b.path("test_image.zig"),
        .target = target,
        .optimize = optimize,
    });
    test_image_module.addImport("zigimg", zigimg_module);

    const test_image_exe = b.addExecutable(.{
        .name = "test_image",
        .root_module = test_image_module,
    });

    const install_test_image = b.addInstallArtifact(test_image_exe, .{});

    const test_image_step = b.step("test-image", "Build and run image load test");
    test_image_step.dependOn(&install_test_image.step);

    const run_test_image = b.addRunArtifact(test_image_exe);
    run_test_image.step.dependOn(&install_test_image.step);
    test_image_step.dependOn(&run_test_image.step);
}
