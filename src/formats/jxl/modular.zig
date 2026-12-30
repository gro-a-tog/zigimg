//! Modular image decoder (ISO/IEC 18181-1, clause H).
//!
//! A Modular image is a set of integer channels decoded with a
//! meta-adaptive (MA) tree that selects a predictor and an entropy context
//! per sample, after which the declared transforms are inverted. Channels
//! larger than a group are decoded piecewise by the LF groups and pass
//! groups of the frame; `ModularImage.prepareGroups` hands out the views.
//!
//! Structure follows jxl-oxide (crates/jxl-modular).

const std = @import("std");
const Image = @import("../../Image.zig");
const bit_reader = @import("bit_reader.zig");
const entropy = @import("entropy.zig");
const grid = @import("grid.zig");
const predictor = @import("predictor.zig");
const parallel = @import("parallel.zig");
const transform = @import("transform.zig");

const BitReader = bit_reader.BitReader;
const U32 = bit_reader.U32;
const Predictor = predictor.Predictor;
const WpHeader = predictor.WpHeader;

pub const Grid = grid.View(i32);
pub const Plane = grid.Plane(i32);

/// Prints the Modular headers and channel layouts being decoded.
pub var debug_trace: bool = false;

const MAX_TREE_NODES = 1 << 26;
const MAX_TRANSFORMS = 512;
/// Limit of the specification's highest level.
pub const max_transformed_channels = 1 << 16;

//------------------------------------------------------------------------------
// Channels

pub const ChannelInfo = struct {
    width: u32,
    height: u32,
    /// Downsampling shifts; -1 for meta channels, which are never grouped.
    hshift: i32,
    vshift: i32,
    /// Size of the channel before any transform, used to lay out groups.
    original_width: u32,
    original_height: u32,

    pub fn meta(width: u32, height: u32) ChannelInfo {
        return .{ .width = width, .height = height, .hshift = -1, .vshift = -1, .original_width = width, .original_height = height };
    }

    /// Whether two channels have the same size and shifts, so that one can
    /// serve as a previous-channel property of the other.
    pub fn sameShape(a: ChannelInfo, b: ChannelInfo) bool {
        return a.width == b.width and a.height == b.height and a.hshift == b.hshift and a.vshift == b.vshift;
    }
};

pub const Channels = struct {
    info: std.ArrayList(ChannelInfo) = .empty,
    nb_meta_channels: u32 = 0,

    pub fn clone(self: *const Channels, allocator: std.mem.Allocator) !Channels {
        var out = Channels{ .nb_meta_channels = self.nb_meta_channels };
        try out.info.appendSlice(allocator, self.info.items);
        return out;
    }

    pub fn deinit(self: *Channels, allocator: std.mem.Allocator) void {
        self.info.deinit(allocator);
        self.* = .{};
    }
};

/// A channel view, plus the channels a palette transform folded into it.
pub const TransformedGrid = struct {
    leader: Grid,
    members: std.ArrayList(Grid) = .empty,

    pub fn deinit(self: *TransformedGrid, allocator: std.mem.Allocator) void {
        self.members.deinit(allocator);
        self.* = undefined;
    }

    pub fn merge(self: *TransformedGrid, allocator: std.mem.Allocator, members: []const Grid) !void {
        try self.members.appendSlice(allocator, members);
    }

    /// Takes back the last `count` merged members.
    pub fn unmerge(self: *TransformedGrid, allocator: std.mem.Allocator, count: usize) ![]Grid {
        if (count > self.members.items.len) return error.InvalidData;
        const out = try allocator.alloc(Grid, count);
        @memcpy(out, self.members.items[self.members.items.len - count ..]);
        self.members.shrinkRetainingCapacity(self.members.items.len - count);
        return out;
    }
};

//------------------------------------------------------------------------------
// MA tree

const Leaf = struct {
    cluster: u8,
    predictor: Predictor,
    offset: i32,
    multiplier: u32,
};

const Node = union(enum) {
    decision: struct {
        property: u32,
        value: i32,
        /// Taken when the property is greater than `value`.
        left: u32,
        right: u32,
    },
    leaf: Leaf,
};

/// The MA tree and the entropy histograms of its leaves.
pub const MaTree = struct {
    nodes: []Node,
    histograms: entropy.Histograms,

    pub fn read(allocator: std.mem.Allocator, br: *BitReader, node_limit: usize) !MaTree {
        var tree_histograms = try entropy.Histograms.read(allocator, br, 6);
        defer tree_histograms.deinit();
        // Distribution 1 tells decision from leaf; if it never yields 0 the tree never ends.
        if (tree_histograms.singleToken(tree_histograms.clusters[1])) |token| {
            if (token != 0) return error.InvalidData;
        }
        var reader = entropy.SymbolReader.init(&tree_histograms);
        defer reader.deinit(allocator);
        try reader.begin(br);

        var nodes: std.ArrayList(Node) = .empty;
        errdefer nodes.deinit(allocator);
        var ctx: u32 = 0;
        var next_child: u32 = 1;
        var index: usize = 0;
        // Nodes are stored in breadth-first order: the children of a decision
        // node are the next two unfilled slots.
        while (index < next_child) : (index += 1) {
            if (nodes.items.len >= MAX_TREE_NODES or nodes.items.len > node_limit) return error.InvalidData;
            const property = try reader.read(allocator, br, 1);
            if (property > 0) {
                const value = bit_reader.unpackSigned(try reader.read(allocator, br, 0));
                try nodes.append(allocator, .{ .decision = .{ .property = property - 1, .value = value, .left = next_child, .right = next_child + 1 } });
                next_child += 2;
            } else {
                const pred = try Predictor.fromInt(try reader.read(allocator, br, 2));
                const offset = bit_reader.unpackSigned(try reader.read(allocator, br, 3));
                const mul_log = try reader.read(allocator, br, 4);
                if (mul_log > 30) return error.InvalidData;
                const mul_bits = try reader.read(allocator, br, 5);
                if (mul_bits > (@as(u32, 1) << @intCast(31 - mul_log)) - 2) return error.InvalidData;
                const multiplier = (mul_bits + 1) << @intCast(mul_log);
                try nodes.append(allocator, .{ .leaf = .{ .cluster = 0, .predictor = pred, .offset = offset, .multiplier = multiplier } });
                ctx += 1;
            }
        }
        try reader.finalize();

        var histograms = try entropy.Histograms.read(allocator, br, ctx);
        errdefer histograms.deinit();
        // Map leaf contexts to clusters, in leaf order.
        var leaf_index: u32 = 0;
        for (nodes.items) |*node| {
            if (node.* == .leaf) {
                node.leaf.cluster = histograms.clusters[leaf_index];
                leaf_index += 1;
            }
        }
        return .{ .nodes = try nodes.toOwnedSlice(allocator), .histograms = histograms };
    }

    pub fn deinit(self: *MaTree, allocator: std.mem.Allocator) void {
        allocator.free(self.nodes);
        self.histograms.deinit();
        self.* = undefined;
    }

    /// Follows decisions that only depend on the channel, stream index or
    /// unavailable previous channels.
    fn skipStatic(self: *const MaTree, index: u32, channel: u32, stream_index: u32, prev_channels: u32) u32 {
        var i = index;
        while (true) {
            switch (self.nodes[i]) {
                .decision => |d| {
                    if (d.property <= 1) {
                        const target: i32 = @intCast(if (d.property == 0) channel else stream_index);
                        i = if (target > d.value) d.left else d.right;
                    } else if (d.property >= predictor.NUM_BASE_PROPERTIES and (d.property - predictor.NUM_BASE_PROPERTIES) / 4 >= prev_channels) {
                        i = if (d.value < 0) d.left else d.right;
                    } else {
                        return i;
                    }
                },
                .leaf => return i,
            }
        }
    }

    /// Builds the tree for one channel, dropping the decisions fixed by the
    /// channel index, stream index and number of usable previous channels.
    pub fn flatten(self: *const MaTree, allocator: std.mem.Allocator, channel: u32, stream_index: u32, prev_channels: u32) !FlatTree {
        var nodes: std.ArrayList(Node) = .empty;
        errdefer nodes.deinit(allocator);
        // Breadth-first copy; queue entries are source indices, output indices follow.
        var queue: std.ArrayList(u32) = .empty;
        defer queue.deinit(allocator);
        try queue.append(allocator, self.skipStatic(0, channel, stream_index, prev_channels));
        var head: usize = 0;
        var need_self_correcting = false;
        var max_prev_depth: u32 = 0;
        while (head < queue.items.len) : (head += 1) {
            const src = queue.items[head];
            switch (self.nodes[src]) {
                .decision => |d| {
                    if (d.property == 15) need_self_correcting = true;
                    if (d.property >= predictor.NUM_BASE_PROPERTIES) {
                        max_prev_depth = @max(max_prev_depth, (d.property - predictor.NUM_BASE_PROPERTIES) / 4 + 1);
                    }
                    const left: u32 = @intCast(queue.items.len);
                    try queue.append(allocator, self.skipStatic(d.left, channel, stream_index, prev_channels));
                    try queue.append(allocator, self.skipStatic(d.right, channel, stream_index, prev_channels));
                    try nodes.append(allocator, .{ .decision = .{ .property = d.property, .value = d.value, .left = left, .right = left + 1 } });
                },
                .leaf => |leaf| {
                    if (leaf.predictor == .self_correcting) need_self_correcting = true;
                    try nodes.append(allocator, .{ .leaf = leaf });
                },
            }
        }
        return .{
            .nodes = try nodes.toOwnedSlice(allocator),
            .need_self_correcting = need_self_correcting,
            .max_prev_channel_depth = max_prev_depth,
        };
    }
};

pub const FlatTree = struct {
    nodes: []Node,
    need_self_correcting: bool,
    max_prev_channel_depth: u32,

    pub fn deinit(self: *FlatTree, allocator: std.mem.Allocator) void {
        allocator.free(self.nodes);
        self.* = undefined;
    }

    pub inline fn getLeaf(self: *const FlatTree, props: anytype) *const Leaf {
        var i: u32 = 0;
        while (true) {
            switch (self.nodes[i]) {
                .decision => |d| i = if (props.get(d.property) > d.value) d.left else d.right,
                .leaf => |*leaf| return leaf,
            }
        }
    }

    pub fn singleNode(self: *const FlatTree) ?*const Leaf {
        return switch (self.nodes[0]) {
            .leaf => |*leaf| leaf,
            else => null,
        };
    }
};

//------------------------------------------------------------------------------
// Modular header

pub const ModularHeader = struct {
    use_global_tree: bool,
    wp_params: WpHeader,
    transforms: []transform.TransformInfo,

    fn read(allocator: std.mem.Allocator, br: *BitReader) !ModularHeader {
        const use_global_tree = try br.readBool();
        const wp_params = try WpHeader.read(br);
        const nb_transforms = try br.readU32(.{ U32.constant(0), U32.constant(1), U32.bitsOffset(2, 4), U32.bitsOffset(18, 8) });
        if (nb_transforms > MAX_TRANSFORMS) return error.InvalidData;
        const transforms = try allocator.alloc(transform.TransformInfo, nb_transforms);
        var built: usize = 0;
        errdefer {
            for (transforms[0..built]) |*t| t.deinit(allocator);
            allocator.free(transforms);
        }
        for (transforms) |*t| {
            t.* = try transform.TransformInfo.read(allocator, br, &wp_params);
            built += 1;
        }
        return .{ .use_global_tree = use_global_tree, .wp_params = wp_params, .transforms = transforms };
    }

    fn deinit(self: *ModularHeader, allocator: std.mem.Allocator) void {
        for (self.transforms) |*t| t.deinit(allocator);
        allocator.free(self.transforms);
        self.* = undefined;
    }
};

/// Reads a (sub-)image header and its MA tree, validating the transforms
/// against `channels`.
fn readLocalHeader(allocator: std.mem.Allocator, br: *BitReader, channels: *const Channels, global_tree: ?*const MaTree) !struct { header: ModularHeader, tree: ?MaTree } {
    var header = try ModularHeader.read(allocator, br);
    errdefer header.deinit(allocator);

    var transformed = try channels.clone(allocator);
    defer transformed.deinit(allocator);
    for (header.transforms) |*t| try t.prepare(allocator, &transformed);
    if (debug_trace) {
        std.debug.print("modular header: global_tree={} transforms={d} channels {d} -> {d}\n", .{ header.use_global_tree, header.transforms.len, channels.info.items.len, transformed.info.items.len });
        for (header.transforms) |t| switch (t) {
            .rct => |r| std.debug.print("  rct begin={d} type={d}\n", .{ r.begin_c, r.rct_type }),
            .palette => |pal| std.debug.print("  palette begin={d} num_c={d} colors={d} deltas={d}\n", .{ pal.begin_c, pal.num_c, pal.nb_colors, pal.nb_deltas }),
            .squeeze => |sq| {
                std.debug.print("  squeeze {d} steps:", .{sq.params.len});
                for (sq.params) |sp| std.debug.print(" ({s} {s} begin={d} num={d})", .{ if (sp.horizontal) "h" else "v", if (sp.in_place) "inplace" else "append", sp.begin_c, sp.num_c });
                std.debug.print("\n", .{});
            },
        };
        for (transformed.info.items, 0..) |ch, i| std.debug.print("  ch{d}: {d}x{d} shift {d},{d}\n", .{ i, ch.width, ch.height, ch.hshift, ch.vshift });
    }
    if (transformed.info.items.len > max_transformed_channels) return error.InvalidData;

    var tree: ?MaTree = null;
    if (header.use_global_tree) {
        if (global_tree == null) return error.InvalidData;
    } else {
        var local_samples: u64 = 0;
        for (transformed.info.items) |ch| local_samples += @as(u64, ch.width) * ch.height;
        const node_limit: usize = @intCast(@min(1024 + local_samples, 1 << 20));
        tree = try MaTree.read(allocator, br, node_limit);
    }
    return .{ .header = header, .tree = tree };
}

//------------------------------------------------------------------------------
// Modular image

pub const ChannelParams = struct {
    width: u32,
    height: u32,
    hshift: u32 = 0,
    vshift: u32 = 0,

    pub fn info(self: ChannelParams) ChannelInfo {
        return .{
            .width = shiftSize(self.width, self.hshift),
            .height = shiftSize(self.height, self.vshift),
            .hshift = @intCast(self.hshift),
            .vshift = @intCast(self.vshift),
            .original_width = self.width,
            .original_height = self.height,
        };
    }
};

pub fn shiftSize(size: u32, shift: u32) u32 {
    return (size + (@as(u32, 1) << @intCast(shift)) - 1) >> @intCast(shift);
}

pub const Params = struct {
    group_dim: u32,
    bit_depth: u32,
    channels: []const ChannelParams,
    global_tree: ?*const MaTree,
};

/// A Modular image with storage for all its channels.
pub const ModularImage = struct {
    header: ModularHeader,
    local_tree: ?MaTree,
    tree: *const MaTree,
    group_dim: u32,
    bit_depth: u32,
    channels: Channels,
    meta_channels: std.ArrayList(Plane),
    image_channels: []Plane,

    /// An image without channels; nothing is coded for it.
    pub fn initEmpty(allocator: std.mem.Allocator, group_dim: u32, bit_depth: u32) !ModularImage {
        return .{
            .header = .{ .use_global_tree = false, .wp_params = .{}, .transforms = try allocator.alloc(transform.TransformInfo, 0) },
            .local_tree = null,
            .tree = undefined,
            .group_dim = group_dim,
            .bit_depth = bit_depth,
            .channels = .{},
            .meta_channels = .empty,
            .image_channels = try allocator.alloc(Plane, 0),
        };
    }

    pub fn read(allocator: std.mem.Allocator, br: *BitReader, params: Params) !ModularImage {
        if (params.channels.len == 0) return initEmpty(allocator, params.group_dim, params.bit_depth);
        var channels = Channels{};
        errdefer channels.deinit(allocator);
        for (params.channels) |ch| try channels.info.append(allocator, ch.info());

        const local = try readLocalHeader(allocator, br, &channels, params.global_tree);
        var header = local.header;
        errdefer header.deinit(allocator);
        var local_tree = local.tree;
        errdefer if (local_tree) |*t| t.deinit(allocator);

        var meta_channels: std.ArrayList(Plane) = .empty;
        errdefer {
            for (meta_channels.items) |*p| p.deinit(allocator);
            meta_channels.deinit(allocator);
        }
        for (header.transforms) |t| try t.prepareMetaChannels(allocator, &meta_channels);

        const image_channels = try allocator.alloc(Plane, channels.info.items.len);
        var built: usize = 0;
        errdefer {
            for (image_channels[0..built]) |*p| p.deinit(allocator);
            allocator.free(image_channels);
        }
        for (image_channels, channels.info.items) |*plane, info| {
            plane.* = try Plane.init(allocator, info.width, info.height);
            built += 1;
        }

        return .{
            .header = header,
            .local_tree = local_tree,
            .tree = undefined,
            .group_dim = params.group_dim,
            .bit_depth = params.bit_depth,
            .channels = channels,
            .meta_channels = meta_channels,
            .image_channels = image_channels,
        };
    }

    /// Resolves the tree pointer; must be called once the image has its final
    /// address (the global tree pointer outlives the image).
    pub fn bindTree(self: *ModularImage, global_tree: ?*const MaTree) void {
        if (self.local_tree) |*t| {
            self.tree = t;
        } else if (global_tree) |t| {
            self.tree = t;
        }
    }

    pub fn deinit(self: *ModularImage, allocator: std.mem.Allocator) void {
        for (self.image_channels) |*p| p.deinit(allocator);
        allocator.free(self.image_channels);
        for (self.meta_channels.items) |*p| p.deinit(allocator);
        self.meta_channels.deinit(allocator);
        self.channels.deinit(allocator);
        if (self.local_tree) |*t| t.deinit(allocator);
        self.header.deinit(allocator);
        self.* = undefined;
    }

    pub fn hasPalette(self: *const ModularImage) bool {
        for (self.header.transforms) |t| if (t == .palette) return true;
        return false;
    }

    pub fn hasSqueeze(self: *const ModularImage) bool {
        for (self.header.transforms) |t| if (t == .squeeze) return true;
        return false;
    }

    /// Applies the transforms and returns views of every transformed channel.
    pub fn prepareSubimage(self: *ModularImage, allocator: std.mem.Allocator) !Subimage {
        var channels = try self.channels.clone(allocator);
        defer channels.deinit(allocator);
        var meta_grids: std.ArrayList(Grid) = .empty;
        defer meta_grids.deinit(allocator);
        for (self.meta_channels.items) |*p| try meta_grids.append(allocator, p.view());
        var grids: std.ArrayList(TransformedGrid) = .empty;
        errdefer {
            for (grids.items) |*g| g.deinit(allocator);
            grids.deinit(allocator);
        }
        for (self.image_channels) |*p| try grids.append(allocator, .{ .leader = p.view() });
        for (self.header.transforms) |t| try t.transformChannels(allocator, &channels, &meta_grids, &grids);

        var sub = Subimage{
            .header = &self.header,
            .tree = self.tree,
            .bit_depth = self.bit_depth,
            .nb_meta_channels = channels.nb_meta_channels,
            .grids = grids,
        };
        try sub.channel_info.appendSlice(allocator, channels.info.items);
        return sub;
    }

    /// The part decoded in the global section: meta channels and channels no
    /// larger than a group.
    pub fn prepareGmodular(self: *ModularImage, allocator: std.mem.Allocator) !Subimage {
        var sub = try self.prepareSubimage(allocator);
        errdefer sub.deinit(allocator);
        var keep: usize = 0;
        while (keep < sub.channel_info.items.len) : (keep += 1) {
            const info = sub.channel_info.items[keep];
            if (keep >= sub.nb_meta_channels and (info.width > self.group_dim or info.height > self.group_dim)) break;
        }
        for (sub.grids.items[keep..]) |*g| g.deinit(allocator);
        sub.channel_info.shrinkRetainingCapacity(keep);
        sub.grids.shrinkRetainingCapacity(keep);
        return sub;
    }

    /// Splits the channels larger than a group into the LF group and pass
    /// group sub-images. `pass_shifts` lists, for the last pass of each
    /// downsampling range, the [min, max) shift range it covers.
    pub fn prepareGroups(self: *ModularImage, allocator: std.mem.Allocator, pass_shifts: []const PassShift, num_lf_groups: usize, num_groups: usize) !Groups {
        const num_passes = pass_shifts[pass_shifts.len - 1].last_pass + 1;
        const group_dim = self.group_dim;
        const group_dim_shift: u5 = @intCast(@ctz(group_dim));

        var sub = try self.prepareSubimage(allocator);
        defer sub.deinit(allocator);

        var groups = Groups{ .lf_groups = &.{}, .pass_groups = &.{} };
        errdefer groups.deinit(allocator);
        const empty = Subimage.empty(&self.header, self.tree, self.bit_depth);
        groups.lf_groups = try allocator.alloc(Subimage, num_lf_groups);
        @memset(groups.lf_groups, empty);
        groups.pass_groups = try allocator.alloc([]Subimage, num_passes);
        @memset(groups.pass_groups, &.{});
        for (groups.pass_groups) |*pass| {
            pass.* = try allocator.alloc(Subimage, num_groups);
            @memset(pass.*, empty);
        }

        // Everything from the first channel larger than a group on is
        // decoded in groups, including smaller channels that follow it.
        var first: usize = 0;
        while (first < sub.channel_info.items.len) : (first += 1) {
            const info = sub.channel_info.items[first];
            if (first >= sub.nb_meta_channels and (info.width > group_dim or info.height > group_dim)) break;
        }
        for (sub.channel_info.items[first..], sub.grids.items[first..]) |info, tg| {
            if (info.hshift < 0 or info.vshift < 0) return error.InvalidData;
            const hshift: u5 = @intCast(info.hshift);
            const vshift: u5 = @intCast(info.vshift);
            const original_width = info.original_width;
            const original_height = info.original_height;
            const view = tg.leader;

            var target: []Subimage = undefined;
            var tiles: []Grid = undefined;
            if (info.hshift < 3 or info.vshift < 3) {
                const shift = @min(info.hshift, info.vshift);
                var pass_idx: usize = 0;
                for (pass_shifts) |ps| {
                    if (shift >= ps.min_shift and shift < ps.max_shift) {
                        pass_idx = ps.last_pass;
                        break;
                    }
                }
                const gw = group_dim >> hshift;
                const gh = group_dim >> vshift;
                if (gw == 0 or gh == 0) return error.InvalidData;
                const cols = (original_width + group_dim - 1) >> group_dim_shift;
                const rows = (original_height + group_dim - 1) >> group_dim_shift;
                if (@as(usize, cols) * rows != num_groups) return error.InvalidData;
                tiles = try view.tiles(allocator, gw, gh, cols, rows);
                target = groups.pass_groups[pass_idx];
            } else {
                const gw = group_dim >> @intCast(info.hshift - 3);
                const gh = group_dim >> @intCast(info.vshift - 3);
                if (gw == 0 or gh == 0) return error.InvalidData;
                const cols = (original_width + (group_dim << 3) - 1) >> (group_dim_shift + 3);
                const rows = (original_height + (group_dim << 3) - 1) >> (group_dim_shift + 3);
                if (@as(usize, cols) * rows != num_lf_groups) return error.InvalidData;
                tiles = try view.tiles(allocator, gw, gh, cols, rows);
                target = groups.lf_groups;
            }
            defer allocator.free(tiles);

            for (target, tiles) |*sub_group, tile| {
                if (tile.isEmpty()) continue;
                try sub_group.channel_info.append(allocator, .{
                    .width = @intCast(tile.width),
                    .height = @intCast(tile.height),
                    .hshift = info.hshift,
                    .vshift = info.vshift,
                    .original_width = @as(u32, @intCast(tile.width)) << hshift,
                    .original_height = @as(u32, @intCast(tile.height)) << vshift,
                });
                try sub_group.grids.append(allocator, .{ .leader = tile });
            }
        }
        return groups;
    }

    /// Inverts the transforms once every group has been decoded.
    /// Undoes the transforms once every group has been decoded.
    pub fn finish(self: *ModularImage, allocator: std.mem.Allocator, par: parallel.Parallel) !void {
        var sub = try self.prepareSubimage(allocator);
        defer sub.deinit(allocator);
        try sub.finish(allocator, par);
    }
};

pub const PassShift = struct {
    last_pass: usize,
    min_shift: i32,
    max_shift: i32,
};

pub const Groups = struct {
    lf_groups: []Subimage,
    pass_groups: [][]Subimage,

    pub fn deinit(self: *Groups, allocator: std.mem.Allocator) void {
        for (self.lf_groups) |*g| g.deinit(allocator);
        allocator.free(self.lf_groups);
        for (self.pass_groups) |pass| {
            for (pass) |*g| g.deinit(allocator);
            allocator.free(pass);
        }
        allocator.free(self.pass_groups);
        self.* = undefined;
    }
};

/// A set of transformed channels ready to be decoded.
pub const Subimage = struct {
    header: *const ModularHeader,
    tree: *const MaTree,
    bit_depth: u32,
    nb_meta_channels: u32 = 0,
    channel_info: std.ArrayList(ChannelInfo) = .empty,
    grids: std.ArrayList(TransformedGrid) = .empty,

    fn empty(header: *const ModularHeader, tree: *const MaTree, bit_depth: u32) Subimage {
        return .{ .header = header, .tree = tree, .bit_depth = bit_depth };
    }

    pub fn deinit(self: *Subimage, allocator: std.mem.Allocator) void {
        for (self.grids.items) |*g| g.deinit(allocator);
        self.grids.deinit(allocator);
        self.channel_info.deinit(allocator);
        self.* = undefined;
    }

    pub fn isEmpty(self: *const Subimage) bool {
        return self.channel_info.items.len == 0;
    }

    /// Inverts the transforms of the header.
    pub fn finish(self: *Subimage, allocator: std.mem.Allocator, par: parallel.Parallel) !void {
        var i = self.header.transforms.len;
        while (i > 0) {
            i -= 1;
            try self.header.transforms[i].inverse(allocator, par, &self.grids, self.bit_depth);
        }
    }

    /// Reads the local header of a group sub-image and decodes it into the
    /// views of this sub-image, including its local transforms.
    pub fn decodeGroup(self: *Subimage, allocator: std.mem.Allocator, br: *BitReader, global_tree: ?*const MaTree, stream_index: u32) !void {
        if (self.isEmpty()) return;

        var channels = Channels{};
        defer channels.deinit(allocator);
        try channels.info.appendSlice(allocator, self.channel_info.items);

        const local = try readLocalHeader(allocator, br, &channels, global_tree);
        var header = local.header;
        defer header.deinit(allocator);
        var local_tree = local.tree;
        defer if (local_tree) |*t| t.deinit(allocator);
        const tree: *const MaTree = if (local_tree) |*t| t else global_tree.?;

        var meta_channels: std.ArrayList(Plane) = .empty;
        defer {
            for (meta_channels.items) |*p| p.deinit(allocator);
            meta_channels.deinit(allocator);
        }
        for (header.transforms) |t| try t.prepareMetaChannels(allocator, &meta_channels);

        var meta_grids: std.ArrayList(Grid) = .empty;
        defer meta_grids.deinit(allocator);
        for (meta_channels.items) |*p| try meta_grids.append(allocator, p.view());

        var grids: std.ArrayList(TransformedGrid) = .empty;
        defer {
            for (grids.items) |*g| g.deinit(allocator);
            grids.deinit(allocator);
        }
        for (self.grids.items) |tg| try grids.append(allocator, .{ .leader = tg.leader });
        for (header.transforms) |t| try t.transformChannels(allocator, &channels, &meta_grids, &grids);

        var sub = Subimage{
            .header = &header,
            .tree = tree,
            .bit_depth = self.bit_depth,
            .nb_meta_channels = channels.nb_meta_channels,
            .grids = grids,
        };
        grids = .empty;
        defer sub.deinit(allocator);
        try sub.channel_info.appendSlice(allocator, channels.info.items);

        if (debug_trace) {
            std.debug.print("group stream {d}: {d} channels, {d} bytes\n", .{ stream_index, sub.channel_info.items.len, br.data.len });
            for (sub.channel_info.items, 0..) |ch, i| std.debug.print("  ch{d}: {d}x{d} shift {d},{d}\n", .{ i, ch.width, ch.height, ch.hshift, ch.vshift });
        }
        try sub.decode(allocator, br, stream_index);
        try sub.finish(allocator, .serial);
    }

    /// Decodes the samples of every channel.
    pub fn decode(self: *Subimage, allocator: std.mem.Allocator, br: *BitReader, stream_index: u32) !void {
        var dist_multiplier: u32 = 0;
        for (self.channel_info.items) |info| dist_multiplier = @max(dist_multiplier, info.width);

        var reader = entropy.SymbolReader.init(&self.tree.histograms);
        defer reader.deinit(allocator);
        try reader.begin(br);

        if (reader.rleMode()) |rle| {
            if (try self.fastLosslessClusters(allocator, stream_index)) |clusters| {
                defer allocator.free(clusters);
                var rle_state = RleState{};
                for (clusters, self.grids.items) |cluster, tg| {
                    if (tg.leader.isEmpty()) continue;
                    try decodeFastLossless(br, &reader, &rle_state, rle, cluster, tg.leader);
                }
                return;
            }
        }

        var state = predictor.PredictorState{};
        defer state.deinit(allocator);
        // Previously decoded channels grouped by shape, most recent first.
        var prev_grids: std.ArrayList(Grid) = .empty;
        defer prev_grids.deinit(allocator);

        for (self.channel_info.items, self.grids.items, 0..) |info, tg, i| {
            const target = tg.leader;
            if (target.isEmpty()) continue;
            var tree = try self.flattenTree(allocator, i, stream_index);
            defer tree.deinit(allocator);

            if (tree.singleNode()) |node| {
                try decodeSingleNode(allocator, br, &reader, dist_multiplier, &state, &self.header.wp_params, target, node);
            } else if (try TreeLut.build(allocator, &tree)) |lut| {
                defer allocator.free(lut.clusters);
                switch (lut.predictor) {
                    .gradient => try decodeGradientLut(allocator, br, &reader, dist_multiplier, lut.clusters, target),
                    else => try decodeWeightedLut(allocator, br, &reader, dist_multiplier, lut.clusters, &self.header.wp_params, target),
                }
            } else {
                prev_grids.clearRetainingCapacity();
                var j = i;
                while (j > 0 and prev_grids.items.len < tree.max_prev_channel_depth) {
                    j -= 1;
                    if (info.sameShape(self.channel_info.items[j])) {
                        try prev_grids.append(allocator, self.grids.items[j].leader);
                    }
                }
                const wp: ?*const WpHeader = if (tree.need_self_correcting) &self.header.wp_params else null;
                try state.reset(allocator, @intCast(target.width), prev_grids.items, wp);
                try decodeSlow(allocator, br, &reader, dist_multiplier, &tree, &state, target);
            }
        }
        try reader.finalize();
    }

    /// The tree as channel `index` sees it. Caller owns the tree.
    fn flattenTree(self: *const Subimage, allocator: std.mem.Allocator, index: usize, stream_index: u32) !FlatTree {
        const info = self.channel_info.items[index];
        var prev_count: u32 = 0;
        for (self.channel_info.items[0..index]) |prev| {
            if (info.sameShape(prev)) prev_count += 1;
        }
        return self.tree.flatten(allocator, @intCast(index), stream_index, prev_count);
    }

    /// The cluster of every channel when each has only the leaf of libjxl's
    /// fast lossless mode, otherwise null. Caller owns the clusters.
    fn fastLosslessClusters(self: *const Subimage, allocator: std.mem.Allocator, stream_index: u32) !?[]u8 {
        const clusters = try allocator.alloc(u8, self.grids.items.len);
        errdefer allocator.free(clusters);
        for (clusters, self.grids.items, 0..) |*cluster, tg, i| {
            if (tg.leader.isEmpty()) continue;
            var tree = try self.flattenTree(allocator, i, stream_index);
            defer tree.deinit(allocator);
            const node = tree.singleNode();
            if (node == null or node.?.predictor != .gradient or node.?.offset != 0 or node.?.multiplier != 1) {
                allocator.free(clusters);
                return null;
            }
            cluster.* = node.?.cluster;
        }
        return clusters;
    }
};

//------------------------------------------------------------------------------
// Sample decoding loops

const RleState = struct {
    value: i32 = 0,
    repeat: u32 = 0,

    inline fn next(self: *RleState, br: *BitReader, reader: *entropy.SymbolReader, cluster: u8, mode: entropy.RleMode) !i32 {
        if (self.repeat == 0) {
            switch (try reader.readRle(br, cluster, mode)) {
                .value => |v| {
                    self.value = bit_reader.unpackSigned(v);
                    self.repeat = 1;
                },
                .repeat => |len| self.repeat = len,
            }
        }
        self.repeat -%= 1;
        return self.value;
    }
};

/// libjxl's fast lossless streams: gradient predictor with RLE tokens.
fn decodeFastLossless(br: *BitReader, reader: *entropy.SymbolReader, rle: *RleState, mode: entropy.RleMode, cluster: u8, target: Grid) !void {
    {
        var w: i32 = 0;
        for (target.row(0)) |*out| {
            w +%= try rle.next(br, reader, cluster, mode);
            out.* = w;
        }
    }
    for (1..target.height) |y| {
        const prev_row = target.row(y - 1);
        const out_row = target.row(y);
        var w = prev_row[0] +% try rle.next(br, reader, cluster, mode);
        out_row[0] = w;
        for (1..target.width) |x| {
            const pred = predictor.gradClamped(prev_row[x], w, prev_row[x - 1]);
            w = pred +% try rle.next(br, reader, cluster, mode);
            out_row[x] = w;
        }
    }
}

/// Property values covered by the lookup tables of the fast paths.
const lut_range: i32 = 512 << 4;

/// A tree that only compares one property, either the gradient (with the
/// gradient predictor) or the error of the weighted predictor (with that
/// predictor), turned into the cluster of every clamped property value.
const TreeLut = struct {
    clusters: []u8,
    predictor: Predictor,

    /// Null when the tree is not of that shape or a split value falls
    /// outside the table.
    fn build(allocator: std.mem.Allocator, tree: *const FlatTree) !?TreeLut {
        var property: ?u32 = null;
        var predictor_kind: ?Predictor = null;
        for (tree.nodes) |node| {
            switch (node) {
                .decision => |d| {
                    if (property) |p| {
                        if (d.property != p) return null;
                    } else {
                        property = d.property;
                    }
                    if (d.value < -lut_range - 1 or d.value >= lut_range - 1) return null;
                },
                .leaf => |leaf| {
                    if (leaf.multiplier != 1 or leaf.offset != 0) return null;
                    if (predictor_kind) |p| {
                        if (leaf.predictor != p) return null;
                    } else {
                        predictor_kind = leaf.predictor;
                    }
                },
            }
        }
        const prop = property orelse return null;
        const pred = predictor_kind orelse return null;
        const wanted: Predictor = if (prop == 9) .gradient else if (prop == 15) .self_correcting else return null;
        if (pred != wanted) return null;

        const clusters = try allocator.alloc(u8, 2 * @as(usize, @intCast(lut_range)));
        errdefer allocator.free(clusters);
        // Ranges are (begin, end]: a decision sends values above its split left.
        const Range = struct { begin: i32, end: i32, node: u32 };
        var stack: std.ArrayList(Range) = .empty;
        defer stack.deinit(allocator);
        try stack.append(allocator, .{ .begin = -lut_range - 1, .end = lut_range - 1, .node = 0 });
        while (stack.pop()) |range| {
            switch (tree.nodes[range.node]) {
                .decision => |d| {
                    const split = std.math.clamp(d.value, range.begin, range.end);
                    try stack.append(allocator, .{ .begin = split, .end = range.end, .node = d.left });
                    try stack.append(allocator, .{ .begin = range.begin, .end = split, .node = d.right });
                },
                .leaf => |leaf| {
                    var v = range.begin + 1;
                    while (v <= range.end) : (v += 1) clusters[@intCast(v + lut_range)] = leaf.cluster;
                },
            }
        }
        return .{ .clusters = clusters, .predictor = pred };
    }
};

inline fn lutIndex(value: i64) usize {
    return @intCast(std.math.clamp(value, -@as(i64, lut_range), lut_range - 1) + lut_range);
}

/// Decodes a channel whose tree only looks at the gradient property and
/// predicts with the clamped gradient.
fn decodeGradientLut(allocator: std.mem.Allocator, br: *BitReader, reader: *entropy.SymbolReader, dist_multiplier: u32, clusters: []const u8, target: Grid) !void {
    const width = target.width;
    for (0..target.height) |y| {
        const row = target.row(y);
        const prev: ?[]const i32 = if (y > 0) target.row(y - 1) else null;
        for (0..width) |x| {
            const left: i32 = if (x > 0) row[x - 1] else if (prev) |p| p[0] else 0;
            const top: i32 = if (prev) |p| p[x] else left;
            const topleft: i32 = if (x > 0 and prev != null) prev.?[x - 1] else left;
            const guess = predictor.gradClamped(top, left, topleft);
            const cluster = clusters[lutIndex(@as(i64, top) + left - topleft)];
            const token = try reader.readClustered(allocator, br, cluster, dist_multiplier);
            row[x] = bit_reader.unpackSigned(token) +% guess;
        }
    }
}

/// Decodes a channel whose tree only looks at the error of the weighted
/// predictor and predicts with it.
fn decodeWeightedLut(allocator: std.mem.Allocator, br: *BitReader, reader: *entropy.SymbolReader, dist_multiplier: u32, clusters: []const u8, wp_header: *const WpHeader, target: Grid) !void {
    const width = target.width;
    var wp = try predictor.SelfCorrecting.init(allocator, @intCast(width), wp_header.*);
    defer wp.deinit(allocator);
    for (0..target.height) |y| {
        const row = target.row(y);
        const prev: ?[]const i32 = if (y > 0) target.row(y - 1) else null;
        const prev2: ?[]const i32 = if (y > 1) target.row(y - 2) else null;
        for (0..width) |x| {
            const w: i32 = if (x > 0) row[x - 1] else if (prev) |p| p[0] else 0;
            const n: i32 = if (prev) |p| p[x] else w;
            const nw: i32 = if (x > 0 and prev != null) prev.?[x - 1] else w;
            const ne: i32 = if (prev != null and x + 1 < width) prev.?[x + 1] else n;
            const nn: i32 = if (prev2) |p| p[x] else n;
            const pred = wp.predict(n, nw, ne, w, nn);
            const cluster = clusters[lutIndex(pred.max_error)];
            const token = try reader.readClustered(allocator, br, cluster, dist_multiplier);
            const value = bit_reader.unpackSigned(token) +% @as(i32, @truncate((pred.prediction + 3) >> 3));
            row[x] = value;
            wp.record(pred, value);
        }
    }
}

fn decodeSingleNode(
    allocator: std.mem.Allocator,
    br: *BitReader,
    reader: *entropy.SymbolReader,
    dist_multiplier: u32,
    state: *predictor.PredictorState,
    wp_header: *const WpHeader,
    target: Grid,
    node: *const Leaf,
) !void {
    const cluster = node.cluster;
    const multiplier: i32 = @bitCast(node.multiplier);
    if (node.predictor == .zero) {
        if (reader.histograms.singleToken(cluster)) |token| {
            const value = bit_reader.unpackSigned(token) *% multiplier +% node.offset;
            for (0..target.height) |y| @memset(target.row(y), value);
            return;
        }
        for (0..target.height) |y| {
            for (target.row(y)) |*out| {
                const token = try reader.readClustered(allocator, br, cluster, dist_multiplier);
                out.* = bit_reader.unpackSigned(token) *% multiplier +% node.offset;
            }
        }
        return;
    }
    if (node.predictor == .gradient and node.offset == 0 and node.multiplier == 1) {
        var w: i32 = 0;
        for (target.row(0)) |*out| {
            w +%= bit_reader.unpackSigned(try reader.readClustered(allocator, br, cluster, dist_multiplier));
            out.* = w;
        }
        for (1..target.height) |y| {
            const prev_row = target.row(y - 1);
            const out_row = target.row(y);
            w = prev_row[0] +% bit_reader.unpackSigned(try reader.readClustered(allocator, br, cluster, dist_multiplier));
            out_row[0] = w;
            for (1..target.width) |x| {
                const pred = predictor.gradClamped(prev_row[x], w, prev_row[x - 1]);
                w = pred +% bit_reader.unpackSigned(try reader.readClustered(allocator, br, cluster, dist_multiplier));
                out_row[x] = w;
            }
        }
        return;
    }

    const wp: ?*const WpHeader = if (node.predictor == .self_correcting) wp_header else null;
    try state.reset(allocator, @intCast(target.width), &.{}, wp);
    const tree = FlatTree{ .nodes = @constCast(&[_]Node{.{ .leaf = node.* }}), .need_self_correcting = wp != null, .max_prev_channel_depth = 0 };
    try decodeSlow(allocator, br, reader, dist_multiplier, &tree, state, target);
}

inline fn decodeOne(
    allocator: std.mem.Allocator,
    br: *BitReader,
    reader: *entropy.SymbolReader,
    dist_multiplier: u32,
    tree: *const FlatTree,
    state: *predictor.PredictorState,
    comptime edge: bool,
) !i32 {
    const props = state.properties(edge);
    const leaf = tree.getLeaf(&props);
    const token = try reader.readClustered(allocator, br, leaf.cluster, dist_multiplier);
    const diff = bit_reader.unpackSigned(token) *% @as(i32, @bitCast(leaf.multiplier)) +% leaf.offset;
    const value = diff +% props.predict(leaf.predictor);
    props.record(value);
    return value;
}

fn decodeSlow(
    allocator: std.mem.Allocator,
    br: *BitReader,
    reader: *entropy.SymbolReader,
    dist_multiplier: u32,
    tree: *const FlatTree,
    state: *predictor.PredictorState,
    target: Grid,
) !void {
    const width = target.width;
    for (0..target.height) |y| {
        const row = target.row(y);
        if (y < 2 or width <= 4) {
            for (row) |*out| out.* = try decodeOne(allocator, br, reader, dist_multiplier, tree, state, true);
        } else {
            for (row[0..2]) |*out| out.* = try decodeOne(allocator, br, reader, dist_multiplier, tree, state, true);
            for (row[2 .. width - 2]) |*out| out.* = try decodeOne(allocator, br, reader, dist_multiplier, tree, state, false);
            for (row[width - 2 ..]) |*out| out.* = try decodeOne(allocator, br, reader, dist_multiplier, tree, state, true);
        }
    }
}

test {
    _ = transform;
}
