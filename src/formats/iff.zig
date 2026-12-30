const color = @import("../color.zig");
const FormatInterface = @import("../FormatInterface.zig");
const Image = @import("../Image.zig");
const utils = @import("../utils.zig");
const std = @import("std");
const PixelStorage = color.PixelStorage;
const PixelFormat = @import("../pixel_format.zig").PixelFormat;
const packbits = @import("../compressions/packbits.zig");
const io = @import("../io.zig");

const iff_description_length = 12;
const IFFMagicHeader = "FORM";
const ILBMMagicHeader = "ILBM";
const ACBMMagicHeader = "ACBM";
const PBMMagicHeader = "PBM ";
const DEEPMMagicHeader = "DEEP";

pub const Chunk = struct {
    id: u32,
    name: []const u8,

    pub fn init(name: []const u8) Chunk {
        std.debug.assert(name.len == 4);
        return .{
            .name = name,
            .id = std.mem.bigToNative(u32, std.mem.bytesToValue(u32, name)),
        };
    }
};

pub const Chunks = struct {
    pub const BMHD = Chunk.init("BMHD");
    pub const BODY = Chunk.init("BODY");
    pub const CAMG = Chunk.init("CAMG");
    pub const CMAP = Chunk.init("CMAP");
    pub const ABIT = Chunk.init("ABIT");
    // DEEP specific chunks
    pub const DGBL = Chunk.init("DBGL");
    pub const DLOC = Chunk.init("DLOC");
};

pub const ChunkHeader = extern struct {
    type: u32 align(1),
    length: u32 align(1),

    const Self = @This();

    pub fn name(self: *const Self) []const u8 {
        return std.mem.asBytes(&self.type);
    }
};

pub const IlbmCompressionType = enum(u8) {
    none = 0,
    // packbits compression
    byterun = 1,
    // Atari-ST files
    byterun2 = 2,
    _,
};

pub const DeepCompressionType = enum(u16) {
    none = 0,
    rle = 1,
    huffman = 2,
    dynamic_chuff = 3,
    jpeg = 4,
};

pub const MaskType = enum(u8) {
    none = 0,
    has_mask = 1,
    has_transparent_color = 2,
    has_lasso = 3,
    _,
};

pub const ViewportMode = enum(u32) {
    ehb = 0x80,
    ham = 0x800,
    pub fn isEhb(mode: u32) bool {
        return (@backingInt(ViewportMode.ehb) & mode) != 0;
    }
    pub fn isHam(mode: u32) bool {
        return (@backingInt(ViewportMode.ham) & mode) != 0;
    }
};

pub const IffFormat = enum(u8) {
    // Amiga line-interleaved format
    ilbm = 0,
    // PC-DeluxePaint chunky format
    pbm = 1,
    // AmigaBasic plane-interleaved format
    acbm = 2,
    // TVPaint/Aura .deep files
    deep = 3,
    bad = 4,
};

pub const BmhdHeader = extern struct {
    width: u16 = 0,
    height: u16 = 0,
    x: i16 = 0,
    y: i16 = 0,
    planes: u8 = 0,
    mask_type: MaskType = .none,
    compression_type: IlbmCompressionType = .none,
    pad: u8 = 0,
    transparent_color: u16 = 0,
    x_asoect: u8 = 0,
    y_aspect: u8 = 0,
    page_width: u16 = 0,
    page_height: u16 = 0,

    const Self = @This();

    pub const HeaderSize = @sizeOf(BmhdHeader);

    pub fn debug(self: *const Self) void {
        std.log.debug("{}", .{self});
    }
};

pub const DgblHeader = extern struct {
    width: u16 = 0,
    height: u16 = 0,
    compression_type: DeepCompressionType = .none,
    x_aspect: u8 = 0,
    y_aspect: u8 = 0,

    const Self = @This();

    pub fn debug(self: *const Self) void {
        std.log.debug("{}", .{self});
    }
};

const Header = enum { bmhd, dgbl };

pub const IffHeader = union(Header) {
    bmhd: BmhdHeader,
    dgbl: DgblHeader,

    fn width(self: IffHeader) u16 {
        return switch (self) {
            IffHeader.dgbl => |dgbl| dgbl.width,
            IffHeader.bmhd => |bmhd| bmhd.width,
        };
    }

    fn height(self: IffHeader) u16 {
        return switch (self) {
            IffHeader.dgbl => |dgbl| dgbl.height,
            IffHeader.bmhd => |bmhd| bmhd.height,
        };
    }

    fn debug(self: IffHeader) void {
        switch (self) {
            IffHeader.dgbl => |dgbl| dgbl.debug(),
            IffHeader.bmhd => |bmhd| bmhd.debug(),
        }
    }
};

fn getIffFormatId(magic_buffer: []const u8) Image.ReadError!IffFormat {
    if (magic_buffer.len != iff_description_length) {
        return Image.ReadError.InvalidData;
    }

    const is_iff = std.mem.eql(u8, magic_buffer[0..4], IFFMagicHeader[0..]);
    if (!is_iff) {
        return Image.ReadError.InvalidData;
    }

    if (std.mem.eql(u8, magic_buffer[8..], PBMMagicHeader[0..]))
        return IffFormat.pbm;

    if (std.mem.eql(u8, magic_buffer[8..], ILBMMagicHeader[0..]))
        return IffFormat.ilbm;

    if (std.mem.eql(u8, magic_buffer[8..], ACBMMagicHeader[0..]))
        return IffFormat.acbm;

    return Image.ReadError.InvalidData;
}

pub fn peekIffFormatId(reader: *std.Io.Reader) Image.ReadError!IffFormat {
    const magic_buffer = try reader.peek(iff_description_length);

    return getIffFormatId(magic_buffer);
}

pub fn takeIffFormatId(reader: *std.Io.Reader) Image.ReadError!IffFormat {
    const magic_buffer = try reader.take(iff_description_length);

    return getIffFormatId(magic_buffer);
}

pub fn decodeBmhdChunk(read_stream: *io.ReadStream) Image.ReadError!BmhdHeader {
    const reader = read_stream.reader();

    const chunk = try reader.takeStruct(ChunkHeader, .big);
    if (chunk.type != Chunks.BMHD.id) return Image.ReadError.InvalidData;
    if (chunk.length != @sizeOf(BmhdHeader)) return Image.ReadError.InvalidData;

    const header = try reader.takeStruct(BmhdHeader, .big);
    return header;
}

pub fn decodeDbglChunk(_: *io.ReadStream) Image.ReadError!DgblHeader {
    return DgblHeader{
        .width = 0,
        .height = 0,
        .compression_type = .none,
        .x_aspect = 0,
        .y_aspect = 0,
    };
}

pub fn loadHeader(read_stream: *io.ReadStream, format_id: IffFormat) Image.ReadError!IffHeader {
    return if (format_id == IffFormat.deep) IffHeader{ .dgbl = try decodeDbglChunk(read_stream) } else IffHeader{ .bmhd = try decodeBmhdChunk(read_stream) };
}

pub fn extendEhbPalette(palette: *utils.FixedStorage(color.Rgba32, 256)) void {
    const known_len = palette.data.len;
    palette.resize(64);
    const data = palette.data;
    if (known_len < 32) @memset(data[known_len..32], color.Rgba32.from.rgb(0, 0, 0));
    for (0..32) |i| {
        const c = data[i];
        // EHB mode extends the palette to 64 colors by adding 32 darker colors
        data[i + 32] = color.Rgba32.from.rgb(c.r >> 1, c.g >> 1, c.b >> 1);
    }
}

pub const IFF = struct {
    format_id: IffFormat = undefined,
    header: IffHeader = undefined,
    palette: utils.FixedStorage(color.Rgba32, 256) = .{},
    pitch: u16 = 0,
    pixel_byte_size: u8 = 0,
    viewport_mode: u32 = 0,

    pub fn width(self: *IFF) usize {
        return self.header.width();
    }

    pub fn height(self: *IFF) usize {
        return self.header.height();
    }

    pub fn pixelFormat(self: *IFF) Image.Error!PixelFormat {
        return switch (self.header.bmhd.planes) {
            1...8 => if (ViewportMode.isHam(self.viewport_mode)) .rgb24 else .indexed8,
            24 => .rgb24,
            else => Image.Error.Unsupported,
        };
    }

    /// How many bytes one pixel takes once its planes are put together.
    fn chunkySize(self: *IFF) usize {
        return if (self.header.bmhd.planes == 24) 3 else 1;
    }

    /// How many bytes the planes take, a mask among them.
    fn planarSize(self: *IFF) usize {
        // Every line of a chunky file is a whole number of 16 bits
        if (self.format_id == .pbm) return std.mem.alignForward(usize, self.width() * self.chunkySize(), 2) * self.height();
        return @as(usize, self.pitch) * self.height() * self.lineCount();
    }

    /// How many lines a file with its planes line by line holds for each line of
    /// the picture.
    fn lineCount(self: *IFF) usize {
        const has_mask_lines = self.format_id == .ilbm and self.header.bmhd.mask_type == .has_mask;
        return @as(usize, self.header.bmhd.planes) + @intFromBool(has_mask_lines);
    }

    pub fn formatInterface() FormatInterface {
        return FormatInterface{
            .formatDetect = formatDetect,
            .readImage = readImage,
            .writeImage = writeImage,
        };
    }

    pub fn formatDetect(read_stream: *io.ReadStream) Image.ReadError!bool {
        const reader = read_stream.reader();

        const iff_format = peekIffFormatId(reader) catch {
            return false;
        };

        return iff_format != .bad;
    }

    pub fn readImage(allocator: std.mem.Allocator, read_stream: *io.ReadStream) Image.ReadError!Image {
        var result = Image{};
        errdefer result.deinit(allocator);

        var iff = IFF{};

        const pixels = try iff.read(read_stream, allocator);

        result.pixels = pixels;
        result.width = iff.width();
        result.height = iff.height();

        return result;
    }

    pub fn writeImage(allocator: std.mem.Allocator, write_stream: *io.WriteStream, image: Image, encoder_options: Image.EncoderOptions) Image.WriteError!void {
        _ = allocator;
        _ = write_stream;
        _ = image;
        _ = encoder_options;
    }

    pub fn read(self: *IFF, read_stream: *io.ReadStream, allocator: std.mem.Allocator) Image.ReadError!color.PixelStorage {
        const reader = read_stream.reader();

        self.format_id = try takeIffFormatId(reader);
        self.header = try loadHeader(read_stream, self.format_id);
        self.pitch = (std.math.divCeil(u16, self.header.width(), 16) catch 0) * 2;

        const pixels = try self.decodeChunks(read_stream, allocator);

        return pixels;
    }

    pub fn decodeChunks(self: *IFF, read_stream: *io.ReadStream, allocator: std.mem.Allocator) !color.PixelStorage {
        const reader = read_stream.reader();
        while (true) {
            const chunk = try reader.takeStruct(ChunkHeader, .big);
            // A chunk of an odd length is followed by one byte that it does not count
            const end: u64 = read_stream.getPos() + chunk.length + (chunk.length & 1);
            switch (chunk.type) {
                Chunks.ABIT.id, Chunks.BODY.id => return try self.decodeILBMPixelChunk(read_stream, &chunk, allocator),
                Chunks.CAMG.id => try self.decodeCAMGChunk(read_stream),
                Chunks.CMAP.id => try self.decodeCMAPChunk(read_stream, &chunk),
                // skip unsupported chunks
                else => {},
            }
            const rest = std.math.sub(u64, end, read_stream.getPos()) catch return Image.ReadError.InvalidData;
            try reader.discardAll64(rest);
        }
    }

    pub fn decodeByteRun2(self: *IFF, read_stream: *io.ReadStream, tmp_buffer: []u8, allocator: std.mem.Allocator) !void {
        const header = self.header.bmhd;
        const pitch = self.pitch;
        const reader = read_stream.reader();

        @memset(tmp_buffer, 0);

        // Atari ST ByteRun2 compression: each bitplane is stored and compressed in column
        for (0..header.planes) |plane| {
            // Each plane is stored in a 'VDAT' chunk inside the 'BODY' chunk
            // skip VDAT chunk ID & size
            try reader.discardAll(8);
            const count = std.math.sub(u16, try reader.takeInt(u16, .big), 2) catch return Image.ReadError.InvalidData;
            const cmds: []u8 = try allocator.alloc(u8, count);
            defer allocator.free(cmds);

            _ = try reader.readSliceAll(cmds);

            var x: u32 = 0;
            var y: u32 = 0;
            var dataCount: u16 = 0;
            var index: usize = 0;
            const plane_offset = plane * self.height() * pitch;
            while (x < pitch) : (index += 1) {
                if (index == cmds.len) return Image.ReadError.InvalidData;
                const cmd: i8 = @bitCast(cmds[index]);
                var repeat: u16 = 0;
                switch (cmd) {
                    0 => dataCount = try reader.takeInt(u16, .big),
                    1 => {
                        dataCount = try reader.takeInt(u16, .big);
                        repeat = try reader.takeInt(u16, .big);
                    },
                    else => {
                        if (cmd < 0) {
                            dataCount = @as(u8, @intCast(@abs(cmd)));
                        } else {
                            dataCount = @intCast(cmd);
                            repeat = try reader.takeInt(u16, .big);
                        }
                    },
                }

                while (dataCount > 0 and x < pitch) : (dataCount -= 1) {
                    const offset = plane_offset + x + y * pitch;
                    if (cmd >= 1) {
                        tmp_buffer[offset] = @truncate(repeat >> 8);
                        tmp_buffer[offset + 1] = @truncate(repeat & 0xFF);
                    } else {
                        tmp_buffer[offset] = try reader.takeByte();
                        tmp_buffer[offset + 1] = try reader.takeByte();
                    }
                    y += 1;
                    if (y >= header.height) {
                        y = 0;
                        x += 2;
                    }
                }
            }
        }
    }

    /// Puts the planes of each pixel together. A pixel of `chunky_buffer` is an
    /// index into the palette, or its three colors where there are 24 planes.
    pub fn planarToChunky(self: *IFF, bitplanes: []const u8, chunky_buffer: []u8) !void {
        const header = self.header.bmhd;
        const line_size = self.width() * self.chunkySize();

        // we already have a chunky buffer: no need to convert planar data
        if (self.format_id == .pbm) {
            const padded_size = std.mem.alignForward(usize, line_size, 2);
            for (0..self.height()) |y| {
                @memcpy(chunky_buffer[y * line_size ..][0..line_size], bitplanes[y * padded_size ..][0..line_size]);
            }
            return;
        }

        @memset(chunky_buffer, 0);

        // Atari bitplanes are stored plane by plane, Amiga bitplanes are interleaved
        const is_interleaved = self.format_id == .ilbm and header.compression_type != .byterun2;
        for (0..self.height()) |y| {
            const line = chunky_buffer[y * line_size ..][0..line_size];
            for (0..header.planes) |plane| {
                const plane_mask: u8 = @as(u8, 1) << @intCast(plane % 8);
                const plane_line = if (is_interleaved) y * self.lineCount() + plane else plane * self.height() + y;
                const bits = bitplanes[plane_line * self.pitch ..][0..self.pitch];
                var offset = plane / 8;
                for (0..self.width()) |x| {
                    if (bits[x / 8] & (@as(u8, 0x80) >> @intCast(x % 8)) != 0) line[offset] |= plane_mask;
                    offset += self.chunkySize();
                }
            }
        }
    }

    pub fn decodeCAMGChunk(self: *IFF, read_stream: *io.ReadStream) !void {
        const reader = read_stream.reader();
        self.viewport_mode = try reader.takeInt(u32, .big);
    }

    /// Colors past the 256 that a pixel can name are left unread.
    pub fn decodeCMAPChunk(self: *IFF, read_stream: *io.ReadStream, chunk: *const ChunkHeader) !void {
        const num_colors = @min(chunk.length / 3, self.palette.storage.len);
        const reader = read_stream.reader();
        self.palette.resize(num_colors);
        const palette = self.palette.data;

        for (0..num_colors) |i| {
            const c = try reader.takeStruct(color.Rgb24, .little);
            palette[i] = c.to.color(color.Rgba32);
        }
    }

    /// A color of the palette, black past its end.
    fn paletteColor(self: *const IFF, index: usize) color.Rgb24 {
        if (index >= self.palette.data.len) return color.Rgb24.from.rgb(0, 0, 0);
        return color.Rgb24.from.u32Rgba(self.palette.data[index].to.u32Rgba());
    }

    /// Turns one line of indices of the HAM mode into its colors: an index takes a
    /// color from the palette, or keeps the previous one but for one component.
    /// A line starts from the first color of the palette, that of the border.
    fn holdAndModify(self: *IFF, indices: []const u8, line: []color.Rgb24) void {
        // The two upper planes tell what the others hold
        const data_bits: u3 = if (self.header.bmhd.planes > 6) 6 else 4;
        const data_mask = (@as(u8, 1) << data_bits) - 1;
        var current = self.paletteColor(0);
        for (indices, line) |index, *pixel| {
            const data = index & data_mask;
            // The upper bits again below, so that the highest value is 255
            const component = (data << @intCast(8 - @as(u4, data_bits))) | (data >> @intCast(2 * @as(u4, data_bits) - 8));
            switch (@as(u2, @intCast(index >> data_bits))) {
                0 => current = self.paletteColor(data),
                1 => current.b = component,
                2 => current.r = component,
                3 => current.g = component,
            }
            pixel.* = current;
        }
    }

    // Decode BODY/ABIT chunks from IFF-ILBM files
    pub fn decodeILBMPixelChunk(self: *IFF, read_stream: *io.ReadStream, chunk: *const ChunkHeader, allocator: std.mem.Allocator) !color.PixelStorage {
        const pixel_format = try self.pixelFormat();
        const bmhd = self.header.bmhd;
        const pixel_count = try Image.countPixels(self.width(), self.height(), pixel_format, 1);
        // Two bytes of `packbits` hold a run of 128 at most
        if (bmhd.compression_type != .byterun2 and self.planarSize() / 64 > chunk.length) return Image.ReadError.InvalidData;
        var pixels = try color.PixelStorage.init(allocator, pixel_format, pixel_count);
        errdefer pixels.deinit(allocator);

        const tmp_buffer: []u8 = try allocator.alloc(u8, self.planarSize());
        defer allocator.free(tmp_buffer);

        const chunky_buffer: []u8 = try allocator.alloc(u8, pixel_count * self.chunkySize());
        defer allocator.free(chunky_buffer);

        // first uncompress planes data if needed
        switch (bmhd.compression_type) {
            IlbmCompressionType.byterun => {
                if (self.format_id == IffFormat.acbm) {
                    // ACBM's ABIT body is not compressed even though
                    // the header's compress method is set to 1
                    const reader = read_stream.reader();
                    _ = try reader.readSliceAll(tmp_buffer);
                } else {
                    try packbits.decode(read_stream, tmp_buffer, chunk.length);
                }
            },
            IlbmCompressionType.byterun2 => try self.decodeByteRun2(read_stream, tmp_buffer, allocator),
            IlbmCompressionType.none => {
                const reader = read_stream.reader();
                _ = try reader.readSliceAll(tmp_buffer);
            },
            _ => return Image.Error.Unsupported,
        }

        try self.planarToChunky(tmp_buffer, chunky_buffer);

        if (ViewportMode.isEhb(self.viewport_mode) and self.palette.data.len < 64) {
            extendEhbPalette(&self.palette);
        }

        switch (pixels) {
            .indexed8 => |*storage| {
                @memcpy(storage.indices[0..], chunky_buffer[0..storage.indices.len]);
                storage.resizePalette(self.palette.data.len);
                for (0..self.palette.data.len) |index| {
                    const palette = storage.palette;
                    palette[index] = self.palette.data[index];
                }
            },
            .rgb24 => |storage| {
                if (bmhd.planes == 24) {
                    @memcpy(std.mem.sliceAsBytes(storage), chunky_buffer);
                } else for (0..self.height()) |row| {
                    const line_start = row * self.width();
                    self.holdAndModify(chunky_buffer[line_start..][0..self.width()], storage[line_start..][0..self.width()]);
                }
            },
            else => unreachable,
        }

        return pixels;
    }
};
