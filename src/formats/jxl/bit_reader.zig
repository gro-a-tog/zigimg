//! JPEG XL codestream bit reader.
//!
//! Bits are consumed LSB-first from an in-memory buffer through a 64-bit
//! window that is refilled eight bytes at a time. On top of the raw bit
//! access it implements the field encodings of the codestream syntax
//! (ISO/IEC 18181-1, Annex A): U32, U64, F16, Bool, Enum and ZeroPadToByte.
//!
//! The refill strategy follows jxl-oxide (crates/jxl-bitstream).

const std = @import("std");
const Image = @import("../../Image.zig");

pub const Error = Image.ReadError;

/// One of the four distributions of a U32 field: a constant when `bits` is 0,
/// otherwise `offset + u(bits)`.
pub const U32 = struct {
    offset: u32 = 0,
    bits: u6 = 0,

    pub fn constant(value: u32) U32 {
        return .{ .offset = value };
    }

    pub fn bitsOffset(offset: u32, bits: u6) U32 {
        return .{ .offset = offset, .bits = bits };
    }
};

pub const BitReader = struct {
    data: []const u8,
    /// Next byte of `data` to load into the window.
    pos: usize = 0,
    /// Bit window, the next bit to read is bit 0.
    window: u64 = 0,
    /// Number of valid bits in `window`.
    window_bits: u32 = 0,
    /// Total number of bits consumed so far.
    read_bits: usize = 0,

    const MAX_PEEK_BITS = 32;

    pub fn init(data: []const u8) BitReader {
        return .{ .data = data };
    }

    /// Number of bits consumed since the start of the buffer.
    pub inline fn bitPosition(self: *const BitReader) usize {
        return self.read_bits;
    }

    /// Byte offset of the next unread bit. Only meaningful on a byte boundary.
    pub fn bytePosition(self: *const BitReader) usize {
        std.debug.assert(self.read_bits % 8 == 0);
        return self.pos - self.window_bits / 8;
    }

    /// The unread bytes, starting at the current byte boundary.
    pub fn remainingBytes(self: *const BitReader) []const u8 {
        return self.data[self.bytePosition()..];
    }

    /// Tops up the window so that at least 56 bits are available when the
    /// buffer has that many bits left.
    inline fn refill(self: *BitReader) void {
        if (self.data.len - self.pos >= 8) {
            const bits = std.mem.readInt(u64, self.data[self.pos..][0..8], .little);
            self.window |= bits << @intCast(self.window_bits);
            const read_bytes = (63 - self.window_bits) >> 3;
            self.window_bits |= 56;
            self.pos += read_bytes;
        } else {
            self.refillSlow();
        }
    }

    fn refillSlow(self: *BitReader) void {
        while (self.window_bits < 56 and self.pos < self.data.len) {
            self.window |= @as(u64, self.data[self.pos]) << @intCast(self.window_bits);
            self.window_bits += 8;
            self.pos += 1;
        }
    }

    /// Returns the next `n` bits (at most 32) without consuming them. Bits
    /// past the end of the buffer read as zero.
    pub inline fn peekBits(self: *BitReader, n: u32) u32 {
        std.debug.assert(n <= MAX_PEEK_BITS);
        self.refill();
        return self.peekBitsPrefilled(n);
    }

    /// Like `peekBits` but without refilling the window. Only valid right
    /// after a `peekBits` that requested at least as many bits.
    pub inline fn peekBitsPrefilled(self: *const BitReader, n: u32) u32 {
        return @truncate(self.window & ((@as(u64, 1) << @intCast(n)) - 1));
    }

    /// Consumes `n` bits (at most 32) previously returned by `peekBits`.
    pub inline fn consumeBits(self: *BitReader, n: u32) Error!void {
        if (n > self.window_bits) return Error.EndOfStream;
        self.window_bits -= n;
        self.window >>= @intCast(n);
        self.read_bits += n;
    }

    /// Reads `n` bits (at most 32).
    pub inline fn readBits(self: *BitReader, n: u32) Error!u32 {
        const value = self.peekBits(n);
        try self.consumeBits(n);
        return value;
    }

    /// Skips `n` bits, which may be more than fit in the window.
    pub fn skipBits(self: *BitReader, n: usize) Error!void {
        if (n <= self.window_bits) {
            self.window_bits -= @intCast(n);
            self.window >>= @intCast(n);
            self.read_bits += n;
            return;
        }

        var remaining = n - self.window_bits;
        self.read_bits += self.window_bits;
        self.window = 0;
        self.window_bits = 0;
        if (remaining > (self.data.len - self.pos) * 8) return Error.EndOfStream;

        self.read_bits += remaining;
        self.pos += remaining / 8;
        remaining %= 8;
        self.refill();
        if (remaining > self.window_bits) return Error.EndOfStream;
        self.window_bits -= @intCast(remaining);
        self.window >>= @intCast(remaining);
    }

    /// ZeroPadToByte: skips to the next byte boundary, the padding must be zero.
    pub fn zeroPadToByte(self: *BitReader) Error!void {
        const n: u32 = @intCast((8 - self.read_bits % 8) % 8);
        if (try self.readBits(n) != 0) return Error.InvalidData;
    }

    pub inline fn readBool(self: *BitReader) Error!bool {
        return (try self.readBits(1)) != 0;
    }

    /// Reads a U32 field: a 2-bit selector followed by the selected distribution.
    pub inline fn readU32(self: *BitReader, comptime d: [4]U32) Error!u32 {
        const selector = try self.readBits(2);
        switch (selector) {
            inline 0...3 => |i| {
                const spec = d[i];
                if (spec.bits == 0) return spec.offset;
                return spec.offset +% try self.readBits(spec.bits);
            },
            else => unreachable,
        }
    }

    /// Reads a U64 field.
    pub fn readU64(self: *BitReader) Error!u64 {
        const selector = try self.readBits(2);
        switch (selector) {
            0 => return 0,
            1 => return @as(u64, try self.readBits(4)) + 1,
            2 => return @as(u64, try self.readBits(8)) + 17,
            3 => {
                var value: u64 = try self.readBits(12);
                var shift: u6 = 12;
                while (try self.readBool()) {
                    if (shift == 60) {
                        value |= @as(u64, try self.readBits(4)) << shift;
                        break;
                    }
                    value |= @as(u64, try self.readBits(8)) << shift;
                    shift += 8;
                }
                return value;
            },
            else => unreachable,
        }
    }

    /// Reads an F16 field as an f32. NaN and infinities are invalid.
    pub fn readF16(self: *BitReader) Error!f32 {
        const bits: u16 = @intCast(try self.readBits(16));
        const value: f16 = @bitCast(bits);
        if (!std.math.isFinite(value)) return Error.InvalidData;
        return @floatCast(value);
    }

    /// Reads an Enum field into `E`, whose tags carry the codestream values.
    pub fn readEnum(self: *BitReader, comptime E: type) Error!E {
        const value = try self.readU32(.{ U32.constant(0), U32.constant(1), U32.bitsOffset(2, 4), U32.bitsOffset(18, 6) });
        return std.enums.fromInt(E, value) orelse Error.InvalidData;
    }
};

/// UnpackSigned as defined by the specification.
pub inline fn unpackSigned(value: u32) i32 {
    const bit = value & 1;
    const base = value >> 1;
    const flip = 0 -% bit;
    return @bitCast(base ^ flip);
}

pub inline fn unpackSigned64(value: u64) i64 {
    const bit = value & 1;
    const base = value >> 1;
    const flip = 0 -% bit;
    return @bitCast(base ^ flip);
}

test "bit reader reads LSB first across refills" {
    const data = [_]u8{ 0b1010_0101, 0xff, 0x00, 0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0 };
    var br = BitReader.init(&data);
    try std.testing.expectEqual(@as(u32, 1), try br.readBits(1));
    try std.testing.expectEqual(@as(u32, 0b10), try br.readBits(2));
    try std.testing.expectEqual(@as(u32, 0b10100), try br.readBits(5));
    try std.testing.expectEqual(@as(u32, 0x00ff), try br.readBits(16));
    try std.testing.expectEqual(@as(usize, 24), br.bitPosition());
    try std.testing.expectEqual(@as(usize, 3), br.bytePosition());
    try std.testing.expectEqual(@as(u32, 0x78563412), try br.readBits(32));
    try std.testing.expectEqual(@as(u32, 0xf0debc9a), try br.readBits(32));
    try std.testing.expectError(Error.EndOfStream, br.readBits(1));
}

test "bit reader U32 example from the specification" {
    const data = [_]u8{0b110010};
    var br = BitReader.init(&data);
    const value = try br.readU32(.{ U32.constant(1), U32.bitsOffset(0, 2), U32.bitsOffset(3, 4), U32.bitsOffset(19, 8) });
    try std.testing.expectEqual(@as(u32, 15), value);
}

test "bit reader U64 selectors" {
    // selector 0
    var br = BitReader.init(&[_]u8{0});
    try std.testing.expectEqual(@as(u64, 0), try br.readU64());
    // selector 1 with 4 bits = 5 -> 6
    br = BitReader.init(&[_]u8{ 0b0101_01, 0 });
    try std.testing.expectEqual(@as(u64, 6), try br.readU64());
    // selector 2 with 8 bits = 0 -> 17
    br = BitReader.init(&[_]u8{ 0b10, 0 });
    try std.testing.expectEqual(@as(u64, 17), try br.readU64());
    // selector 3: 12 bits = 0xabc, then stop bit 0
    br = BitReader.init(&[_]u8{ 0b1111_0011, 0b0010_1010, 0 });
    try std.testing.expectEqual(@as(u64, 0xabc), try br.readU64());
}

test "bit reader zero padding and skipping" {
    const data = [_]u8{ 0b0000_0001, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x11, 0x22, 0x33 };
    var br = BitReader.init(&data);
    try std.testing.expectEqual(@as(u32, 1), try br.readBits(1));
    try br.zeroPadToByte();
    try std.testing.expectEqual(@as(usize, 1), br.bytePosition());
    try br.skipBits(8 * 8);
    try std.testing.expectEqual(@as(u32, 0x33), try br.readBits(8));
    try std.testing.expectError(Error.EndOfStream, br.skipBits(1));

    br = BitReader.init(&[_]u8{0b0000_0011});
    _ = try br.readBits(1);
    try std.testing.expectError(Error.InvalidData, br.zeroPadToByte());
}

test "bit reader F16 and unpackSigned" {
    var br = BitReader.init(&[_]u8{ 0x00, 0x3c, 0x00, 0xc0, 0x00, 0x7c });
    try std.testing.expectEqual(@as(f32, 1.0), try br.readF16());
    try std.testing.expectEqual(@as(f32, -2.0), try br.readF16());
    try std.testing.expectError(Error.InvalidData, br.readF16());

    try std.testing.expectEqual(@as(i32, 0), unpackSigned(0));
    try std.testing.expectEqual(@as(i32, -1), unpackSigned(1));
    try std.testing.expectEqual(@as(i32, 1), unpackSigned(2));
    try std.testing.expectEqual(@as(i32, -2), unpackSigned(3));
    try std.testing.expectEqual(@as(i64, -3), unpackSigned64(5));
}
