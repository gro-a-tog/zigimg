const std = @import("std");
const io = @import("../io.zig");

/// Decodes codes of a growing size, with the clear code and the end code that
/// GIF and TIFF put after the codes of the single values.
pub fn Decoder(comptime endian: std.builtin.Endian) type {
    return struct {
        allocator: std.mem.Allocator,
        dictionary: *Dictionary,
        /// The size in bits of the next code
        code_size: u4,
        initial_code_size: u4,
        /// The number of the next string, `max_codes` when the dictionary is full
        next_code: u16,
        /// The code before the next one, null right after a clear code
        previous_code: ?u12 = null,
        /// Some encoders (eg. TIFF) increase the code size one code too early
        early_change: u1,
        is_ended: bool = false,

        /// The bits that were read and are part of no code yet
        bits: u32 = 0,
        bit_count: u5 = 0,

        const max_code_size = 12;
        const max_codes = 1 << max_code_size;

        /// A string is the string `prefix` and the value `last`. The strings of
        /// the single values are first.
        const Dictionary = struct {
            prefix: [max_codes]u12,
            last: [max_codes]u8,
            first: [max_codes]u8,
            len: [max_codes]u16,
        };

        const Self = @This();

        /// `value_size` is the size in bits of a value, up to 11. A larger one
        /// is `error.InvalidData`.
        pub fn init(allocator: std.mem.Allocator, value_size: u8, early_change: u1) error{ OutOfMemory, InvalidData }!Self {
            if (value_size >= max_code_size) return error.InvalidData;

            const dictionary = try allocator.create(Dictionary);
            const value_count = @as(usize, 1) << @intCast(value_size);
            for (dictionary.last[0..value_count], dictionary.first[0..value_count], 0..) |*last, *first, value| {
                last.* = @truncate(value);
                first.* = @truncate(value);
            }
            @memset(dictionary.len[0..value_count], 1);

            return .{
                .allocator = allocator,
                .dictionary = dictionary,
                .code_size = @intCast(value_size + 1),
                .initial_code_size = @intCast(value_size + 1),
                .next_code = @intCast(value_count + 2),
                .early_change = early_change,
            };
        }

        pub fn deinit(self: *Self) void {
            self.allocator.destroy(self.dictionary);
        }

        /// Decodes until `reader` ends, or until the end code, after which there
        /// is no more data. A code may start in one reader and end in the next.
        pub fn decode(self: *Self, reader: *std.Io.Reader, writer: *std.Io.Writer) !void {
            if (self.is_ended) return;

            const clear_code = @as(u16, 1) << (self.initial_code_size - 1);
            while (try self.takeCode(reader)) |code| {
                if (code == clear_code) {
                    self.code_size = self.initial_code_size;
                    self.next_code = clear_code + 2;
                    self.previous_code = null;
                    continue;
                }
                if (code == clear_code + 1) {
                    self.is_ended = true;
                    return;
                }

                // The next code may come before its string is in the dictionary, which
                // it then ends with its own first value. No code is further ahead.
                if (code > self.next_code) return error.InvalidData;
                const is_known = code < self.next_code;
                const previous = self.previous_code orelse {
                    if (!is_known) return error.InvalidData;
                    try self.writeString(writer, code);
                    self.previous_code = code;
                    continue;
                };

                const new_code = self.next_code;
                if (new_code < max_codes) {
                    const dictionary = self.dictionary;
                    dictionary.prefix[new_code] = previous;
                    dictionary.last[new_code] = dictionary.first[if (is_known) code else previous];
                    dictionary.first[new_code] = dictionary.first[previous];
                    dictionary.len[new_code] = dictionary.len[previous] + 1;

                    self.next_code += 1;
                    if (self.next_code == (@as(u16, 1) << self.code_size) - self.early_change and self.code_size < max_code_size) {
                        self.code_size += 1;
                    }
                }

                try self.writeString(writer, code);
                self.previous_code = code;
            }
        }

        /// Returns null where `reader` ends before the code does.
        fn takeCode(self: *Self, reader: *std.Io.Reader) error{ReadFailed}!?u12 {
            while (self.bit_count < self.code_size) {
                const byte = reader.takeByte() catch |err| switch (err) {
                    error.EndOfStream => return null,
                    error.ReadFailed => |e| return e,
                };
                switch (endian) {
                    .little => self.bits |= @as(u32, byte) << self.bit_count,
                    .big => self.bits = (self.bits << 8) | byte,
                }
                self.bit_count += 8;
            }

            self.bit_count -= self.code_size;
            const mask = (@as(u32, 1) << self.code_size) - 1;
            switch (endian) {
                .little => {
                    defer self.bits >>= self.code_size;
                    return @intCast(self.bits & mask);
                },
                .big => return @intCast((self.bits >> self.bit_count) & mask),
            }
        }

        fn writeString(self: *const Self, writer: *std.Io.Writer, code: u12) std.Io.Writer.Error!void {
            const len = self.dictionary.len[code];
            const free = writer.unusedCapacitySlice();
            if (free.len >= len) {
                self.copyString(free[0..len], code);
                writer.advance(len);
            } else {
                var buffer: [max_codes]u8 = undefined;
                self.copyString(buffer[0..len], code);
                try writer.writeAll(buffer[0..len]);
            }
        }

        fn copyString(self: *const Self, string: []u8, code: u12) void {
            var prefix = code;
            var i = string.len;
            while (i > 0) {
                i -= 1;
                string[i] = self.dictionary.last[prefix];
                prefix = self.dictionary.prefix[prefix];
            }
        }
    };
}

/// LZW Encoder, uses LSB (Least Significant Bit first) ordering
pub fn Encoder(comptime endian: std.builtin.Endian) type {
    return struct {
        // Constants
        const max_code: u32 = (1 << 12) - 1; // 4095 - maximum 12-bit code
        const invalid_code: u32 = std.math.maxInt(u32);
        const table_size: u32 = 4 * (1 << 12); // 16384
        const table_mask: u32 = table_size - 1;
        const invalid_entry: u32 = 0;

        const Self = @This();

        // Bit buffer for accumulating bits before writing bytes
        bits: u32 = 0,
        num_bits: u5 = 0,

        // Code width management
        literal_width: u4, // (typically 8 for GIF)
        width: u5, // current code width in bits
        next_code: u32, // next code to be assigned
        overflow: u32, // code at which width increases

        // State
        saved_code: u32 = invalid_code,
        closed: bool = false,

        // Hash table: maps (prefix_code << 8 | byte) -> code
        // Entry format: (key << 12) | code, where key = (prefix << 8 | byte)
        table: [table_size]u32 = @splat(invalid_entry),

        pub const Error = error{
            WriteFailed,
            InvalidLitWidth,
            EncoderClosed,
            InputTooLarge,
        };

        pub fn init(literal_width: u4) Error!Self {
            if (literal_width < 2 or literal_width > 8) {
                return Error.InvalidLitWidth;
            }

            const clear_code = @as(u32, 1) << literal_width;

            return Self{
                .literal_width = literal_width,
                .width = literal_width + 1,
                .next_code = clear_code + 1,
                .overflow = clear_code << 1,
            };
        }

        pub fn deinit(self: *Self) void {
            _ = self;
            // No allocations to free - table is inline
        }

        /// Write a single code to the output
        fn writeCode(self: *Self, writer: *std.Io.Writer, code: u32) Error!void {
            switch (endian) {
                .little => try self.writeCodeLsb(writer, code),
                .big => try self.writeCodeMsb(writer, code),
            }
        }

        /// Write code using LSB-first ordering (used by GIF)
        fn writeCodeLsb(self: *Self, writer: *std.Io.Writer, code: u32) Error!void {
            self.bits |= code << self.num_bits;
            self.num_bits += @intCast(self.width);

            while (self.num_bits >= 8) {
                writer.writeByte(@truncate(self.bits)) catch return Error.WriteFailed;
                self.bits >>= 8;
                self.num_bits -= 8;
            }
        }

        /// Write code using MSB-first ordering (used by TIFF)
        fn writeCodeMsb(self: *Self, writer: *std.Io.Writer, code: u32) Error!void {
            const shift: u5 = @intCast(32 - @as(u6, self.width) - @as(u6, self.num_bits));
            self.bits |= code << shift;
            self.num_bits += @intCast(self.width);

            while (self.num_bits >= 8) {
                writer.writeByte(@truncate(self.bits >> 24)) catch return Error.WriteFailed;
                self.bits <<= 8;
                self.num_bits -= 8;
            }
        }

        /// Increment next code and handle overflow/reset
        /// Returns true if table was reset (out of codes)
        fn incrementNextCode(self: *Self, writer: *std.Io.Writer) Error!bool {
            self.next_code += 1;

            if (self.next_code == self.overflow) {
                self.width += 1;
                self.overflow <<= 1;
            }

            if (self.next_code == max_code) {
                // Out of codes, so emit clear code and reset
                const clear_code = @as(u32, 1) << self.literal_width;
                try self.writeCode(writer, clear_code);

                self.width = self.literal_width + 1;
                self.next_code = clear_code + 1;
                self.overflow = clear_code << 1;

                // Clear the hash table
                @memset(&self.table, invalid_entry);

                // Signal that we reset
                return true;
            }

            return false;
        }

        /// Encode data and write compressed output
        pub fn encode(self: *Self, writer: *std.Io.Writer, data: []const u8) Error!void {
            if (self.closed) {
                return Error.EncoderClosed;
            }

            if (data.len == 0) {
                return;
            }

            // Validate input bytes are within literal range
            const max_literal: u8 = @as(u8, @truncate((@as(u16, 1) << self.literal_width) - 1));
            if (max_literal != 0xff) {
                for (data) |byte| {
                    if (byte > max_literal) {
                        return Error.InputTooLarge;
                    }
                }
            }

            var code = self.saved_code;
            var input = data;

            if (code == invalid_code) {
                // First write - emit clear code
                const clear_code = @as(u32, 1) << self.literal_width;
                try self.writeCode(writer, clear_code);

                // First byte becomes the initial code
                code = input[0];
                input = input[1..];
            }

            for (input) |byte| {
                const literal = @as(u32, byte);
                const key = (code << 8) | literal;

                // Hash lookup with linear probing
                var hash = ((key >> 12) ^ key) & table_mask;
                var found = false;

                while (self.table[hash] != invalid_entry) {
                    const entry = self.table[hash];
                    if ((entry >> 12) == key) {
                        // Found in table, extend the sequence
                        code = entry & max_code;
                        found = true;
                        break;
                    }
                    hash = (hash + 1) & table_mask;
                }

                if (!found) {
                    // Not in table, emit current code
                    try self.writeCode(writer, code);
                    code = literal;

                    // Try to add new entry to table
                    const reset = try self.incrementNextCode(writer);
                    if (!reset) {
                        // Find empty slot and insert
                        var insert_hash = ((key >> 12) ^ key) & table_mask;
                        while (self.table[insert_hash] != invalid_entry) {
                            insert_hash = (insert_hash + 1) & table_mask;
                        }
                        self.table[insert_hash] = (key << 12) | self.next_code;
                    }
                }
            }

            self.saved_code = code;
        }

        /// Finish encoding: emit final code and EOF
        pub fn finish(self: *Self, writer: *std.Io.Writer) Error!void {
            if (self.closed) {
                return;
            }
            self.closed = true;

            const clear_code = @as(u32, 1) << self.literal_width;
            const eof_code = clear_code + 1;

            if (self.saved_code != invalid_code) {
                // Write the final pending code
                try self.writeCode(writer, self.saved_code);
                _ = try self.incrementNextCode(writer);
            } else {
                // No data was written, so just emit clear code
                try self.writeCode(writer, clear_code);
            }

            // Write EOF code
            try self.writeCode(writer, eof_code);

            // Flush remaining bits
            if (self.num_bits > 0) {
                if (endian == .big) {
                    self.bits >>= 24;
                }
                writer.writeByte(@truncate(self.bits)) catch return Error.WriteFailed;
            }
        }
    };
}

// ============================================================================
// Decoder Tests
// ============================================================================

test "Should decode a simple LZW little-endian stream" {
    const initial_code_size = 2;
    const test_data = [_]u8{ 0x4c, 0x01 };

    var read_stream = io.ReadStream.initMemory(test_data[0..]);

    var out_data_storage: [256]u8 = undefined;
    var out_write_stream = io.WriteStream.initMemory(out_data_storage[0..]);

    var lzw = try Decoder(.little).init(std.testing.allocator, initial_code_size, 0);
    defer lzw.deinit();

    const out_writer = out_write_stream.writer();
    try lzw.decode(read_stream.reader(), out_writer);

    try std.testing.expectEqual(@as(usize, 1), out_writer.end);
    try std.testing.expectEqual(@as(u8, 1), out_data_storage[0]);
}

test "Decoding a stream that never emits a clear code does not overflow next_code" {
    const initial_code_size = 2;

    // Pack codes LSB-first while mirroring the decoder's code-width growth so the
    // crafted stream stays in sync with it. A clear code followed by a long run of a
    // single root code keeps adding dictionary entries without ever resetting, which is
    // what some real-world GIF encoders produce. The first code after a clear does not
    // add a dictionary entry, matching the decoder.
    var packed_bits = std.array_list.Managed(u8).init(std.testing.allocator);
    defer packed_bits.deinit();

    var bit_buffer: u32 = 0;
    var bit_count: u6 = 0;
    var code_size: u8 = initial_code_size;
    var next_code: u32 = (@as(u32, 1) << @intCast(initial_code_size)) + 2;

    const writeCode = struct {
        fn call(list: *std.array_list.Managed(u8), buf: *u32, count: *u6, value: u13, width: u8) !void {
            buf.* |= @as(u32, value) << @intCast(count.*);
            count.* += @intCast(width);
            while (count.* >= 8) {
                try list.append(@truncate(buf.*));
                buf.* >>= 8;
                count.* -= 8;
            }
        }
    }.call;

    const clear_code: u13 = @as(u13, 1) << @intCast(initial_code_size);
    try writeCode(&packed_bits, &bit_buffer, &bit_count, clear_code, code_size + 1);

    // Emit enough copies of root code 0 to push next_code past the u13 maximum (8191).
    var emitted: usize = 0;
    while (emitted < 9000) : (emitted += 1) {
        try writeCode(&packed_bits, &bit_buffer, &bit_count, 0, code_size + 1);
        if (emitted > 0) {
            next_code += 1;
            const max_code = @as(u32, 1) << @intCast(code_size + 1);
            if (next_code == max_code and (code_size + 1) < 12) {
                code_size += 1;
            }
        }
    }
    if (bit_count > 0) {
        try packed_bits.append(@truncate(bit_buffer));
    }

    var read_stream = io.ReadStream.initMemory(packed_bits.items);

    var out_data_storage: [16384]u8 = undefined;
    var out_write_stream = io.WriteStream.initMemory(out_data_storage[0..]);

    var lzw = try Decoder(.little).init(std.testing.allocator, initial_code_size, 0);
    defer lzw.deinit();

    // Must not panic on integer overflow; a malformed stream may fail, but cleanly.
    lzw.decode(read_stream.reader(), out_write_stream.writer()) catch {};
}

// ============================================================================
// Encoder Tests
// ============================================================================

test "Encoder init with valid literal_width" {
    var encoder = try Encoder(.little).init(8);
    defer encoder.deinit();

    try std.testing.expectEqual(@as(u4, 8), encoder.literal_width);
    try std.testing.expectEqual(@as(u5, 9), encoder.width);
    try std.testing.expectEqual(@as(u32, 257), encoder.next_code); // clear(256) + 1
    try std.testing.expectEqual(@as(u32, 512), encoder.overflow);
}

test "Encoder init with minimum literal_width" {
    var encoder = try Encoder(.little).init(2);
    defer encoder.deinit();

    try std.testing.expectEqual(@as(u4, 2), encoder.literal_width);
    try std.testing.expectEqual(@as(u5, 3), encoder.width);
    try std.testing.expectEqual(@as(u32, 5), encoder.next_code); // clear(4) + 1
    try std.testing.expectEqual(@as(u32, 8), encoder.overflow);
}

test "Encoder init rejects invalid literal_width" {
    const result1 = Encoder(.little).init(1);
    try std.testing.expectError(Encoder(.little).Error.InvalidLitWidth, result1);

    const result2 = Encoder(.little).init(9);
    try std.testing.expectError(Encoder(.little).Error.InvalidLitWidth, result2);
}

test "Encoder encode empty data does nothing" {
    var encoder = try Encoder(.little).init(8);
    defer encoder.deinit();

    var out_buffer: [256]u8 = undefined;
    var write_stream = io.WriteStream.initMemory(&out_buffer);
    const writer = write_stream.writer();

    try encoder.encode(writer, &[_]u8{});

    try std.testing.expectEqual(@as(usize, 0), writer.end);
    try std.testing.expectEqual(Encoder(.little).invalid_code, encoder.saved_code);
}

test "Encoder encode single byte" {
    var encoder = try Encoder(.little).init(8);
    defer encoder.deinit();

    var out_buffer: [256]u8 = undefined;
    var write_stream = io.WriteStream.initMemory(&out_buffer);
    const writer = write_stream.writer();

    try encoder.encode(writer, &[_]u8{0x41}); // 'A'
    try encoder.finish(writer);

    // Should have written: clear code, 'A', eof code
    try std.testing.expect(writer.end > 0);
}

test "Encoder rejects data after close" {
    var encoder = try Encoder(.little).init(8);
    defer encoder.deinit();

    var out_buffer: [256]u8 = undefined;
    var write_stream = io.WriteStream.initMemory(&out_buffer);
    const writer = write_stream.writer();

    try encoder.encode(writer, &[_]u8{0x41});
    try encoder.finish(writer);

    const result = encoder.encode(writer, &[_]u8{0x42});
    try std.testing.expectError(Encoder(.little).Error.EncoderClosed, result);
}

test "Encoder validates input range for small literal_width" {
    var encoder = try Encoder(.little).init(2); // max value is 3
    defer encoder.deinit();

    var out_buffer: [256]u8 = undefined;
    var write_stream = io.WriteStream.initMemory(&out_buffer);
    const writer = write_stream.writer();

    // Value 4 is too large for literal_width=2
    const result = encoder.encode(writer, &[_]u8{4});
    try std.testing.expectError(Encoder(.little).Error.InputTooLarge, result);
}

test "Encoder roundtrip: encode then decode simple data" {
    const original = "AAAAAAA";

    // Encode
    var encoded_buffer: [256]u8 = undefined;
    var encode_stream = io.WriteStream.initMemory(&encoded_buffer);
    const encode_writer = encode_stream.writer();

    var encoder = try Encoder(.little).init(8);
    try encoder.encode(encode_writer, original);
    try encoder.finish(encode_writer);

    const encoded_len = encode_writer.end;
    try std.testing.expect(encoded_len > 0);

    // Decode
    var decoded_buffer: [256]u8 = undefined;
    var decode_write_stream = io.WriteStream.initMemory(&decoded_buffer);
    const decode_writer = decode_write_stream.writer();

    var read_stream = io.ReadStream.initMemory(encoded_buffer[0..encoded_len]);
    var decoder = try Decoder(.little).init(std.testing.allocator, 8, 0);
    defer decoder.deinit();

    try decoder.decode(read_stream.reader(), decode_writer);

    // Verify roundtrip
    try std.testing.expectEqualSlices(u8, original, decoded_buffer[0..decode_writer.end]);
}

test "Encoder roundtrip: encode then decode varied data" {
    const original = [_]u8{ 0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7 };

    // Encode
    var encoded_buffer: [256]u8 = undefined;
    var encode_stream = io.WriteStream.initMemory(&encoded_buffer);
    const encode_writer = encode_stream.writer();

    var encoder = try Encoder(.little).init(8);
    try encoder.encode(encode_writer, &original);
    try encoder.finish(encode_writer);

    const encoded_len = encode_writer.end;

    // Decode
    var decoded_buffer: [256]u8 = undefined;
    var decode_write_stream = io.WriteStream.initMemory(&decoded_buffer);
    const decode_writer = decode_write_stream.writer();

    var read_stream = io.ReadStream.initMemory(encoded_buffer[0..encoded_len]);
    var decoder = try Decoder(.little).init(std.testing.allocator, 8, 0);
    defer decoder.deinit();

    try decoder.decode(read_stream.reader(), decode_writer);

    try std.testing.expectEqualSlices(u8, &original, decoded_buffer[0..decode_writer.end]);
}

test "Encoder roundtrip: encode then decode with small literal_width" {
    // For GIF with small palettes, literal_width can be 2-7
    const original = [_]u8{ 0, 1, 2, 3, 0, 1, 0, 2, 1, 3 }; // values 0-3

    // Encode with literal_width=2
    var encoded_buffer: [256]u8 = undefined;
    var encode_stream = io.WriteStream.initMemory(&encoded_buffer);
    const encode_writer = encode_stream.writer();

    var encoder = try Encoder(.little).init(2);
    try encoder.encode(encode_writer, &original);
    try encoder.finish(encode_writer);

    const encoded_len = encode_writer.end;

    // Decode
    var decoded_buffer: [256]u8 = undefined;
    var decode_write_stream = io.WriteStream.initMemory(&decoded_buffer);
    const decode_writer = decode_write_stream.writer();

    var read_stream = io.ReadStream.initMemory(encoded_buffer[0..encoded_len]);
    var decoder = try Decoder(.little).init(std.testing.allocator, 2, 0);
    defer decoder.deinit();

    try decoder.decode(read_stream.reader(), decode_writer);

    try std.testing.expectEqualSlices(u8, &original, decoded_buffer[0..decode_writer.end]);
}
