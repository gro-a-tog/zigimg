const std = @import("std");
const io = @import("../io.zig");

/// Unpacks `length` bytes of the stream into `temp_buffer`. What they do not
/// fill is zero, and more than it holds is `error.InvalidData`.
pub fn decode(read_stream: *io.ReadStream, temp_buffer: []u8, length: u32) !void {
    const reader = read_stream.reader();

    var output_offset: usize = 0;
    var input_offset: u32 = 0;
    defer @memset(temp_buffer[output_offset..], 0);

    while (input_offset < length -| 1) {
        const control: usize = try reader.takeByte();
        input_offset += 1;
        if (control < 128) {
            for (0..control + 1) |_| {
                if (input_offset >= length) {
                    return;
                }
                const byte = try reader.takeByte();
                if (output_offset >= temp_buffer.len) return error.InvalidData;
                temp_buffer[output_offset] = byte;
                output_offset += 1;
                input_offset += 1;
            }
        } else if (control > 128) {
            const value = try reader.takeByte();
            input_offset += 1;
            const run = 257 - control;
            if (run > temp_buffer.len - output_offset) return error.InvalidData;
            @memset(temp_buffer[output_offset..][0..run], value);
            output_offset += run;
        }
    }
}
