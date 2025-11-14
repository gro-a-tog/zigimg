const std = @import("std");

// Using HLSL nomenclature for the vector and matrix types
pub const float2 = @Vector(2, f32);
pub const float3 = @Vector(3, f32);
pub const float4 = @Vector(4, f32);

pub const float2x2 = Matrix([2]float2);
pub const float3x3 = Matrix([3]float3);
pub const float4x4 = Matrix([4]float4);

pub fn Matrix(comptime T: type) type {
    return struct {
        matrix: T,

        const ComponentSize = @typeInfo(T).array.len;
        const VectorType = @Vector(ComponentSize, f32);
        const ArrayType = [ComponentSize]f32;
        const Self = @This();

        pub fn determinant(self: Self) f32 {
            if (ComponentSize == 2) {
                return self.matrix[0][0] * self.matrix[1][1] - self.matrix[0][1] * self.matrix[1][0];
            } else {
                var temp = self;

                // To find the determinant, use a Gaussian elimination to transform the temp matrix into the row echelon form
                for (0..(ComponentSize - 1)) |row| {
                    for ((row + 1)..ComponentSize) |next_row| {
                        const row_arr: ArrayType = temp.matrix[row];
                        const next_row_arr: ArrayType = temp.matrix[next_row];
                        const factor = next_row_arr[row] / row_arr[row];

                        var updated_row: ArrayType = temp.matrix[next_row];
                        for (0..ComponentSize) |column| {
                            updated_row[column] = next_row_arr[column] - factor * row_arr[column];
                        }
                        temp.matrix[next_row] = updated_row;
                    }
                }

                // Once the temp matrix is in row echelon form, multiply the diagonal to find the determinant
                var result: f32 = temp.matrix[0][0];

                for (1..ComponentSize) |diagonal| {
                    const diag_row: ArrayType = temp.matrix[diagonal];
                    result *= diag_row[diagonal];
                }

                return result;
            }
        }

        pub fn fromArray(array: [ComponentSize * ComponentSize]f32) Self {
            var result: Self = undefined;

            for (0..ComponentSize) |row| {
                const stride = row * ComponentSize;
                var row_arr: ArrayType = undefined;
                for (0..ComponentSize) |column| {
                    row_arr[column] = array[stride + column];
                }
                result.matrix[row] = row_arr;
            }

            return result;
        }

        pub fn identity() Self {
            var result: Self = std.mem.zeroes(Self);

            inline for (0..ComponentSize) |diagonal| {
                result.matrix[diagonal][diagonal] = 1;
            }

            return result;
        }

        pub fn inverse(self: Self) Self {
            var temp = self;
            var result: Self = identity();

            for (0..ComponentSize) |row| {
                // Transform the pivot to 1 by multiplying the row by its inverse
                var temp_row: ArrayType = temp.matrix[row];
                const inverse_pivot = 1.0 / temp_row[row];

                var result_row: ArrayType = result.matrix[row];
                for (0..ComponentSize) |column| {
                    temp_row[column] *= inverse_pivot;
                    result_row[column] *= inverse_pivot;
                }
                temp.matrix[row] = temp_row;
                result.matrix[row] = result_row;

                // Then do Gaussian elimination from current row to bottom
                for ((row + 1)..ComponentSize) |next_row| {
                    const temp_row_const: ArrayType = temp.matrix[row];
                    var temp_next: ArrayType = temp.matrix[next_row];
                    const factor = temp_next[row] / temp_row_const[row];

                    var result_next: ArrayType = result.matrix[next_row];
                    const result_row_const: ArrayType = result.matrix[row];
                    for (0..ComponentSize) |column| {
                        temp_next[column] = temp_next[column] - factor * temp_row_const[column];
                        result_next[column] = result_next[column] - factor * result_row_const[column];
                    }
                    temp.matrix[next_row] = temp_next;
                    result.matrix[next_row] = result_next;
                }
            }

            // Then do a Gaussian elimination bottom-up to transform the temp matrix into an identity matrix.
            // The result will be the inverse of the matrix
            var row: usize = ComponentSize -% 1;
            while (row >= 1 and row < ComponentSize) : (row -%= 1) {
                var previous_row = row -% 1;

                while (previous_row >= 0 and previous_row < ComponentSize) : (previous_row -%= 1) {
                    const temp_row_const: ArrayType = temp.matrix[row];
                    var temp_prev: ArrayType = temp.matrix[previous_row];
                    const factor = temp_prev[row] / temp_row_const[row];

                    var result_prev: ArrayType = result.matrix[previous_row];
                    const result_row_const: ArrayType = result.matrix[row];
                    for (0..ComponentSize) |column| {
                        temp_prev[column] = temp_prev[column] - factor * temp_row_const[column];
                        result_prev[column] = result_prev[column] - factor * result_row_const[column];
                    }
                    temp.matrix[previous_row] = temp_prev;
                    result.matrix[previous_row] = result_prev;
                }
            }

            return result;
        }

        pub fn mulVector(self: Self, vector: VectorType) VectorType {
            var result: VectorType = std.mem.zeroes(VectorType);

            inline for (0..ComponentSize) |row| {
                result[row] = @reduce(.Add, self.matrix[row] * vector);
            }

            return result;
        }

        pub fn mul(self: Self, right: Self) Self {
            var result = std.mem.zeroes(Self);

            const transposed_right = right.transpose();

            for (0..ComponentSize) |row| {
                var result_row: ArrayType = undefined;
                for (0..ComponentSize) |column| {
                    result_row[column] = @reduce(.Add, self.matrix[row] * transposed_right.matrix[column]);
                }
                result.matrix[row] = result_row;
            }

            return result;
        }

        pub fn transpose(self: Self) Self {
            var result = std.mem.zeroes(Self);

            for (0..ComponentSize) |row| {
                var result_row: ArrayType = undefined;
                for (0..ComponentSize) |column| {
                    const src_row: ArrayType = self.matrix[column];
                    result_row[column] = src_row[row];
                }
                result.matrix[row] = result_row;
            }

            return result;
        }
    };
}

pub fn clamp2(value: float2, min: f32, max: f32) float2 {
    const all_min: float2 = @splat(min);
    const all_max: float2 = @splat(max);

    return @min(@max(value, all_min), all_max);
}

pub fn clamp3(value: float3, min: f32, max: f32) float3 {
    const all_min: float3 = @splat(min);
    const all_max: float3 = @splat(max);

    return @min(@max(value, all_min), all_max);
}

pub fn clamp4(value: float4, min: f32, max: f32) float4 {
    const all_min: float4 = @splat(min);
    const all_max: float4 = @splat(max);

    return @min(@max(value, all_min), all_max);
}
