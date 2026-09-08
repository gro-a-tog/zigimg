// Reference decoder dump for the JPEG XL test fixtures.
//
// Decodes a .jxl file with libjxl and writes every frame as raw samples in
// the image's own sample type (8-bit, 16-bit little-endian or 32-bit float
// little-endian), followed by a text description of what was decoded.
//
// Build: cc -O2 -o jxl_dump jxl_dump.c $(pkg-config --cflags --libs libjxl libjxl_threads)
// Usage: jxl_dump input.jxl output.samples output.info

#include <jxl/decode.h>
#include <jxl/thread_parallel_runner.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char* color_space_name(JxlColorSpace cs) {
  switch (cs) {
    case JXL_COLOR_SPACE_RGB: return "rgb";
    case JXL_COLOR_SPACE_GRAY: return "gray";
    case JXL_COLOR_SPACE_XYB: return "xyb";
    default: return "unknown";
  }
}

static const char* white_point_name(JxlWhitePoint wp) {
  switch (wp) {
    case JXL_WHITE_POINT_D65: return "d65";
    case JXL_WHITE_POINT_CUSTOM: return "custom";
    case JXL_WHITE_POINT_E: return "e";
    case JXL_WHITE_POINT_DCI: return "dci";
    default: return "unknown";
  }
}

static const char* primaries_name(JxlPrimaries p) {
  switch (p) {
    case JXL_PRIMARIES_SRGB: return "srgb";
    case JXL_PRIMARIES_CUSTOM: return "custom";
    case JXL_PRIMARIES_2100: return "bt2100";
    case JXL_PRIMARIES_P3: return "p3";
    default: return "unknown";
  }
}

static const char* transfer_function_name(JxlTransferFunction tf) {
  switch (tf) {
    case JXL_TRANSFER_FUNCTION_709: return "bt709";
    case JXL_TRANSFER_FUNCTION_UNKNOWN: return "unknown";
    case JXL_TRANSFER_FUNCTION_LINEAR: return "linear";
    case JXL_TRANSFER_FUNCTION_SRGB: return "srgb";
    case JXL_TRANSFER_FUNCTION_PQ: return "pq";
    case JXL_TRANSFER_FUNCTION_DCI: return "dci";
    case JXL_TRANSFER_FUNCTION_HLG: return "hlg";
    case JXL_TRANSFER_FUNCTION_GAMMA: return "gamma";
    default: return "unknown";
  }
}

static int fail(const char* message) {
  fprintf(stderr, "jxl_dump: %s\n", message);
  return 1;
}

int main(int argc, char** argv) {
  if (argc != 4) return fail("usage: jxl_dump input.jxl output.samples output.info");

  FILE* in = fopen(argv[1], "rb");
  if (!in) return fail("cannot open input");
  fseek(in, 0, SEEK_END);
  long size = ftell(in);
  fseek(in, 0, SEEK_SET);
  unsigned char* data = malloc(size);
  if (fread(data, 1, size, in) != (size_t)size) return fail("cannot read input");
  fclose(in);

  FILE* samples = fopen(argv[2], "wb");
  FILE* info = fopen(argv[3], "w");
  if (!samples || !info) return fail("cannot open outputs");

  JxlDecoder* dec = JxlDecoderCreate(NULL);
  void* runner = JxlThreadParallelRunnerCreate(NULL, JxlThreadParallelRunnerDefaultNumWorkerThreads());
  if (JxlDecoderSetParallelRunner(dec, JxlThreadParallelRunner, runner) != JXL_DEC_SUCCESS) return fail("runner");
  if (JxlDecoderSubscribeEvents(dec, JXL_DEC_BASIC_INFO | JXL_DEC_COLOR_ENCODING | JXL_DEC_FRAME | JXL_DEC_FULL_IMAGE) != JXL_DEC_SUCCESS) return fail("subscribe");
  JxlDecoderSetInput(dec, data, size);
  JxlDecoderCloseInput(dec);

  JxlBasicInfo basic;
  JxlPixelFormat format = {0, JXL_TYPE_UINT8, JXL_LITTLE_ENDIAN, 0};
  unsigned char* buffer = NULL;
  size_t buffer_size = 0;
  int frame_count = 0;
  const char* sample_type = "u8";

  for (;;) {
    JxlDecoderStatus status = JxlDecoderProcessInput(dec);
    if (status == JXL_DEC_ERROR) return fail("decoding error");
    if (status == JXL_DEC_NEED_MORE_INPUT) return fail("truncated input");
    if (status == JXL_DEC_SUCCESS) break;

    if (status == JXL_DEC_BASIC_INFO) {
      if (JxlDecoderGetBasicInfo(dec, &basic) != JXL_DEC_SUCCESS) return fail("basic info");
      format.num_channels = basic.num_color_channels + (basic.alpha_bits > 0 ? 1 : 0);
      if (basic.exponent_bits_per_sample > 0) {
        format.data_type = JXL_TYPE_FLOAT;
        sample_type = "f32";
      } else if (basic.bits_per_sample > 8) {
        format.data_type = JXL_TYPE_UINT16;
        sample_type = "u16";
      }
      fprintf(info, "width %u\nheight %u\n", basic.xsize, basic.ysize);
      fprintf(info, "channels %u\nsample_type %s\n", format.num_channels, sample_type);
      fprintf(info, "bits_per_sample %u\nexponent_bits %u\n", basic.bits_per_sample, basic.exponent_bits_per_sample);
      fprintf(info, "alpha_bits %u\nalpha_premultiplied %d\n", basic.alpha_bits, basic.alpha_premultiplied);
      fprintf(info, "orientation %d\nuses_original_profile %d\n", basic.orientation, basic.uses_original_profile);
      fprintf(info, "num_extra_channels %u\nhave_animation %d\n", basic.num_extra_channels, basic.have_animation);
      if (basic.have_animation) {
        fprintf(info, "tps %u/%u\nnum_loops %u\n", basic.animation.tps_numerator, basic.animation.tps_denominator, basic.animation.num_loops);
      }
      fprintf(info, "intensity_target %g\n", basic.intensity_target);
    } else if (status == JXL_DEC_COLOR_ENCODING) {
      JxlColorEncoding encoding;
      if (JxlDecoderGetColorAsEncodedProfile(dec, JXL_COLOR_PROFILE_TARGET_DATA, &encoding) == JXL_DEC_SUCCESS) {
        fprintf(info, "color_space %s\nwhite_point %s\nprimaries %s\ntransfer_function %s\n",
                color_space_name(encoding.color_space), white_point_name(encoding.white_point),
                primaries_name(encoding.primaries), transfer_function_name(encoding.transfer_function));
        if (encoding.transfer_function == JXL_TRANSFER_FUNCTION_GAMMA) fprintf(info, "gamma %g\n", encoding.gamma);
      } else {
        fprintf(info, "color_space icc\n");
      }
      size_t icc_size = 0;
      if (JxlDecoderGetICCProfileSize(dec, JXL_COLOR_PROFILE_TARGET_ORIGINAL, &icc_size) == JXL_DEC_SUCCESS) {
        fprintf(info, "icc_size %zu\n", icc_size);
      }
    } else if (status == JXL_DEC_NEED_IMAGE_OUT_BUFFER) {
      if (JxlDecoderImageOutBufferSize(dec, &format, &buffer_size) != JXL_DEC_SUCCESS) return fail("buffer size");
      buffer = realloc(buffer, buffer_size);
      if (JxlDecoderSetImageOutBuffer(dec, &format, buffer, buffer_size) != JXL_DEC_SUCCESS) return fail("set buffer");
    } else if (status == JXL_DEC_FRAME) {
      JxlFrameHeader frame;
      if (JxlDecoderGetFrameHeader(dec, &frame) != JXL_DEC_SUCCESS) return fail("frame header");
      double ms = 0;
      if (basic.have_animation) {
        ms = frame.duration * 1000.0 * basic.animation.tps_denominator / basic.animation.tps_numerator;
      }
      fprintf(info, "frame %d duration_ms %g is_last %d\n", frame_count, ms, frame.is_last);
    } else if (status == JXL_DEC_FULL_IMAGE) {
      if (fwrite(buffer, 1, buffer_size, samples) != buffer_size) return fail("cannot write samples");
      frame_count++;
    }
  }

  fprintf(info, "frames %d\n", frame_count);
  fclose(samples);
  fclose(info);
  JxlThreadParallelRunnerDestroy(runner);
  JxlDecoderDestroy(dec);
  free(buffer);
  free(data);
  return 0;
}
