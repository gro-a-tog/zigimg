#!/bin/sh
# Regenerates the JPEG XL test fixtures and their reference dumps.
#
# Sources are PNG files of ../../../../test-suite/fixtures (the zigimg test
# suite checked out next to this repository) and the WebP fixtures of ../webp.
# Requires cjxl (libjxl 0.12), dwebp, ImageMagick and a C compiler.
#
# Every <name>.jxl gets a reference dump made with libjxl through jxl_dump.c:
# raw samples of all frames in the image's own sample type, named by layout
# (.rgb/.rgba/.gray/.graya for 8-bit, the same with a 16 suffix for 16-bit
# little-endian, an f suffix for 32-bit float), and <name>.info describing
# what libjxl decoded. Large fixtures listed in NO_REFERENCE keep no dump.
set -eu
cd "$(dirname "$0")"

SUITE=../../../../test-suite/fixtures
WEBP=../webp
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

cc -O2 -o "$WORK/jxl_dump" jxl_dump.c $(pkg-config --cflags --libs libjxl libjxl_threads)

# Source images.
for f in basn2c08 basn6a08 basn0g08 basn4a08 basn0g16 basn2c16 basn6a16 basn3p08; do
    cp "$SUITE/png/$f.png" "$WORK/"
done
cp "$SUITE/gif/animation.gif" "$WORK/"
cp "$SUITE/jpeg/huff_simple0.jpg" "$SUITE/jpeg/subsampling_420.jpg" "$WORK/"
dwebp -quiet "$WEBP/lossy_512x512.webp" -o "$WORK/photo_512x512.png"
dwebp -quiet "$WEBP/lossy_1920x1080.webp" -o "$WORK/photo_1920x1080.png"
dwebp -quiet "$WEBP/lossy_gradient_256x256.webp" -o "$WORK/gradient_256x256.png"
magick "$WORK/photo_512x512.png" -crop 300x200+100+150 +repage "$WORK/photo_300x200.png"
magick "$WORK/photo_512x512.png" -crop 256x192+100+150 +repage -resize 64x48 "$WORK/photo_64x48.png"
magick "$WORK/basn2c08.png" -depth 32 -define quantum:format=floating-point "$WORK/basn2c08.pfm"
magick "$WEBP/animation_64x48.webp" "APNG:$WORK/animation_64x48.png"
# Repeated tiles so that the encoder finds patches.
magick -size 16x16 xc:white -fill navy -draw "circle 8,8 8,3" -fill orange -draw "rectangle 2,12 14,14" -depth 8 -type TrueColor "$WORK/tile.png"
magick -size 96x64 tile:"$WORK/tile.png" -depth 8 -type TrueColor "$WORK/tiles_96x64.png"

encode() {
    name=$1
    source=$2
    shift 2
    cjxl --quiet "$WORK/$source" "$name.jxl" "$@"
}

# Modular (lossless).
encode lossless_rgb_32x32 basn2c08.png -d 0
encode lossless_rgba_32x32 basn6a08.png -d 0
encode lossless_gray_32x32 basn0g08.png -d 0
encode lossless_graya_32x32 basn4a08.png -d 0
encode lossless_gray16_32x32 basn0g16.png -d 0
encode lossless_rgb16_32x32 basn2c16.png -d 0
encode lossless_rgba16_32x32 basn6a16.png -d 0
encode lossless_palette_32x32 basn3p08.png -d 0
encode lossless_float_32x32 basn2c08.pfm -d 0
encode lossless_photo_e1_64x48 photo_64x48.png -d 0 -e 1
encode lossless_photo_e3_64x48 photo_64x48.png -d 0 -e 3
encode lossless_photo_e7_64x48 photo_64x48.png -d 0 -e 7
encode lossless_photo_e9_64x48 photo_64x48.png -d 0 -e 9
encode lossless_photo_300x200 photo_300x200.png -d 0 -e 5
encode lossless_group_order_300x200 photo_300x200.png -d 0 -e 3 --group_order=1
encode lossless_tiles_96x64 tiles_96x64.png -d 0 -e 9 --patches=1
encode lossy_modular_64x48 photo_64x48.png -m 1 -d 1

# VarDCT (lossy).
encode lossy_rgb_32x32 basn2c08.png -d 1
encode lossy_rgba_32x32 basn6a08.png -d 1
encode lossy_gray_32x32 basn0g08.png -d 1
encode lossy_rgb16_32x32 basn2c16.png -d 1
encode lossy_photo_d1_64x48 photo_64x48.png -d 1 -e 7
encode lossy_photo_d3_64x48 photo_64x48.png -d 3 -e 7
encode lossy_photo_d8_64x48 photo_64x48.png -d 8 -e 7
encode lossy_nofilters_64x48 photo_64x48.png -d 1 -e 7 --epf=0 --gaborish=0
encode lossy_epf3_64x48 photo_64x48.png -d 1 -e 7 --epf=3
encode lossy_photo_300x200 photo_300x200.png -d 1 -e 7
encode lossy_progressive_300x200 photo_300x200.png -d 1 -e 7 -p
encode lossy_progressive_dc_300x200 photo_300x200.png -d 1 -e 7 --progressive_dc=1
encode lossy_resampling2_256x256 gradient_256x256.png -d 1 --resampling=2
encode lossy_resampling4_64x48 photo_64x48.png -d 1 --resampling=4
encode lossy_noise_256x256 gradient_256x256.png -d 3 --noise=1
encode lossy_tiles_96x64 tiles_96x64.png -d 1 -e 9 --patches=1
encode lossy_dots_64x48 photo_64x48.png -d 1 -e 9 --dots=1

# JPEG recompression (VarDCT in YCbCr with reconstruction data).
encode jpeg_16x8 huff_simple0.jpg -j 1
encode jpeg_420 subsampling_420.jpg -j 1

# Animation.
encode animation_2x2 animation.gif -d 0
encode animation_64x48 animation_64x48.png -d 0
encode animation_lossy_64x48 animation_64x48.png -d 1 -e 7

# Benchmark input, no reference dump.
encode lossy_photo_1920x1080 photo_1920x1080.png -d 1 -e 7
NO_REFERENCE="lossy_photo_1920x1080"

for f in *.jxl; do
    name=${f%.jxl}
    rm -f "$name".rgb "$name".rgba "$name".gray "$name".graya "$name".rgb16 "$name".rgba16 "$name".gray16 "$name".graya16 "$name".rgbf "$name".rgbaf "$name".grayf "$name".grayaf "$name".info
    case " $NO_REFERENCE " in *" $name "*) continue ;; esac
    "$WORK/jxl_dump" "$f" "$WORK/samples" "$name.info"
    channels=$(sed -n 's/^channels //p' "$name.info")
    sample_type=$(sed -n 's/^sample_type //p' "$name.info")
    case $channels in
        1) ext=gray ;;
        2) ext=graya ;;
        3) ext=rgb ;;
        4) ext=rgba ;;
    esac
    case $sample_type in
        u16) ext=${ext}16 ;;
        f32) ext=${ext}f ;;
    esac
    mv "$WORK/samples" "$name.$ext"
done
