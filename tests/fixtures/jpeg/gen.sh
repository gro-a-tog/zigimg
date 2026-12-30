#!/bin/sh
# Makes the JPEG fixtures and the pixels djpeg reads from them. The files here
# were made with libjpeg-turbo 3.1.4.1.
set -e
cd "$(dirname "$0")"

# picture WIDTH HEIGHT: plain colors with hard edges beside a slope, as a PPM.
picture() {
    awk -v w="$1" -v h="$2" 'BEGIN {
        printf "P3\n%d %d\n255\n", w, h
        for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
            if (int(x / 5) % 2 == int(y / 3) % 2) print (x * 53) % 256, (y * 91) % 256, (x * y * 7) % 256
            else print int(255 * x / w), int(255 * y / h), 255 - int(255 * x / w)
        }
    }'
}

# fixture NAME WIDTH HEIGHT OPTIONS...
fixture() {
    name=$1 width=$2 height=$3
    shift 3
    picture "$width" "$height" | cjpeg -optimize "$@" > "$name.jpg"
    djpeg -ppm "$name.jpg" | tail -c "$((width * height * 3))" > "$name.rgb"
}

fixture blend_420 35 37 -sample 2x2
fixture blend_422 35 37 -sample 2x1
fixture blend_440 35 37 -sample 1x2
fixture blend_420_progressive 35 37 -sample 2x2 -progressive
fixture blend_420_1x5 1 5 -sample 2x2
fixture blend_420_2x5 2 5 -sample 2x2
fixture blend_420_4x5 4 5 -sample 2x2
fixture blend_420_5x5 5 5 -sample 2x2
fixture blend_420_5x1 5 1 -sample 2x2
fixture repeat_411 35 37 -sample 4x1
fixture restart_420 35 37 -sample 2x2 -restart 2B
fixture restart_422_progressive 35 37 -sample 2x2,1x2,1x2 -progressive -restart 3B
