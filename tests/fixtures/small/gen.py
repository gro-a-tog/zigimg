#!/usr/bin/env python3
"""Makes small pictures in every format, and what they show as raw RGBA.

ImageMagick 7 writes all but the IFF files and a few others, which are put
together here. The width is odd and over 16, so that rows of one bit, of 16
bits and of three bytes all need padding.
"""
import os
import struct
import subprocess

WIDTH, HEIGHT = 17, 5
os.chdir(os.path.dirname(os.path.abspath(__file__)))
SPOTS = [(x, y) for y in range(HEIGHT) for x in range(WIDTH)]


def color(x, y):
    if x // 5 % 2 == y // 3 % 2:
        return x * 53 % 256, y * 91 % 256, x * y * 7 % 256
    return 255 * x // WIDTH, 255 * y // HEIGHT, 255 - 255 * x // WIDTH


PALETTE = [(i * 13, i * 67 % 256, 255 - i * 11) for i in range(20)]
INDEXES = [(x // 3 + 5 * y) % 20 for x, y in SPOTS]
RGB = [color(x, y) for x, y in SPOTS]
GRAY = [(sum(c) // 3,) * 3 for c in RGB]
ALPHA = [x * 15 for x, _ in SPOTS]
PICTURES = {
    "rgb": [c + (255,) for c in RGB],
    "rgba": [c + (a,) for c, a in zip(RGB, ALPHA)],
    "gray": [c + (255,) for c in GRAY],
    "graya": [c + (a,) for c, a in zip(GRAY, ALPHA)],
    "palette": [PALETTE[i] + (255,) for i in INDEXES],
    "bilevel": [(255 * ((x * y + x) % 3 == 0),) * 3 + (255,) for x, y in SPOTS],
}


def write(name, data):
    with open(name, "wb") as file:
        file.write(data)


def pam(pixels, depth):
    """`pixels` for ImageMagick, in 16 bits whose upper 8 are those of each."""
    maxval = 255 if depth == 8 else 65535
    head = f"P7\nWIDTH {WIDTH}\nHEIGHT {HEIGHT}\nDEPTH 4\nMAXVAL {maxval}\nTUPLTYPE RGB_ALPHA\nENDHDR\n"
    values = [v for pixel in pixels for v in pixel]
    if depth == 8:
        return head.encode() + bytes(values)
    # The lower 8 differ from them, so that the order of the bytes shows
    deep = [v * 257 + (40 if v < 128 else -40) for v in values]
    return head.encode() + struct.pack(f">{len(deep)}H", *deep)


def magick(source, target, *options, depth=8):
    subprocess.run(["magick", "-", *options, target], input=pam(PICTURES[source], depth), check=True)


for name, pixels in PICTURES.items():
    write(name + ".rgba", bytes(v for pixel in pixels for v in pixel))

BILEVEL = ["-alpha", "off", "-type", "Bilevel"]
GRAYSCALE = ["-alpha", "off", "-colorspace", "Gray", "-type", "Grayscale"]
INDEXED = ["-alpha", "off", "-type", "Palette"]
TRUE = ["-alpha", "off", "-type", "TrueColor"]

for compression in "None", "RLE":
    end = "" if compression == "None" else "_rle"
    compress = ["-compress", compression]
    magick("rgb", f"sun:rgb{end}.ras", *TRUE, *compress)
    magick("palette", f"sun:palette{end}.ras", *INDEXED, *compress)
    magick("bilevel", f"sun:bilevel{end}.ras", *BILEVEL, *compress)
    magick("rgb", f"sgi:rgb{end}.sgi", *TRUE, *compress)
    magick("rgba", f"sgi:rgba{end}.sgi", *compress)
    magick("gray", f"sgi:gray{end}.sgi", *GRAYSCALE, *compress)
    magick("rgb", f"sgi:deep{end}.sgi", *TRUE, *compress, "-depth", "16", depth=16)
    magick("gray", f"sgi:gray_deep{end}.sgi", *GRAYSCALE, *compress, "-depth", "16", depth=16)
    magick("rgb", f"rgb{end}.pcx", *TRUE, *compress)
    magick("palette", f"palette{end}.pcx", *INDEXED, *compress)
    # ImageMagick takes the bits the other way round than its palette says
    magick("bilevel", f"bilevel{end}.pcx", "-negate", *BILEVEL, *compress)
    magick("rgb", f"rgb{end}.tga", *TRUE, *compress)
    magick("rgba", f"rgba{end}.tga", *compress)
    magick("gray", f"gray{end}.tga", *GRAYSCALE, *compress)
    magick("palette", f"palette{end}.tga", *INDEXED, *compress)
magick("rgb", "rgb.tiff", *TRUE, "-compress", "LZW")
magick("rgb", "rgb_be.tiff", *TRUE, "-compress", "RLE", "-endian", "MSB", "-define", "tiff:rows-per-strip=2")
magick("rgba", "rgba.tiff", "-compress", "Zip")
magick("gray", "gray.tiff", *GRAYSCALE, "-compress", "None")
magick("palette", "palette.tiff", *INDEXED, "-compress", "RLE")
magick("bilevel", "bilevel.tiff", *BILEVEL, "-depth", "1", "-compress", "None")
magick("bilevel", "bilevel_lzw.tiff", *BILEVEL, "-depth", "1", "-compress", "LZW")
magick("rgb", "rgb.qoi", *TRUE)
magick("rgba", "rgba.qoi")
magick("rgba", "farbfeld:rgba.ff", "-depth", "16", depth=16)
magick("rgba", "rgba.bmp")
magick("rgb", "rgb.bmp", *TRUE)
magick("bilevel", "bilevel.xbm", *BILEVEL)
magick("rgb", "rgb.pam", *TRUE)
magick("graya", "graya.pam", "-colorspace", "Gray")
magick("rgba", "deep.pam", depth=16)
magick("rgb", "rgb.ppm", *TRUE)
magick("gray", "gray_text.pgm", *GRAYSCALE, "-compress", "None")
magick("bilevel", "bilevel.pbm", *BILEVEL)

FRAMES = ["-size", f"{WIDTH}x{HEIGHT}", "-depth", "8", "rgba:palette.rgba", "rgba:bilevel.rgba", "rgba:palette.rgba"]
subprocess.run(["magick", "-delay", "10", *FRAMES, "-loop", "0", "animation.gif"], check=True)
subprocess.run(["magick", *FRAMES, "animation.pam"], check=True)


def rows(values, size):
    return [values[i : i + size] for i in range(0, len(values), size)]


def chunk(kind, data):
    return kind + struct.pack(">I", len(data)) + data + b"\0" * (len(data) % 2)


def packed(row):
    """PackBits (TIFF 6.0, section 9)."""
    out, i = b"", 0
    while i < len(row):
        j = i
        while j < len(row) and row[j] == row[i]:
            j += 1
        out += bytes([257 - (j - i), row[i]]) if j - i > 1 else bytes([0, row[i]])
        i = j
    return out


def planes_of(row, count):
    size = (WIDTH + 15) // 16 * 2
    lines = []
    for plane in range(count):
        bits = sum((value >> plane & 1) << (8 * size - 1 - x) for x, value in enumerate(row))
        lines.append(bits.to_bytes(size, "big"))
    return lines


def iff(name, kind, lines, planes, palette=(), mask=0, compress=0, mode=0):
    header = struct.pack(">HHhhBBBBHBBhh", WIDTH, HEIGHT, 0, 0, planes, mask, compress, 0, 0, 1, 1, WIDTH, HEIGHT)
    data = kind + chunk(b"BMHD", header)
    if palette:
        data += chunk(b"CMAP", bytes(v for c in palette for v in c))
    if mode:
        data += chunk(b"CAMG", struct.pack(">I", mode))
    # A chunk of an odd length has a byte of padding
    data += chunk(b"ANNO", b"odd")
    data += chunk(b"BODY", b"".join(packed(line) if compress else line for line in lines))
    write(name, chunk(b"FORM", data))


def planar(values, count, mask=False):
    lines = []
    for row in rows(values, WIDTH):
        lines += planes_of(row, count) + ([b"\x55" * ((WIDTH + 15) // 16 * 2)] if mask else [])
    return lines


iff("palette.iff", b"ILBM", planar(INDEXES, 5), 5, PALETTE)
iff("palette_rle.iff", b"ILBM", planar(INDEXES, 5), 5, PALETTE, compress=1)
iff("palette_mask.iff", b"ILBM", planar(INDEXES, 5, mask=True), 5, PALETTE, mask=1)
iff("palette_chunky.iff", b"PBM ", [bytes(row) + b"\0" * (WIDTH % 2) for row in rows(INDEXES, WIDTH)], 8, PALETTE)
iff("rgb.iff", b"ILBM", planar([r | g << 8 | b << 16 for r, g, b in RGB], 24), 24)

# Hold and modify: the upper two bits take a color of the palette, or set the
# upper four bits of the blue, the red or the green of the pixel before.
held = [(i * 7 % 4) << 4 | (i * 5 % 16) for i in range(WIDTH * HEIGHT)]
iff("held.iff", b"ILBM", planar(held, 6), 6, PALETTE[:16], mode=0x800)
shown = []
for row in rows(held, WIDTH):
    pixel = list(PALETTE[0])
    for value in row:
        kind, data = value >> 4, value & 15
        if kind == 0:
            pixel = list(PALETTE[data])
        else:
            pixel[(2, 0, 1)[kind - 1]] = data * 17
        shown += pixel + [255]
write("held.rgba", bytes(shown))

# The gray of a maximum other than 255 is scaled up
levels = [(x * y) % 8 for x, y in SPOTS]
write("scaled.pgm", f"P2\n{WIDTH} {HEIGHT}\n7\n{' '.join(map(str, levels))}\n".encode())
write("scaled.rgba", bytes(v for level in levels for v in [(level * 255 + 3) // 7] * 3 + [255]))
