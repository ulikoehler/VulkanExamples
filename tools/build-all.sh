#!/bin/bash
# Build every example. Each pNN-* dir contains a standalone main.cpp
# that links against the shared vkmini.hpp helper.
set -u
cd "$(dirname "$0")/.."
ok=0; fail=0
for d in p*/; do
    [ -f "$d/main.cpp" ] || continue
    libs="-lvulkan -lglfw -lshaderc"
    cflags=""
    grep -q "png.h" "$d/main.cpp" && libs="$libs -lpng"
    grep -q "<thread>" "$d/main.cpp" && libs="$libs -pthread"
    # FFmpeg decode/encode examples (vaapi, hevc, mjpeg ingest)
    grep -q "libavcodec" "$d/main.cpp" && \
        libs="$libs -lavcodec -lavformat -lavutil -lswscale"
    # text rendering (SDF glyph atlas); headers live in pkg-config dirs
    if grep -q "ft2build.h" "$d/main.cpp"; then
        cflags="$cflags $(pkg-config --cflags freetype2 harfbuzz 2>/dev/null)"
        libs="$libs -lfreetype -lharfbuzz"
    fi
    # JPEG decode/encode references
    grep -q "jpeglib.h" "$d/main.cpp" && libs="$libs -ljpeg"
    if g++ -std=c++23 -O2 $cflags "$d/main.cpp" -o "$d/app" $libs 2>"$d/.build.log"; then
        ok=$((ok+1))
    else
        fail=$((fail+1)); echo "FAIL: $d (see $d/.build.log)"
    fi
done
echo "built $ok, failed $fail"
[ "$fail" -eq 0 ]
