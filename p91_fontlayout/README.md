# p91_fontlayout — GPU text layout (integer nm) + CPU tessellation

Stroke-font text layout computed in a **compute shader** using
**integer nanometre** arithmetic: one invocation per text job serially
accumulates glyph advances (the inherently serial part of typesetting)
and emits per-glyph instances — position in nm + glyph id. The
tessellation of stroke polylines into segment quads with round joint
triangles still happens on the CPU after readback. Companion example
[`p92_fonttess`](../p92_fonttess) moves tessellation onto the GPU as
well, eliminating the geometry round-trip entirely.

```
text jobs + char stream  --(layout kernel, GPU)-->  glyph instances (nm)
glyph instances          --(CPU tessellation)-->    joined triangles
triangles                --(vertex-pulled draw)-->  framebuffer
```

Why integer nanometres:

- EDA tools (KiCad et al.) represent all geometry as int32 nm —
  bit-exact parity with that model requires integer metrics, including
  round-half-away-from-zero scaling.
- Integer arithmetic is reproducible bit-exactly on every GPU; f32
  reduction order is not, and fp64 is an optional feature.
- The ±2.1 m range of i32-nm is exactly the representable range of the
  integer-unit model itself; layout offsets are text-local and small.

Glyph data is the CC0 **NewStroke** font (Vladimir Uryvaev /
vovanium), flattened to struct-of-arrays tables by
`tools/gen_fontdata.py` into `fontdata.hpp` (Latin-1 coverage, integer
font units, 21 units per em).

## Run

```bash
g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc
./app --headless out.ppm
python3 check.py
```

![screenshot](../screenshots/p91_fontlayout.png)
