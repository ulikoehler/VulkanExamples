# p92_fonttess — GPU text layout + GPU tessellation, zero geometry round-trips

Full GPU text pipeline for a stroke font in **one command buffer** —
the host never sees a single vertex:

```
                    ┌─────────────── one command buffer ───────────────┐
text jobs + chars ──► layout kernel ──► tess kernel ──► finalize ──► drawIndirect
                    │  instances(nm)    triangles         indirect      framebuffer
                    └──────────────────────────────────────────────────┘
```

1. **layout** (as in [`p91_fontlayout`](../p91_fontlayout)): integer-nm
   advance accumulation, one invocation per text job.
2. **tess**: one invocation per glyph instance walks the glyph's stroke
   polylines, extrudes every segment to a quad (2 triangles), fills
   internal joints with triangular disk fans, and allocates vertex
   memory with `atomicAdd` on a global counter. Italic shear, rotation
   and pen width all happen here, on the GPU.
3. **finalize**: a single-invocation kernel copies the vertex counter
   into a `VkDrawIndirectCommand` buffer.
4. `vkCmdDrawIndirect` consumes it — the vertex count itself never
   passes through host memory.

Key concepts:

- **Atomic vertex-memory allocation** — per-instance triangle counts
  are data-dependent ('i' vs '@'), so output positions are unknowable
  ahead of time; atomic slot allocation handles it, and the
  nondeterministic slot *order* is irrelevant for opaque triangle soup.
- **GPU-generated indirect draw parameters** — the classic GPU-driven
  rendering pattern, here applied to text.
- **Integer-nanometre metrics end to end** — only the final rotation
  is floating point.

## Run

```bash
g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc
./app --headless out.ppm
python3 check.py
```

![screenshot](../screenshots/p92_fonttess.png)

Large-text detail (20 mm glyph height):

![large GPU Text rendering](../screenshots/p92_fonttess_gpu_text.png)
