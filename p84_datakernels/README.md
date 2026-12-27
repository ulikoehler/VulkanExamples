# p84_datakernels — GPU data-parallel primitives in Vulkan compute

A suite of structure-of-arrays column kernels distilled from the
[VolcanoPlot](https://github.com/ulikoehler/VolcanoPlot) compute layer
(`docs/COMPUTE.md`). Each algorithm is self-contained GLSL plus a
short host-side orchestration, verified against a CPU reference —
`./app` runs the whole suite, `./app --bench` times GPU vs CPU.

**Tutorial post:** _GPU data-parallel algorithms in Vulkan compute
shaders_ on [TechOverflow](https://techoverflow.net) (link added once
published).

## The algorithms

| Kernel | What it does |
|--------|--------------|
| `median5` | 5-point median despike, numpy-`reflect` edge handling, NaN-last ordering (f32) |
| `rangeOp` | range blank (out-of-range → NaN) or clamp, NaN-preserving (f32) |
| `reduce` | two-pass workgroup tree reduction → {count, sum, min, max} over non-NaN values (f32/f64) |
| `scan` | 3-pass inclusive prefix sum: per-256-block Hillis–Steele → single-workgroup block offsets → elementwise apply (u32/f64) |
| `compact` | u32 mask → exclusive write offsets (mask-scan) → scatter kept rows |
| `searchsorted` | per-query binary search over sorted f64 `xs`, side = left/right |
| `nearest` | lower_bound + 2-candidate scan, round-half-even tie-break (f64) |
| `radixSort` | LSD radix sort of (order-preserving f64→uvec2 key, u32 payload): 8×8-bit stable passes, each = histogram + flat scan + stable scatter |
| `dedupKeepLast` | on sorted keys: run-start flags → scan → per-run `atomicMax` payload → keep-mask (overlay-wins) |
| `lmFit` | batched Levenberg–Marquardt: **one workgroup per curve** runs the whole LM loop on device (numeric Jacobian → normal equations → Cholesky → accept/reject); fp64 soft-float transcendentals since Vulkan GLSL has no `exp`/`pow`/`sin` for doubles |
| `bucketStats` | per-bucket {count, sum, min, max} via fp64 SSBO atomics (`VK_EXT_shader_atomic_float` + `_float2`) |

## Techniques on display

- **Shared-memory tree reductions** and **Hillis–Steele block scans**
  with a single-workgroup fixup pass for global offsets.
- **Stable LSD radix sort** without 64-bit int ops: f64 keys are
  transformed to order-preserving `uvec2`, sorted as 8×8-bit digits;
  stability inside each 2048-element tile is reconstructed with a
  per-row-per-digit rank scan in shared memory.
- **fp64 in GLSL**: `unpackDouble2x32`/`packDouble2x32` for the key
  transform; hand-rolled `exp`/`ln`/`pow`/`sin` (Taylor + argument
  reduction, ~1e-15 relative) for the LM fitter.
- **fp64 SSBO atomics** (`atomicAdd`/`Min`/`Max` on `double*`) for
  bucketed statistics — requires `VK_EXT_shader_atomic_float` and
  `VK_EXT_shader_atomic_float2`; the example SKIPs gracefully when
  the device lacks them.
- **One-workgroup-per-curve** batched nonlinear least squares: all
  LM state lives in shared memory, one dispatch fits thousands of
  curves.

## Build & run

```bash
g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lglfw -lshaderc
./check.py          # builds + verifies all kernels vs CPU refs
./app --bench       # GPU vs CPU timings per op
```

Requires `shaderFloat64` for the f64 kernels (universally supported on
discrete GPUs; some APUs/iGPUs lack it — those ops SKIP). fp64 atomics
are needed only for `bucketStats`.

See the [repository README](../README.md) for dependencies and the
shared `vkmini.hpp` helper.
