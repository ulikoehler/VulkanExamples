# p87_computechain — multi-kernel compute chains with GPU-side control flow

Four compute kernels in **one command buffer** detect the position of a
bright vertical bar and recenter it — the host only ever sees input
and output image. Distilled from the
[s8stab](https://github.com/ulikoehler/Super8Stabilizer) detection
chain, stripped to the mechanics.

**Tutorial post:** [Multi-kernel compute chains in Vulkan — GPU-generated control data without host round-trips](https://techoverflow.net/2026/12/29/multi-kernel-compute-chains-in-vulkan-gpu-control-data-without-host-round-trips/)
on [TechOverflow](https://techoverflow.net).

## The chain

```
in.pgm ──> kernel1 profile   column means (1 invocation/column)
              │ barrier (SHADER_WRITE→SHADER_READ)
           kernel2 scores    GLRT change-point score per candidate x
              │ barrier
           kernel3 assemble  dispatch(1,1,1): serial argmax, parabolic
                            sub-pixel interpolation → result[0] = sx
              │ barrier
           kernel4 shift     reads sx from result buffer, applies
                            horizontal bilinear shift
              ▼
           out.pgm (bar centered)
```

## Techniques on display

- **Compute-to-compute memory barriers**: kernel N+1 reads what kernel
  N wrote; Vulkan inserts no implicit ordering — each dependency is a
  `VkMemoryBarrier` (`eShaderWrite→eShaderRead`,
  `eComputeShader→eComputeShader`).
- **Single-invocation assembly stage** (`dispatch(1,1,1)`): the serial
  epilogue (argmax + sub-pixel fit + control decision) loops over a
  few hundred values — microseconds, and it avoids both a parallel
  tree reduction and the host round-trip.
- **GPU-generated control data**: kernel 4's behavior depends on values
  kernel 3 wrote *in the same submission* — no readback, no second
  submit, no host involvement.
- **Shared descriptor layout across pipelines**: all four pipelines use
  the same 5-binding set layout, so one descriptor set serves the
  entire chain (kernels ignore bindings they don't use).
- **Change-point coordinate convention**: GLRT candidates measure edges
  on pixel *boundaries*, 0.5 px above pixel-center coordinates —
  a systematic bias the assembly kernel corrects explicitly.

## Build / run

```bash
g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc

./app --selftest out.pgm     # synthetic bar, recentered
./app in.pgm out.pgm         # your own grayscale image (width % 4 == 0)
./check.py                   # end-to-end verification
```

## Verification

`check.py` synthesizes bars at known sub-pixel positions
(191.37, 256.00, 320.68, …) and checks both the kernel-3 control data
(detected center) and the kernel-4 output image (bar centroid after
recentering): sub-pixel exact on the synthetic corpus, and a centered
input passes through the chain bit-identical.
