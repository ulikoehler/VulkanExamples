# p86_nv12proc — NV12 semi-planar video processing in Vulkan compute

Sub-pixel bilinear shift of a raw NV12 frame — the correction kernel
distilled from [s8stab](https://github.com/ulikoehler/Super8Stabilizer)
(Super-8 scan stabilization). No `VkImage`, no sampler: the frame is a
flat byte array in a storage buffer, exactly like hardware decoders
hand it over.

**Tutorial post:** [How to process NV12 video frames in Vulkan compute shaders](https://techoverflow.net/2026/12/29/how-to-process-nv12-video-frames-in-vulkan-compute-shaders/)
on [TechOverflow](https://techoverflow.net).

## What it demonstrates

- **NV12 layout arithmetic**: Y plane `W×H` bytes at offset 0,
  interleaved UV plane `W×H/2` bytes at offset `W·H` — one byte per
  luma pixel, one U,V pair per 2×2 block (4:2:0).
- **Byte access without 8-bit storage**: every pixel read is a uint
  word load + bit extraction, every output pixel is assembled into a
  4-byte word — one invocation per output word, so no atomics.
- **Subsampled chroma**: the chroma pass runs at half resolution and
  half shift (`sx/2, sy/2`); U and V are deinterleaved per byte index
  (`cx = byte/2`, `which = byte&1`).
- **Independent dispatches need no barrier**: luma and chroma passes
  write disjoint output regions of the same frame — both are recorded
  back-to-back in one command buffer.
- **Padding semantics**: out-of-frame texels contribute the pad value
  (luma 16 = video black, chroma 128 = neutral), not edge clamping.

## Build / run

```bash
g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc

./app 1440 1080 in.nv12 out.nv12 2.35 -1.7   # shift content by (sx,sy)
./app --bench 100 1920 1080                   # throughput test
./check.py                                    # verify vs numpy reference
```

`width % 4 == 0`, height even (uint word packing + 4:2:0).

## Verification

`check.py` generates a structured test frame (hard-edged shapes, a
2-pixel checkerboard worst case, noise) and compares against a numpy
implementation of the same kernel: integer shifts are **bit-exact**,
fractional shifts within 1 LSB on single-digit pixel counts (fp32 vs
fp64 rounding order in the bilinear weights).
