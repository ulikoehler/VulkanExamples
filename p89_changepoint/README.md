# p89_changepoint — maximum-likelihood step-edge localization in Vulkan compute

Batched GLRT change-point detection: hundreds of 1D signals are
analyzed per dispatch — scores in parallel, then a per-signal serial
analysis stage implementing the four localization tricks distilled
from [s8stab](https://github.com/ulikoehler/Super8Stabilizer).

**Tutorial post:** [Maximum-likelihood edge detection in Vulkan compute shaders](https://techoverflow.net/2026/12/29/maximum-likelihood-edge-detection-in-vulkan-compute-shaders/)
on [TechOverflow](https://techoverflow.net).

## The algorithms

| Technique | What it buys |
|-----------|--------------|
| **GLRT score** `dir·√(n1n2/(n1+n2))·(m2−m1)` | exact ML statistic for two constant segments, unknown means, equal variance (AWGN) |
| **Parabolic sub-pixel interpolation** | peak position beyond sample grid |
| **Centroid refinement** over the *connected* supra-threshold region | wide/soft edges produce score plateaus where argmax jumps noise-driven; the weighted centroid stays centered — contiguity excludes secondary structures separated by sub-threshold valleys |
| **Joint edge-pair scoring** `rise(c)+fall(c+d)` | a spurious stronger edge (neighboring hole/object) can imitate ONE side of a pulse, never both at the exact width `d` |

## Measured effect (512 synthetic signals, noisy)

```
step edges:  mean err argmax 0.47 px, centroid 0.27 px
pulses:      mean err joint 0.11 px, independent 35.05 px
```

The pulse corpus contains a brighter, narrower distractor pulse 70 px
away (the neighboring-hole scenario): independent per-edge argmax locks
onto it and the midpoint is off by half the separation; joint scoring
is unaffected. GPU positions are **bit-identical** to the fp32 CPU
reference implementation.

## Build / run

```bash
g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc
./check.py          # verify GPU vs CPU + accuracy statistics
./app --bench 4096  # throughput (≈850k signals/s on a Renoir APU)
./app --dump DIR    # example signal + score curves as CSV for plotting
```

## Structure

```
signals[N][256] ──> kernel1 scores   one invocation per (signal, candidate)
                       │ barrier
                    kernel2 analyze  one invocation per signal: argmax,
                                     parabola, centroid, joint scoring
                       ▼
                    result[N][8]     positions + peak heights
```
