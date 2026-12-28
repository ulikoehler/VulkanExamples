# p85_lmfit — batched Levenberg–Marquardt curve fitting in Vulkan compute

A self-contained, from-scratch Levenberg–Marquardt implementation that
fits **thousands of small parametric curves in a single compute
dispatch**: one workgroup (64 threads) per curve runs the entire LM
loop on device — numeric-Jacobian normal equations, a serial Cholesky
solve on thread 0, Marquardt damping with Jacobian reuse on rejected
steps, and shared-memory tree reductions for the per-point partial
sums. `./app` verifies GPU vs CPU, `./app --bench` times both.

**Tutorial post:** _Levenberg–Marquardt in Vulkan compute shaders —
batched curve fitting on the GPU_ on
[TechOverflow](https://techoverflow.net) (link added once published).

## The algorithm

| Piece | Where |
|-------|-------|
| Model registry (3 models, ≤5 params) | `modelEval()` (host) / `modelEval()` (GLSL) |
| fp64 transcendentals `dkExp`/`dkCos`/`dkLn` | argument reduction + Taylor (~1e-16 rel) — Vulkan GLSL has no double `exp`/`cos`/`log` |
| Per-point Jacobian + `JᵀJ`/`Jᵀr` accumulation | all threads stride the curve's points, partials in `shared double[64][31]` |
| Tree reduction → normal equations | 5-step shared-memory reduce, deterministic |
| LM inner loop | thread 0: Cholesky of `(JᵀJ + λ·diag)` → δ; all threads: trial-cost pass → accept/reject, λ ×10 / ÷10, up to 12 retries per Jacobian |
| Termination | relative cost improvement < 1e-12, λ > 1e12, or 10 consecutive rejects |

Models (per-curve id, deliberately noise-sensitive shapes):

- `0` damped oscillation `A·e^(−t/τ)·cos(ωt+φ)+c` — 5 params
- `1` double exponential `A1·e^(−t/τ1)+A2·e^(−t/τ2)+c` — 5 params
- `2` stretched exponential `A·e^(−(t/τ)^β)+c` — 4 params

## Modes

```bash
g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lglfw -lshaderc
./check.py                 # builds + verifies vs CPU reference
./app                      # verify: 96 noisy curves, cost parity ~1e-15
./app --bench [nc] [m] [iters]   # default 8192 curves x 224 pts
./app --dump DIR           # CSVs of fitted curves for plotting
```

Requires `shaderFloat64` (all discrete GPUs; some APUs lack it — the
example exits with a message). Workgroup size adapts to
`maxComputeSharedMemorySize` (64 or 32 threads).

## Benchmarks (AMD Radeon Graphics, RADV Renoir APU)

`./app --bench`, 3% noise + ~40% initial-parameter error + 1.5%
outliers — a deliberately hard regime. CPU-16T uses all 16 hardware
threads.

| curves | GPU (ms) | CPU-1T (ms) | speedup | CPU-16T (ms) | GPU vs 16T |
|-------:|---------:|------------:|--------:|-------------:|-----------:|
| 1,024  | 73.1     | 540.2       | 7.4×    | 64.3         | 0.9×       |
| 4,096  | 276.2    | 2155.5      | 7.8×    | 264.6        | 1.0×       |
| 8,192  | 534.5    | 4423.7      | 8.3×    | 580.2        | 1.1×       |
| 16,384 | 1078.1   | 8803.9      | 8.2×    | 1200.7       | 1.1×       |

On this fp64-weak APU the GPU roughly matches a 16-thread CPU and
beats a single thread ~8×. Discrete GPUs have far higher fp64
throughput — the same kernel is compute-bound on transcendentals, so
the gap widens with fp64 rate. GPU cost agrees with CPU to ~1e-15 on
the verify batch; ≤1/8192 bench curves lands >10% worse (different
local minimum, not a kernel error).

See the [repository README](../README.md) for dependencies and the
shared `vkmini.hpp` helper.
