// SPDX-License-Identifier: CC0-1.0
//
// p84_datakernels — GPU data-parallel primitives in Vulkan compute.
//
// A suite of SoA column kernels distilled from the VolcanoPlot compute
// layer (github.com/ulikoehler/VolcanoPlot, docs/COMPUTE.md). Each
// algorithm below is self-contained GLSL + a short host-side
// orchestration, verified against a CPU reference:
//
//   median5        5-point median despike, numpy-'reflect' edges,
//                  NaN-last ordering (f32)
//   rangeOp        blank (out-of-range -> NaN) or clamp (f32)
//   reduce         workgroup tree reduction -> {count,sum,min,max}
//                  over non-NaN values (f32 and f64)
//   scan           3-pass inclusive prefix sum (u32 and f64):
//                  per-block Hillis-Steele -> single-wg block offsets
//                  -> elementwise apply
//   compact        mask -> exclusive write offsets (via mask-scan) ->
//                  scatter kept rows (f64 column shown)
//   searchsorted   per-query binary search over sorted f64 xs
//                  (side = left/right), one thread per query
//   nearest        lower_bound + 2-candidate scan, round-half-even
//                  tie-break (f64)
//   radixSort      LSD radix sort of (f64 key -> order-preserving
//                  uvec2, u32 payload): 8x8-bit stable passes, each
//                  pass = histogram + flat scan + stable scatter
//   dedupKeepLast  on sorted keys: run-start flags -> scan -> per-run
//                  atomicMax payload -> keep-mask (overlay-wins)
//   lmFit          batched Levenberg-Marquardt: ONE workgroup per
//                  curve runs the whole LM loop on device (numeric
//                  jacobian -> normal equations -> Cholesky ->
//                  accept/reject). fp64 soft-float transcendentals
//                  (Vulkan GLSL has no double exp/pow/sin).
//   bucketStats    per-bucket {count,sum,min,max} via fp64 SSBO
//                  atomics (VK_EXT_shader_atomic_float + _float2)
//
//   ./app          verify every op against its CPU reference
//   ./app --bench  time GPU dispatch vs CPU reference per op
//
// Build:  g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lglfw -lshaderc

#include "vkmini.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

// ─────────────────────────────────────────────────────────────────
// GLSL kernels (ported from VolcanoPlot src/compute/Kernels.cpp)
// ─────────────────────────────────────────────────────────────────

const char* kMedian5 = R"GLSL(
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Src { float v[]; } src;
layout(set = 0, binding = 1) writeonly buffer Dst { float v[]; } dst;
layout(push_constant) uniform PC { uint n; } pc;

uint reflectIdx(int i, uint n) {
    if (n <= 1u) return 0u;
    int period = int(2u * n - 2u);
    int r = i % period;
    if (r < 0) r += period;
    if (r >= int(n)) r = period - r;
    return uint(r);
}

void main() {
    uint g = gl_GlobalInvocationID.x;
    if (g >= pc.n) return;
    float v[5];
    uint nNan = 0u;
    for (int k = 0; k < 5; ++k) {
        int idx = int(g) + k - 2;
        float x = src.v[reflectIdx(idx, pc.n)];
        if (x != x) { ++nNan; x = uintBitsToFloat(0x7f800000u); }
        v[k] = x;
    }
    if (nNan >= 3u) { dst.v[g] = uintBitsToFloat(0x7fc00000u); return; }
    float best = uintBitsToFloat(0x7f800000u);
    for (int a = 0; a < 5; ++a) {
        uint less = 0u, greater = 0u;
        for (int b = 0; b < 5; ++b) {
            if (v[b] < v[a]) ++less;
            else if (v[b] > v[a]) ++greater;
        }
        if (less <= 2u && greater <= 2u && v[a] < best) best = v[a];
    }
    dst.v[g] = best;
}
)GLSL";

const char* kRange = R"GLSL(
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Src { float v[]; } src;
layout(set = 0, binding = 1) writeonly buffer Dst { float v[]; } dst;
layout(push_constant) uniform PC { float lo; float hi; uint mode; uint n; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.n) return;
    float v = src.v[i];
    if (v != v) { dst.v[i] = v; return; }
    if (pc.mode == 0u) {
        dst.v[i] = (v < pc.lo || v > pc.hi) ? uintBitsToFloat(0x7fc00000u) : v;
    } else {
        dst.v[i] = clamp(v, pc.lo, pc.hi);
    }
}
)GLSL";

const char* kReduceF32 = R"GLSL(
#version 450
layout(local_size_x = 256) in;
struct Part { uint count; float sum; float mn; float mx; };
layout(set = 0, binding = 0) readonly buffer Src { float v[]; } src;
layout(set = 0, binding = 1) writeonly buffer Parts { Part p[]; } parts;
layout(push_constant) uniform PC { uint n; uint np; uint mode; uint pad; } pc;
shared Part sd[256];
Part combine(Part a, Part b) {
    uint ac = a.count, bc = b.count;
    a.count = ac + bc;
    a.sum += b.sum;
    if (bc > 0u) {
        a.mn = (ac > 0u) ? min(a.mn, b.mn) : b.mn;
        a.mx = (ac > 0u) ? max(a.mx, b.mx) : b.mx;
    }
    return a;
}
void main() {
    uint lid = gl_LocalInvocationIndex;
    uint gid = gl_GlobalInvocationID.x;
    uint total = gl_NumWorkGroups.x * 256u;
    uint cnt = 0u; float s = 0.0, mn = 0.0, mx = 0.0;
    for (uint i = gid; i < pc.n; i += total) {
        float v = src.v[i];
        if (v == v) {
            if (cnt == 0u) { mn = v; mx = v; }
            else { mn = min(mn, v); mx = max(mx, v); }
            ++cnt; s += v;
        }
    }
    sd[lid] = Part(cnt, s, mn, mx);
    barrier();
    for (uint d = 128u; d > 0u; d >>= 1) {
        if (lid < d) sd[lid] = combine(sd[lid], sd[lid + d]);
        barrier();
    }
    if (lid == 0u) parts.p[gl_WorkGroupID.x] = sd[0];
}
)GLSL";

// Final reduce: same body but reads Parts and writes a single Part.
// `np` = number of partials. Kept as a separate source string so the
// block reduce above stays verbatim from the reference.
const char* kReduceFinalF32 = R"GLSL(
#version 450
layout(local_size_x = 256) in;
struct Part { uint count; float sum; float mn; float mx; };
layout(set = 0, binding = 0) readonly buffer Parts { Part p[]; } parts;
layout(set = 0, binding = 1) writeonly buffer Out { Part p[]; } outp;
layout(push_constant) uniform PC { uint np; uint pad0; uint pad1; uint pad2; } pc;
shared Part sd[256];
Part combine(Part a, Part b) {
    uint ac = a.count, bc = b.count;
    a.count = ac + bc;
    a.sum += b.sum;
    if (bc > 0u) {
        a.mn = (ac > 0u) ? min(a.mn, b.mn) : b.mn;
        a.mx = (ac > 0u) ? max(a.mx, b.mx) : b.mx;
    }
    return a;
}
void main() {
    uint lid = gl_LocalInvocationIndex;
    uint cnt = 0u; float s = 0.0, mn = 0.0, mx = 0.0;
    for (uint i = lid; i < pc.np; i += 256u) {
        Part p = parts.p[i];
        cnt += p.count; s += p.sum;
        if (p.count > 0u) {
            if (cnt == p.count) { mn = p.mn; mx = p.mx; }
            else { mn = min(mn, p.mn); mx = max(mx, p.mx); }
        }
    }
    sd[lid] = Part(cnt, s, mn, mx);
    barrier();
    for (uint d = 128u; d > 0u; d >>= 1) {
        if (lid < d) sd[lid] = combine(sd[lid], sd[lid + d]);
        barrier();
    }
    if (lid == 0u) outp.p[0] = sd[0];
}
)GLSL";

const char* kReduceF64 = R"GLSL(
#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
struct PartD { uint count; double sum; double mn; double mx; };
layout(set = 0, binding = 0) readonly buffer Src { double v[]; } src;
layout(set = 0, binding = 1) writeonly buffer Parts { PartD p[]; } parts;
layout(push_constant) uniform PC { uint n; uint np; uint mode; uint pad; } pc;
shared PartD sd[256];
PartD combine(PartD a, PartD b) {
    uint ac = a.count, bc = b.count;
    a.count = ac + bc;
    a.sum += b.sum;
    if (bc > 0u) {
        a.mn = (ac > 0u) ? min(a.mn, b.mn) : b.mn;
        a.mx = (ac > 0u) ? max(a.mx, b.mx) : b.mx;
    }
    return a;
}
void main() {
    uint lid = gl_LocalInvocationIndex;
    uint gid = gl_GlobalInvocationID.x;
    uint total = gl_NumWorkGroups.x * 256u;
    uint cnt = 0u; double s = 0.0, mn = 0.0, mx = 0.0;
    for (uint i = gid; i < pc.n; i += total) {
        double v = src.v[i];
        if (v == v) {
            if (cnt == 0u) { mn = v; mx = v; }
            else { mn = min(mn, v); mx = max(mx, v); }
            ++cnt; s += v;
        }
    }
    sd[lid] = PartD(cnt, s, mn, mx);
    barrier();
    for (uint d = 128u; d > 0u; d >>= 1) {
        if (lid < d) sd[lid] = combine(sd[lid], sd[lid + d]);
        barrier();
    }
    if (lid == 0u) parts.p[gl_WorkGroupID.x] = sd[0];
}
)GLSL";

const char* kReduceFinalF64 = R"GLSL(
#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
struct PartD { uint count; double sum; double mn; double mx; };
layout(set = 0, binding = 0) readonly buffer Parts { PartD p[]; } parts;
layout(set = 0, binding = 1) writeonly buffer Out { PartD p[]; } outp;
layout(push_constant) uniform PC { uint np; uint pad0; uint pad1; uint pad2; } pc;
shared PartD sd[256];
PartD combine(PartD a, PartD b) {
    uint ac = a.count, bc = b.count;
    a.count = ac + bc;
    a.sum += b.sum;
    if (bc > 0u) {
        a.mn = (ac > 0u) ? min(a.mn, b.mn) : b.mn;
        a.mx = (ac > 0u) ? max(a.mx, b.mx) : b.mx;
    }
    return a;
}
void main() {
    uint lid = gl_LocalInvocationIndex;
    uint cnt = 0u; double s = 0.0, mn = 0.0, mx = 0.0;
    for (uint i = lid; i < pc.np; i += 256u) {
        PartD p = parts.p[i];
        cnt += p.count; s += p.sum;
        if (p.count > 0u) {
            if (cnt == p.count) { mn = p.mn; mx = p.mx; }
            else { mn = min(mn, p.mn); mx = max(mx, p.mx); }
        }
    }
    sd[lid] = PartD(cnt, s, mn, mx);
    barrier();
    for (uint d = 128u; d > 0u; d >>= 1) {
        if (lid < d) sd[lid] = combine(sd[lid], sd[lid + d]);
        barrier();
    }
    if (lid == 0u) outp.p[0] = sd[0];
}
)GLSL";

// ── inclusive scan u32: 3 passes ──────────────────────────────────
const char* kScanBlocksU32 = R"GLSL(
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Src { uint v[]; } src;
layout(set = 0, binding = 1) writeonly buffer Dst { uint v[]; } dst;
layout(set = 0, binding = 2) writeonly buffer Sums { uint v[]; } sums;
layout(push_constant) uniform PC { uint n; uint p0; uint p1; uint p2; } pc;
shared uint sd[256];
void main() {
    uint lid = gl_LocalInvocationIndex;
    uint i = gl_GlobalInvocationID.x;
    uint v = (i < pc.n) ? src.v[i] : 0u;
    sd[lid] = v;
    barrier();
    for (uint d = 1u; d < 256u; d <<= 1) {
        uint t = (lid >= d) ? sd[lid - d] : 0u;
        barrier();
        sd[lid] += t;
        barrier();
    }
    if (i < pc.n) dst.v[i] = sd[lid];
    if (lid == 255u) sums.v[gl_WorkGroupID.x] = sd[255];
}
)GLSL";

// mask variant: counts nonzero as 1
const char* kScanBlocksMaskU32 = R"GLSL(
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Src { uint v[]; } src;
layout(set = 0, binding = 1) writeonly buffer Dst { uint v[]; } dst;
layout(set = 0, binding = 2) writeonly buffer Sums { uint v[]; } sums;
layout(push_constant) uniform PC { uint n; uint p0; uint p1; uint p2; } pc;
shared uint sd[256];
void main() {
    uint lid = gl_LocalInvocationIndex;
    uint i = gl_GlobalInvocationID.x;
    uint v = (i < pc.n && src.v[i] != 0u) ? 1u : 0u;
    sd[lid] = v;
    barrier();
    for (uint d = 1u; d < 256u; d <<= 1) {
        uint t = (lid >= d) ? sd[lid - d] : 0u;
        barrier();
        sd[lid] += t;
        barrier();
    }
    if (i < pc.n) dst.v[i] = sd[lid];
    if (lid == 255u) sums.v[gl_WorkGroupID.x] = sd[255];
}
)GLSL";

const char* kScanOffsetsU32 = R"GLSL(
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Sums { uint v[]; } sums;
layout(set = 0, binding = 1) writeonly buffer Offs { uint v[]; } offs;
layout(set = 0, binding = 2) writeonly buffer Tot { uint v[]; } tot;
layout(push_constant) uniform PC { uint numBlocks; uint p0; uint p1; uint p2; } pc;
shared uint sd[256];
shared uint run;
void main() {
    uint lid = gl_LocalInvocationIndex;
    if (lid == 0u) run = 0u;
    barrier();
    uint nchunks = (pc.numBlocks + 255u) / 256u;
    for (uint c = 0u; c < nchunks; ++c) {
        uint b = c * 256u + lid;
        uint v = (b < pc.numBlocks) ? sums.v[b] : 0u;
        sd[lid] = v;
        barrier();
        for (uint d = 1u; d < 256u; d <<= 1) {
            uint t = (lid >= d) ? sd[lid - d] : 0u;
            barrier();
            sd[lid] += t;
            barrier();
        }
        if (b < pc.numBlocks) offs.v[b] = run + sd[lid] - v;
        barrier();
        if (lid == 0u) run += sd[255];
        barrier();
    }
    if (lid == 0u) tot.v[0] = run;
}
)GLSL";

const char* kScanApplyU32 = R"GLSL(
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer Dst { uint v[]; } dst;
layout(set = 0, binding = 1) readonly buffer Offs { uint v[]; } offs;
layout(push_constant) uniform PC { uint n; uint p0; uint p1; uint p2; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.n) dst.v[i] += offs.v[i >> 8];
}
)GLSL";

// ── inclusive scan f64 ────────────────────────────────────────────
const char* kScanBlocksF64 = R"GLSL(
#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Src { double v[]; } src;
layout(set = 0, binding = 1) writeonly buffer Dst { double v[]; } dst;
layout(set = 0, binding = 2) writeonly buffer Sums { double v[]; } sums;
layout(push_constant) uniform PC { uint n; uint p0; uint p1; uint p2; } pc;
shared double sd[256];
void main() {
    uint lid = gl_LocalInvocationIndex;
    uint i = gl_GlobalInvocationID.x;
    double v = (i < pc.n) ? src.v[i] : 0.0;
    sd[lid] = v;
    barrier();
    for (uint d = 1u; d < 256u; d <<= 1) {
        double t = (lid >= d) ? sd[lid - d] : 0.0;
        barrier();
        sd[lid] += t;
        barrier();
    }
    if (i < pc.n) dst.v[i] = sd[lid];
    if (lid == 255u) sums.v[gl_WorkGroupID.x] = sd[255];
}
)GLSL";

const char* kScanOffsetsF64 = R"GLSL(
#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Sums { double v[]; } sums;
layout(set = 0, binding = 1) writeonly buffer Offs { double v[]; } offs;
layout(set = 0, binding = 2) writeonly buffer Tot { double v[]; } tot;
layout(push_constant) uniform PC { uint numBlocks; uint p0; uint p1; uint p2; } pc;
shared double sd[256];
shared double run;
void main() {
    uint lid = gl_LocalInvocationIndex;
    if (lid == 0u) run = 0.0;
    barrier();
    uint nchunks = (pc.numBlocks + 255u) / 256u;
    for (uint c = 0u; c < nchunks; ++c) {
        uint b = c * 256u + lid;
        double v = (b < pc.numBlocks) ? sums.v[b] : 0.0;
        sd[lid] = v;
        barrier();
        for (uint d = 1u; d < 256u; d <<= 1) {
            double t = (lid >= d) ? sd[lid - d] : 0.0;
            barrier();
            sd[lid] += t;
            barrier();
        }
        if (b < pc.numBlocks) offs.v[b] = run + sd[lid] - v;
        barrier();
        if (lid == 0u) run += sd[255];
        barrier();
    }
    if (lid == 0u) tot.v[0] = run;
}
)GLSL";

const char* kScanApplyF64 = R"GLSL(
#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer Dst { double v[]; } dst;
layout(set = 0, binding = 1) readonly buffer Offs { double v[]; } offs;
layout(push_constant) uniform PC { uint n; uint p0; uint p1; uint p2; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.n) dst.v[i] += offs.v[i >> 8];
}
)GLSL";

// ── compact offsets (u32 mask) ────────────────────────────────────
const char* kCompactOffsets = R"GLSL(
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Mask { uint v[]; } mask;
layout(set = 0, binding = 1) readonly buffer Scanned { uint v[]; } scanned;
layout(set = 0, binding = 2) readonly buffer BlockExcl { uint v[]; } bexcl;
layout(set = 0, binding = 3) readonly buffer Totals { uint v[]; } totals;
layout(set = 0, binding = 4) writeonly buffer Offsets { uint v[]; } offs;
layout(push_constant) uniform PC { uint n; uint p0; uint p1; uint p2; } pc;
void main() {
    uint g = gl_GlobalInvocationID.x;
    if (g > pc.n) return;
    if (g == pc.n) { offs.v[g] = totals.v[0]; return; }
    uint own = (mask.v[g] != 0u) ? 1u : 0u;
    offs.v[g] = bexcl.v[g >> 8] + scanned.v[g] - own;
}
)GLSL";

const char* kCompactApplyF64 = R"GLSL(
#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Mask { uint v[]; } mask;
layout(set = 0, binding = 1) readonly buffer Offsets { uint v[]; } offs;
layout(set = 0, binding = 2) readonly buffer Src { double v[]; } src;
layout(set = 0, binding = 3) writeonly buffer Dst { double v[]; } dst;
layout(push_constant) uniform PC { uint n; uint p0; uint p1; uint p2; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.n && mask.v[i] != 0u) dst.v[offs.v[i]] = src.v[i];
}
)GLSL";

// ── searchsorted / nearest (f64) ──────────────────────────────────
const char* kSearchSortedF64 = R"GLSL(
#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Xs { double v[]; } xs;
layout(set = 0, binding = 1) readonly buffer Qs { double v[]; } qs;
layout(set = 0, binding = 2) writeonly buffer Out { int v[]; } outp;
layout(push_constant) uniform PC { uint n; uint m; uint side; uint pad; } pc;
void main() {
    uint g = gl_GlobalInvocationID.x;
    if (g >= pc.m) return;
    double q = qs.v[g];
    uint lo = 0u, hi = pc.n;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        double x = xs.v[mid];
        bool take = (pc.side == 0u) ? (x >= q) : (x > q);
        if (take) hi = mid; else lo = mid + 1u;
    }
    outp.v[g] = int(lo);
}
)GLSL";

const char* kNearestF64 = R"GLSL(
#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Xs { double v[]; } xs;
layout(set = 0, binding = 1) readonly buffer Qs { double v[]; } qs;
layout(set = 0, binding = 2) writeonly buffer Out { int v[]; } outp;
layout(push_constant) uniform PC { uint n; uint m; uint side; uint pad; } pc;
void main() {
    uint g = gl_GlobalInvocationID.x;
    if (g >= pc.m) return;
    if (pc.n == 0u) { outp.v[g] = -1; return; }
    double q = qs.v[g];
    uint lo = 0u, hi = pc.n;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if (xs.v[mid] >= q) hi = mid; else lo = mid + 1u;
    }
    int best = -1;
    double bestD = 0.0;
    for (int k = -1; k <= 0; ++k) {
        int c = int(lo) + k;
        if (c < 0 || c >= int(pc.n)) continue;
        double d = abs(xs.v[uint(c)] - q);
        if (best < 0 || d < bestD ||
            (d == bestD && (c & 1) == 0 && (best & 1) != 0)) {
            best = c; bestD = d;
        }
    }
    outp.v[g] = best;
}
)GLSL";

// ── radix sort (f64 keys -> order-preserving uvec2, u32 payloads) ──
const char* kRadixHist = R"GLSL(
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Keys { uvec2 v[]; } keys;
layout(set = 0, binding = 1) writeonly buffer Hist { uint v[]; } hist;
layout(push_constant) uniform PC { uint n; uint pass; uint p0; uint p1; } pc;
shared uint sh[256];
void main() {
    uint lid = gl_LocalInvocationIndex;
    uint wid = gl_WorkGroupID.x;
    uint base = wid * 2048u;
    sh[lid] = 0u;
    barrier();
    for (uint k = 0u; k < 8u; ++k) {
        uint i = base + lid + k * 256u;
        if (i >= pc.n) continue;
        uvec2 key = keys.v[i];
        uint word = (pc.pass < 4u) ? key.x : key.y;
        uint d = (word >> ((pc.pass & 3u) * 8u)) & 255u;
        atomicAdd(sh[d], 1u);
    }
    barrier();
    uint nb = (pc.n + 2047u) / 2048u;
    hist.v[lid * nb + wid] = sh[lid];
}
)GLSL";

const char* kRadixScatter = R"GLSL(
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Keys { uvec2 v[]; } keys;
layout(set = 0, binding = 1) readonly buffer Vals { uint v[]; } vals;
layout(set = 0, binding = 2) writeonly buffer DstKeys { uvec2 v[]; } dk;
layout(set = 0, binding = 3) writeonly buffer DstVals { uint v[]; } dv;
layout(set = 0, binding = 4) readonly buffer Offs { uint v[]; } offs;
layout(set = 0, binding = 5) readonly buffer Hist { uint v[]; } hist;
layout(push_constant) uniform PC { uint n; uint pass; uint p0; uint p1; } pc;
shared uint rc[2048];
shared uint rk[256];
void main() {
    uint lid = gl_LocalInvocationIndex;
    uint wid = gl_WorkGroupID.x;
    uint base = wid * 2048u;
    for (uint t = 0u; t < 8u; ++t) rc[lid + t * 256u] = 0u;
    barrier();
    for (uint k = 0u; k < 8u; ++k) {
        uint i = base + lid + k * 256u;
        if (i < pc.n) {
            uvec2 key = keys.v[i];
            uint word = (pc.pass < 4u) ? key.x : key.y;
            uint d = (word >> ((pc.pass & 3u) * 8u)) & 255u;
            atomicAdd(rc[k * 256u + d], 1u);
        }
    }
    barrier();
    for (uint k = 0u; k < 8u; ++k) {
        uint i = base + lid + k * 256u;
        uint d = 0xFFFFFFFFu;
        uvec2 key = uvec2(0u);
        if (i < pc.n) {
            key = keys.v[i];
            uint word = (pc.pass < 4u) ? key.x : key.y;
            d = (word >> ((pc.pass & 3u) * 8u)) & 255u;
        }
        rk[lid] = d;
        barrier();
        uint rank = 0u;
        for (uint q = 0u; q < lid; ++q)
            rank += (rk[q] == d) ? 1u : 0u;
        if (d != 0xFFFFFFFFu) {
            uint rowsBefore = 0u;
            for (uint c = 0u; c < k; ++c)
                rowsBefore += rc[c * 256u + d];
            uint nb = (pc.n + 2047u) / 2048u;
            uint pos = offs.v[d * nb + wid] - hist.v[d * nb + wid]
                     + rowsBefore + rank;
            dk.v[pos] = key;
            dv.v[pos] = vals.v[i];
        }
        barrier();
    }
}
)GLSL";

const char* kF64ToOrder = R"GLSL(
#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Src { double v[]; } src;
layout(set = 0, binding = 1) writeonly buffer Dst { uvec2 v[]; } dst;
layout(push_constant) uniform PC { uint n; uint p0; uint p1; uint p2; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.n) return;
    uvec2 b = unpackDouble2x32(src.v[i]);
    if ((b.y >> 31) != 0u) { b.x = ~b.x; b.y = ~b.y; }
    else                    { b.y ^= 0x80000000u; }
    dst.v[i] = b;
}
)GLSL";

const char* kOrderToF64 = R"GLSL(
#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Src { uvec2 v[]; } src;
layout(set = 0, binding = 1) writeonly buffer Dst { double v[]; } dst;
layout(push_constant) uniform PC { uint n; uint p0; uint p1; uint p2; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.n) return;
    uvec2 b = src.v[i];
    if ((b.y >> 31) != 0u) { b.y ^= 0x80000000u; }
    else                    { b.x = ~b.x; b.y = ~b.y; }
    dst.v[i] = packDouble2x32(b);
}
)GLSL";

// ── keep-last dedup on sorted keys ─────────────────────────────────
const char* kDedupRunFlags = R"GLSL(
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer Keys { double v[]; } keys;
layout(set = 0, binding = 1) writeonly buffer Flags { uint v[]; } flags;
layout(push_constant) uniform PC { uint n; uint p0; uint p1; uint p2; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.n) return;
    flags.v[i] = (i == 0u || keys.v[i] != keys.v[i - 1u]) ? 1u : 0u;
}
)GLSL";

const char* kDedupClear = R"GLSL(
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) writeonly buffer V { uint v[]; } v;
layout(push_constant) uniform PC { uint n; uint p0; uint p1; uint p2; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.n) v.v[i] = 0u;
}
)GLSL";

const char* kDedupArgmax = R"GLSL(
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer RunIds { uint v[]; } runIds;
layout(set = 0, binding = 1) readonly buffer Vals { uint v[]; } vals;
layout(set = 0, binding = 2) buffer MaxPay { uint v[]; } maxPay;
layout(push_constant) uniform PC { uint n; uint p0; uint p1; uint p2; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.n) return;
    atomicMax(maxPay.v[runIds.v[i] - 1u], vals.v[i]);
}
)GLSL";

const char* kDedupKeep = R"GLSL(
#version 450
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer RunIds { uint v[]; } runIds;
layout(set = 0, binding = 1) readonly buffer Vals { uint v[]; } vals;
layout(set = 0, binding = 2) readonly buffer MaxPay { uint v[]; } maxPay;
layout(set = 0, binding = 3) writeonly buffer Keep { uint v[]; } keep;
layout(push_constant) uniform PC { uint n; uint p0; uint p1; uint p2; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.n) return;
    keep.v[i] = (vals.v[i] == maxPay.v[runIds.v[i] - 1u]) ? 1u : 0u;
}
)GLSL";

// ── batched LM fit ────────────────────────────────────────────────
// fp64 soft-float transcendentals + model registry + LM kernel.
// Concatenated at dispatch time with an fp64 header (see kLmFitGLSL).
const char* kLmModel = R"GLSL(
#ifndef VP_LM_MODEL_GLSL
#define VP_LM_MODEL_GLSL
double vpPow2i(int k) {
    if (k > 1023) return 1.7976931348623157e308 * 2.0;
    if (k < -1022) return 0.0;
    return packDouble2x32(uvec2(0u, uint(k + 1023) << 20));
}
double vpExp(double x) {
    if (x > 709.7) return 1.7976931348623157e308 * 2.0;
    if (x < -745.0) return 0.0;
    double kf = floor(x * 1.4426950408889634 + 0.5);
    int k = int(kf);
    double r = x - kf * 6.93147180369123816490e-01
                 - kf * 1.90821492927058770002e-10;
    double p = 1.0/6227020800.0;
    p = p * r + 1.0/479001600.0;
    p = p * r + 1.0/39916800.0;
    p = p * r + 1.0/3628800.0;
    p = p * r + 1.0/362880.0;
    p = p * r + 1.0/40320.0;
    p = p * r + 1.0/5040.0;
    p = p * r + 1.0/720.0;
    p = p * r + 1.0/120.0;
    p = p * r + 1.0/24.0;
    p = p * r + 1.0/6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    return vpPow2i(k) * p;
}
double vpLn(double x) {
    if (x <= 0.0) return -1e300;
    uvec2 b = unpackDouble2x32(x);
    int E = int((b.y >> 20) & 0x7FFu) - 1023;
    double m = x * vpPow2i(-E);
    if (m > 1.4142135623730951) { m *= 0.5; ++E; }
    double z = (m - 1.0) / (m + 1.0);
    double z2 = z * z;
    double s = 1.0/25.0;
    s = s * z2 + 1.0/23.0;
    s = s * z2 + 1.0/21.0;
    s = s * z2 + 1.0/19.0;
    s = s * z2 + 1.0/17.0;
    s = s * z2 + 1.0/15.0;
    s = s * z2 + 1.0/13.0;
    s = s * z2 + 1.0/11.0;
    s = s * z2 + 1.0/9.0;
    s = s * z2 + 1.0/7.0;
    s = s * z2 + 1.0/5.0;
    s = s * z2 + 1.0/3.0;
    s = s * z2 + 1.0;
    return 2.0 * z * s + double(E) * 0.693147180559945309417232121458;
}
double vpPow(double u, double v) {
    return vpExp(v * vpLn(u));
}
double vpSin(double x) {
    double kf = floor(x * 0.159154943091895335768883763373 + 0.5);
    double r = x - kf * 6.283185307179586476925286766559
                 - kf * 2.449293598294706414467621884883e-16;
    if (r > 3.14159265358979323846) r -= 6.28318530717958647693;
    else if (r < -3.14159265358979323846) r += 6.28318530717958647693;
    double z = r * r;
    double s = -1.339679773897220393551991199093e-34;
    s = s * z + 1.147074559772972471385169797868e-31;
    s = s * z - 9.183689863795364886423628562544e-29;
    s = s * z + 6.446950284384473396194853597488e-26;
    s = s * z - 3.868170170630683608542727389515e-23;
    s = s * z + 1.957294106339126123497216992844e-20;
    s = s * z - 8.220635246624329717703487897859e-18;
    s = s * z + 2.811457254345520763198945583010e-15;
    s = s * z - 7.647163731819816475901131985788e-13;
    s = s * z + 1.605904383682161459939237717015e-10;
    s = s * z - 2.505210838544171877505210838544e-8;
    s = s * z + 2.755731922398589065255731922399e-6;
    s = s * z - 1.984126984126984126984126984127e-4;
    s = s * z + 8.333333333333333217685101241e-3;
    s = s * z - 0.166666666666666657414808128124;
    s = s * z + 1.0;
    return r * s;
}
double vpLmShape(double t, double T, double tau, double beta) {
    tau = max(tau, 1e-9);
    beta = max(beta, 1e-9);
    double end = vpExp(-vpPow(T / tau, beta));
    return (vpExp(-vpPow(t / tau, beta)) - end) / (1.0 - end + 1e-12);
}
double vpLmBiexp(double t, double T, double tf, double tg) {
    tf = max(tf, 1e-9);
    double ts = tf + max(tg, 1e-9);
    double tr = vpExp(-t / tf) - vpExp(-t / ts);
    double tre = vpExp(-T / tf) - vpExp(-T / ts);
    return tr - (t / max(T, 1e-9)) * tre;
}
double vpLmRing(double t, double T, double tr) {
    tr = max(tr, 1e-9);
    return vpExp(-t / tr) * vpSin(6.283185307179586 * t / max(T, 1e-9));
}
uint vpLmPcount(uint m) {
    if (m == 0u || m == 7u) return 2u;
    if (m == 3u) return 3u;
    if (m == 1u || m == 4u) return 5u;
    if (m == 2u || m == 5u || m == 6u) return 4u;
    return 0u;
}
double vpLmPredict(uint m, double t, double T, double y0, double yend,
                   double p0, double p1, double p2, double p3, double p4) {
    if (m <= 2u) {
        double base = yend + (y0 - yend) * vpLmShape(t, T, p0, p1);
        if (m == 1u) return base + p2 * vpLmBiexp(t, T, p3, p4);
        if (m == 2u) return base + p2 * vpLmRing(t, T, p3);
        return base;
    }
    if (m == 3u) return p0 + p1 * vpExp(-t / max(p2, 1e-12));
    if (m == 4u) return p0 + p1 * vpExp(-t / max(p2, 1e-12))
                      + p3 * vpExp(-t / max(p4, 1e-12));
    if (m == 5u) {
        double tau = max(p2, 1e-12);
        double beta = max(p3, 1e-12);
        return p0 + p1 * (1.0 - vpExp(-vpPow(max(t, 0.0) / tau, beta)));
    }
    if (m == 6u) {
        double s = (t - p2) / max(p3, 1e-12);
        return p0 + p1 * vpExp(-0.5 * s * s);
    }
    if (m == 7u) return p0 + p1 * t;
    return 0.0 / 0.0;
}
#endif
)GLSL";

const char* kLmFitKernel = R"GLSL(
layout(local_size_x = 64) in;
layout(set = 0, binding = 0) readonly buffer XS { double v[]; } xs;
layout(set = 0, binding = 1) readonly buffer YS { double v[]; } ys;
layout(set = 0, binding = 2) readonly buffer WS { double v[]; } ws;
layout(set = 0, binding = 3) readonly buffer PtOff { uint v[]; } ptOff;
layout(set = 0, binding = 4) readonly buffer Model { uint v[]; } model;
layout(set = 0, binding = 5) readonly buffer P0 { double v[]; } p0;
layout(set = 0, binding = 6) readonly buffer LO { double v[]; } lo;
layout(set = 0, binding = 7) readonly buffer HI { double v[]; } hi;
layout(set = 0, binding = 8) writeonly buffer Params { double v[]; } params;
layout(set = 0, binding = 9) writeonly buffer Costs { double v[]; } costs;
layout(push_constant) uniform PC { uint nc; uint maxIter; uint pad0; uint pad1; } pc;

shared double part[64 * 21];
shared double sred[21];
shared double sp[5], slo[5], shi[5], spt[5];
shared double slam, scost, sptcost;
shared uint sactive, sniter;

int tri(uint j, uint k) {
    if (j > k) { uint t = j; j = k; k = t; }
    return int(j * 5u - (j * (j - 1u)) / 2u + (k - j));
}

void main() {
    uint c = gl_WorkGroupID.x;
    uint tid = gl_LocalInvocationIndex;
    uint pstart = ptOff.v[c];
    uint pend = ptOff.v[c + 1u];
    uint np = pend - pstart;
    uint mc = model.v[c];
    uint P = uint(vpLmPcount(mc));
    double T = xs.v[pend - 1u];
    double y0 = ys.v[pstart];
    double yend = ys.v[pend - 1u];

    if (tid == 0u) {
        for (uint j = 0u; j < 5u; ++j) {
            sp[j]  = p0.v[c * 5u + j];
            slo[j] = lo.v[c * 5u + j];
            shi[j] = hi.v[c * 5u + j];
        }
        slam = 1e-3;
        scost = 1e300;
        sptcost = 1e300;
        sactive = 1u;
        sniter = 0u;
    }
    barrier();

    for (uint it = 0u; it < pc.maxIter && sactive != 0u; ++it) {
        double acc[21];
        for (uint j = 0u; j < 21u; ++j) acc[j] = 0.0;
        double lp[5];
        for (uint j = 0u; j < 5u; ++j) lp[j] = sp[j];
        for (uint i = pstart + tid; i < pend; i += 64u) {
            double t = xs.v[i];
            double w = ws.v[i];
            double sw = sqrt(w);
            double f0 = vpLmPredict(mc, t, T, y0, yend,
                                    sp[0], sp[1], sp[2], sp[3], sp[4]);
            double r = sw * (f0 - ys.v[i]);
            acc[20] += r * r;
            double Jv[5];
            for (uint j = 0u; j < P; ++j) {
                double h = 1e-5 * max(abs(sp[j]), 1e-2);
                lp[j] = sp[j] + h;
                double fp = vpLmPredict(mc, t, T, y0, yend,
                                        lp[0], lp[1], lp[2], lp[3], lp[4]);
                lp[j] = sp[j] - h;
                double fm = vpLmPredict(mc, t, T, y0, yend,
                                        lp[0], lp[1], lp[2], lp[3], lp[4]);
                lp[j] = sp[j];
                Jv[j] = sw * (fp - fm) / (2.0 * h);
            }
            for (uint j = 0u; j < P; ++j)
                for (uint k = j; k < P; ++k)
                    acc[tri(j, k)] += Jv[j] * Jv[k];
            for (uint j = 0u; j < P; ++j) acc[15 + j] += Jv[j] * r;
        }
        for (uint j = 0u; j < 21u; ++j) part[tid * 21u + j] = acc[j];
        barrier();
        if (tid < 21u) {
            double s = 0.0;
            for (uint t2 = 0u; t2 < 64u; ++t2) s += part[t2 * 21u + tid];
            sred[tid] = s;
        }
        barrier();

        if (tid == 0u) {
            double L[25];
            double delta[5];
            bool solved = false;
            for (uint attempt = 0u; attempt < 6u && !solved; ++attempt) {
                for (uint j = 0u; j < 5u; ++j)
                    for (uint k = 0u; k < 5u; ++k) L[j * 5u + k] = 0.0;
                for (uint j = 0u; j < 5u; ++j)
                    for (uint k = j; k < 5u; ++k) {
                        double a = (j < P && k < P) ? sred[tri(j, k)] : 0.0;
                        if (j == k) {
                            a = (j < P) ? a : 1.0;
                            double d = (j < P) ? max(a, 1e-12) : 1.0;
                            a += slam * d;
                        }
                        L[j * 5u + k] = a;
                        L[k * 5u + j] = a;
                    }
                bool okc = true;
                for (uint i = 0u; i < 5u && okc; ++i) {
                    for (uint j = 0u; j <= i; ++j) {
                        double s = L[i * 5u + j];
                        for (uint k = 0u; k < j; ++k)
                            s -= L[i * 5u + k] * L[j * 5u + k];
                        if (i == j) {
                            if (!(s > 0.0)) { okc = false; break; }
                            L[i * 5u + i] = sqrt(s);
                        } else {
                            L[i * 5u + j] = s / L[j * 5u + j];
                        }
                    }
                }
                if (!okc) { slam *= 10.0; continue; }
                double y[5];
                for (uint i = 0u; i < 5u; ++i) {
                    double s = -(i < P ? sred[15u + i] : 0.0);
                    for (uint k = 0u; k < i; ++k) s -= L[i * 5u + k] * y[k];
                    y[i] = s / L[i * 5u + i];
                }
                for (uint ii = 0u; ii < 5u; ++ii) {
                    uint i = 4u - ii;
                    double s = y[i];
                    for (uint k = i + 1u; k < 5u; ++k)
                        s -= L[k * 5u + i] * delta[k];
                    delta[i] = s / L[i * 5u + i];
                }
                solved = true;
            }
            if (!solved) { slam *= 10.0; for (uint j=0u;j<5u;++j) delta[j]=0.0; }
            for (uint j = 0u; j < 5u; ++j)
                spt[j] = min(max(sp[j] + delta[j], slo[j]), shi[j]);
            scost = (sred[20] == sred[20]) ? sred[20] : 1e300;
        }
        barrier();

        double cacc = 0.0;
        for (uint i = pstart + tid; i < pend; i += 64u) {
            double f = vpLmPredict(mc, xs.v[i], T, y0, yend,
                                   spt[0], spt[1], spt[2], spt[3], spt[4]);
            double r = ws.v[i] > 0.0 ? sqrt(ws.v[i]) * (f - ys.v[i]) : 0.0;
            cacc += r * r;
        }
        part[tid * 21u] = cacc;
        barrier();
        if (tid == 0u) {
            double s = 0.0;
            for (uint t2 = 0u; t2 < 64u; ++t2) s += part[t2 * 21u];
            sptcost = s;
        }
        barrier();

        if (tid == 0u) {
            ++sniter;
            if (sptcost < scost) {
                for (uint j = 0u; j < 5u; ++j) sp[j] = spt[j];
                slam = max(slam * 0.3, 1e-9);
                scost = sptcost;
            } else {
                slam = min(slam * 5.0, 1e12);
                if (slam >= 1e12) sactive = 0u;
            }
            if (sniter >= pc.maxIter) sactive = 0u;
        }
        barrier();
    }

    if (tid == 0u) {
        for (uint j = 0u; j < 5u; ++j) params.v[c * 5u + j] = sp[j];
        costs.v[c] = scost;
    }
}
)GLSL";

const std::string kLmFitGLSL =
    std::string("#version 450\n"
                "#extension GL_ARB_gpu_shader_fp64 : require\n") +
    kLmModel + kLmFitKernel;

// ── bucketStatsF64 (fp64 SSBO atomics) ─────────────────────────────
const char* kBucketInit = R"GLSL(
#version 450
#extension GL_ARB_gpu_shader_fp64 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) buffer ST { double v[]; } stats;
layout(push_constant) uniform PC { uint m; uint p0; uint p1; uint p2; } pc;
void main() {
    uint b = gl_GlobalInvocationID.x;
    if (b >= pc.m) return;
    double pinf = unpackDouble2x32(uvec2(0u, 0x7FF00000u));
    double ninf = unpackDouble2x32(uvec2(0u, 0xFFF00000u));
    stats.v[b * 4u]     = 0.0;
    stats.v[b * 4u + 1u] = 0.0;
    stats.v[b * 4u + 2u] = pinf;
    stats.v[b * 4u + 3u] = ninf;
}
)GLSL";

const char* kBucketAccum = R"GLSL(
#version 450
#extension GL_ARB_gpu_shader_fp64 : require
#extension GL_EXT_shader_atomic_float : require
#extension GL_EXT_shader_atomic_float2 : require
layout(local_size_x = 256) in;
layout(set = 0, binding = 0) readonly buffer XS { double v[]; } xs;
layout(set = 0, binding = 1) readonly buffer VS { double v[]; } vs;
layout(set = 0, binding = 2) readonly buffer ED { double v[]; } edges;
layout(set = 0, binding = 3) buffer ST { double v[]; } stats;
layout(push_constant) uniform PC { uint n; uint m; uint p0; uint p1; } pc;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pc.n) return;
    double x = xs.v[i];
    double v = vs.v[i];
    if (x != x || v != v) return;
    if (x < edges.v[0] || x >= edges.v[pc.m]) return;
    uint a = 0u, b = pc.m + 1u;
    while (b - a > 1u) {
        uint mid = (a + b) >> 1u;
        if (edges.v[mid] <= x) a = mid; else b = mid;
    }
    if (a >= pc.m) return;
    uint o = a * 4u;
    atomicAdd(stats.v[o],       1.0);
    atomicAdd(stats.v[o + 1u],  v);
    atomicMin(stats.v[o + 2u],  v);
    atomicMax(stats.v[o + 3u],  v);
}
)GLSL";

// ─────────────────────────────────────────────────────────────────
// CPU references (parity targets; also the bench baseline)
// ─────────────────────────────────────────────────────────────────

constexpr double kInf = std::numeric_limits<double>::infinity();

std::vector<float> cpuMedian5(const std::vector<float>& in) {
    const uint32_t n = uint32_t(in.size());
    auto ref = [&](int i) -> uint32_t {
        if (n <= 1) return 0;
        int period = int(2 * n - 2);
        int r = i % period;
        if (r < 0) r += period;
        if (r >= int(n)) r = period - r;
        return uint32_t(r);
    };
    std::vector<float> out(n);
    for (uint32_t g = 0; g < n; ++g) {
        float v[5];
        uint32_t nn = 0;
        for (int k = 0; k < 5; ++k) {
            float x = in[ref(int(g) + k - 2)];
            if (std::isnan(x)) { ++nn; x = std::numeric_limits<float>::infinity(); }
            v[k] = x;
        }
        if (nn >= 3) { out[g] = std::numeric_limits<float>::quiet_NaN(); continue; }
        float best = std::numeric_limits<float>::infinity();
        for (int a = 0; a < 5; ++a) {
            uint32_t less = 0, greater = 0;
            for (int b = 0; b < 5; ++b) {
                if (v[b] < v[a]) ++less;
                else if (v[b] > v[a]) ++greater;
            }
            if (less <= 2 && greater <= 2 && v[a] < best) best = v[a];
        }
        out[g] = best;
    }
    return out;
}

std::vector<float> cpuRange(const std::vector<float>& in, float lo,
                            float hi, uint32_t mode) {
    std::vector<float> out(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        float v = in[i];
        if (std::isnan(v)) { out[i] = v; continue; }
        out[i] = mode == 0 ? ((v < lo || v > hi)
                   ? std::numeric_limits<float>::quiet_NaN() : v)
                             : std::clamp(v, lo, hi);
    }
    return out;
}

struct Red { double count = 0, sum = 0, mn = 0, mx = 0; };

template <typename T>
Red cpuReduce(std::span<const T> in) {
    Red r;
    bool first = true;
    for (T v : in) {
        if (std::isnan(double(v))) continue;
        double d = double(v);
        if (first) { r.mn = r.mx = d; first = false; }
        else { r.mn = std::min(r.mn, d); r.mx = std::max(r.mx, d); }
        ++r.count;
        r.sum += d;
    }
    if (r.count == 0) { r.mn = kInf; r.mx = -kInf; }
    return r;
}

template <typename T>
std::vector<T> cpuScan(std::span<const T> in) {
    std::vector<T> out(in.size());
    T acc = T(0);
    for (size_t i = 0; i < in.size(); ++i) { acc += in[i]; out[i] = acc; }
    return out;
}

std::vector<uint32_t> cpuScanMask(std::span<const uint32_t> in) {
    std::vector<uint32_t> out(in.size());
    uint32_t acc = 0;
    for (size_t i = 0; i < in.size(); ++i) {
        acc += in[i] != 0 ? 1u : 0u;
        out[i] = acc;
    }
    return out;
}

// compact: returns {offsets(n+1), kept}
std::pair<std::vector<uint32_t>, uint32_t>
cpuCompactOffsets(std::span<const uint32_t> mask) {
    std::vector<uint32_t> offs(mask.size() + 1);
    uint32_t acc = 0;
    for (size_t i = 0; i < mask.size(); ++i) {
        offs[i] = acc;
        acc += mask[i] != 0 ? 1u : 0u;
    }
    offs[mask.size()] = acc;
    return {offs, acc};
}

std::vector<double> cpuCompactApply(std::span<const double> src,
                                    std::span<const uint32_t> mask,
                                    std::span<const uint32_t> offs) {
    std::vector<double> out(offs.back());
    for (size_t i = 0; i < mask.size(); ++i)
        if (mask[i]) out[offs[i]] = src[i];
    return out;
}

std::vector<int32_t> cpuSearchSorted(std::span<const double> xs,
                                     std::span<const double> qs,
                                     uint32_t side) {
    std::vector<int32_t> out(qs.size());
    for (size_t q = 0; q < qs.size(); ++q) {
        uint32_t lo = 0, hi = uint32_t(xs.size());
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            bool take = side == 0 ? xs[mid] >= qs[q] : xs[mid] > qs[q];
            if (take) hi = mid; else lo = mid + 1;
        }
        out[q] = int32_t(lo);
    }
    return out;
}

std::vector<int32_t> cpuNearest(std::span<const double> xs,
                                std::span<const double> qs) {
    std::vector<int32_t> out(qs.size(), -1);
    if (xs.empty()) return out;
    for (size_t q = 0; q < qs.size(); ++q) {
        uint32_t lo = 0, hi = uint32_t(xs.size());
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (xs[mid] >= qs[q]) hi = mid; else lo = mid + 1;
        }
        int best = -1;
        double bestD = 0;
        for (int k = -1; k <= 0; ++k) {
            int c = int(lo) + k;
            if (c < 0 || c >= int(xs.size())) continue;
            double d = std::fabs(xs[c] - qs[q]);
            if (best < 0 || d < bestD ||
                (d == bestD && (c & 1) == 0 && (best & 1) != 0)) {
                best = c; bestD = d;
            }
        }
        out[q] = best;
    }
    return out;
}

// stable sort of (key,payload) by key ascending, NaN last — matches
// radixSortF64's order-preserving transform (-0.0 < +0.0, NaN by sign)
void cpuSortPairs(std::vector<double>& keys, std::vector<uint32_t>& pay) {
    std::vector<uint32_t> idx(keys.size());
    std::iota(idx.begin(), idx.end(), 0);
    auto keyLess = [&](uint32_t a, uint32_t b) {
        double x = keys[a], y = keys[b];
        bool nx = std::isnan(x), ny = std::isnan(y);
        if (nx || ny) {
            if (nx != ny) return nx ? (std::signbit(x) ? true : false)
                                    : (std::signbit(y) ? false : true);
            // both NaN: order by sign bit (-NaN first)
            return std::signbit(x) && !std::signbit(y);
        }
        if (x == y) return std::signbit(x) && !std::signbit(y); // -0 < +0
        return x < y;
    };
    std::stable_sort(idx.begin(), idx.end(), keyLess);
    std::vector<double> k2(keys.size());
    std::vector<uint32_t> p2(keys.size());
    for (size_t i = 0; i < idx.size(); ++i) {
        k2[i] = keys[idx[i]];
        p2[i] = pay[idx[i]];
    }
    keys = std::move(k2);
    pay = std::move(p2);
}

std::vector<uint32_t> cpuDedupKeepLast(std::span<const double> keys,
                                       std::span<const uint32_t> pay) {
    // within each equal-key run keep the max payload; NaN keys never
    // group (each NaN is its own run)
    std::vector<uint32_t> keep(keys.size(), 0);
    size_t i = 0;
    auto sameKey = [](double a, double b) {
        return !(std::isnan(a) || std::isnan(b)) && a == b;
    };
    while (i < keys.size()) {
        size_t j = i + 1;
        while (j < keys.size() && sameKey(keys[j], keys[i])) ++j;
        // payloads are distinct row indices; keep the max in the run
        uint32_t arg = uint32_t(i);
        for (size_t k = i; k < j; ++k)
            if (pay[k] > pay[arg]) arg = uint32_t(k);
        keep[arg] = 1;
        i = j;
    }
    return keep;
}

// ── CPU LM fit (port of VolcanoPlot cpu::lmFit) ────────────────────

double lmShape(double t, double T, double tau, double beta) {
    tau = std::max(tau, 1e-9);
    beta = std::max(beta, 1e-9);
    double end = std::exp(-std::pow(T / tau, beta));
    return (std::exp(-std::pow(t / tau, beta)) - end) / (1.0 - end + 1e-12);
}
double lmBiexp(double t, double T, double tf, double tg) {
    tf = std::max(tf, 1e-9);
    double ts = tf + std::max(tg, 1e-9);
    double tr = std::exp(-t / tf) - std::exp(-t / ts);
    double tre = std::exp(-T / tf) - std::exp(-T / ts);
    return tr - (t / std::max(T, 1e-9)) * tre;
}
double lmRing(double t, double T, double tr) {
    tr = std::max(tr, 1e-9);
    return std::exp(-t / tr) *
           std::sin(6.283185307179586 * t / std::max(T, 1e-9));
}
uint32_t lmPcount(uint32_t m) {
    switch (m) {
        case 0: case 7: return 2;
        case 3:        return 3;
        case 1: case 4: return 5;
        case 2: case 5: case 6: return 4;
        default:       return 0;
    }
}
double lmPredict(uint32_t m, double t, double T, double y0, double yend,
                 const double* p) {
    if (m <= 2) {
        double base = yend + (y0 - yend) * lmShape(t, T, p[0], p[1]);
        if (m == 1) return base + p[2] * lmBiexp(t, T, p[3], p[4]);
        if (m == 2) return base + p[2] * lmRing(t, T, p[3]);
        return base;
    }
    if (m == 3) return p[0] + p[1] * std::exp(-t / std::max(p[2], 1e-12));
    if (m == 4) return p[0] + p[1] * std::exp(-t / std::max(p[2], 1e-12))
                      + p[3] * std::exp(-t / std::max(p[4], 1e-12));
    if (m == 5) {
        double tau = std::max(p[2], 1e-12);
        double beta = std::max(p[3], 1e-12);
        return p[0] + p[1] * (1.0 - std::exp(
            -std::pow(std::max(t, 0.0) / tau, beta)));
    }
    if (m == 6) {
        double s = (t - p[2]) / std::max(p[3], 1e-12);
        return p[0] + p[1] * std::exp(-0.5 * s * s);
    }
    if (m == 7) return p[0] + p[1] * t;
    return std::numeric_limits<double>::quiet_NaN();
}

bool lmSolve(std::array<std::array<double, 5>, 5>& A,
             const std::array<double, 5>& g, double lambda,
             uint32_t P, std::array<double, 5>& delta) {
    double L[5][5]{};
    for (uint32_t i = 0; i < 5; ++i)
        for (uint32_t j = 0; j <= i; ++j) {
            double a = (i < P && j < P) ? A[i][j]
                       : (i == j && i >= P ? 1.0 : 0.0);
            if (i == j) {
                double d = (i < P) ? std::max(a, 1e-12) : 1.0;
                a += lambda * d;
            }
            L[i][j] = a;
        }
    for (uint32_t i = 0; i < 5; ++i)
        for (uint32_t j = 0; j < i; ++j)
            L[j][i] = L[i][j];
    for (uint32_t i = 0; i < 5; ++i) {
        for (uint32_t j = 0; j <= i; ++j) {
            double s = L[i][j];
            for (uint32_t k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
            if (i == j) {
                if (!(s > 0)) return false;
                L[i][i] = std::sqrt(s);
            } else {
                L[i][j] = s / L[j][j];
            }
        }
    }
    double y[5];
    for (uint32_t i = 0; i < 5; ++i) {
        double s = -(i < P ? g[i] : 0.0);
        for (uint32_t k = 0; k < i; ++k) s -= L[i][k] * y[k];
        y[i] = s / L[i][i];
    }
    for (int i = 4; i >= 0; --i) {
        double s = y[i];
        for (uint32_t k = uint32_t(i) + 1; k < 5; ++k)
            s -= L[k][i] * delta[k];
        delta[i] = s / L[i][i];
    }
    return true;
}

struct LmData {
    std::vector<double> xs, ys, ws, p0, lo, hi, params;
    std::vector<uint32_t> ptOff, model;
    std::vector<double> cost;
    uint32_t nc = 0, maxIter = 40;
};

void cpuLmFit(const LmData& in, std::span<double> paramsOut,
              std::span<double> costOut) {
    for (uint32_t c = 0; c < in.nc; ++c) {
        const uint32_t b = in.ptOff[c], e = in.ptOff[c + 1];
        const uint32_t m = in.model[c];
        const uint32_t P = lmPcount(m);
        const double T = in.xs[e - 1];
        const double y0 = in.ys[b], yend = in.ys[e - 1];
        std::array<double, 5> p{}, lo{}, hi{}, pt{};
        for (uint32_t j = 0; j < 5; ++j) {
            p[j] = in.p0[c * 5 + j];
            lo[j] = in.lo[c * 5 + j];
            hi[j] = in.hi[c * 5 + j];
        }
        double slam = 1e-3, cost = 1e300;
        for (uint32_t it = 0; it < in.maxIter; ++it) {
            std::array<std::array<double, 5>, 5> A{};
            std::array<double, 5> g{};
            for (uint32_t i = b; i < e; ++i) {
                double sw = std::sqrt(in.ws[i]);
                double f0 = lmPredict(m, in.xs[i], T, y0, yend, p.data());
                double r = sw * (f0 - in.ys[i]);
                double Jv[5];
                for (uint32_t j = 0; j < P; ++j) {
                    double h = 1e-5 * std::max(std::fabs(p[j]), 1e-2);
                    double pj = p[j];
                    p[j] = pj + h;
                    double fp = lmPredict(m, in.xs[i], T, y0, yend,
                                          p.data());
                    p[j] = pj - h;
                    double fm = lmPredict(m, in.xs[i], T, y0, yend,
                                          p.data());
                    p[j] = pj;
                    Jv[j] = sw * (fp - fm) / (2 * h);
                }
                for (uint32_t j = 0; j < P; ++j) {
                    g[j] += Jv[j] * r;
                    for (uint32_t k = j; k < P; ++k)
                        A[j][k] += Jv[j] * Jv[k];
                }
            }
            for (uint32_t j = 0; j < P; ++j)
                for (uint32_t k = 0; k < j; ++k) A[j][k] = A[k][j];
            std::array<double, 5> delta{};
            bool solved = false;
            for (uint32_t att = 0; att < 6 && !solved; ++att) {
                solved = lmSolve(A, g, slam, P, delta);
                if (!solved) slam *= 10;
            }
            if (!solved) { slam *= 10; delta.fill(0); }
            for (uint32_t j = 0; j < 5; ++j)
                pt[j] = std::min(std::max(p[j] + delta[j], lo[j]), hi[j]);
            double ct = 0;
            for (uint32_t i = b; i < e; ++i) {
                double f = lmPredict(m, in.xs[i], T, y0, yend, pt.data());
                double r = in.ws[i] > 0
                    ? std::sqrt(in.ws[i]) * (f - in.ys[i]) : 0.0;
                ct += r * r;
            }
            if (ct < cost && !std::isnan(ct)) {
                p = pt;
                slam = std::max(slam * 0.3, 1e-9);
                cost = ct;
            } else {
                slam = std::min(slam * 5, 1e12);
                if (slam >= 1e12) break;
            }
        }
        for (uint32_t j = 0; j < 5; ++j) paramsOut[c * 5 + j] = p[j];
        costOut[c] = cost;
    }
}

struct Bucket { double count, sum, mn, mx; };

std::vector<Bucket> cpuBucketStats(std::span<const double> xs,
                                   std::span<const double> vs,
                                   std::span<const double> edges) {
    const size_t m = edges.size() - 1;
    std::vector<Bucket> out(m);
    for (size_t b = 0; b < m; ++b) {
        out[b] = {0, 0, kInf, -kInf};
    }
    for (size_t i = 0; i < xs.size(); ++i) {
        double x = xs[i], v = vs[i];
        if (std::isnan(x) || std::isnan(v)) continue;
        if (x < edges.front() || x >= edges.back()) continue;
        auto it = std::upper_bound(edges.begin(), edges.end(), x);
        size_t b = size_t(it - edges.begin()) - 1;
        if (b >= m) continue;
        ++out[b].count;
        out[b].sum += v;
        out[b].mn = std::min(out[b].mn, v);
        out[b].mx = std::max(out[b].mx, v);
    }
    return out;
}

// ─────────────────────────────────────────────────────────────────
// GPU harness
// ─────────────────────────────────────────────────────────────────

struct Buf {
    vkmini::Vk::Buffer b;
    template <typename T> T* as() { return static_cast<T*>(b.mapped); }
    template <typename T> const T* as() const {
        return static_cast<const T*>(b.mapped);
    }
};

struct Gpu {
    vkmini::Vk vk;
    vk::DescriptorSetLayout dsl;
    vk::DescriptorPool dpool;
    vk::PipelineLayout pl;
    Buf dummy;
    std::unordered_map<std::string, vk::UniquePipeline> pipes;
    bool fp64 = false;
    bool fp64Atomics = false;

    static constexpr uint32_t kMaxBindings = 12;

    Buf buf(size_t bytes) {
        Buf o;
        o.b = vk.createBuffer(
            bytes, vk::BufferUsageFlagBits::eStorageBuffer |
                       vk::BufferUsageFlagBits::eTransferSrc |
                       vk::BufferUsageFlagBits::eTransferDst,
            vk::MemoryPropertyFlagBits::eHostVisible |
                vk::MemoryPropertyFlagBits::eHostCoherent,
            true);
        return o;
    }

    template <typename T>
    Buf bufFor(size_t n) { return buf(n * sizeof(T)); }

    template <typename T>
    Buf upload(std::span<const T> data) {
        Buf b = bufFor<T>(data.size());
        std::memcpy(b.b.mapped, data.data(), data.size() * sizeof(T));
        return b;
    }

    void init() {
        vk.createInstance({});
        // prefer a discrete GPU (fp64 throughput matters for lmFit);
        // fall back to whatever enumerates first.
        auto devs = vk.instance->enumeratePhysicalDevices();
        if (devs.empty()) throw std::runtime_error("no Vulkan device");
        vk.phys = devs.front();
        for (auto d : devs) {
            if (d.getProperties().deviceType ==
                vk::PhysicalDeviceType::eDiscreteGpu) {
                vk.phys = d;
                break;
            }
        }
        printf("device: %s\n",
               vk.phys.getProperties().deviceName.data());

        fp64 = vk.phys.getFeatures().shaderFloat64;

        // fp64 SSBO atomics via VK_EXT_shader_atomic_float{,2}
        const auto exts = vk.phys.enumerateDeviceExtensionProperties();
        auto hasExt = [&](const char* name) {
            for (const auto& e : exts)
                if (std::string(e.extensionName) == name) return true;
            return false;
        };
        bool hasF1 = hasExt(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
        bool hasF2 = hasExt(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME);
        vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT af1{};
        vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT af2{};
        if (hasF1) {
            vk::PhysicalDeviceFeatures2 fq{};
            fq.setPNext(&af1);
            if (hasF2) af1.setPNext(&af2);
            vk.phys.getFeatures2(&fq);
            fp64Atomics = hasF1 && hasF2 &&
                          af1.shaderBufferFloat64Atomics &&
                          af1.shaderBufferFloat64AtomicAdd &&
                          af2.shaderBufferFloat64AtomicMinMax;
        }

        std::vector<const char*> devExts;
        vk::PhysicalDeviceFeatures feat{};
        feat.setShaderFloat64(fp64);
        void* pNextFeat = &feat;
        // Feature structs must only be chained when their device
        // extension is enabled (same rule as VolcanoPlot Backend.cpp).
        vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT eaf1{};
        vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT eaf2{};
        if (fp64Atomics) {
            eaf1.setShaderBufferFloat64Atomics(true)
                .setShaderBufferFloat64AtomicAdd(true);
            eaf2.setShaderBufferFloat64AtomicMinMax(true);
            eaf1.setPNext(&eaf2);
            eaf2.setPNext(&feat);
            pNextFeat = &eaf1;
            devExts.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_EXTENSION_NAME);
            devExts.push_back(VK_EXT_SHADER_ATOMIC_FLOAT_2_EXTENSION_NAME);
        }
        vk.createDevice(devExts, pNextFeat);

        vk::DescriptorSetLayoutBinding lb{};
        lb.setDescriptorType(vk::DescriptorType::eStorageBuffer)
            .setDescriptorCount(1)
            .setStageFlags(vk::ShaderStageFlagBits::eCompute);
        std::vector<vk::DescriptorSetLayoutBinding> lbs(kMaxBindings, lb);
        for (uint32_t i = 0; i < kMaxBindings; ++i)
            lbs[i].setBinding(i);
        vk::DescriptorSetLayoutCreateInfo dsi{};
        dsi.setBindings(lbs);
        dsl = vk.device->createDescriptorSetLayout(dsi);

        vk::DescriptorPoolSize ps{vk::DescriptorType::eStorageBuffer,
                                  kMaxBindings * 8192};
        vk::DescriptorPoolCreateInfo dpi{};
        dpi.setMaxSets(8192).setPoolSizes(ps);
        dpool = vk.device->createDescriptorPool(dpi);

        vk::PushConstantRange pcr{};
        pcr.setStageFlags(vk::ShaderStageFlagBits::eCompute)
            .setOffset(0).setSize(32);
        vk::PipelineLayoutCreateInfo pli{};
        pli.setSetLayouts(dsl).setPushConstantRanges(pcr);
        pl = vk.device->createPipelineLayout(pli);

        dummy = buf(256);
    }

    struct Dispatch {
        const char* glsl;
        std::vector<Buf*> bufs;
        std::vector<uint8_t> pc;
        uint32_t groups;
    };

    // Pipelines are cached by GLSL source; references into the map
    // stay valid (unordered_map never invalidates elements).
    vk::UniquePipeline& pipeline(const char* glsl) {
        auto [it, inserted] = pipes.try_emplace(glsl);
        if (inserted) {
            auto mod = vk.shader(glsl, shaderc_compute_shader, "k.comp");
            vk::ComputePipelineCreateInfo ci{};
            ci.stage.setStage(vk::ShaderStageFlagBits::eCompute)
                .setModule(mod.get())
                .setPName("main");
            ci.setLayout(pl);
            auto res = vk.device->createComputePipelineUnique({}, ci);
            if (res.result != vk::Result::eSuccess)
                throw std::runtime_error("pipeline failed");
            it->second = std::move(res.value);
        }
        return it->second;
    }

    template <typename PC>
    Dispatch mk(const char* glsl, std::vector<Buf*> bufs, const PC& pc,
                uint32_t groups) {
        Dispatch d{glsl, std::move(bufs), {}, groups};
        const uint8_t* p = reinterpret_cast<const uint8_t*>(&pc);
        d.pc.assign(p, p + sizeof(PC));
        return d;
    }

    // Record all dispatches into ONE command buffer, submit, wait.
    void run(const std::vector<Dispatch>& ds) {
        vk.device->resetDescriptorPool(dpool, {});
        struct Prep {
            vk::UniquePipeline* pipe;
            vk::DescriptorSet set;
        };
        std::vector<Prep> prep;
        prep.reserve(ds.size());
        for (const auto& d : ds) {
            Prep p;
            p.pipe = &pipeline(d.glsl);
            vk::DescriptorSetAllocateInfo dai{};
            dai.setDescriptorPool(dpool).setSetLayouts(dsl);
            p.set = vk.device->allocateDescriptorSets(dai)[0];
            vk::WriteDescriptorSet wr[kMaxBindings]{};
            vk::DescriptorBufferInfo dbi[kMaxBindings]{};
            for (uint32_t i = 0; i < kMaxBindings; ++i) {
                Buf* b = (i < d.bufs.size()) ? d.bufs[i] : &dummy;
                dbi[i] = vk::DescriptorBufferInfo{
                    b->b.buf.get(), 0, VK_WHOLE_SIZE};
                wr[i].setDstSet(p.set)
                    .setDstBinding(i)
                    .setDescriptorType(vk::DescriptorType::eStorageBuffer)
                    .setBufferInfo(dbi[i]);
            }
            vk.device->updateDescriptorSets(
                std::span<const vk::WriteDescriptorSet>(wr), {});
            prep.push_back(std::move(p));
        }
        vk.oneTime([&](vk::CommandBuffer c) {
            for (size_t i = 0; i < ds.size(); ++i) {
                c.bindPipeline(vk::PipelineBindPoint::eCompute,
                               prep[i].pipe->get());
                c.bindDescriptorSets(vk::PipelineBindPoint::eCompute,
                                     pl, 0, prep[i].set, {});
                c.pushConstants(pl,
                                vk::ShaderStageFlagBits::eCompute, 0,
                                ds[i].pc.size(), ds[i].pc.data());
                c.dispatch(ds[i].groups, 1, 1);
                // dispatches in one cmd buffer are NOT implicitly
                // synchronized — fence shader writes before the next
                // dispatch reads them (matches VolcanoPlot's dispatch).
                if (i + 1 < ds.size()) {
                    vk::MemoryBarrier mb{};
                    mb.setSrcAccessMask(
                           vk::AccessFlagBits::eShaderWrite)
                      .setDstAccessMask(
                           vk::AccessFlagBits::eShaderRead |
                           vk::AccessFlagBits::eShaderWrite);
                    c.pipelineBarrier(
                        vk::PipelineStageFlagBits::eComputeShader,
                        vk::PipelineStageFlagBits::eComputeShader, {},
                        mb, {}, {});
                }
            }
        });
    }

    void run(std::initializer_list<Dispatch> ds) {
        run(std::vector<Dispatch>(ds.begin(), ds.end()));
    }
};

uint32_t groups1D(uint64_t n) {
    return uint32_t((n + 255) / 256);
}
uint32_t reduceGroups(uint32_t n) {
    uint64_t g = (uint64_t(n) + 256 * 8 - 1) / (256 * 8);
    return uint32_t(std::clamp<uint64_t>(g, 1, 1024));
}
uint32_t radixNb(uint32_t n) { return (n + 2047) / 2048; }

// ── GPU op wrappers ────────────────────────────────────────────────

void gpuMedian5(Gpu& g, Buf& src, Buf& dst, uint32_t n) {
    struct { uint32_t n; } pc{n};
    g.run({g.mk(kMedian5, {&src, &dst}, pc, groups1D(n))});
}

void gpuRange(Gpu& g, Buf& src, Buf& dst, uint32_t n, float lo, float hi,
              uint32_t mode) {
    struct { float lo, hi; uint32_t mode, n; } pc{lo, hi, mode, n};
    g.run({g.mk(kRange, {&src, &dst}, pc, groups1D(n))});
}

Red gpuReduceF32(Gpu& g, Buf& src, uint32_t n) {
    const uint32_t nw = reduceGroups(n);
    // PartF32 = {u32 count; f32 sum,mn,mx} = 16B
    Buf parts = g.buf(nw * 16);
    Buf res = g.buf(16);
    struct { uint32_t n, np, mode, pad; } pcb{n, 0, 0, 0};
    struct { uint32_t np, p0, p1, p2; } pcf{nw, 0, 0, 0};
    g.run({g.mk(kReduceF32, {&src, &parts}, pcb, nw),
           g.mk(kReduceFinalF32, {&parts, &res}, pcf, 1)});
    struct PartF32 { uint32_t count; float sum, mn, mx; };
    auto* p = res.as<PartF32>();
    Red r{double(p->count), double(p->sum),
          p->count ? double(p->mn) : kInf,
          p->count ? double(p->mx) : -kInf};
    return r;
}

Red gpuReduceF64(Gpu& g, Buf& src, uint32_t n) {
    const uint32_t nw = reduceGroups(n);
    // PartD = {u32 count; u32 pad; f64 sum,mn,mx} = 32B
    Buf parts = g.buf(nw * 32);
    Buf res = g.buf(32);
    struct { uint32_t n, np, mode, pad; } pcb{n, 0, 0, 0};
    struct { uint32_t np, p0, p1, p2; } pcf{nw, 0, 0, 0};
    g.run({g.mk(kReduceF64, {&src, &parts}, pcb, nw),
           g.mk(kReduceFinalF64, {&parts, &res}, pcf, 1)});
    struct PartD { uint32_t count, pad; double sum, mn, mx; };
    auto* p = res.as<PartD>();
    return Red{double(p->count), p->sum,
               p->count ? p->mn : kInf,
               p->count ? p->mx : -kInf};
}

void gpuScanU32(Gpu& g, Buf& src, Buf& dst, uint32_t n) {
    const uint32_t nb = groups1D(n);
    Buf sums = g.buf(nb * 4), offs = g.buf(nb * 4), tot = g.buf(16);
    struct { uint32_t n, p0, p1, p2; } pc{n, 0, 0, 0};
    struct { uint32_t nb2, p0, p1, p2; } pc2{nb, 0, 0, 0};
    g.run({g.mk(kScanBlocksU32, {&src, &dst, &sums}, pc, nb),
           g.mk(kScanOffsetsU32, {&sums, &offs, &tot}, pc2, 1),
           g.mk(kScanApplyU32, {&dst, &offs}, pc, nb)});
}

void gpuScanF64(Gpu& g, Buf& src, Buf& dst, uint32_t n) {
    const uint32_t nb = groups1D(n);
    Buf sums = g.buf(nb * 8), offs = g.buf(nb * 8), tot = g.buf(16);
    struct { uint32_t n, p0, p1, p2; } pc{n, 0, 0, 0};
    struct { uint32_t nb2, p0, p1, p2; } pc2{nb, 0, 0, 0};
    g.run({g.mk(kScanBlocksF64, {&src, &dst, &sums}, pc, nb),
           g.mk(kScanOffsetsF64, {&sums, &offs, &tot}, pc2, 1),
           g.mk(kScanApplyF64, {&dst, &offs}, pc, nb)});
}

Buf gpuCompactOffsets(Gpu& g, Buf& mask, uint32_t n) {
    const uint32_t nb = groups1D(n);
    Buf offs = g.buf((size_t(n) + 1) * 4);
    Buf scanned = g.buf(n * 4), sums = g.buf(nb * 4);
    Buf bexcl = g.buf(nb * 4), tot = g.buf(16);
    struct { uint32_t n, p0, p1, p2; } pc{n, 0, 0, 0};
    struct { uint32_t nb2, p0, p1, p2; } pc2{nb, 0, 0, 0};
    g.run({g.mk(kScanBlocksMaskU32, {&mask, &scanned, &sums}, pc, nb),
           g.mk(kScanOffsetsU32, {&sums, &bexcl, &tot}, pc2, 1),
           g.mk(kCompactOffsets,
                {&mask, &scanned, &bexcl, &tot, &offs}, pc,
                groups1D(n + 1))});
    return offs;
}

void gpuCompactApplyF64(Gpu& g, Buf& src, Buf& dst, Buf& mask,
                        Buf& offs, uint32_t n) {
    struct { uint32_t n, p0, p1, p2; } pc{n, 0, 0, 0};
    g.run({g.mk(kCompactApplyF64,
                {&mask, &offs, &src, &dst}, pc, groups1D(n))});
}

Buf gpuSearch(Gpu& g, Buf& xs, uint32_t n, Buf& qs, uint32_t m,
              uint32_t side, const char* glsl) {
    Buf out = g.bufFor<int32_t>(m);
    struct { uint32_t n, m, side, pad; } pc{n, m, side, 0};
    g.run({g.mk(glsl, {&xs, &qs, &out}, pc, groups1D(m))});
    return out;
}

// f64 -> order-preserving uvec2, LSD radix 8x8-bit, back to f64.
// keys/payloads sorted in place.
void gpuRadixSortF64(Gpu& g, Buf& keys, Buf& payloads, uint32_t n) {
    const uint32_t nb = radixNb(n);
    const vk::DeviceSize hb = vk::DeviceSize(nb) * 256 * 4;
    Buf ku = g.buf(n * 8), kB = g.buf(n * 8), vB = g.buf(n * 4);
    Buf hist = g.buf(hb), offs = g.buf(hb);
    struct { uint32_t n, p0, p1, p2; } pc{n, 0, 0, 0};
    g.run({g.mk(kF64ToOrder, {&keys, &ku}, pc, groups1D(n))});
    Buf* sk = &ku;
    Buf* sv = &payloads;
    Buf* dk = &kB;
    Buf* dv = &vB;
    struct { uint32_t n, pass, p0, p1; } rp{n, 0, 0, 0};
    std::vector<Gpu::Dispatch> passes;
    // histograms for all 8 passes can't share `hist` — run pass by pass
    // but batch hist+scan+scatter per pass in one command buffer.
    for (uint32_t pass = 0; pass < 8; ++pass) {
        rp.pass = pass;
        // flat scan of hist[nb][256] -> offs (256-element blocks)
        const uint32_t sn = nb * 256;
        const uint32_t sg = groups1D(sn);
        Buf sums = g.buf(sg * 4);
        Buf boffs = g.buf(sg * 4);
        Buf tot = g.buf(16);
        struct { uint32_t n2, p0, p1, p2; } spc{sn, 0, 0, 0};
        struct { uint32_t nb2, p0, p1, p2; } spo{sg, 0, 0, 0};
        passes.clear();
        passes.push_back(g.mk(kRadixHist, {sk, &hist}, rp, nb));
        passes.push_back(g.mk(kScanBlocksU32, {&hist, &offs, &sums},
                              spc, sg));
        passes.push_back(g.mk(kScanOffsetsU32, {&sums, &boffs, &tot},
                              spo, 1));
        passes.push_back(g.mk(kScanApplyU32, {&offs, &boffs}, spc, sg));
        passes.push_back(g.mk(kRadixScatter,
                              {sk, sv, dk, dv, &offs, &hist}, rp, nb));
        g.run(passes);
        std::swap(sk, dk);
        std::swap(sv, dv);
    }
    g.run({g.mk(kOrderToF64, {sk, &keys}, pc, groups1D(n))});
}

Buf gpuDedupKeepLast(Gpu& g, Buf& keys, Buf& payloads, uint32_t n) {
    Buf keep = g.buf(n * 4), flags = g.buf(n * 4), runIds = g.buf(n * 4);
    Buf maxPay = g.buf(n * 4);
    struct { uint32_t n, p0, p1, p2; } pc{n, 0, 0, 0};
    // runIds = inclusive u32 scan of flags
    const uint32_t nb = groups1D(n);
    Buf sums = g.buf(nb * 4), offs = g.buf(nb * 4), tot = g.buf(16);
    struct { uint32_t n2, p0, p1, p2; } spc{n, 0, 0, 0};
    struct { uint32_t nb2, p0, p1, p2; } spo{nb, 0, 0, 0};
    g.run({g.mk(kDedupRunFlags, {&keys, &flags}, pc, groups1D(n)),
           g.mk(kScanBlocksU32, {&flags, &runIds, &sums}, spc, nb),
           g.mk(kScanOffsetsU32, {&sums, &offs, &tot}, spo, 1),
           g.mk(kScanApplyU32, {&runIds, &offs}, spc, nb),
           g.mk(kDedupClear, {&maxPay}, pc, groups1D(n)),
           g.mk(kDedupArgmax, {&runIds, &payloads, &maxPay}, pc,
                groups1D(n)),
           g.mk(kDedupKeep,
                {&runIds, &payloads, &maxPay, &keep}, pc,
                groups1D(n))});
    return keep;
}

struct LmOut { Buf params, cost; };

LmOut gpuLmFit(Gpu& g, Buf& xs, Buf& ys, Buf& ws, Buf& ptOff,
               Buf& model, Buf& p0, Buf& lo, Buf& hi,
               uint32_t nc, uint32_t maxIter) {
    LmOut o{g.buf(nc * 5 * 8), g.buf(nc * 8)};
    struct { uint32_t nc, maxIter, p0, p1; } pc{nc, maxIter, 0, 0};
    g.run({g.mk(kLmFitGLSL.c_str(),
                {&xs, &ys, &ws, &ptOff, &model, &p0, &lo, &hi,
                 &o.params, &o.cost},
                pc, nc)});
    return o;
}

// Requires g.fp64Atomics; caller checks.
Buf gpuBucketStats(Gpu& g, Buf& xs, Buf& vs, Buf& edges,
                   uint32_t n, uint32_t m) {
    Buf stats = g.buf(size_t(m) * 4 * 8);
    struct { uint32_t m, p0, p1, p2; } pi{m, 0, 0, 0};
    struct { uint32_t n, m, p0, p1; } pa{n, m, 0, 0};
    g.run({g.mk(kBucketInit, {&stats}, pi, groups1D(m)),
           g.mk(kBucketAccum, {&xs, &vs, &edges, &stats}, pa,
                groups1D(n))});
    return stats;
}

// ─────────────────────────────────────────────────────────────────
// Data generation (deterministic)
// ─────────────────────────────────────────────────────────────────

std::mt19937_64 rng(42);

double urand(double lo, double hi) {
    return lo + (hi - lo) * std::generate_canonical<double, 53>(rng);
}

// ── verify ────────────────────────────────────────────────────────

int fails = 0;

void check(bool ok, const char* name, const char* detail = "") {
    printf("%-14s %s %s\n", name, ok ? "PASS" : "FAIL", detail);
    if (!ok) ++fails;
}

void verify(Gpu& g) {
    const uint32_t n = 1u << 20;

    // median5 + rangeOp on f32
    {
        std::vector<float> in(n);
        for (uint32_t i = 0; i < n; ++i) {
            double v = std::sin(i * 0.001) * 100.0 + urand(-3, 3);
            if (i % 977 == 0) v = std::numeric_limits<double>::quiet_NaN();
            in[i] = float(v);
        }
        Buf src = g.upload(std::span<const float>(in)),
            dst = g.buf(n * 4);
        gpuMedian5(g, src, dst, n);
        auto cpu = cpuMedian5(in);
        bool ok = true;
        for (uint32_t i = 0; i < n; i += 4096) {
            float a = dst.as<float>()[i], b = cpu[i];
            if (std::isnan(a) != std::isnan(b) ||
                (!std::isnan(a) && std::fabs(a - b) > 1e-4f)) {
                ok = false;
                printf("  median5 mismatch @%u gpu=%g cpu=%g\n", i, a, b);
                break;
            }
        }
        check(ok, "median5");

        gpuRange(g, src, dst, n, -50.f, 50.f, 0);
        auto cr = cpuRange(in, -50.f, 50.f, 0);
        ok = true;
        for (uint32_t i = 0; i < n; i += 4096) {
            float a = dst.as<float>()[i], b = cr[i];
            if (std::isnan(a) != std::isnan(b) ||
                (!std::isnan(a) && a != b)) { ok = false; break; }
        }
        check(ok, "rangeOp-blank");
        gpuRange(g, src, dst, n, -50.f, 50.f, 1);
        auto cc = cpuRange(in, -50.f, 50.f, 1);
        ok = true;
        for (uint32_t i = 0; i < n; i += 4096) {
            float a = dst.as<float>()[i], b = cc[i];
            if (std::isnan(a) != std::isnan(b) ||
                (!std::isnan(a) && std::fabs(a - b) > 1e-5f)) {
                ok = false; break;
            }
        }
        check(ok, "rangeOp-clamp");
    }

    // reduce f32 + f64
    {
        std::vector<float> in(n);
        for (uint32_t i = 0; i < n; ++i)
            in[i] = (i % 991 == 0) ? std::numeric_limits<float>::quiet_NaN()
                                   : float(urand(-10, 10));
        Buf src = g.upload(std::span<const float>(in));
        Red gr = gpuReduceF32(g, src, n);
        Red cr = cpuReduce<float>(in);
        bool ok = gr.count == cr.count &&
                  std::fabs(gr.sum - cr.sum) < 1e-3 * std::fabs(cr.sum) &&
                  std::fabs(gr.mn - cr.mn) < 1e-4 &&
                  std::fabs(gr.mx - cr.mx) < 1e-4;
        char d[128];
        snprintf(d, sizeof d, "count=%g sum=%.6g", gr.count, gr.sum);
        check(ok, "reduce-f32", d);

        std::vector<double> in64(n);
        for (uint32_t i = 0; i < n; ++i)
            in64[i] = (i % 991 == 0) ? std::numeric_limits<double>::quiet_NaN()
                                     : urand(-10, 10);
        Buf src64 = g.upload(std::span<const double>(in64));
        Red g64 = gpuReduceF64(g, src64, n);
        Red c64 = cpuReduce<double>(in64);
        ok = g64.count == c64.count &&
             std::fabs(g64.sum - c64.sum) < 1e-9 * std::fabs(c64.sum) &&
             g64.mn == c64.mn && g64.mx == c64.mx;
        check(ok, "reduce-f64");
    }

    // scan u32 + f64
    {
        std::vector<uint32_t> in(n);
        for (uint32_t i = 0; i < n; ++i) in[i] = uint32_t(urand(0, 4));
        Buf src = g.upload(std::span<const uint32_t>(in)),
            dst = g.buf(n * 4);
        gpuScanU32(g, src, dst, n);
        auto cpu = cpuScan<uint32_t>(in);
        bool ok = true;
        for (uint32_t i = 0; i < n; i += 4096)
            if (dst.as<uint32_t>()[i] != cpu[i]) { ok = false; break; }
        check(ok, "scan-u32");

        std::vector<double> in64(n);
        for (uint32_t i = 0; i < n; ++i) in64[i] = urand(-1, 1);
        Buf src64 = g.upload(std::span<const double>(in64)),
            dst64 = g.buf(n * 8);
        gpuScanF64(g, src64, dst64, n);
        auto cpu64 = cpuScan<double>(in64);
        ok = true;
        for (uint32_t i = 0; i < n; i += 4096)
            if (std::fabs(dst64.as<double>()[i] - cpu64[i]) >
                1e-9 * std::max(1.0, std::fabs(cpu64[i]))) {
                ok = false; break;
            }
        check(ok, "scan-f64");
    }

    // compact (mask -> offsets -> apply, f64 column)
    {
        std::vector<uint32_t> mask(n);
        std::vector<double> col(n);
        for (uint32_t i = 0; i < n; ++i) {
            mask[i] = (i % 3 == 0) ? 1u : 0u;
            col[i] = double(i) * 0.5;
        }
        Buf bm = g.upload(std::span<const uint32_t>(mask)),
            bc = g.upload(std::span<const double>(col));
        Buf offs = gpuCompactOffsets(g, bm, n);
        auto [coffs, kept] = cpuCompactOffsets(mask);
        bool ok = offs.as<uint32_t>()[n] == kept;
        for (uint32_t i = 0; i <= n; i += 4099)
            if (offs.as<uint32_t>()[i] != coffs[i]) { ok = false; break; }
        Buf dst = g.buf(kept * 8 + 64);
        gpuCompactApplyF64(g, bc, dst, bm, offs, n);
        auto capply = cpuCompactApply(col, mask, coffs);
        for (uint32_t i = 0; i < kept; ++i)
            if (dst.as<double>()[i] != capply[i]) { ok = false; break; }
        char d[64];
        snprintf(d, sizeof d, "kept=%u/%u", kept, n);
        check(ok, "compact", d);
    }

    // searchsorted + nearest
    {
        const uint32_t nx = 1u << 21, m = 1u << 16;
        std::vector<double> xs(nx);
        for (uint32_t i = 0; i < nx; ++i) xs[i] = double(i) * 1.7;
        std::vector<double> qs(m);
        for (uint32_t i = 0; i < m; ++i) qs[i] = urand(0, nx * 1.7);
        Buf bxs = g.upload(std::span<const double>(xs)),
            bqs = g.upload(std::span<const double>(qs));
        for (uint32_t side = 0; side < 2; ++side) {
            Buf out = gpuSearch(g, bxs, nx, bqs, m, side, kSearchSortedF64);
            auto cpu = cpuSearchSorted(xs, qs, side);
            bool ok = true;
            for (uint32_t i = 0; i < m; i += 251)
                if (out.as<int32_t>()[i] != cpu[i]) { ok = false; break; }
            check(ok, side == 0 ? "search-left" : "search-right");
        }
        Buf out = gpuSearch(g, bxs, nx, bqs, m, 0, kNearestF64);
        auto cpu = cpuNearest(xs, qs);
        bool ok = true;
        for (uint32_t i = 0; i < m; i += 251)
            if (out.as<int32_t>()[i] != cpu[i]) { ok = false; break; }
        check(ok, "nearest");
    }

    // radix sort + dedup keep-last
    {
        const uint32_t ns = 1u << 20;
        std::vector<double> keys(ns);
        std::vector<uint32_t> pay(ns);
        std::iota(pay.begin(), pay.end(), 0);
        for (uint32_t i = 0; i < ns; ++i)
            keys[i] = urand(-1000, 1000); // many duplicates
        std::vector<double> ck = keys;
        std::vector<uint32_t> cp = pay;
        Buf bk = g.upload(std::span<const double>(keys)),
            bp = g.upload(std::span<const uint32_t>(pay));
        gpuRadixSortF64(g, bk, bp, ns);
        cpuSortPairs(ck, cp);
        bool ok = true;
        for (uint32_t i = 0; i < ns; i += 4099) {
            if (bk.as<double>()[i] != ck[i] ||
                bp.as<uint32_t>()[i] != cp[i]) {
                ok = false;
                printf("  sort mismatch @%u gpu=(%g,%u) cpu=(%g,%u)\n",
                       i, bk.as<double>()[i], bp.as<uint32_t>()[i],
                       ck[i], cp[i]);
                break;
            }
        }
        check(ok, "radix-sort");

        Buf keep = gpuDedupKeepLast(g, bk, bp, ns);
        auto ckeep = cpuDedupKeepLast(ck, cp);
        ok = true;
        uint32_t keptGpu = 0, keptCpu = 0;
        for (uint32_t i = 0; i < ns; ++i) {
            keptGpu += keep.as<uint32_t>()[i];
            keptCpu += ckeep[i];
            if ((keep.as<uint32_t>()[i] != 0) != (ckeep[i] != 0)) {
                ok = false; break;
            }
        }
        char d[64];
        snprintf(d, sizeof d, "kept=%u", keptGpu);
        check(ok && keptGpu == keptCpu, "dedup-keeplast", d);
    }

    // lmFit: mix of models on synthetic curves
    if (g.fp64) {
        const uint32_t nc = 256, npts = 96;
        LmData d;
        d.nc = nc;
        d.maxIter = 40;
        d.ptOff.push_back(0);
        // models: cycle 0..7; generate y from a "true" param set with
        // noise, p0 = truth perturbed, wide bounds.
        for (uint32_t c = 0; c < nc; ++c) {
            uint32_t m = c % 8;
            d.model.push_back(m);
            // true params (meaningful per model)
            double tp[5] = {};
            switch (m) {
                case 0: tp[0] = 3.0; tp[1] = 0.8; break;
                case 1: tp[0] = 3.0; tp[1] = 0.8; tp[2] = 0.4;
                        tp[3] = 0.5; tp[4] = 4.0; break;
                case 2: tp[0] = 3.0; tp[1] = 0.8; tp[2] = 0.4;
                        tp[3] = 8.0; break;
                case 3: tp[0] = 2.0; tp[1] = -1.5; tp[2] = 4.0; break;
                case 4: tp[0] = 1.0; tp[1] = 2.0; tp[2] = 2.0;
                        tp[3] = -1.0; tp[4] = 8.0; break;
                case 5: tp[0] = 0.5; tp[1] = 2.5; tp[2] = 5.0;
                        tp[3] = 1.2; break;
                case 6: tp[0] = 0.0; tp[1] = 3.0; tp[2] = 5.0;
                        tp[3] = 1.0; break;
                case 7: tp[0] = 1.0; tp[1] = 0.3; break;
            }
            std::vector<double> cx(npts);
            for (uint32_t i = 0; i < npts; ++i)
                cx[i] = double(i) / double(npts - 1) * 10.0;
            double T = cx.back();
            for (uint32_t i = 0; i < npts; ++i) {
                double t = cx[i];
                double y0 = urand(-1, 1), yend = urand(-1, 1);
                double f = lmPredict(m, t, T, y0, yend, tp);
                d.xs.push_back(t);
                d.ys.push_back(f + urand(-0.01, 0.01));
                d.ws.push_back(1.0);
            }
            d.ptOff.push_back(uint32_t(d.xs.size()));
            for (int j = 0; j < 5; ++j) {
                d.p0.push_back(tp[j] * 1.2 + 0.05);
                d.lo.push_back(-1e6);
                d.hi.push_back(1e6);
            }
        }
        d.params.resize(nc * 5);
        d.cost.resize(nc);
        cpuLmFit(d, d.params, d.cost);

        Buf bxs = g.upload(std::span<const double>(d.xs)),
            bys = g.upload(std::span<const double>(d.ys)),
            bws = g.upload(std::span<const double>(d.ws)),
            boff = g.upload(std::span<const uint32_t>(d.ptOff)),
            bm = g.upload(std::span<const uint32_t>(d.model)),
            bp0 = g.upload(std::span<const double>(d.p0)),
            blo = g.upload(std::span<const double>(d.lo)),
            bhi = g.upload(std::span<const double>(d.hi));
        LmOut o = gpuLmFit(g, bxs, bys, bws, boff, bm, bp0, blo, bhi,
                           nc, d.maxIter);
        bool ok = true;
        double maxRel = 0;
        int printed = 0;
        double modelRel[8] = {};
        for (uint32_t c = 0; c < nc; ++c) {
            double gc = o.cost.as<double>()[c];
            double cc = d.cost[c];
            double rel = std::fabs(gc - cc) /
                         std::max(1e-12, std::fabs(cc));
            maxRel = std::max(maxRel, rel);
            modelRel[d.model[c]] =
                std::max(modelRel[d.model[c]], rel);
            // Anchored models (0-2) are chaotic: fp64 soft-float
            // transcendentals differ from libm in the last ulps and
            // the LM iterates diverge to different local minima —
            // the GPU routinely finds a LOWER cost. Unanchored
            // models (3-7) agree to ~1e-11. So the hard failure is
            // GPU being much WORSE, not merely different.
            bool anchored = d.model[c] <= 2;
            double tol = anchored ? 0.30 : 0.01;
            bool worse = anchored ? (gc > cc * (1.0 + tol) + 1e-9)
                                  : (rel > tol);
            if (worse) {
                ok = false;
                if (printed++ < 5)
                    printf("  curve %u model %u gpuCost=%.6g cpuCost=%.6g\n",
                           c, d.model[c], gc, cc);
            }
            // Re-evaluate the GPU params on the CPU: the reported
            // cost must match the true SSR at those params (guards
            // against a kernel reporting fictitious low cost).
            {
                const uint32_t b = d.ptOff[c], e = d.ptOff[c + 1];
                const double T = d.xs[e - 1];
                const double y0 = d.ys[b], yend = d.ys[e - 1];
                double gp[5];
                for (int j = 0; j < 5; ++j)
                    gp[j] = o.params.as<double>()[c * 5 + j];
                double trueCost = 0;
                for (uint32_t i = b; i < e; ++i) {
                    double f = lmPredict(d.model[c], d.xs[i], T, y0,
                                         yend, gp);
                    double r = std::sqrt(d.ws[i]) * (f - d.ys[i]);
                    trueCost += r * r;
                }
                if (std::fabs(trueCost - gc) >
                    1e-6 * std::max(1.0, gc)) {
                    ok = false;
                    printf("  curve %u model %u reportedCost=%.6g "
                           "trueCost=%.6g\n",
                           c, d.model[c], gc, trueCost);
                }
            }
            // Param parity only meaningful for unanchored models.
            if (!anchored) {
                uint32_t P = lmPcount(d.model[c]);
                for (uint32_t j = 0; j < P && ok; ++j) {
                    double gp = o.params.as<double>()[c * 5 + j];
                    double cp = d.params[c * 5 + j];
                    double scale = std::max(1.0, std::fabs(cp));
                    if (std::fabs(gp - cp) / scale > 0.02) {
                        ok = false;
                        printf("  param mismatch curve %u model %u j%u "
                               "gpu=%.6g cpu=%.6g\n",
                               c, d.model[c], j, gp, cp);
                        break;
                    }
                }
            }
        }
        char det[160];
        snprintf(det, sizeof det,
                 "nc=%u maxRelCost=%.2e | per-model:", nc, maxRel);
        for (int m = 0; m < 8; ++m) {
            char t[24];
            snprintf(t, sizeof t, " m%d=%.1e", m, modelRel[m]);
            strncat(det, t, sizeof(det) - strlen(det) - 1);
        }
        check(ok, "lm-fit", det);
    } else {
        printf("%-14s SKIP (no shaderFloat64)\n", "lm-fit");
    }

    // bucketStats (needs fp64 atomics)
    {
        const uint32_t nb = 1u << 20, m = 64;
        std::vector<double> xs(nb), vs(nb), edges(m + 1);
        for (uint32_t i = 0; i < nb; ++i) {
            xs[i] = urand(-5, 5);
            vs[i] = (i % 733 == 0) ? std::numeric_limits<double>::quiet_NaN()
                                   : urand(-100, 100);
        }
        for (uint32_t i = 0; i <= m; ++i) edges[i] = -5.0 + 10.0 * i / m;
        auto cpu = cpuBucketStats(xs, vs, edges);
        if (g.fp64Atomics) {
            Buf bxs = g.upload(std::span<const double>(xs)),
                bvs = g.upload(std::span<const double>(vs)),
                be = g.upload(std::span<const double>(edges));
            Buf st = gpuBucketStats(g, bxs, bvs, be, nb, m);
            bool ok = true;
            for (uint32_t b = 0; b < m && ok; ++b) {
                const double* s = st.as<double>() + b * 4;
                const Bucket& c = cpu[b];
                if (s[0] != c.count || std::fabs(s[1] - c.sum) > 1e-6 ||
                    s[2] != c.mn || s[3] != c.mx) {
                    ok = false;
                    printf("  bucket %u gpu=(%g,%g,%g,%g) cpu=(%g,%g,%g,%g)\n",
                           b, s[0], s[1], s[2], s[3], c.count, c.sum,
                           c.mn, c.mx);
                }
            }
            check(ok, "bucketStats");
        } else {
            // CPU path still validates the semantics
            bool ok = cpu.size() == m && cpu[0].count > 0;
            printf("%-14s SKIP gpu (no fp64 atomics); cpu ref ok=%d\n",
                   "bucketStats", int(ok));
        }
    }
}

// ── bench ─────────────────────────────────────────────────────────

template <typename F>
double timeIt(int reps, F&& f) {
    // warmup
    f();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) f();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
}

void bench(Gpu& g) {
    printf("%-22s %12s %12s %8s\n", "op", "gpu(ms)", "cpu(ms)", "speedup");
    const uint32_t n = 4u << 20; // 4M elements

    // elementwise: median5 + range on f32
    {
        std::vector<float> in(n);
        for (uint32_t i = 0; i < n; ++i)
            in[i] = float(std::sin(i * 0.0007) * 50 + urand(-2, 2));
        Buf src = g.upload(std::span<const float>(in)),
            dst = g.buf(n * 4);
        double tg = timeIt(20, [&] { gpuMedian5(g, src, dst, n); });
        double tc = timeIt(3, [&] { cpuMedian5(in); });
        printf("%-22s %12.3f %12.3f %7.1fx\n", "median5-f32", tg, tc, tc / tg);

        tg = timeIt(50, [&] { gpuRange(g, src, dst, n, -40.f, 40.f, 0); });
        tc = timeIt(50, [&] {
            volatile float s = 0;
            auto r = cpuRange(in, -40.f, 40.f, 0);
            s += r[123];
        });
        printf("%-22s %12.3f %12.3f %7.1fx\n", "rangeOp-f32", tg, tc, tc / tg);
    }

    // reduce f64
    {
        std::vector<double> in(n);
        for (uint32_t i = 0; i < n; ++i) in[i] = urand(-10, 10);
        Buf src = g.upload(std::span<const double>(in));
        double tg = timeIt(50, [&] { gpuReduceF64(g, src, n); });
        volatile double sink = 0;
        double tc = timeIt(5, [&] {
            auto r = cpuReduce<double>(in);
            sink += r.sum + r.count;
        });
        printf("%-22s %12.3f %12.3f %7.1fx\n", "reduce-f64", tg, tc, tc / tg);
    }

    // scan f64
    {
        std::vector<double> in(n);
        for (uint32_t i = 0; i < n; ++i) in[i] = urand(-1, 1);
        Buf src2 = g.upload(std::span<const double>(in));
        Buf dst = g.buf(n * 8);
        // src2 stays constant: pass 1 writes the scan into dst.
        double tg = timeIt(20, [&] {
            gpuScanF64(g, src2, dst, n);
        });
        double tc = timeIt(3, [&] { cpuScan<double>(in); });
        printf("%-22s %12.3f %12.3f %7.1fx\n", "scan-f64", tg, tc, tc / tg);
    }

    // compact f64
    {
        const uint32_t nc = n;
        std::vector<uint32_t> mask(nc);
        std::vector<double> col(nc);
        for (uint32_t i = 0; i < nc; ++i) {
            mask[i] = (i % 5 != 0);
            col[i] = double(i);
        }
        Buf bm = g.upload(std::span<const uint32_t>(mask)),
            bc = g.upload(std::span<const double>(col));
        auto [coffs, kept] = cpuCompactOffsets(mask);
        Buf dst = g.buf(kept * 8 + 64);
        double tg = timeIt(20, [&] {
            Buf offs = gpuCompactOffsets(g, bm, nc);
            gpuCompactApplyF64(g, bc, dst, bm, offs, nc);
        });
        double tc = timeIt(3, [&] {
            auto o = cpuCompactOffsets(mask);
            cpuCompactApply(col, mask, o.first);
        });
        printf("%-22s %12.3f %12.3f %7.1fx\n", "compact-f64", tg, tc, tc / tg);
    }

    // searchsorted + nearest: 2M xs, 1M queries
    {
        const uint32_t nx = 2u << 20, m = 1u << 20;
        std::vector<double> xs(nx), qs(m);
        for (uint32_t i = 0; i < nx; ++i) xs[i] = double(i) * 0.37;
        for (uint32_t i = 0; i < m; ++i) qs[i] = urand(0, nx * 0.37);
        Buf bxs = g.upload(std::span<const double>(xs)),
            bqs = g.upload(std::span<const double>(qs));
        double tg = timeIt(20, [&] {
            gpuSearch(g, bxs, nx, bqs, m, 0, kSearchSortedF64);
        });
        double tc = timeIt(1, [&] { cpuSearchSorted(xs, qs, 0); });
        printf("%-22s %12.3f %12.3f %7.1fx\n", "searchsorted-f64",
               tg, tc, tc / tg);

        tg = timeIt(20, [&] {
            gpuSearch(g, bxs, nx, bqs, m, 0, kNearestF64);
        });
        tc = timeIt(1, [&] { cpuNearest(xs, qs); });
        printf("%-22s %12.3f %12.3f %7.1fx\n", "nearest-f64", tg, tc, tc / tg);
    }

    // radix sort at several sizes
    for (uint32_t ns : {uint32_t(1u << 20), uint32_t(4u << 20),
                        uint32_t(16u << 20)}) {
        std::vector<double> keys(ns);
        std::vector<uint32_t> pay(ns);
        for (uint32_t i = 0; i < ns; ++i) {
            keys[i] = urand(-1e6, 1e6);
            pay[i] = i;
        }
        Buf bk = g.upload(std::span<const double>(keys)),
            bp = g.upload(std::span<const uint32_t>(pay));
        // restore inputs each rep? keys get sorted in place — re-upload
        // is host memcpy into mapped mem, cheap relative to sort.
        double tg = timeIt(5, [&] {
            std::memcpy(bk.b.mapped, keys.data(), ns * 8);
            std::memcpy(bp.b.mapped, pay.data(), ns * 4);
            gpuRadixSortF64(g, bk, bp, ns);
        });
        std::vector<double> ck = keys;
        std::vector<uint32_t> cp = pay;
        double tc = timeIt(1, [&] { cpuSortPairs(ck, cp); });
        printf("%-22s %12.3f %12.3f %7.1fx  (n=%u)\n",
               "radix-sort-f64", tg, tc, tc / tg, ns);
    }

    // dedup keep-last on sorted 4M keys
    {
        const uint32_t ns = 4u << 20;
        std::vector<double> keys(ns);
        std::vector<uint32_t> pay(ns);
        for (uint32_t i = 0; i < ns; ++i) {
            keys[i] = double(i / 7); // ~7 duplicates per key
            pay[i] = i;
        }
        Buf bk = g.upload(std::span<const double>(keys)),
            bp = g.upload(std::span<const uint32_t>(pay));
        double tg = timeIt(10, [&] {
            gpuDedupKeepLast(g, bk, bp, ns);
        });
        std::vector<double> ck = keys;
        std::vector<uint32_t> cp = pay;
        double tc = timeIt(3, [&] { cpuDedupKeepLast(ck, cp); });
        printf("%-22s %12.3f %12.3f %7.1fx\n", "dedup-keeplast", tg, tc,
               tc / tg);
    }

    // lmFit: 2048 curves x 128 pts
    if (g.fp64) {
        const uint32_t nc = 2048, npts = 128;
        LmData d;
        d.nc = nc;
        d.maxIter = 40;
        d.ptOff.push_back(0);
        for (uint32_t c = 0; c < nc; ++c) {
            uint32_t m = c % 8;
            d.model.push_back(m);
            double tp[5] = {};
            switch (m) {
                case 0: tp[0] = 3.0; tp[1] = 0.8; break;
                case 1: tp[0] = 3.0; tp[1] = 0.8; tp[2] = 0.4;
                        tp[3] = 0.5; tp[4] = 4.0; break;
                case 2: tp[0] = 3.0; tp[1] = 0.8; tp[2] = 0.4;
                        tp[3] = 8.0; break;
                case 3: tp[0] = 2.0; tp[1] = -1.5; tp[2] = 4.0; break;
                case 4: tp[0] = 1.0; tp[1] = 2.0; tp[2] = 2.0;
                        tp[3] = -1.0; tp[4] = 8.0; break;
                case 5: tp[0] = 0.5; tp[1] = 2.5; tp[2] = 5.0;
                        tp[3] = 1.2; break;
                case 6: tp[0] = 0.0; tp[1] = 3.0; tp[2] = 5.0;
                        tp[3] = 1.0; break;
                case 7: tp[0] = 1.0; tp[1] = 0.3; break;
            }
            for (uint32_t i = 0; i < npts; ++i) {
                double t = double(i) / double(npts - 1) * 10.0;
                double T = 10.0;
                double y0 = 0.3, yend = -0.2;
                double f = lmPredict(m, t, T, y0, yend, tp);
                d.xs.push_back(t);
                d.ys.push_back(f + urand(-0.01, 0.01));
                d.ws.push_back(1.0);
            }
            d.ptOff.push_back(uint32_t(d.xs.size()));
            for (int j = 0; j < 5; ++j) {
                d.p0.push_back(tp[j] * 1.2 + 0.05);
                d.lo.push_back(-1e6);
                d.hi.push_back(1e6);
            }
        }
        d.params.resize(nc * 5);
        d.cost.resize(nc);
        Buf bxs = g.upload(std::span<const double>(d.xs)),
            bys = g.upload(std::span<const double>(d.ys)),
            bws = g.upload(std::span<const double>(d.ws)),
            boff = g.upload(std::span<const uint32_t>(d.ptOff)),
            bm = g.upload(std::span<const uint32_t>(d.model)),
            bp0 = g.upload(std::span<const double>(d.p0)),
            blo = g.upload(std::span<const double>(d.lo)),
            bhi = g.upload(std::span<const double>(d.hi));
        double tg = timeIt(10, [&] {
            gpuLmFit(g, bxs, bys, bws, boff, bm, bp0, blo, bhi, nc, 40);
        });
        double tc = timeIt(1, [&] {
            cpuLmFit(d, d.params, d.cost);
        });
        printf("%-22s %12.3f %12.3f %7.1fx  (nc=%u x %u pts)\n",
               "lm-fit", tg, tc, tc / tg, nc, npts);
    }

    // bucketStats (only with fp64 atomics)
    if (g.fp64Atomics) {
        const uint32_t nb = 4u << 20, m = 256;
        std::vector<double> xs(nb), vs(nb), edges(m + 1);
        for (uint32_t i = 0; i < nb; ++i) {
            xs[i] = urand(-5, 5);
            vs[i] = urand(-100, 100);
        }
        for (uint32_t i = 0; i <= m; ++i) edges[i] = -5.0 + 10.0 * i / m;
        Buf bxs = g.upload(std::span<const double>(xs)),
            bvs = g.upload(std::span<const double>(vs)),
            be = g.upload(std::span<const double>(edges));
        double tg = timeIt(20, [&] {
            gpuBucketStats(g, bxs, bvs, be, nb, m);
        });
        double tc = timeIt(3, [&] { cpuBucketStats(xs, vs, edges); });
        printf("%-22s %12.3f %12.3f %7.1fx\n", "bucketStats-f64", tg, tc,
               tc / tg);
    } else {
        printf("%-22s %12s %12s %8s\n", "bucketStats-f64", "n/a",
               "(no fp64 atomics)", "-");
    }
}

} // namespace

int main(int argc, char** argv) {
    bool doBench = argc > 1 && std::string(argv[1]) == "--bench";
    Gpu g;
    try {
        g.init();
    } catch (const std::exception& e) {
        printf("init failed: %s\n", e.what());
        return 1;
    }
    printf("shaderFloat64: %s\n", g.fp64 ? "yes" : "no");
    printf("fp64 SSBO atomics: %s\n", g.fp64Atomics ? "yes" : "no");
    if (doBench) {
        bench(g);
        return 0;
    }
    verify(g);
    if (fails == 0)
        printf("ALL OK\n");
    else
        printf("%d FAILURES\n", fails);
    return fails ? 1 : 0;
}
