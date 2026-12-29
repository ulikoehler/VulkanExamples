#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
# check.py — verify p86_nv12proc against a numpy reference of the same
# bilinear shift (pad semantics: out-of-frame texels contribute the pad
# value, NOT edge clamping). Integer shifts must be bit-exact;
# fractional shifts allow 1 LSB from fp32-vs-fp64 rounding order.
import os
import subprocess
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
r = subprocess.run(
    "g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc".split(),
    capture_output=True, text=True)
if r.returncode:
    print(r.stderr)
    sys.exit("BUILD FAILED")

W, H = 640, 480


def make_frame(seed=7):
    """Test frame: gradients + sharp shapes in Y, structured color in UV."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    Y = (xx * 255.0 / W * 0.3 + yy * 255.0 / H * 0.3)
    # bright rectangle with hard edges (tests sub-pixel ringing)
    Y[(yy > 100) & (yy < 300) & (xx > 150) & (xx < 450)] = 235
    # dark circle
    Y[(xx - 500) ** 2 + (yy - 380) ** 2 < 60 ** 2] = 30
    # fine checkerboard region (worst case for bilinear)
    cb = ((xx // 2 + yy // 2) % 2) * 200 + 28
    m = (xx > 40) & (xx < 140) & (yy > 320) & (yy < 440)
    Y[m] = cb[m]
    Y += rng.integers(0, 6, (H, W))  # light noise
    Y = np.clip(Y, 16, 235).astype(np.uint8)

    U = np.full((H // 2, W // 2), 128, dtype=np.float64)
    V = np.full((H // 2, W // 2), 128, dtype=np.float64)
    cy, cx = np.mgrid[0:H // 2, 0:W // 2]
    U[(cx - 120) ** 2 + (cy - 120) ** 2 < 80 ** 2] = 90   # blue-ish blotch
    V[(cx > 180) & (cx < 280) & (cy > 60) & (cy < 160)] = 210  # red rect
    U = U.astype(np.uint8)
    V = V.astype(np.uint8)

    frame = np.zeros(H * W * 3 // 2, dtype=np.uint8)
    frame[:H * W] = Y.ravel()
    uv = np.empty((H // 2, W), dtype=np.uint8)
    uv[:, 0::2] = U
    uv[:, 1::2] = V
    frame[H * W:] = uv.ravel()
    return frame


def bilinear_shift(arr, sx, sy, pad):
    """out(y,x) = arr(x - sx, y - sy) bilinear; OOB texels -> pad.
    arr is a 2D float64 array; returns float64 array."""
    h, w = arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    fx = xx - sx
    fy = yy - sy
    x0 = np.floor(fx)
    y0 = np.floor(fy)
    ax = fx - x0
    ay = fy - y0
    x0 = x0.astype(np.int64)
    y0 = y0.astype(np.int64)

    def texel(xs, ys):
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        v = np.full_like(arr, pad, dtype=np.float64)
        xi = np.clip(xs, 0, w - 1)
        yi = np.clip(ys, 0, h - 1)
        v[ok] = arr[yi[ok], xi[ok]]
        return v

    v00 = texel(x0, y0)
    v10 = texel(x0 + 1, y0)
    v01 = texel(x0, y0 + 1)
    v11 = texel(x0 + 1, y0 + 1)
    return (v00 * (1 - ax) + v10 * ax) * (1 - ay) + \
           (v01 * (1 - ax) + v11 * ax) * ay


def ref_shift(frame, sx, sy):
    """numpy reference mirroring the shader exactly (round half up)."""
    Y = frame[:H * W].reshape(H, W).astype(np.float64)
    uv = frame[H * W:].reshape(H // 2, W)
    U = uv[:, 0::2].astype(np.float64)
    V = uv[:, 1::2].astype(np.float64)

    Yo = bilinear_shift(Y, sx, sy, 16.0)
    Yo = np.floor(np.clip(Yo, 0, 255) + 0.5).astype(np.uint8)

    Uo = bilinear_shift(U, sx / 2, sy / 2, 128.0)
    Vo = bilinear_shift(V, sx / 2, sy / 2, 128.0)
    Uo = np.floor(np.clip(Uo, 0, 255) + 0.5).astype(np.uint8)
    Vo = np.floor(np.clip(Vo, 0, 255) + 0.5).astype(np.uint8)

    out = np.zeros_like(frame)
    out[:H * W] = Yo.ravel()
    uvo = np.empty((H // 2, W), dtype=np.uint8)
    uvo[:, 0::2] = Uo
    uvo[:, 1::2] = Vo
    out[H * W:] = uvo.ravel()
    return out


def split(frame):
    Y = frame[:H * W].reshape(H, W)
    uv = frame[H * W:].reshape(H // 2, W)
    return Y, uv[:, 0::2], uv[:, 1::2]


frame = make_frame()
open("in.nv12", "wb").write(frame.tobytes())

cases = [
    (3.0, -2.0, "integer shift"),
    (2.37, 1.64, "fractional +/+"),
    (-5.71, 3.29, "fractional -/+"),
    (0.5, 0.5, "exact half-pixel"),
    (40.8, -35.2, "large shift (padding)"),
    (0.0, 0.0, "identity"),
]

fails = 0
for sx, sy, label in cases:
    subprocess.run(["./app", str(W), str(H), "in.nv12", "out.nv12",
                    str(sx), str(sy)], check=True, capture_output=True)
    gpu = np.fromfile("out.nv12", dtype=np.uint8)
    ref = ref_shift(frame, sx, sy)
    diff = gpu.astype(np.int32) - ref.astype(np.int32)
    md = np.abs(diff).max()
    nz = (diff != 0).sum()
    is_int = (sx == int(sx)) and (sy == int(sy))
    # luma/chroma breakdown
    gY, gU, gV = split(gpu)
    rY, rU, rV = split(ref)
    dluma = np.abs(gY.astype(np.int32) - rY.astype(np.int32)).max()
    du = np.abs(gU.astype(np.int32) - rU.astype(np.int32)).max()
    dv = np.abs(gV.astype(np.int32) - rV.astype(np.int32)).max()
    status = "OK"
    if is_int and md != 0:
        status = "FAIL (integer shift must be exact)"
        fails += 1
    elif md > 1:
        status = "FAIL (>1 LSB)"
        fails += 1
    elif nz > gpu.size // 200:  # >0.5% off-by-one is suspicious
        status = f"FAIL ({nz} px differ)"
        fails += 1
    print(f"{label:28s} maxdiff={md} ndiff={nz:6d} "
          f"(luma {dluma} U {du} V {dv})  {status}")

# padding semantics spot check: large shift must produce exact pad rows
subprocess.run(["./app", str(W), str(H), "in.nv12", "out.nv12",
                "100.0", "0.0"], check=True, capture_output=True)
gpu = np.fromfile("out.nv12", dtype=np.uint8)
gY, gU, gV = split(gpu)
assert (gY[:, :99] == 16).all(), "left pad columns must be video black 16"
assert (gU[:, :49] == 128).all() and (gV[:, :49] == 128).all(), \
    "chroma pad must be neutral 128"
print("padding: luma=16, chroma=128 exact               OK")

if fails:
    sys.exit(f"{fails} case(s) FAILED")
print("OK: NV12 sub-pixel shift verified against numpy reference")
