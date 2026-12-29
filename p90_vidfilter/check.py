#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
# check.py — stream a synthetic video through the filter using ffmpeg
# pipes exactly like in production, then verify per frame: correct NV12
# size, GPU-resident counter burn-in incrementing, and pixel content
# matching a numpy reference of the shift.
import os
import subprocess
import sys

import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))
r = subprocess.run(
    "g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc -lpthread".split(),
    capture_output=True, text=True)
if r.returncode:
    print(r.stderr)
    sys.exit("BUILD FAILED")

W, H = 320, 240
NFRAMES = 30
SX, SY = 3.25, -1.75
FSZ = W * H * 3 // 2

# generate test video with ffmpeg (testsrc2, 30 frames)
gen = subprocess.run(
    ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
     f"testsrc2=size={W}x{H}:rate=25:duration={NFRAMES / 25}",
     "-pix_fmt", "nv12", "-f", "rawvideo", "-"],
    capture_output=True)
assert gen.returncode == 0, gen.stderr.decode()
src = gen.stdout
n_in = len(src) // FSZ
print(f"ffmpeg produced {n_in} frames ({len(src)} bytes)")
assert n_in >= NFRAMES - 1, "too few frames from ffmpeg"

# stream through the filter: stdin -> app -> stdout, exactly the
# production pipe topology
proc = subprocess.run(["./app", str(W), str(H), str(SX), str(SY)],
                      input=src, capture_output=True)
print(proc.stderr.decode().strip())
assert proc.returncode == 0, proc.stderr.decode()
out = proc.stdout
n_out = len(out) // FSZ
assert n_out == n_in, f"frame count mismatch: {n_in} in, {n_out} out"
assert len(out) % FSZ == 0, "trailing partial frame"
print(f"OK: {n_out} frames through the pipe, sizes exact")


def bilinear_shift(arr, sx, sy, pad):
    h, w = arr.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    fx, fy = xx - sx, yy - sy
    x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    ax, ay = fx - x0, fy - y0

    def texel(xs, ys):
        ok = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        v = np.full((h, w), pad, dtype=np.float64)
        xi, yi = np.clip(xs, 0, w - 1), np.clip(ys, 0, h - 1)
        v[ok] = arr[yi[ok], xi[ok]].astype(np.float64)
        return v

    v00, v10 = texel(x0, y0), texel(x0 + 1, y0)
    v01, v11 = texel(x0, y0 + 1), texel(x0 + 1, y0 + 1)
    return (v00 * (1 - ax) + v10 * ax) * (1 - ay) + \
           (v01 * (1 - ax) + v11 * ax) * ay


def ref_frame(frame):
    Y = frame[:W * H].reshape(H, W)
    uv = frame[W * H:].reshape(H // 2, W)
    U, V = uv[:, 0::2], uv[:, 1::2]
    Yo = np.floor(np.clip(bilinear_shift(Y, SX, SY, 16.0), 0, 255) + 0.5)
    Uo = np.floor(np.clip(bilinear_shift(U, SX / 2, SY / 2, 128.0), 0, 255) + 0.5)
    Vo = np.floor(np.clip(bilinear_shift(V, SX / 2, SY / 2, 128.0), 0, 255) + 0.5)
    out = np.zeros(FSZ, dtype=np.uint8)
    out[:W * H] = Yo.astype(np.uint8).ravel()
    uvo = np.empty((H // 2, W), dtype=np.uint8)
    uvo[:, 0::2] = Uo.astype(np.uint8)
    uvo[:, 1::2] = Vo.astype(np.uint8)
    out[W * H:] = uvo.ravel()
    return out


def counter_bits(Y):
    bits = []
    for row in range(2):
        for x in range(8):
            bits.append(1 if Y[row, x] > 128 else 0)
    val = 0
    for i, b in enumerate(bits):
        val |= b << i
    return val


worst = 0
nctr_ok = 0
for f in range(n_out):
    fin = np.frombuffer(src[f * FSZ:(f + 1) * FSZ], dtype=np.uint8).copy()
    fout = np.frombuffer(out[f * FSZ:(f + 1) * FSZ], dtype=np.uint8)
    Y = fout[:W * H].reshape(H, W)

    # persistent GPU state: counter must equal the frame index
    ctr = counter_bits(Y)
    if ctr == f:
        nctr_ok += 1

    # pixel content vs reference, masking the burn-in corner
    ref = ref_frame(fin)
    mask = np.ones((H, W), dtype=bool)
    mask[0:2, 0:8] = False
    d = np.abs(fout[:W * H].reshape(H, W).astype(int) -
               ref[:W * H].reshape(H, W).astype(int))
    d[~mask] = 0
    dluma = d.max()
    dchroma = np.abs(fout[W * H:].astype(int) - ref[W * H:].astype(int)).max()
    worst = max(worst, dluma, dchroma)
    assert dluma <= 1 and dchroma <= 1, \
        f"frame {f}: luma diff {dluma}, chroma diff {dchroma}"

assert nctr_ok == n_out, \
    f"counter mismatch: only {nctr_ok}/{n_out} frames correct"
print(f"OK: counter burn-in correct on all {nctr_ok} frames "
      f"(GPU-resident state across submissions)")
print(f"OK: all frames match numpy reference within 1 LSB "
      f"(worst diff {worst})")
print("OK: streaming video filter verified end to end")
