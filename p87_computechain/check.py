#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
# check.py — verify the 4-kernel compute chain end to end: synthetic
# bars at known sub-pixel positions must be detected and recentered
# onto the image center. Verifies BOTH the kernel-3 control data
# (detected center, printed by the app) and the kernel-4 output image.
import os
import re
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

W, H = 512, 256


def synth_bar(xcenter, width=34.0, seed=42):
    """Same generator as the C++ selftest (LCG noise, smooth edges)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    d = xx - xcenter
    edge = width / 2.0
    v = np.full_like(d, 28.0)
    rise = (d >= -edge - 1) & (d <= -edge + 1)
    v[rise] = 28 + (220 - 28) * (d[rise] + edge + 1) / 2.0
    v[np.abs(d) < edge - 1] = 220
    fall = (d >= edge - 1) & (d <= edge + 1)
    v[fall] = 28 + (220 - 28) * (edge + 1 - d[fall]) / 2.0
    v += rng.integers(0, 5, (H, W))
    return np.clip(v, 0, 255).astype(np.uint8)


def write_pgm(path, img):
    with open(path, "wb") as f:
        f.write(f"P5\n{W} {H}\n255\n".encode())
        f.write(img.tobytes())


def read_pgm(path):
    with open(path, "rb") as f:
        magic = f.readline()
        dims = f.readline()
        mx = f.readline()
        w, h = map(int, dims.split())
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(h, w)


def bar_center(img):
    """Independent measurement: centroid of the column-mean profile
    above its midpoint level (NOT the detector's own logic)."""
    prof = img.astype(np.float64).mean(axis=0)
    lo, hi = prof.min(), prof.max()
    thr = lo + 0.5 * (hi - lo)
    mask = prof > thr
    xs = np.nonzero(mask)[0]
    # contiguous region around the global peak
    pk = prof.argmax()
    sel = xs[np.abs(xs - pk) < 40]
    wsum = (prof[sel] - thr).sum()
    return float((sel * (prof[sel] - thr)).sum() / wsum)


cases = [
    (191.37, "bar left of center, fractional"),
    (256.00, "bar exactly at center"),
    (320.68, "bar right of center"),
    (128.50, "far left, exact half pixel"),
    (400.11, "far right"),
]

fails = 0
for xpos, label in cases:
    img = synth_bar(xpos)
    write_pgm("tc_in.pgm", img)
    r = subprocess.run(["./app", "tc_in.pgm", "tc_out.pgm"],
                       capture_output=True, text=True)
    if r.returncode:
        print(r.stderr)
        sys.exit("APP FAILED")
    m = re.search(r"center=([0-9.]+).*shift=([+-0-9.]+)", r.stdout)
    det_center = float(m.group(1))
    det_err = abs(det_center - xpos)

    out = read_pgm("tc_out.pgm")
    out_center = bar_center(out)
    out_err = abs(out_center - W / 2)

    ok = det_err < 0.5 and out_err < 0.5
    if not ok:
        fails += 1
    print(f"{label:36s} true={xpos:7.2f} det={det_center:7.2f} "
          f"(err {det_err:.2f})  out_center={out_center:6.2f} "
          f"(err {out_err:.2f})  {'OK' if ok else 'FAIL'}")

# the identity case must be nearly lossless: shift ~0 -> output == input
img = synth_bar(256.0)
write_pgm("tc_in.pgm", img)
subprocess.run(["./app", "tc_in.pgm", "tc_out.pgm"], check=True,
               capture_output=True)
out = read_pgm("tc_out.pgm")
nd = (out.astype(int) != img.astype(int)).sum()
print(f"centered input: {nd}/{img.size} px changed by chain "
      f"({'OK' if nd < img.size // 20 else 'FAIL'})")
if nd >= img.size // 20:
    fails += 1

if fails:
    sys.exit(f"{fails} case(s) FAILED")
print("OK: compute chain detects and recenters with sub-pixel accuracy")
