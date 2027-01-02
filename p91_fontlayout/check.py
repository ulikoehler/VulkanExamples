#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
# check.py — verify p91's GPU-layout text render: every demo line must
# rasterize dark stroke pixels into its band on the white background,
# and the rotated line must appear in its diagonal corridor.
#
# The layout pass ran on the GPU in integer nanometres, tessellation on
# the CPU; rasterization of plain triangles without MSAA is
# spec-deterministic, so the densities are stable across devices.
import sys

W, H = 1280, 720
PX_PER_MM = 9.0
ORIGIN_MM = 2.0  # world mm at pixel (0,0)


def load_ppm(path):
    d = open(path, "rb").read()
    hdr, data = d.split(b"255\n", 1)
    parts = hdr.split()
    w, h = int(parts[1]), int(parts[2])
    assert len(data) == w * h * 3
    return w, h, data


def mm2px(mm):
    return int((mm - ORIGIN_MM) * PX_PER_MM)


def dark_in_band(data, w, x0mm, x1mm, y0mm, y1mm):
    """count pixels darker than 128 in the mm rectangle"""
    xa, xb = max(0, mm2px(x0mm)), min(w, mm2px(x1mm))
    ya, yb = max(0, mm2px(y0mm)), min(H, mm2px(y1mm))
    n = 0
    for y in range(ya, yb):
        base = (y * w + xa) * 3
        for x in range(xa, xb):
            i = base + (x - xa) * 3
            if data[i] < 128:
                n += 1
    return n


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "out.ppm"
    w, h, data = load_ppm(path)
    assert (w, h) == (W, H)

    # corners must be white background
    for x, y in [(2, 2), (w - 3, 2), (2, h - 3), (w - 3, h - 3)]:
        i = (y * w + x) * 3
        assert data[i] > 200, f"corner ({x},{y}) not white: {data[i]}"

    # each horizontal line: (x0,x1,y0,y1) in world mm, min dark pixels
    lines = [
        ("title",   6, 60,  4, 11, 400),
        ("metrics", 6, 70, 16, 20, 150),
        ("alpha",   6, 70, 23, 27, 150),
        ("latin1",  6, 70, 30, 34, 150),
        ("punct",   6, 70, 37, 41, 100),
        ("italic",  6, 45, 46, 51, 100),
        ("stroke",  6, 50, 63, 69, 300),
    ]
    for name, x0, x1, y0, y1, want in lines:
        n = dark_in_band(data, w, x0, x1, y0, y1)
        print(f"{name}: {n} dark px (want >= {want})")
        assert n >= want, f"{name}: only {n} dark pixels"

    # rotated line: diagonal corridor — dark pixels must appear both in
    # the upper-left and lower-right part of its sweep
    ul = dark_in_band(data, w, 55, 65, 52, 57)
    lr = dark_in_band(data, w, 75, 85, 62, 68)
    print(f"rotated: upper-left {ul}, lower-right {lr}")
    assert ul >= 20 and lr >= 20, "rotated text missing along diagonal"

    for x, y in [(382, 570), (383, 570), (406, 611), (406, 612)]:
        i = (y * w + x) * 3
        assert data[i] < 128, f"stroke joint gap at pixel ({x},{y})"

    print("OK: GPU layout + CPU tessellation render verified")


if __name__ == "__main__":
    main()
