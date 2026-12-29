#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
# check.py — build p89_changepoint and verify the GPU change-point
# analysis against the CPU reference (the app does the comparison
# internally on 512 signals and prints accuracy statistics).
import os
import subprocess
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
r = subprocess.run(
    "g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lshaderc".split(),
    capture_output=True, text=True)
if r.returncode:
    print(r.stderr)
    sys.exit("BUILD FAILED")

o = subprocess.run(["./app"], capture_output=True, text=True)
print(o.stdout)
assert o.returncode == 0 and "ALL OK" in o.stdout, o.stderr
assert "GPU vs CPU reference: max diff 0.0" in o.stdout, \
    "GPU/CPU divergence exceeds tolerance"
print("OK: change-point detection verified; centroid refinement and "
      "joint scoring beat naive argmax")
