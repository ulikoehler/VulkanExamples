#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
# check.py — build p85_lmfit and verify the GPU Levenberg–Marquardt
# kernel against the CPU reference implementation.
import subprocess, sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
r = subprocess.run("g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lglfw -lshaderc".split(),
                   capture_output=True, text=True)
if r.returncode:
    print(r.stderr); sys.exit("BUILD FAILED")
o = subprocess.run(["./app"], check=True, capture_output=True,
                   text=True).stdout
print(o)
assert "ALL OK" in o, o
print("OK: GPU LM fitter verified against CPU reference")
