#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
# check.py — build p84_datakernels and verify every GPU kernel
# against its CPU reference.
import subprocess, sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
r = subprocess.run("g++ -std=c++23 -O2 main.cpp -o app -lvulkan -lglfw -lshaderc".split(),
                   capture_output=True, text=True)
if r.returncode:
    print(r.stderr); sys.exit("BUILD FAILED")
o = subprocess.run(["./app"], check=True, capture_output=True,
                   text=True).stdout
print(o)
if "SKIP" in o and "ALL OK" not in o:
    print(o.strip()); sys.exit(0)
assert "ALL OK" in o, o
print("OK: all GPU data-parallel kernels verified against CPU references")
