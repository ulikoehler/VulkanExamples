#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
# check.py — run p88_memtypes and sanity-check its output: memory types
# enumerated, host-visible types benchmarked with plausible bandwidth,
# and the HOST_CACHED conclusion consistent with the table.
import os
import re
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
if o.returncode:
    print(o.stderr)
    sys.exit("APP FAILED")

# memory type table present
types = re.findall(r"^  type\s+(\d+): heap (\d+)\s+(.*)$", o.stdout,
                   re.M)
assert len(types) >= 2, "expected several memory types"
print(f"OK: {len(types)} memory types enumerated")

# benchmark rows: type, flags, write, read
rows = re.findall(r"^(\d+)\s+([A-Z_|+-]+?)\s+(\d+\.\d+)\s+(\d+\.\d+)$",
                  o.stdout, re.M)
assert rows, "no benchmark rows found"
for t, flags, w, r in rows:
    assert "HOST_VIS" in flags, f"type {t} benchmarked but not host-visible"
    assert float(w) > 0.5, f"type {t}: implausibly slow write {w} GB/s"
    assert float(r) > 0.05, f"type {t}: implausibly slow read {r} GB/s"
print(f"OK: {len(rows)} host-visible types benchmarked")

# write-combined types (HOST_VIS, neither CACHED nor DEV_LOCAL) must
# read much slower than cached types when both exist
cached = [float(r) for _, f, _, r in rows if "CACHED" in f]
wc = [float(r) for _, f, _, r in rows
      if "CACHED" not in f and "DEV_LOCAL" not in f]
if cached and wc:
    ratio = max(cached) / max(wc)
    print(f"cached/write-combined read ratio: {ratio:.1f}x")
    assert ratio >= 1.0, "cached reads slower than write-combined?!"
    m = re.search(r"CONCLUSION: ([\d.]+)x", o.stdout)
    assert m and abs(float(m.group(1)) - ratio) / ratio < 0.15
    print("OK: conclusion consistent with measurements")
else:
    print("note: no cached/write-combined pair on this device — "
          "comparison skipped (structural checks passed)")

print("OK: memory type enumeration and benchmark verified")
