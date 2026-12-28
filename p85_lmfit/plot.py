#!/usr/bin/env python3
# SPDX-License-Identifier: CC0-1.0
# plot.py — regenerate the benchmark/fit figures used in the
# TechOverflow post "Levenberg–Marquardt in Vulkan compute shaders".
#
#   ./plot.py [OUTDIR]
#
# Runs ./app --bench at several curve counts, reads the CSVs written by
# ./app --dump, and writes PNGs (default OUTDIR: the TechOverflow
# static image dir for 2026/12).
import csv, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else \
    "/home/uli/dev/TechOverflow/static/images/2026/12"
os.makedirs(OUT, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── 1. benchmark scaling ────────────────────────────────────────────
sizes = [1024, 4096, 8192, 16384]
rows = []
for nc in sizes:
    out = subprocess.run(["./app", "--bench", str(nc), "224", "60"],
                         cwd=HERE, capture_output=True, text=True).stdout
    gpu = float(re.search(r"gpu\s+([\d.]+) ms", out).group(1))
    c1 = float(re.search(r"cpu-1T\s+([\d.]+) ms", out).group(1))
    cms = re.findall(r"cpu-(\d+)T\s+([\d.]+) ms", out)
    cn_t, nth = (float(cms[-1][1]), int(cms[-1][0])) if cms else (c1, 1)
    rows.append((nc, gpu, c1, cn_t, nth))
    print(f"nc={nc}: gpu={gpu:.1f} cpu1={c1:.1f} cpuN={cn_t:.1f}")

nc = np.array([r[0] for r in rows])
gpu = np.array([r[1] for r in rows])
c1 = np.array([r[2] for r in rows])
cn = np.array([r[3] for r in rows])

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(nc, gpu, "o-", color="#d62728", lw=2, label="GPU (Vulkan compute, fp64)")
ax.plot(nc, c1, "s-", color="#1f77b4", lw=2, label="CPU, 1 thread")
ax.plot(nc, cn, "^-", color="#2ca02c", lw=2,
        label=f"CPU, {rows[0][4]} threads")
ax.set_xscale("log", base=2)
ax.set_yscale("log")
ax.set_xlabel("curves fitted (224 points each)")
ax.set_ylabel("time [ms]")
ax.set_title("Batched Levenberg–Marquardt: GPU vs CPU\n"
             "AMD Radeon Graphics (RADV Renoir APU), 3% noise, "
             "40% init error, 1.5% outliers")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "lmfit-bench-scaling.png"), dpi=150)
plt.close(fig)

speedup = c1 / gpu
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.plot(nc, speedup, "o-", color="#d62728", lw=2)
for x, y in zip(nc, speedup):
    ax.annotate(f"{y:.1f}×", (x, y), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=9)
ax.axhline(1.0, color="k", lw=0.8, ls="--")
ax.set_xscale("log", base=2)
ax.set_xlabel("curves fitted")
ax.set_ylabel("CPU-1T / GPU time")
ax.set_title("GPU speedup vs single-threaded CPU")
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "lmfit-speedup.png"), dpi=150)
plt.close(fig)

# ── 2. fit quality: example curves ──────────────────────────────────
dump = "/tmp/lmdump"
if not os.path.exists(os.path.join(dump, "fit_curves.csv")):
    subprocess.run(["./app", "--dump", dump], cwd=HERE, check=True,
                   capture_output=True)

curves = {}
with open(os.path.join(dump, "fit_curves.csv")) as f:
    for row in csv.DictReader(f):
        curves.setdefault(int(row["curve"]), {"model": int(row["model"]),
                                              "t": [], "y": [],
                                              "yg": [], "yc": []})
        d = curves[int(row["curve"])]
        d["t"].append(float(row["t"]))
        d["y"].append(float(row["y"]))
        d["yg"].append(float(row["y_gpu"]))
        d["yc"].append(float(row["y_cpu"]))

names = {0: "damped oscillation", 1: "double exponential",
         2: "stretched exponential"}
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, cid in zip(axes, [0, 1, 2]):
    d = curves[cid]
    ax.plot(d["t"], d["y"], ".", ms=2, color="0.55", label="noisy data")
    ax.plot(d["t"], d["yg"], "-", lw=1.4, color="#d62728",
            label="GPU fit")
    ax.plot(d["t"], d["yc"], "--", lw=1.0, color="#1f77b4",
            label="CPU fit")
    ax.set_title(f"{names[d['model']]} (curve {cid})")
    ax.set_xlabel("t")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("y")
axes[-1].legend(fontsize=8, loc="best")
fig.suptitle("GPU vs CPU Levenberg–Marquardt fits — curves overlap "
             "(GPU red solid, CPU blue dashed)")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "lmfit-example-fits.png"), dpi=150)
plt.close(fig)

# ── 3. cost parity scatter ──────────────────────────────────────────
cg, cc = [], []
with open(os.path.join(dump, "summary.csv")) as f:
    for row in csv.DictReader(f):
        cg.append(float(row["cost_gpu"]))
        cc.append(float(row["cost_cpu"]))
cg, cc = np.array(cg), np.array(cc)
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.scatter(cc, cg, s=12, color="#d62728", alpha=0.7)
lim = [min(cc.min(), cg.min()) * 0.8, max(cc.max(), cg.max()) * 1.2]
ax.plot(lim, lim, "k--", lw=1)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("final cost — CPU")
ax.set_ylabel("final cost — GPU")
ax.set_title("LM final cost: GPU vs CPU (48 noisy curves)")
ax.grid(True, which="both", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "lmfit-cost-parity.png"), dpi=150)
plt.close(fig)

print("wrote PNGs to", OUT)
