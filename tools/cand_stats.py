#!/usr/bin/env python3
"""
cand_stats.py - diagnostic plot of the Heimdall + FETCH candidates of one or more searches.

One row per search, three panels:
  1. DM against time, marker area proportional to S/N, colour = boxcar width (ms);
     candidates accepted by FETCH (probability >= --prob) circled in red, the known burst as a green star;
  2. number of candidates against DM;
  3. S/N against DM, same colours.

Each search is a folder holding (in any sub-folder) the wrapper's *_all_candidates.csv and, if present,
results_a.csv (FETCH).

  python3 cand_stats.py DIR_ORIG DIR_CLEAN --labels original RFINE --burst 15.0 220 --tsamp 0.00013824 -o cands.png
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("dirs", nargs="+")
ap.add_argument("--labels", nargs="+")
ap.add_argument("--burst", nargs=2, type=float, metavar=("T", "DM"), help="known burst: time [s] and DM")
ap.add_argument("--tsamp", type=float, default=None, help="sampling time [s], to show widths in ms")
ap.add_argument("--prob", type=float, default=0.5, help="FETCH probability threshold (default 0.5)")
ap.add_argument("-o", "--out", default="cand_stats.png")
a = ap.parse_args()
labels = a.labels or [os.path.basename(os.path.normpath(d)) for d in a.dirs]

PAT = re.compile(r"tcand_([\d.]+?)_dm_([\d.]+?)_snr_")


def load(d):
    fc = sorted(glob.glob(os.path.join(d, "**", "*_all_candidates.csv"), recursive=True))
    if not fc:
        raise SystemExit(f"no *_all_candidates.csv under {d}")
    c = pd.read_csv(fc[0])
    c["prob"] = np.nan
    fr = sorted(glob.glob(os.path.join(d, "**", "results_a.csv"), recursive=True))
    if fr:
        r = pd.read_csv(fr[0])
        pc = [k for k in r.columns if "prob" in k.lower()][0]
        for cand, p in zip(r["candidate"].astype(str), r[pc]):
            m = PAT.search(os.path.basename(cand))
            if not m:
                continue
            t, dm = float(m.group(1)), float(m.group(2))
            k = np.argmin(np.abs(c["stime"] - t) + np.abs(c["dm"] - dm) * 1e-3)
            if abs(c["stime"].iloc[k] - t) < 1e-3:
                c.loc[c.index[k], "prob"] = p
    return c, bool(fr)


data = [load(d) for d in a.dirs]
allc = pd.concat([c for c, _ in data])
wms = (2.0 ** allc["width"]) * (a.tsamp * 1e3 if a.tsamp else 1)
wlab = "boxcar width (ms)" if a.tsamp else "boxcar width (samples)"
norm = matplotlib.colors.LogNorm(vmin=max(wms.min(), 1e-3), vmax=wms.max())
dmbins = np.linspace(allc["dm"].min(), allc["dm"].max(), 41)
smax = allc["snr"].max()

fig, axes = plt.subplots(len(data), 3, figsize=(16, 4.2 * len(data)), squeeze=False,
                         gridspec_kw=dict(width_ratios=[2.2, 1, 1.2]))
for row, ((c, has_fetch), lab) in enumerate(zip(data, labels)):
    w = (2.0 ** c["width"]) * (a.tsamp * 1e3 if a.tsamp else 1)
    size = 8 + 120 * (c["snr"] / smax) ** 1.5
    acc = c["prob"] >= a.prob
    ax = axes[row, 0]
    sc = ax.scatter(c["stime"], c["dm"], s=size, c=w, cmap="viridis", norm=norm, alpha=0.7, lw=0)
    ax.scatter(c.loc[acc, "stime"], c.loc[acc, "dm"], s=size[acc] + 60, facecolors="none", edgecolors="red", lw=1.2,
               label=f"FETCH p ≥ {a.prob:g} ({int(acc.sum())})")
    if a.burst:
        ax.scatter([a.burst[0]], [a.burst[1]], marker="*", s=260, facecolors="none", edgecolors="green", lw=1.5,
                   label="known burst")
    ax.set_ylabel("DM (pc cm$^{-3}$)")
    ax.set_title(f"{lab}: {len(c)} candidates" + ("" if has_fetch else " (no FETCH results)"), loc="left")
    ax.legend(loc="upper right", fontsize=8)
    if row == len(data) - 1:
        ax.set_xlabel("time (s)")
    ax = axes[row, 1]
    ax.hist(c["dm"], bins=dmbins, color="0.4")
    ax.set_xlabel("DM (pc cm$^{-3}$)" if row == len(data) - 1 else "")
    ax.set_ylabel("candidates")
    ax = axes[row, 2]
    ax.scatter(c["dm"], c["snr"], s=10, c=w, cmap="viridis", norm=norm, alpha=0.7, lw=0)
    ax.scatter(c.loc[acc, "dm"], c.loc[acc, "snr"], s=50, facecolors="none", edgecolors="red", lw=1.2)
    if a.burst:
        near = c[(abs(c["stime"] - a.burst[0]) < 0.5) & (abs(c["dm"] - a.burst[1]) < 0.2 * a.burst[1])]
        if len(near):
            b = near.loc[near["snr"].idxmax()]
            ax.scatter([b["dm"]], [b["snr"]], marker="*", s=260, facecolors="none", edgecolors="green", lw=1.5)
            prob = "" if np.isnan(b["prob"]) else f", FETCH p = {b['prob']:.2f}"
            axes[row, 0].text(0.01, 0.03, f"burst found: t = {b['stime']:.3f} s, DM {b['dm']:.1f}, S/N {b['snr']:.1f}{prob}",
                              transform=axes[row, 0].transAxes, va="bottom", fontsize=9, color="green")
        else:
            axes[row, 0].text(0.01, 0.03, "burst not found", transform=axes[row, 0].transAxes, va="bottom",
                              fontsize=9, color="red")
    ax.set_yscale("log")
    ax.set_ylabel("S/N")
    ax.set_xlabel("DM (pc cm$^{-3}$)" if row == len(data) - 1 else "")
    fig.colorbar(sc, ax=ax, label=wlab)
fig.tight_layout()
fig.savefig(a.out, dpi=130)
print("written", a.out)
for (c, _), lab in zip(data, labels):
    print(f"{lab}: {len(c)} candidates, FETCH p >= {a.prob:g}: {int((c['prob'] >= a.prob).sum())}")
