"""Aggregate ls dose-response runs. Judgment: 500k-1M mean, line 4000."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LS = 2000
for a in sys.argv[1:]:
    if a.startswith("ls="):
        LS = int(a.split("=", 1)[1])

GROUPS = {
    "adr": [6, 9, 18, 8, 14, 5, 7],
    "sac": [2, 4, 8, 14, 5, 7],
}
OUT = f"plots_ls{LS}_dose"
os.makedirs(OUT, exist_ok=True)
lines = []
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, (method, seeds) in zip(axes, GROUPS.items()):
    for seed in seeds:
        path = (f"./npz_logs_{method}_ls{LS}_halfcheetah/"
                f"{method}_ls{LS}_halfcheetah_seed{seed}.npz")
        if not os.path.exists(path):
            lines.append(f"{method} seed {seed}: missing")
            continue
        d = np.load(path)
        t, r = d["timesteps"], d["returns"]
        mask = (t >= 500_000) & (t <= 1_000_000)
        final = r[mask].mean() if mask.any() else float("nan")
        verdict = "RESCUED/kept" if final >= 4000 else "COLLAPSED"
        lines.append(f"{method} seed {seed}: {final:,.1f} {verdict}")
        ax.plot(t / 1000, r, label=f"seed {seed} ({final:,.0f})")
    ax.axhline(4000, color="gray", ls="--", lw=1)
    ax.set_xlabel("steps (k)")
    ax.set_title(f"{method.upper()} ls={LS}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
axes[0].set_ylabel("eval return")
fig.tight_layout()
fig.savefig(f"{OUT}/ls{LS}_dose_curves.png", dpi=150)
summary = "\n".join(lines)
with open(f"{OUT}/ls{LS}_dose_summary.txt", "w") as f:
    f.write(summary + "\n")
print(summary)
