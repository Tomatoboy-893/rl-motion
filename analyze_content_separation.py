"""Analyze content separation runs. Judgment: 500k-1M mean, line 4000."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = [2, 4, 8, 14]
OUT = "plots_content_separation"
os.makedirs(OUT, exist_ok=True)
lines = []
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for ax, arm in zip(axes, ["forward", "random"]):
    for seed in SEEDS:
        path = (f"./npz_logs_content_{arm}_halfcheetah/"
                f"content_{arm}_halfcheetah_seed{seed}.npz")
        if not os.path.exists(path):
            lines.append(f"{arm} seed {seed}: missing")
            continue
        d = np.load(path)
        ts, ret = d["timesteps"], d["returns"]
        mask = (ts >= 500_000) & (ts <= 1_000_000)
        mean = float(ret[mask].mean()) if mask.any() else float("nan")
        verdict = "RESCUED/kept" if mean >= 4000 else "COLLAPSED"
        lines.append(f"{arm} seed {seed}: {mean:,.1f} {verdict}")
        ax.plot(ts / 1000, ret, label=f"seed {seed} ({mean:,.0f})")
    ax.axhline(4000, color="gray", ls="--", lw=1)
    ax.set_title(f"{arm}_removed ls=2000")
    ax.set_xlabel("steps (k)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
axes[0].set_ylabel("eval return")
plt.tight_layout()
plt.savefig(f"{OUT}/content_separation_curves.png", dpi=150)
with open(f"{OUT}/content_separation_summary.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
