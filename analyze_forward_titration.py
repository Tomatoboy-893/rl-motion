"""Analyze seed 8 forward titration (f=0 from content separation)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ARMS = [
    ("f000", "./npz_logs_content_forward_halfcheetah/content_forward_halfcheetah_seed8.npz"),
    ("f025", "./npz_logs_titration_f025_halfcheetah/titration_f025_halfcheetah_seed8.npz"),
    ("f050", "./npz_logs_titration_f050_halfcheetah/titration_f050_halfcheetah_seed8.npz"),
    ("f100", "./npz_logs_titration_f100_halfcheetah/titration_f100_halfcheetah_seed8.npz"),
]
os.makedirs("plots_titration", exist_ok=True)
lines = []
fig, ax = plt.subplots(figsize=(8, 5))
for tag, path in ARMS:
    if not os.path.exists(path):
        lines.append(f"{tag} seed 8: MISSING")
        continue
    d = np.load(path)
    ts, ret = d["timesteps"], d["returns"]
    mask = (ts >= 500_000) & (ts <= 1_000_000)
    mean = ret[mask].mean()
    verdict = "RESCUED/kept" if mean >= 4000 else "COLLAPSED"
    lines.append(f"{tag} seed 8: {mean:,.1f} {verdict}")
    ax.plot(ts / 1000, ret, label=f"{tag} ({mean:,.0f})")
ax.axhline(4000, color="gray", linestyle="--", linewidth=1)
ax.set_xlabel("steps (k)")
ax.set_ylabel("eval return")
ax.set_title("seed 8 forward titration ls=2000")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("plots_titration/titration_curves.png", dpi=150)
with open("plots_titration/titration_summary.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
