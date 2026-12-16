"""ADR vs SAC entropy curves for Humanoid/Ant (both ls10000).

Usage: python3 plot_entropy_adr_vs_sac.py env=humanoid
       python3 plot_entropy_adr_vs_sac.py env=ant
Reads npz_logs_{env}_adr_vs_sac_ls10000/{method}_ls10000_{env}_seed{s}.npz
pi_entropies is recorded per gradient update; x-axis is positional
(0..1M steps), smoothed with a moving average for readability.
Output: plots_{env}_adr_vs_sac_ls10000/{env}_entropy_curves.png
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ENV_MAP = {"humanoid": "Humanoid-v5", "ant": "Ant-v5",
           "walker2d": "Walker2d-v5"}
ENV_KEY = "humanoid"
for _arg in sys.argv[1:]:
    if _arg.startswith("env="):
        ENV_KEY = _arg[len("env="):]
assert ENV_KEY in ENV_MAP
LOG_DIR = f"./npz_logs_{ENV_KEY}_adr_vs_sac_ls10000"
OUT_DIR = f"./plots_{ENV_KEY}_adr_vs_sac_ls10000"
SEEDS = [0, 1, 2, 3, 4]


def smooth(y, w=2000):
    if len(y) < w:
        return y
    kernel = np.ones(w) / w
    pad = w // 2
    ypad = np.pad(y, pad, mode="edge")
    return np.convolve(ypad, kernel, mode="valid")[:len(y)]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, method, title in zip(
            axes, ("adr", "sac"),
            (f"Senior ADR + ls10000 ({ENV_MAP[ENV_KEY]})",
             f"Pure SAC + ls10000 ({ENV_MAP[ENV_KEY]})")):
        curves = []
        for seed in SEEDS:
            path = f"{LOG_DIR}/{method}_ls10000_{ENV_KEY}_seed{seed}.npz"
            if not os.path.exists(path):
                print(f"MISSING {path}")
                continue
            d = np.load(path)
            ent = np.asarray(d["pi_entropies"], dtype=float)
            x = np.linspace(0, 1000, len(ent))  # steps (k), positional
            y = smooth(ent)
            ax.plot(x, y, alpha=0.6, label=f"seed {seed}")
            curves.append(y)
            print(f"{method} seed {seed}: n={len(ent)} "
                  f"entropy_end={ent[-1000:].mean():.2f}")
        if curves:
            n = min(len(c) for c in curves)
            mean = np.mean([c[:n] for c in curves], axis=0)
            ax.plot(np.linspace(0, 1000, n), mean, color="black",
                    linewidth=2, label="mean")
        ax.set_title(title)
        ax.set_xlabel("steps (k)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("policy entropy")
    fig.tight_layout()
    out = f"{OUT_DIR}/{ENV_KEY}_entropy_curves.png"
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
