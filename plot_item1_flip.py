#!/usr/bin/env python3
"""
項目1（反転介入）のプロット
============================
./npz_logs_item1_halfcheetah/ を読み、./plots_item1_halfcheetah/ に出す。

- transplant_returns_pure_sac.png / transplant_returns_fixed_prior.png:
  手法ごとに移植4条件の評価リターン（50-500k、4,000 のラインつき）。
- assist_curves.png: アシスト2本の評価リターンと、無アシストの
  seed 8（item25 の npz があれば破線で重ねる）。
- assist_xvel.png: 手法ごとに、アシスト中の x速度（窓平均）と
  item25 の seed 7 / seed 8 の x速度の重ね描き。

使い方:
    python3 plot_item1_flip.py
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IN_DIR = "./npz_logs_item1_halfcheetah"
ITEM25_DIR = "./npz_logs_item25_halfcheetah"
OUT_DIR = "./plots_item1_halfcheetah"
CONDS = [("own", 8, "-"), ("donor", 8, "-"), ("poison", 7, "-"), ("own7", 7, "-")]
COLORS = {"own": "#d62728", "donor": "#2ca02c",
          "poison": "#9467bd", "own7": "#1f77b4"}


def load(path):
    return np.load(path) if os.path.exists(path) else None


def rolling(y, k=5):
    y = np.asarray(y, dtype=float)
    if len(y) < k or k <= 1:
        return y
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    yp = np.pad(y, (pad_l, pad_r), mode="edge")
    return np.convolve(yp, np.ones(k) / k, mode="valid")


def plot_transplant(algo):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    found = False
    for cond, nets, style in CONDS:
        d = load(os.path.join(
            IN_DIR, f"{algo}_halfcheetah_seed{nets}_item1_{cond}.npz"))
        if d is None:
            continue
        found = True
        ax.plot(d["timesteps"] / 1000, d["returns"], style,
                color=COLORS[cond], lw=1.2,
                label=f"{cond} (model seed {nets})")
    if not found:
        plt.close(fig)
        return
    ax.axhline(4000, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("steps (k)")
    ax.set_ylabel("eval return")
    ax.set_title(f"Item 1 transplant ({algo}): 50k branch, 450k continuation")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"transplant_returns_{algo}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f" saved: {out}")


def plot_assist_curves():
    fig, ax = plt.subplots(figsize=(9, 4.5))
    found = False
    for algo, style, name in [("pure_sac", "-", "SAC"), ("fixed_prior", "--", "FixedPrior")]:
        d = load(os.path.join(IN_DIR, f"{algo}_halfcheetah_seed8_item1_assist.npz"))
        if d is not None:
            found = True
            ax.plot(d["timesteps"] / 1000, d["returns"], style, lw=1.3,
                    label=f"{name} seed 8 + assist")
        ref = load(os.path.join(ITEM25_DIR, f"{algo}_halfcheetah_seed8_item25.npz"))
        if ref is not None:
            ax.plot(ref["timesteps"] / 1000, ref["returns"], style, lw=0.9,
                    alpha=0.45, label=f"{name} seed 8 (no assist, item25)")
    if not found:
        plt.close(fig)
        return
    ax.axhline(4000, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("steps (k)")
    ax.set_ylabel("eval return")
    ax.set_title("Item 1 assist: eval returns (0-500k)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "assist_curves.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f" saved: {out}")


def plot_assist_xvel():
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for ax, algo in zip(axes, ("pure_sac", "fixed_prior")):
        d = load(os.path.join(IN_DIR, f"{algo}_halfcheetah_seed8_item1_assist.npz"))
        if d is not None and "data_window_end" in d:
            ax.plot(d["data_window_end"] / 1000,
                    rolling(d["obs_mean"][:, 8], k=11), color="#2ca02c",
                    lw=1.4, label="seed 8 + assist")
        for seed, color, lab in [(7, "#1f77b4", "seed 7 (item25)"),
                                 (8, "#d62728", "seed 8 (item25)")]:
            ref = load(os.path.join(
                ITEM25_DIR, f"{algo}_halfcheetah_seed{seed}_item25.npz"))
            if ref is not None and "data_window_end" in ref:
                ax.plot(ref["data_window_end"] / 1000,
                        rolling(ref["obs_mean"][:, 8], k=11), color=color,
                        lw=1.1, alpha=0.7, label=lab)
        ax.axvline(50, color="gray", lw=0.8, ls=":")
        ax.set_ylabel("x-velocity")
        ax.set_title(f"Assist x-velocity ({algo})")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("steps (k)")
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "assist_xvel.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f" saved: {out}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for algo in ("pure_sac", "fixed_prior"):
        plot_transplant(algo)
    plot_assist_curves()
    plot_assist_xvel()


if __name__ == "__main__":
    main()
