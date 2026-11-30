#!/usr/bin/env python3
"""
項目2＋5 統合再走のプロット
============================
./npz_logs_item25_halfcheetah/ の4本を読み、./plots_item25_halfcheetah/ に出す。

- returns_item25.png:
  評価リターン（0-500k）。4本すべて。再現の確認と全体像用。
- item2_decomp_pure_sac.png / item2_decomp_fixed_prior.png:
  手法ごとに4段。E[log π]（+6 の線つき）、H_gauss、C（tanh 補正）、
  D（= E[log π] - 6、0 の線つき）。崩壊 seed 8 と健全 seed 7 の重ね描き。
- item5_earlydata_pure_sac.png / item5_earlydata_fixed_prior.png:
  手法ごとに4段。訓練エピソードのリターン平均、|行動| 平均、
  観測の x 速度（index 2）の平均、報酬平均（いずれも 1,000 steps 窓）。

使い方:
    python3 plot_item25_rerun.py
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

IN_DIR = "./npz_logs_item25_halfcheetah"
OUT_DIR = "./plots_item25_halfcheetah"
RUNS = [("pure_sac", 8), ("pure_sac", 7), ("fixed_prior", 8), ("fixed_prior", 7)]
COLOR = {8: "#d62728", 7: "#1f77b4"}
LABEL = {8: "seed 8 (collapsed)", 7: "seed 7 (healthy)"}


def load(algo, seed):
    path = os.path.join(IN_DIR, f"{algo}_halfcheetah_seed{seed}_item25.npz")
    if not os.path.exists(path):
        print(f" ファイルなし: {path}")
        return None
    return np.load(path)


def rolling(y, k=5):
    y = np.asarray(y, dtype=float)
    if len(y) < k or k <= 1:
        return y
    pad_l = k // 2
    pad_r = k - 1 - pad_l
    yp = np.pad(y, (pad_l, pad_r), mode="edge")
    return np.convolve(yp, np.ones(k) / k, mode="valid")


def plot_returns(data):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for (algo, seed), d in data.items():
        style = "-" if algo == "pure_sac" else "--"
        ax.plot(d["timesteps"] / 1000, d["returns"], style,
                color=COLOR[seed], lw=1.2,
                label=f"{'SAC' if algo == 'pure_sac' else 'FixedPrior'} {LABEL[seed]}")
    ax.axhline(4000, color="gray", lw=0.8, ls=":")
    ax.set_xlabel("steps (k)")
    ax.set_ylabel("eval return")
    ax.set_title("Item25 rerun: eval returns (0-500k)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, "returns_item25.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f" saved: {out}")


def plot_decomp(algo, data):
    fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
    for seed in (8, 7):
        d = data.get((algo, seed))
        if d is None:
            continue
        ts = d["decomp_timesteps"] / 1000
        c = COLOR[seed]
        axes[0].plot(ts, rolling(d["elogp"]), color=c, lw=1.4, label=LABEL[seed])
        axes[1].plot(ts, rolling(d["h_gauss"]), color=c, lw=1.4, label=LABEL[seed])
        axes[2].plot(ts, rolling(d["neg_jac"]), color=c, lw=1.4, label=LABEL[seed])
        axes[3].plot(ts, rolling(d["alpha_term"], k=9), color=c, lw=1.4,
                     label=LABEL[seed])
    axes[0].axhline(6.0, color="gray", lw=0.8, ls=":")
    axes[0].set_ylabel("E[log pi]")
    axes[0].set_title(f"Item 2: decomposition of E[log pi] ({algo})")
    axes[1].set_ylabel("H_gauss")
    axes[2].set_ylabel("C (tanh corr.)")
    axes[3].axhline(0.0, color="gray", lw=0.8, ls=":")
    axes[3].set_ylabel("D = E[log pi] - 6")
    axes[3].set_xlabel("steps (k)")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"item2_decomp_{algo}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f" saved: {out}")


def plot_early(algo, data):
    fig, axes = plt.subplots(5, 1, figsize=(9, 12), sharex=True)
    for seed in (8, 7):
        d = data.get((algo, seed))
        if d is None or "data_window_end" not in d:
            continue
        ts = d["data_window_end"] / 1000
        c = COLOR[seed]
        axes[0].plot(ts, rolling(d["train_ep_return_mean"], k=11), color=c,
                     lw=1.4, label=LABEL[seed])
        axes[1].plot(ts, rolling(d["act_abs_mean"].mean(axis=1), k=11), color=c,
                     lw=1.4, label=LABEL[seed])
        # HalfCheetah obs: index 8 = x velocity, index 2 = back-thigh joint angle
        axes[2].plot(ts, rolling(d["obs_mean"][:, 8], k=11), color=c, lw=1.4,
                     label=LABEL[seed])
        axes[3].plot(ts, rolling(d["obs_mean"][:, 2], k=11), color=c, lw=1.4,
                     label=LABEL[seed])
        axes[4].plot(ts, rolling(d["rew_mean"], k=11), color=c, lw=1.4,
                     label=LABEL[seed])
    axes[0].set_ylabel("train ep return")
    axes[0].set_title(f"Item 5: early training data ({algo})")
    axes[1].set_ylabel("mean |action|")
    axes[2].set_ylabel("obs x-velocity")
    axes[3].set_ylabel("back-thigh angle")
    axes[4].set_ylabel("reward")
    axes[4].set_xlabel("steps (k)")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"item5_earlydata_{algo}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f" saved: {out}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = {}
    for algo, seed in RUNS:
        d = load(algo, seed)
        if d is not None:
            data[(algo, seed)] = d
    if not data:
        print(" npz が1つもありません。中止します。")
        return
    plot_returns(data)
    for algo in ("pure_sac", "fixed_prior"):
        plot_decomp(algo, data)
        plot_early(algo, data)


if __name__ == "__main__":
    main()
