#!/usr/bin/env python3
"""
項目4（α を戻す介入）のプロット
================================
./npz_logs_alpha_halfcheetah/ の4本（2手法 × alpha_reset / alpha_fixed）と、
対照としてステップ3の control（./npz_logs_step3_halfcheetah/）を読み、
./plots_alpha_halfcheetah/ に図を出す。

図（手法ごとに2枚）:
  alpha_returns_{algo}.png
      評価リターンの推移（500k–1M）。control / alpha_reset / alpha_fixed の
      3本と、救済ライン 4,000、最終区間（900k–1M）の網掛け。
  alpha_logs_{algo}.png
      α の軌道（平滑化）と目標値の線。alpha_reset で α が沈み直したか、
      alpha_fixed で固定されたままかを見る。先輩版は β と KL、
      両手法ともエントロピー（pre-tanh）のパネルも付ける。

使い方:
    python3 plot_alpha_intervention.py
"""

import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ALPHA_DIR = "./npz_logs_alpha_halfcheetah"
STEP3_DIR = "./npz_logs_step3_halfcheetah"
OUT_DIR = "./plots_alpha_halfcheetah"
ALGOS = ["pure_sac", "fixed_prior"]
ALGO_LABEL = {"pure_sac": "SAC", "fixed_prior": "Senior ADR (FixedPrior)"}
SEED = 8
CONDITIONS = ["alpha_reset", "alpha_fixed"]
ALPHA_TARGETS = {"pure_sac": 0.1581, "fixed_prior": 0.1226}
BRANCH_ALPHA = {"pure_sac": 0.04086, "fixed_prior": 0.01577}
BRANCH_STEP = 500_000
END_STEP = 1_000_000
FINAL_LO, FINAL_HI = 900_000, 1_000_000
RESCUE_LINE = 4000.0

COLORS = {"control": "gray", "alpha_reset": "tab:blue", "alpha_fixed": "tab:red"}


def load_npz(path):
    if not os.path.exists(path):
        print(f" [warn] ファイルなし: {path}")
        return None
    return np.load(path)


def rolling_mean(y, points=400):
    """長い系列を points 点程度まで平滑化する。(x なし、値のみ)"""
    y = np.asarray(y, dtype=float)
    if y.size <= points:
        return y
    w = max(1, y.size // points)
    kernel = np.ones(w) / w
    return np.convolve(y, kernel, mode="valid")


def log_axis(n):
    """alpha_logs 等（ステップ配列を持たない系列）の x 軸。500k–1M に線形対応させる。"""
    if n <= 1:
        return np.array([BRANCH_STEP], dtype=float)
    return np.linspace(BRANCH_STEP, END_STEP, n)


def plot_returns(algo):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ctrl_path = os.path.join(
        STEP3_DIR, f"{algo}_halfcheetah_seed{SEED}_step3_control.npz")
    ctrl = load_npz(ctrl_path)
    if ctrl is not None:
        ax.plot(ctrl["timesteps"], ctrl["returns"], color=COLORS["control"],
                lw=1.2, label="control (step3)")
    for condition in CONDITIONS:
        path = os.path.join(
            ALPHA_DIR, f"{algo}_halfcheetah_seed{SEED}_{condition}.npz")
        data = load_npz(path)
        if data is None:
            continue
        ax.plot(data["timesteps"], data["returns"], color=COLORS[condition],
                lw=1.2, label=condition)
        mask = (data["timesteps"] >= FINAL_LO) & (data["timesteps"] <= FINAL_HI)
        if mask.sum():
            print(f" {algo} {condition}: 最終区間平均 = "
                  f"{data['returns'][mask].mean():,.1f} (n={int(mask.sum())})")
    ax.axhline(RESCUE_LINE, color="black", ls="--", lw=1.0,
               label="rescue line 4,000")
    ax.axvspan(FINAL_LO, FINAL_HI, color="gray", alpha=0.08)
    ax.set_xlim(BRANCH_STEP, END_STEP)
    ax.set_xlabel("timesteps")
    ax.set_ylabel("eval return (mean of 5 episodes)")
    ax.set_title(f"Item 4 alpha intervention: returns ({ALGO_LABEL[algo]}, seed {SEED})")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"alpha_returns_{algo}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f" saved: {out}")


def plot_logs(algo):
    series = {}  # condition -> data
    for condition in CONDITIONS:
        path = os.path.join(
            ALPHA_DIR, f"{algo}_halfcheetah_seed{SEED}_{condition}.npz")
        data = load_npz(path)
        if data is not None:
            series[condition] = data
    if not series:
        return

    has_beta = any("beta_logs" in d for d in series.values())
    panels = ["alpha", "entropy"] + (["beta", "kl"] if has_beta else [])
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 2.6 * len(panels)),
                             sharex=True)
    if len(panels) == 1:
        axes = [axes]
    axmap = dict(zip(panels, axes))

    for condition, data in series.items():
        color = COLORS[condition]
        if "alpha_logs" in data:
            y = rolling_mean(data["alpha_logs"])
            axmap["alpha"].plot(log_axis(len(y)), y, color=color, lw=1.2,
                                label=condition)
        if "pi_entropies" in data:
            y = rolling_mean(data["pi_entropies"])
            axmap["entropy"].plot(log_axis(len(y)), y, color=color, lw=1.2,
                                  label=condition)
        if has_beta and "beta_logs" in data:
            y = rolling_mean(data["beta_logs"])
            axmap["beta"].plot(log_axis(len(y)), y, color=color, lw=1.2,
                               label=condition)
        if has_beta and "kl_values" in data:
            y = rolling_mean(data["kl_values"])
            axmap["kl"].plot(log_axis(len(y)), y, color=color, lw=1.2,
                             label=condition)

    target = ALPHA_TARGETS[algo]
    axmap["alpha"].axhline(target, color="black", ls="--", lw=1.0,
                           label=f"target alpha = {target}")
    axmap["alpha"].axhline(BRANCH_ALPHA[algo], color="black", ls=":", lw=1.0,
                           label=f"branch alpha = {BRANCH_ALPHA[algo]}")
    axmap["alpha"].set_ylabel("alpha")
    axmap["alpha"].set_title(
        f"Item 4 alpha intervention: alpha / entropy"
        + (" / beta / KL" if has_beta else "")
        + f" ({ALGO_LABEL[algo]}, seed {SEED})")
    axmap["entropy"].set_ylabel("entropy (pre-tanh)")
    if has_beta:
        axmap["beta"].set_ylabel("beta")
        axmap["kl"].set_ylabel("KL")
        axmap["kl"].axhline(6.0, color="black", ls="--", lw=1.0,
                             label="KL target 6.0")
    for ax in axes:
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("timesteps (alpha/entropy logs are mapped linearly 500k-1M)")
    axes[-1].set_xlim(BRANCH_STEP, END_STEP)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, f"alpha_logs_{algo}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f" saved: {out}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    for algo in ALGOS:
        plot_returns(algo)
        plot_logs(algo)
    print("=== PLOT DONE ===")


if __name__ == "__main__":
    main()
