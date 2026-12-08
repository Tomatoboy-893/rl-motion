"""
先生の意見の検証ランの集計と作図
================================
run_professor_suggestions_halfcheetah.py の npz を読み、
アームごとに判定窓（500k-1M）の平均と「這い帯域から抜けたか」を出し、
ベースライン（既存ラン）の学習曲線と重ねた図を作る。

判定（実行前に固定した枠組み）:
  判定窓 500k-1M の評価平均が 4,000 以上 = 崩壊を防げた
  這い帯域は約 2,640（SAC 崩壊3本の最終区間平均の水準）

使い方:
  python3 analyze_professor_suggestions.py
出力:
  plots_profsuggest/profsuggest_curves.png
  plots_profsuggest/profsuggest_summary.txt
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NEW_DIR = "./npz_logs_profsuggest_halfcheetah"
BASE_DIR = "./npz_logs_pure_sac_halfcheetah"
OUT_DIR = "./plots_profsuggest"
ARMS = ["ls10000", "te_m3", "both", "ls2000"]
SEEDS = [8, 2, 7]
CRAWL_BAND = 2640.0
RESCUE_LINE = 4000.0


def load(path):
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return np.asarray(d["timesteps"]), np.asarray(d["returns"])


def window_mean(t, r, lo=500_000, hi=1_000_000):
    m = (t >= lo) & (t <= hi)
    if m.sum() == 0:
        return float("nan")
    return float(r[m].mean())


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = ["professor suggestions summary: window 500k-1M mean, rescue line 4000"]
    fig, axes = plt.subplots(1, len(SEEDS), figsize=(5 * len(SEEDS), 4), sharey=True)

    for ax, seed in zip(axes, SEEDS):
        base = load(f"{BASE_DIR}/pure_sac_halfcheetah_seed{seed}.npz")
        if base is not None:
            t, r = base
            ax.plot(t / 1000, r, color="gray", lw=1.2, label="baseline (existing)")
            lines.append(f"seed {seed}, baseline, window_mean={window_mean(t, r):.1f}, "
                         f"max={r.max():.1f}")
        for arm in ARMS:
            got = load(f"{NEW_DIR}/pure_sac_halfcheetah_seed{seed}_{arm}.npz")
            if got is None:
                continue
            t, r = got
            ax.plot(t / 1000, r, lw=1.2, label=arm)
            wm = window_mean(t, r)
            escaped = bool((r > CRAWL_BAND + 500).any())
            verdict = "PREVENTED" if wm >= RESCUE_LINE else "not prevented"
            lines.append(f"seed {seed}, {arm}, window_mean={wm:.1f}, "
                         f"max={r.max():.1f}, escaped_crawl_band={escaped}, {verdict}")
        ax.axhline(RESCUE_LINE, color="red", ls="--", lw=0.8)
        ax.axhline(CRAWL_BAND, color="black", ls=":", lw=0.8)
        ax.set_title(f"Pure SAC, seed {seed}")
        ax.set_xlabel("steps (k)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("eval return (5 episodes, deterministic)")
    fig.suptitle("Professor suggestions: learning_starts / target_entropy (1M steps)")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/profsuggest_curves.png", dpi=150)

    text = "\n".join(lines)
    with open(f"{OUT_DIR}/profsuggest_summary.txt", "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"Saved {OUT_DIR}/profsuggest_curves.png and profsuggest_summary.txt")


if __name__ == "__main__":
    main()
