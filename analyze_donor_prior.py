"""
donor prior 版 ADR の検証ランの集計と作図

run_donor_prior_halfcheetah.py の npz を読み、事前に固定した判定
（判定窓 500k–1M の評価リターンの平均、ライン 4,000）で
シードごとに「救済／対照の維持」を判定する。
あわせて、分布制御が設計通りだったか（KL が目標 6.0 付近か、
β が生存しているか）を同じ窓で確認する。

使い方
------
  python3 analyze_donor_prior.py

出力:
  plots_donor/donor_curves.png
  plots_donor/donor_summary.txt
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NEW_DIR = "./npz_logs_donor_halfcheetah"
OUT_DIR = "./plots_donor"
LINE = 4000.0
SEEDS = [8, 6, 9, 7]  # 先輩版で崩壊した 8・6・9 と、対照の 7
COLLAPSED = {8, 6, 9}


def window_mean(t, r, lo=500_000, hi=1_000_000):
    m = (t >= lo) & (t <= hi)
    return float(r[m].mean()) if m.any() else float("nan")


def series_window_mean(values, frac_lo=0.5):
    """更新ごとの系列（KL・β）は後半の平均で代表させる"""
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan")
    return float(v[int(len(v) * frac_lo):].mean())


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = ["donor prior summary: window 500k-1M mean, rescue line 4000",
             "baseline: zero-mean prior ADR collapsed on seeds 8/6/9, "
             "healthy on seed 7 (existing runs)"]
    results = {}

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    axes = axes.ravel()

    for ax, seed in zip(axes, SEEDS):
        path = f"{NEW_DIR}/fixed_prior_donor_halfcheetah_seed{seed}.npz"
        if not os.path.exists(path):
            lines.append(f"seed {seed}: MISSING ({path})")
            ax.set_title(f"seed {seed}: missing")
            continue
        d = np.load(path)
        t, r = d["timesteps"], d["returns"]
        wm = window_mean(t, r)
        kl = series_window_mean(d["kl_values"])
        beta_end = float(np.asarray(d["beta_logs"])[-1])
        ent = series_window_mean(d["pi_entropies"])
        results[seed] = wm

        role = "collapsed" if seed in COLLAPSED else "control"
        if seed in COLLAPSED:
            verdict = "RESCUED" if wm >= LINE else "still collapsed"
        else:
            verdict = "control kept" if wm >= LINE else "CONTROL BROKEN"
        lines.append(
            f"seed {seed} ({role}): 500k-1M mean = {wm:,.1f} -> {verdict} | "
            f"KL(2nd half) = {kl:.2f} (target 6.0), beta_end = {beta_end:.3f}, "
            f"entropy(2nd half) = {ent:.2f}")

        ax.plot(t / 1000, r, lw=1.0)
        ax.axhline(LINE, color="gray", ls="--", lw=0.8)
        ax.set_title(f"seed {seed} ({role}): {wm:,.0f} -> {verdict}")
        ax.set_xlabel("steps (k)")
        ax.set_ylabel("eval return")
        ax.grid(alpha=0.3)

    rescued = sum(1 for s in COLLAPSED
                  if results.get(s, 0.0) >= LINE)
    control_ok = results.get(7, 0.0) >= LINE
    lines.append("")
    lines.append(f"rescued: {rescued}/3 collapsed seeds; control kept: "
                 f"{control_ok}")
    if rescued >= 2 and control_ok:
        lines.append("READING (pre-fixed): prior content reaches the data "
                     "circulation -> stage 2 (seeds 10-19 rate comparison) "
                     "is warranted.")
    elif rescued <= 1:
        lines.append("READING (pre-fixed): state-independent priors do not "
                     "reach the collapse determinant, in content either -> "
                     "the prior axis closes on measurement.")
    else:
        lines.append("READING (pre-fixed): partial / control broken -> "
                     "interpret with care, no stage 2 as designed.")

    fig.suptitle("ADR with donor prior (seed 7 policy) vs zero-mean prior")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/donor_curves.png", dpi=150)

    text = "\n".join(lines)
    with open(f"{OUT_DIR}/donor_summary.txt", "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nSaved {OUT_DIR}/donor_curves.png and donor_summary.txt")


if __name__ == "__main__":
    main()
