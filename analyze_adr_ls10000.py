"""
ADR（先輩版）＋ learning_starts=10000 検証ランの集計と作図

run_adr_ls10000_halfcheetah.py の npz を読み、事前に固定した判定
（判定窓 500k–1M の評価リターンの平均、ライン 4,000）で
シードごとに救済／対照の維持を判定する。
あわせて分布制御（KL が目標 6.0 付近か、β が生存しているか）を確認する。

使い方
------
  python3 analyze_adr_ls10000.py

出力:
  plots_adr_ls10000/adr_ls10000_curves.png
  plots_adr_ls10000/adr_ls10000_summary.txt
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NEW_DIR = "./npz_logs_adr_ls10000_halfcheetah"
OUT_DIR = "./plots_adr_ls10000"
LINE = 4000.0
SEEDS = [6, 9, 18, 8, 14, 5, 7]
ROLES = {6: "ADR-only collapsed", 9: "ADR-only collapsed",
         18: "ADR-only collapsed", 8: "collapsed under all",
         14: "collapsed under all", 5: "control", 7: "control"}


def window_mean(t, r, lo=500_000, hi=1_000_000):
    m = (t >= lo) & (t <= hi)
    return float(r[m].mean()) if m.any() else float("nan")


def series_window_mean(values, frac_lo=0.5):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan")
    return float(v[int(len(v) * frac_lo):].mean())


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = ["ADR + ls10000 summary: window 500k-1M mean, line 4000",
             "baseline: senior ADR (learning_starts=100) collapsed on "
             "seeds 6/9/18 (ADR-only) and 8/14 (both methods), "
             "succeeded on seeds 5/7 (existing runs)"]
    results = {}

    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax in axes[len(SEEDS):]:
        ax.axis("off")

    for ax, seed in zip(axes, SEEDS):
        path = f"{NEW_DIR}/fixed_prior_ls10000_halfcheetah_seed{seed}.npz"
        if not os.path.exists(path):
            lines.append(f"seed {seed} ({ROLES[seed]}): MISSING ({path})")
            ax.set_title(f"seed {seed}: missing")
            continue
        d = np.load(path)
        t, r = d["timesteps"], d["returns"]
        wm = window_mean(t, r)
        kl = series_window_mean(d["kl_values"])
        beta_end = float(np.asarray(d["beta_logs"])[-1])
        ent = series_window_mean(d["pi_entropies"])
        results[seed] = wm

        if ROLES[seed] == "control":
            verdict = "control kept" if wm >= LINE else "CONTROL BROKEN"
        else:
            verdict = "RESCUED" if wm >= LINE else "still collapsed"
        lines.append(
            f"seed {seed} ({ROLES[seed]}): 500k-1M mean = {wm:,.1f} -> "
            f"{verdict} | KL(2nd half) = {kl:.2f} (target 6.0), "
            f"beta_end = {beta_end:.3f}, entropy(2nd half) = {ent:.2f}")

        ax.plot(t / 1000, r, lw=1.0)
        ax.axhline(LINE, color="gray", ls="--", lw=0.8)
        ax.set_title(f"seed {seed} ({ROLES[seed]}): {wm:,.0f} -> {verdict}")
        ax.set_xlabel("steps (k)")
        ax.set_ylabel("eval return")
        ax.grid(alpha=0.3)

    lines.append("")
    adr_only = [s for s in (6, 9, 18) if s in results]
    rescued = sum(1 for s in adr_only if results[s] >= LINE)
    controls = [s for s in (5, 7) if s in results]
    control_ok = bool(controls) and all(results[s] >= LINE for s in controls)
    lines.append(f"ADR-only collapsed seeds present: {adr_only}, "
                 f"rescued: {rescued}/{len(adr_only)}, "
                 f"control kept: {control_ok}")
    if len(adr_only) >= 2 and rescued >= 2 and control_ok:
        lines.append("READING (pre-fixed): warm-up extension reaches "
                     "ADR's fork as well (early data supply / update "
                     "timing matters under ADR too).")
    elif len(adr_only) >= 2 and rescued == 0:
        lines.append("READING (pre-fixed): warm-up extension does not "
                     "reach ADR's collapse either (consistent with "
                     "forward-experience content, not data volume, "
                     "being the determinant).")
    else:
        lines.append("READING (pre-fixed): partial / incomplete -> "
                     "interpret with care.")

    fig.suptitle("Senior ADR with learning_starts=10000")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/adr_ls10000_curves.png", dpi=150)

    text = "\n".join(lines)
    with open(f"{OUT_DIR}/adr_ls10000_summary.txt", "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nSaved {OUT_DIR}/adr_ls10000_curves.png and "
          "adr_ls10000_summary.txt")


if __name__ == "__main__":
    main()
