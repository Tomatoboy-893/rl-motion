"""
Pure SAC ＋ learning_starts=10000 検証ランの集計と作図

run_sac_ls10000_halfcheetah.py の npz を読み、事前に固定した判定
（判定窓 500k–1M の評価リターンの平均、ライン 4,000）で
シードごとに救済／対照の維持を判定する。
ADR 版（analyze_adr_ls10000.py、崩壊5本全救済・対照維持）との
対照で ADR の寄与を分離する。

使い方
------
  python3 analyze_sac_ls10000.py

出力:
  plots_sac_ls10000/sac_ls10000_curves.png
  plots_sac_ls10000/sac_ls10000_summary.txt
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NEW_DIR = "./npz_logs_sac_ls10000_halfcheetah"
OUT_DIR = "./plots_sac_ls10000"
LINE = 4000.0
SEEDS = [2, 4, 8, 14, 5, 7]
ROLES = {2: "SAC-only collapsed", 4: "SAC-only collapsed",
         8: "collapsed under all", 14: "collapsed under all",
         5: "control", 7: "control"}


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
    lines = ["Pure SAC + ls10000 summary: window 500k-1M mean, line 4000",
             "baseline: Pure SAC (learning_starts=100) collapsed on "
             "seeds 2/4 (SAC-only) and 8/14 (both methods), "
             "succeeded on seeds 5/7 (existing runs)",
             "ADR + ls10000 reference: collapsed 5/5 rescued "
             "(6: 10,201 / 9: 11,416 / 18: 8,760 / 8: 9,899 / "
             "14: 10,161), controls kept (5: 10,995 / 7: 10,189)"]
    results = {}

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True)
    axes = axes.ravel()

    for ax, seed in zip(axes, SEEDS):
        path = f"{NEW_DIR}/pure_sac_ls10000_halfcheetah_seed{seed}.npz"
        if not os.path.exists(path):
            lines.append(f"seed {seed} ({ROLES[seed]}): MISSING ({path})")
            ax.set_title(f"seed {seed}: missing")
            continue
        d = np.load(path)
        t, r = d["timesteps"], d["returns"]
        wm = window_mean(t, r)
        ent = series_window_mean(d["pi_entropies"])
        alpha_end = float(np.asarray(d["alpha_logs"])[-1])
        results[seed] = wm

        if ROLES[seed] == "control":
            verdict = "control kept" if wm >= LINE else "CONTROL BROKEN"
        else:
            verdict = "RESCUED" if wm >= LINE else "still collapsed"
        lines.append(
            f"seed {seed} ({ROLES[seed]}): 500k-1M mean = {wm:,.1f} -> "
            f"{verdict} | entropy(2nd half) = {ent:.2f}, "
            f"alpha_end = {alpha_end:.3f}")

        ax.plot(t / 1000, r, lw=1.0)
        ax.axhline(LINE, color="gray", ls="--", lw=0.8)
        ax.set_title(f"seed {seed} ({ROLES[seed]}): {wm:,.0f} -> {verdict}")
        ax.set_xlabel("steps (k)")
        ax.set_ylabel("eval return")
        ax.grid(alpha=0.3)

    lines.append("")
    collapsed = [s for s in (2, 4, 8, 14) if s in results]
    rescued = sum(1 for s in collapsed if results[s] >= LINE)
    controls = [s for s in (5, 7) if s in results]
    control_ok = bool(controls) and all(results[s] >= LINE for s in controls)
    lines.append(f"collapsed seeds present: {collapsed}, "
                 f"rescued: {rescued}/{len(collapsed)}, "
                 f"control kept: {control_ok}")
    if len(collapsed) == 4 and rescued == 4 and control_ok:
        lines.append("READING (pre-fixed): ls10000 rescues SAC too -> "
                     "the effect is a data-side condition independent "
                     "of method; ADR's distribution control is not "
                     "the determinant of collapse prevention.")
    elif len(collapsed) == 4 and rescued == 0:
        lines.append("READING (pre-fixed): ls10000 does not rescue SAC "
                     "-> the ADR + ls10000 combination has a specific "
                     "effect.")
    else:
        lines.append("READING (pre-fixed): partial rescue -> effect is "
                     "partial and interacts with method; interpret "
                     "with care.")

    fig.suptitle("Pure SAC with learning_starts=10000")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/sac_ls10000_curves.png", dpi=150)

    text = "\n".join(lines)
    with open(f"{OUT_DIR}/sac_ls10000_summary.txt", "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nSaved {OUT_DIR}/sac_ls10000_curves.png and "
          "sac_ls10000_summary.txt")


if __name__ == "__main__":
    main()
