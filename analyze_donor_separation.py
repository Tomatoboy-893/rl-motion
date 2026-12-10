"""
donor prior 分離ランの集計と作図

run_donor_separation_halfcheetah.py の npz を読み、事前に固定した
判定（判定窓 500k–1M の評価リターンの平均、ライン 4,000）で
アームごとに「救済」を判定する。あわせて、分布制御が設計通り
だったか（KL が目標 6.0 付近か、β が生存しているか）を同じ窓で
確認する。

使い方
------
  python3 analyze_donor_separation.py

出力:
  plots_donor_sep/donor_sep_curves.png
  plots_donor_sep/donor_sep_summary.txt

読み分け（事前に固定、run_donor_separation_halfcheetah.py と同一）
------------------------------------------------------------------
- mean_only だけが 4,000 超え → 中心の移動が主因。
- width_only だけが 4,000 超え → 幅の変化が主因。
- 両方とも 4,000 超え → どちらか一方で十分で、この 2 本では
  分離できない（ReDo 介入の redo／random と同じ構造の留保）。
- 両方とも 4,000 未満 → 救済には平均と幅の両方が要るか、seed 6 が
  分岐の境界近くにいて donor 丸ごとの摂動で反転したかのどちらか。
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NEW_DIR = "./npz_logs_donor_sep_halfcheetah"
OUT_DIR = "./plots_donor_sep"
LINE = 4000.0
SEED = 6
ARMS = ["mean_only", "width_only"]
ARM_LABEL = {
    "mean_only": "mean only (donor mean, std 2.0)",
    "width_only": "width only (mean 0, donor std)",
}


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
    lines = ["donor separation summary: window 500k-1M mean, rescue line 4000",
             "seed 6 only (the seed rescued by the full donor prior, 7,833); "
             "full-donor baseline: seed 8 still collapsed at 2,392",
             "mean_only = donor mean, std 2.0 uniform; "
             "width_only = mean 0, donor std"]
    results = {}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)

    for ax, arm in zip(axes, ARMS):
        path = f"{NEW_DIR}/fixed_prior_donorsep_{arm}_seed{SEED}.npz"
        if not os.path.exists(path):
            lines.append(f"{arm}: MISSING ({path})")
            ax.set_title(f"{arm}: missing")
            continue
        d = np.load(path)
        t, r = d["timesteps"], d["returns"]
        wm = window_mean(t, r)
        kl = series_window_mean(d["kl_values"])
        beta_end = float(np.asarray(d["beta_logs"])[-1])
        ent = series_window_mean(d["pi_entropies"])
        results[arm] = wm

        verdict = "RESCUED" if wm >= LINE else "still collapsed"
        lines.append(
            f"{arm} (seed {SEED}): 500k-1M mean = {wm:,.1f} -> {verdict} | "
            f"KL(2nd half) = {kl:.2f} (target 6.0), beta_end = {beta_end:.3f}, "
            f"entropy(2nd half) = {ent:.2f}")

        ax.plot(t / 1000, r, lw=1.0)
        ax.axhline(LINE, color="gray", ls="--", lw=0.8)
        ax.set_title(f"{ARM_LABEL[arm]}: {wm:,.0f} -> {verdict}")
        ax.set_xlabel("steps (k)")
        ax.set_ylabel("eval return")
        ax.grid(alpha=0.3)

    mean_ok = results.get("mean_only", 0.0) >= LINE
    width_ok = results.get("width_only", 0.0) >= LINE
    lines.append("")
    if "mean_only" not in results or "width_only" not in results:
        lines.append("READING (pre-fixed): incomplete — run the missing arm "
                     "before reading.")
    elif mean_ok and not width_ok:
        lines.append("READING (pre-fixed): mean shift is the main driver "
                     "(mean_only rescued, width_only did not).")
    elif width_ok and not mean_ok:
        lines.append("READING (pre-fixed): width change is the main driver "
                     "(width_only rescued, mean_only did not).")
    elif mean_ok and width_ok:
        lines.append("READING (pre-fixed): either part alone suffices — "
                     "the two arms do not separate the driver "
                     "(same reservation as the ReDo redo/random result).")
    else:
        lines.append("READING (pre-fixed): neither part alone reproduces "
                     "the rescue — the full donor effect needs both "
                     "together, or seed 6 sat near the branch boundary "
                     "and flipped on the full-donor perturbation.")

    fig.suptitle("Donor prior separation on seed 6: mean-only vs width-only")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/donor_sep_curves.png", dpi=150)

    text = "\n".join(lines)
    with open(f"{OUT_DIR}/donor_sep_summary.txt", "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nSaved {OUT_DIR}/donor_sep_curves.png and donor_sep_summary.txt")


if __name__ == "__main__":
    main()
