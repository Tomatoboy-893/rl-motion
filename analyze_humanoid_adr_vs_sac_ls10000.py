"""
他環境 ADR 対 SAC（両手法 ls10000）の集計

判定（事前に固定、run_humanoid_adr_vs_sac_ls10000.py と同じ）
------------------------------------------------------------
- 主指標1（最終水準）: 500k–1M 評価リターン平均。シード対応の勝敗と
  平均差、両手法の平均・中央値・IQM。
- 主指標2（立ち上がり）: 0–500k と 0–1M の AUC。シード対応の勝敗と
  平均差。
- 副指標: KL・β・エントロピー終端値。低水準張り付きは記述のみ。
- n=5 対応比較。統計的有意性は主張しない。

使い方: python3 analyze_humanoid_adr_vs_sac_ls10000.py env=humanoid
  （env は humanoid / ant / walker2d。省略時は humanoid）
出力: plots_{env}_adr_vs_sac_ls10000/
  {env}_adr_vs_sac_curves.png / {env}_adr_vs_sac_summary.txt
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
assert ENV_KEY in ENV_MAP, f"env must be one of {list(ENV_MAP)}"
ENV_ID = ENV_MAP[ENV_KEY]
LOG_DIR = f"./npz_logs_{ENV_KEY}_adr_vs_sac_ls10000"
OUT_DIR = f"./plots_{ENV_KEY}_adr_vs_sac_ls10000"
SEEDS = [0, 1, 2, 3, 4]
METHODS = ("adr", "sac")

_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def load(method, seed):
    path = f"{LOG_DIR}/{method}_ls10000_{ENV_KEY}_seed{seed}.npz"
    if not os.path.exists(path):
        return None
    return np.load(path)


def window_mean(t, r, lo, hi):
    mask = (t >= lo) & (t <= hi)
    return float(r[mask].mean()) if mask.any() else float("nan")


def auc(t, r, hi):
    mask = t <= hi
    if mask.sum() < 2:
        return float("nan")
    return float(_trapezoid(r[mask], t[mask]))


def iqm(values):
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    lo, hi = n // 4, n - n // 4
    return float(v[lo:hi].mean()) if hi > lo else float(v.mean())


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = {(m, s): load(m, s) for m in METHODS for s in SEEDS}

    lines = []
    lines.append(f"{ENV_ID} ADR vs SAC (both learning_starts=10000)")
    lines.append("seeds 0-4 paired, 1M steps each, eval every 5k / 5 episodes")
    lines.append("")

    metrics = {}
    for method in METHODS:
        for seed in SEEDS:
            d = data[(method, seed)]
            if d is None:
                lines.append(f"{method} seed {seed}: MISSING")
                continue
            t, r = d["timesteps"], d["returns"]
            m = {
                "final": window_mean(t, r, 500_000, 1_000_000),
                "auc500k": auc(t, r, 500_000),
                "auc1m": auc(t, r, 1_000_000),
            }
            if "pi_entropies" in d and len(d["pi_entropies"]):
                m["entropy_end"] = float(np.mean(d["pi_entropies"][-1000:]))
            if method == "adr" and "kl_values" in d and len(d["kl_values"]):
                m["kl_end"] = float(np.mean(d["kl_values"][-1000:]))
                m["beta_end"] = float(d["beta_logs"][-1])
            metrics[(method, seed)] = m
            extra = ""
            if "kl_end" in m:
                extra = (f" KL_end={m['kl_end']:.2f} "
                         f"beta_end={m['beta_end']:.3f}")
            if "entropy_end" in m:
                extra += f" entropy_end={m['entropy_end']:.2f}"
            lines.append(
                f"{method} seed {seed}: final(500k-1M)={m['final']:.1f} "
                f"AUC0-500k={m['auc500k']:.3e} AUC0-1M={m['auc1m']:.3e}"
                f"{extra}")
    lines.append("")

    for key, label in (("final", "final level 500k-1M mean"),
                       ("auc500k", "ramp-up AUC 0-500k"),
                       ("auc1m", "AUC 0-1M")):
        pairs = [(metrics[("adr", s)][key], metrics[("sac", s)][key])
                 for s in SEEDS
                 if ("adr", s) in metrics and ("sac", s) in metrics]
        if not pairs:
            lines.append(f"{label}: no complete pairs")
            continue
        adr_vals = [p[0] for p in pairs]
        sac_vals = [p[1] for p in pairs]
        wins = sum(1 for a, s in pairs if a > s)
        lines.append(
            f"{label}: ADR mean={np.mean(adr_vals):.4g} "
            f"median={np.median(adr_vals):.4g} IQM={iqm(adr_vals):.4g} | "
            f"SAC mean={np.mean(sac_vals):.4g} "
            f"median={np.median(sac_vals):.4g} IQM={iqm(sac_vals):.4g} | "
            f"paired ADR wins {wins}/{len(pairs)}, "
            f"mean paired diff (ADR-SAC)="
            f"{np.mean(np.array(adr_vals) - np.array(sac_vals)):.4g}")
    lines.append("")
    lines.append("Reading (pre-fixed): ADR wins both final level and "
                 "ramp-up -> distribution-side environment where ADR "
                 "helps. Tie or SAC ahead -> distribution control does "
                 "not reach performance on Humanoid either. Split -> "
                 "report each axis separately, no overall superiority. "
                 "n=5 paired; no significance claim.")

    summary = "\n".join(lines)
    print(summary)
    with open(f"{OUT_DIR}/{ENV_KEY}_adr_vs_sac_summary.txt", "w") as f:
        f.write(summary + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, method in zip(axes, METHODS):
        curves = []
        for seed in SEEDS:
            d = data[(method, seed)]
            if d is None:
                continue
            t, r = d["timesteps"] / 1000.0, d["returns"]
            ax.plot(t, r, alpha=0.45, linewidth=1, label=f"seed {seed}")
            curves.append((t, r))
        if curves:
            grid = curves[0][0]
            stacked = np.vstack([np.interp(grid, t, r) for t, r in curves])
            ax.plot(grid, stacked.mean(axis=0), color="black", linewidth=2,
                    label="mean")
            ax.fill_between(grid, stacked.mean(axis=0) - stacked.std(axis=0),
                            stacked.mean(axis=0) + stacked.std(axis=0),
                            color="black", alpha=0.12)
        ax.set_title(f"{'Senior ADR' if method == 'adr' else 'Pure SAC'}"
                     f" + ls10000 ({ENV_ID})")
        ax.set_xlabel("steps (k)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("eval return")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/{ENV_KEY}_adr_vs_sac_curves.png", dpi=150)
    print(f"Saved to {OUT_DIR}/{ENV_KEY}_adr_vs_sac_curves.png")


if __name__ == "__main__":
    main()
