"""Summarize seed-8 weights applied to rescued forward-removed pools.

Pools 2, 4, 14; warmup 2000; forward-removed; judgment 500k-1M, line 4000.
Known own-init cells: seed2 6,291 rescued; seed4 8,220 rescued;
seed14 9,421 rescued. Seed8 pool with weights8 collapsed 1,931.

Pre-fixed reading:
- all collapse: seed-8 weights are generally fragile without forward data.
- all rescued: fragility is specific to the seed-8 pool combination.
- mixed: dependence varies by pool; no single-side explanation.
Outputs plots_cross/cross_curves.png and cross_summary.txt.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = [
    (2, 6291), (4, 8220), (14, 9421),
]


def window_mean(ts, ret):
    mask = (ts >= 500_000) & (ts <= 1_000_000)
    return (float(ret[mask].mean()), int(mask.sum())) if mask.any() else (float("nan"), 0)


def main():
    os.makedirs("plots_cross", exist_ok=True)
    lines = ["cross-pool weights8: pools 2/4/14 forward-removed, warmup 2000, "
             "judgment 500k-1M mean, line 4000"]
    fig, ax = plt.subplots(figsize=(9, 5))
    verdicts = []
    for pool, known in RUNS:
        path = (f"./npz_logs_cross_weights8_learn{pool}_pool{pool}_f000_halfcheetah/"
                f"cross_weights8_learn{pool}_pool{pool}_f000_halfcheetah_seed{pool}.npz")
        label = f"weights8 pool{pool} forward-removed"
        if not os.path.exists(path):
            lines.append(f"{label}: MISSING {path}")
            verdicts.append(None)
            continue
        data = np.load(path)
        ts, ret = data["timesteps"], data["returns"]
        mean, n = window_mean(ts, ret)
        verdict = "rescued" if mean >= 4000 else "collapsed"
        verdicts.append(verdict)
        lines.append(f"{label}: 500k-1M mean {mean:,.1f} ({verdict}, n={n}, "
                     f"last step {int(ts.max()):,}); own-init known {known:,} rescued")
        ax.plot(ts, ret, label=f"{label}: {mean:,.0f}")
    if None not in verdicts:
        if all(v == "collapsed" for v in verdicts):
            lines.append("reading: seed-8 weights generally fragile")
        elif all(v == "rescued" for v in verdicts):
            lines.append("reading: fragility specific to seed-8 pool combination")
        else:
            lines.append("reading: mixed; dependence varies by pool")
    ax.axhline(4000, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("timesteps")
    ax.set_ylabel("eval return")
    ax.set_title("seed-8 weights on rescued forward-removed pools")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("plots_cross/cross_curves.png", dpi=150)
    summary = "\n".join(lines) + "\n"
    with open("plots_cross/cross_summary.txt", "w") as f:
        f.write(summary)
    print(summary)


if __name__ == "__main__":
    main()
