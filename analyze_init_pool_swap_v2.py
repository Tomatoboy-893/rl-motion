"""Summarize init x pool swap v2 runs (init7 x pool8, frac=0 and frac=1).

Judgment fixed in advance: mean eval return over 500k-1M steps, line 4000.
Known cells (init8 x pool8): intact 8,059 rescued; forward-removed 1,931 collapsed.
Reading: frac=0 rescued -> init side can overcome the same forward-removed pool;
frac=0 collapsed -> pool content dominates regardless of init side;
frac=1 collapsed -> suspect procedure/combination, hold interpretation of frac=0.
Outputs plots_swap_v2/swap_v2_curves.png and plots_swap_v2/swap_v2_summary.txt
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = [
    ("init7 pool8 forward-removed (frac=0)",
     "./npz_logs_titration_swap_init7_pool8_f000_halfcheetah/"
     "titration_swap_init7_pool8_f000_halfcheetah_seed8.npz"),
    ("init7 pool8 intact (frac=1)",
     "./npz_logs_titration_swap_init7_pool8_f100_halfcheetah/"
     "titration_swap_init7_pool8_f100_halfcheetah_seed8.npz"),
]
KNOWN = [("init8 pool8 forward-removed (known)", 1931.3),
         ("init8 pool8 intact (known)", 8059.0)]


def window_mean(timesteps, returns):
    mask = (timesteps >= 500_000) & (timesteps <= 1_000_000)
    if not mask.any():
        return float("nan"), 0
    return float(returns[mask].mean()), int(mask.sum())


def main():
    os.makedirs("plots_swap_v2", exist_ok=True)
    lines = ["init x pool swap v2: init7 x pool8, warmup 2000, "
             "judgment 500k-1M mean, line 4000"]
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, path in RUNS:
        if not os.path.exists(path):
            lines.append(f"{label}: MISSING {path}")
            continue
        data = np.load(path)
        ts, ret = data["timesteps"], data["returns"]
        mean, n = window_mean(ts, ret)
        verdict = "rescued" if mean >= 4000 else "collapsed"
        lines.append(f"{label}: 500k-1M mean {mean:,.1f} ({verdict}, "
                     f"n={n} evals, last step {int(ts.max()):,})")
        ax.plot(ts, ret, label=f"{label}: {mean:,.0f}")
    for label, mean in KNOWN:
        lines.append(f"{label}: 500k-1M mean {mean:,.1f} "
                     f"({'rescued' if mean >= 4000 else 'collapsed'})")
    ax.axhline(4000, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("timesteps")
    ax.set_ylabel("eval return")
    ax.set_title("init7 x pool8 swap v2 (forward-removed vs intact)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("plots_swap_v2/swap_v2_curves.png", dpi=150)
    summary = "\n".join(lines) + "\n"
    with open("plots_swap_v2/swap_v2_summary.txt", "w") as f:
        f.write(summary)
    print(summary)


if __name__ == "__main__":
    main()
