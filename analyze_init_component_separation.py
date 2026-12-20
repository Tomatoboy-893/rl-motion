"""Summarize initial-weight vs learning-randomness separation.

Fixed pool: seed 8, warmup 2000, forward-removed, draw=0.
Judgment: 500k-1M mean, collapse line 4000.
Known diagonal cells: weights8/learn8 1,931 collapsed;
weights7/learn7 7,862 rescued.

Pre-fixed reading:
- weights7/learn8 rescued and weights8/learn7 collapsed:
  initial weights dominate.
- weights7/learn8 collapsed and weights8/learn7 rescued:
  learning randomness dominates.
- both rescued or both collapsed:
  neither component alone explains the reversal; the combination matters.
Outputs plots_component/component_curves.png and component_summary.txt.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = [
    ("weights7 learn8 pool8 forward-removed",
     "./npz_logs_component_weights7_learn8_pool8_f000_halfcheetah/"
     "component_weights7_learn8_pool8_f000_halfcheetah_seed8.npz"),
    ("weights8 learn7 pool8 forward-removed",
     "./npz_logs_component_weights8_learn7_pool8_f000_halfcheetah/"
     "component_weights8_learn7_pool8_f000_halfcheetah_seed8.npz"),
]
KNOWN = [
    ("weights8 learn8 pool8 forward-removed (known)", 1931.3),
    ("weights7 learn7 pool8 forward-removed (known)", 7862.4),
]


def window_mean(timesteps, returns):
    mask = (timesteps >= 500_000) & (timesteps <= 1_000_000)
    if not mask.any():
        return float("nan"), 0
    return float(returns[mask].mean()), int(mask.sum())


def main():
    os.makedirs("plots_component", exist_ok=True)
    lines = ["init component separation: pool8 forward-removed, warmup 2000, "
             "judgment 500k-1M mean, line 4000"]
    fig, ax = plt.subplots(figsize=(9, 5))
    verdicts = []
    for label, path in RUNS:
        if not os.path.exists(path):
            lines.append(f"{label}: MISSING {path}")
            verdicts.append(None)
            continue
        data = np.load(path)
        ts, ret = data["timesteps"], data["returns"]
        mean, n = window_mean(ts, ret)
        verdict = "rescued" if mean >= 4000 else "collapsed"
        verdicts.append(verdict)
        lines.append(f"{label}: 500k-1M mean {mean:,.1f} ({verdict}, "
                     f"n={n} evals, last step {int(ts.max()):,})")
        ax.plot(ts, ret, label=f"{label}: {mean:,.0f}")
    for label, mean in KNOWN:
        lines.append(f"{label}: 500k-1M mean {mean:,.1f} "
                     f"({'rescued' if mean >= 4000 else 'collapsed'})")
    if verdicts == ["rescued", "collapsed"]:
        lines.append("reading: initial weights dominate")
    elif verdicts == ["collapsed", "rescued"]:
        lines.append("reading: learning randomness dominates")
    elif None not in verdicts:
        lines.append("reading: neither component alone; combination matters")
    ax.axhline(4000, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("timesteps")
    ax.set_ylabel("eval return")
    ax.set_title("initial weights vs learning randomness (pool8 forward-removed)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("plots_component/component_curves.png", dpi=150)
    summary = "\n".join(lines) + "\n"
    with open("plots_component/component_summary.txt", "w") as f:
        f.write(summary)
    print(summary)


if __name__ == "__main__":
    main()
