"""Summarize buffer-sampling-seed runs on the collapsing cell.

Fixed: weights8, learn8, pool8 forward-removed, warmup 2000.
Judgment: 500k-1M mean, collapse line 4000. Known ordinary sampling: 1,931.
Pre-fixed reading: any rescued run means sampling draw alone can flip
outcome; all collapsed means sampling draw alone did not flip it in the
tested draws.
Outputs plots_sampling/sampling_curves.png and sampling_summary.txt.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SAMPLE_SEEDS = [101, 102, 103]

def window_mean(ts, ret):
    mask = (ts >= 500_000) & (ts <= 1_000_000)
    return (float(ret[mask].mean()), int(mask.sum())) if mask.any() else (float("nan"), 0)

def main():
    os.makedirs("plots_sampling", exist_ok=True)
    lines = ["buffer sampling seed: weights8 learn8 pool8 forward-removed, warmup 2000, judgment 500k-1M mean, line 4000",
             "known ordinary sampling: 500k-1M mean 1,931.3 (collapsed)"]
    fig, ax = plt.subplots(figsize=(9, 5))
    verdicts = []
    for seed in SAMPLE_SEEDS:
        tag = f"sampling_weights8_learn8_pool8_f000_sample{seed}"
        path = f"./npz_logs_{tag}_halfcheetah/{tag}_halfcheetah_seed8.npz"
        if not os.path.exists(path):
            lines.append(f"sample={seed}: MISSING {path}")
            continue
        data = np.load(path); ts, ret = data["timesteps"], data["returns"]
        mean, n = window_mean(ts, ret)
        verdict = "rescued" if mean >= 4000 else "collapsed"
        verdicts.append(verdict)
        lines.append(f"sample={seed}: 500k-1M mean {mean:,.1f} ({verdict}, n={n} evals, last step {int(ts.max()):,})")
        ax.plot(ts, ret, label=f"sample={seed}: {mean:,.0f}")
    if verdicts and "rescued" in verdicts:
        lines.append("reading: sampling draw alone can flip outcome")
    elif verdicts:
        lines.append("reading: sampling draw alone did not flip outcome in tested draws")
    ax.axhline(4000, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("timesteps"); ax.set_ylabel("eval return")
    ax.set_title("buffer sampling seed only (weights8, pool8 forward-removed)")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig("plots_sampling/sampling_curves.png", dpi=150)
    summary = "\n".join(lines) + "\n"
    open("plots_sampling/sampling_summary.txt", "w").write(summary)
    print(summary)

if __name__ == "__main__":
    main()
