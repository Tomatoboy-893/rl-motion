"""Summarize buffer-sampling-seed runs.

Fixed across arms: HalfCheetah-v5, Pure SAC, weights8, learn8, pool8.
Only the replay-buffer sampling seed differs. Judgment: 500k-1M mean,
collapse line 4000.

Pre-fixed reading (existence, not a rescue rate):
  - at least one rescued AND at least one collapsed among the seeded
    arms: sampling draw alone can flip outcome on this fixed cell.
  - all arms the same verdict: no flip in the tested draws; this does
    not bound how often a flip would occur over other draws.

Usage:
  python3 analyze_buffer_sampling_seed.py warmup=100 mode=intact samples=100,101
  python3 analyze_buffer_sampling_seed.py warmup=2000 mode=forward samples=101,102,103
Outputs plots_sampling/sampling_curves.png and sampling_summary.txt.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WARMUP = 100
MODE = "intact"
SAMPLES = ["100", "101"]
for arg in sys.argv[1:]:
    if arg.startswith("warmup="):
        WARMUP = int(arg.split("=", 1)[1])
    elif arg.startswith("mode="):
        MODE = arg.split("=", 1)[1]
    elif arg.startswith("samples="):
        SAMPLES = [s.strip() for s in arg.split("=", 1)[1].split(",") if s.strip()]
assert MODE in ("forward", "intact"), "mode must be forward or intact"
assert WARMUP in (100, 2000), "warmup must be 100 or 2000"


def tag_for(sample):
    # Must match TAG in run_buffer_sampling_seed.py exactly.
    return (f"sampling_weights8_learn8_pool8_{MODE}_warmup{WARMUP}_"
            f"sample{sample}")


def window_mean(ts, ret):
    mask = (ts >= 500_000) & (ts <= 1_000_000)
    return (float(ret[mask].mean()), int(mask.sum())) if mask.any() else (float("nan"), 0)


def main():
    os.makedirs("plots_sampling", exist_ok=True)
    lines = [f"buffer sampling seed: weights8 learn8 pool8 mode={MODE} "
             f"warmup={WARMUP}, judgment 500k-1M mean, line 4000"]
    fig, ax = plt.subplots(figsize=(9, 5))
    verdicts = []
    for sample in SAMPLES:
        tag = tag_for(sample)
        path = f"./npz_logs_{tag}_halfcheetah/{tag}_halfcheetah_seed8.npz"
        if not os.path.exists(path):
            lines.append(f"sample={sample}: MISSING {path}")
            continue
        data = np.load(path)
        ts, ret = data["timesteps"], data["returns"]
        mean, n = window_mean(ts, ret)
        if n == 0:
            lines.append(f"sample={sample}: judgment window not reached "
                         f"(last step {int(ts.max()):,}); not counted")
            ax.plot(ts, ret, label=f"sample={sample}: interim")
            continue
        verdict = "rescued" if mean >= 4000 else "collapsed"
        verdicts.append(verdict)
        lines.append(f"sample={sample}: 500k-1M mean {mean:,.1f} "
                     f"({verdict}, n={n} evals, last step {int(ts.max()):,})")
        ax.plot(ts, ret, label=f"sample={sample}: {mean:,.0f}")
    if "rescued" in verdicts and "collapsed" in verdicts:
        lines.append("reading: sampling draw alone flipped outcome on "
                     "this fixed cell (existence only, not a rate)")
    elif verdicts:
        lines.append("reading: no flip among tested draws "
                     f"({', '.join(verdicts)}); flip frequency unmeasured")
    else:
        lines.append("reading: no completed arm in judgment window yet")
    ax.axhline(4000, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("timesteps")
    ax.set_ylabel("eval return")
    ax.set_title(f"buffer sampling seed only (weights8, pool8 {MODE}, "
                 f"warmup{WARMUP})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("plots_sampling/sampling_curves.png", dpi=150)
    summary = "\n".join(lines) + "\n"
    open("plots_sampling/sampling_summary.txt", "w").write(summary)
    print(summary)


if __name__ == "__main__":
    main()
