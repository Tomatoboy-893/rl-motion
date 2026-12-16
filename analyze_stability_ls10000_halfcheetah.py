"""HalfCheetah ls10000 stability (variance) analysis: ADR vs SAC.

Question: under learning_starts=10000 (collapse prevented), is ADR's
final-level seed-to-seed variance smaller than SAC's?
Pre-fixed metrics: final level = 500k-1M eval mean; variance ratio
(ADR/SAC), IQR ratio, SD, CV, paired wins, mean diff.
Seeds: existing common 8,14,5,7 plus fresh 20-29 (paired).
Reads npz_logs_adr_ls10000_halfcheetah/fixed_prior_ls10000_halfcheetah_seed{s}.npz
and npz_logs_sac_ls10000_halfcheetah/*.npz (name probed).
Output: plots_stability_ls10000/stability_summary.txt + curves png.
"""
import glob
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = [8, 14, 5, 7] + list(range(20, 30))
OUT_DIR = "./plots_stability_ls10000"


def load(method, seed):
    if method == "adr":
        pats = [f"./npz_logs_adr_ls10000_halfcheetah/"
                f"fixed_prior_ls10000_halfcheetah_seed{seed}.npz"]
    else:
        pats = glob.glob(f"./npz_logs_sac_ls10000_halfcheetah/*seed{seed}.npz")
    for p in pats:
        if os.path.exists(p):
            return np.load(p)
    return None


def final_level(d):
    t, r = d["timesteps"], d["returns"]
    m = (t >= 500_000) & (t <= 1_000_000)
    return float(r[m].mean())


def stats(v):
    v = np.asarray(v, dtype=float)
    q1, q3 = np.percentile(v, [25, 75])
    return dict(n=len(v), mean=float(v.mean()), sd=float(v.std(ddof=1)),
                var=float(v.var(ddof=1)), iqr=float(q3 - q1),
                cv=float(v.std(ddof=1) / v.mean()),
                lo=float(v.min()), hi=float(v.max()))


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    vals = {"adr": {}, "sac": {}}
    curves = {"adr": {}, "sac": {}}
    for method in vals:
        for seed in SEEDS:
            d = load(method, seed)
            if d is None:
                print(f"MISSING {method} seed {seed}")
                continue
            vals[method][seed] = final_level(d)
            curves[method][seed] = (d["timesteps"], d["returns"])
    lines = ["HalfCheetah-v5 ls10000 stability: ADR vs SAC",
             f"seeds paired: {SEEDS}", ""]
    for seed in SEEDS:
        a = vals["adr"].get(seed)
        s = vals["sac"].get(seed)
        lines.append(f"seed {seed}: ADR {a if a is None else round(a,1)} "
                     f"SAC {s if s is None else round(s,1)}")
    lines.append("")
    paired = [s for s in SEEDS if s in vals["adr"] and s in vals["sac"]]
    for label, seeds in (("existing common 4", [8, 14, 5, 7]),
                         ("fresh 10", list(range(20, 30))),
                         ("all paired", paired)):
        use = [s for s in seeds if s in vals["adr"] and s in vals["sac"]]
        if len(use) < 2:
            lines.append(f"[{label}] not enough pairs ({len(use)})")
            continue
        sa = stats([vals["adr"][s] for s in use])
        ss = stats([vals["sac"][s] for s in use])
        wins = sum(1 for s in use if vals["adr"][s] > vals["sac"][s])
        lines.append(f"[{label}] n={len(use)} paired ADR wins {wins}/{len(use)}")
        lines.append(f"  ADR mean={sa['mean']:.0f} sd={sa['sd']:.0f} "
                     f"var={sa['var']:.0f} IQR={sa['iqr']:.0f} CV={sa['cv']:.3f} "
                     f"range={sa['lo']:.0f}-{sa['hi']:.0f}")
        lines.append(f"  SAC mean={ss['mean']:.0f} sd={ss['sd']:.0f} "
                     f"var={ss['var']:.0f} IQR={ss['iqr']:.0f} CV={ss['cv']:.3f} "
                     f"range={ss['lo']:.0f}-{ss['hi']:.0f}")
        lines.append(f"  variance ratio ADR/SAC={sa['var']/ss['var']:.3f} "
                     f"IQR ratio={sa['iqr']/ss['iqr']:.3f} "
                     f"mean diff={sa['mean']-ss['mean']:+.0f}")
    lines.append("")
    lines.append("Reading (pre-fixed): variance/IQR ratio clearly <1 in "
                 "fresh 10 -> ADR more stable under ls10000 in HalfCheetah. "
                 "Ratio near/above 1 -> no stability claim. "
                 "Mean superiority is a separate axis.")
    text = "\n".join(lines)
    print(text)
    with open(f"{OUT_DIR}/stability_summary.txt", "w") as f:
        f.write(text + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for ax, method, title in zip(axes, ("adr", "sac"),
                                 ("Senior ADR + ls10000 (HalfCheetah-v5)",
                                  "Pure SAC + ls10000 (HalfCheetah-v5)")):
        for seed, (t, r) in sorted(curves[method].items()):
            ax.plot(t / 1000, r, alpha=0.5, label=f"seed {seed}")
        ax.set_title(title)
        ax.set_xlabel("steps (k)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, ncol=2)
    axes[0].set_ylabel("eval return")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/stability_curves.png", dpi=150)
    print(f"saved {OUT_DIR}/stability_curves.png")


if __name__ == "__main__":
    main()
