import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Shuffle permutations 201/202/203 on collapsed seeds 8/22/24.
# Judgement: 500k-1M mean, line 4000.
os.makedirs("plots_shuffle_permutations", exist_ok=True)
fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
lines = []
for ax, seed in zip(axes, [8, 22, 24]):
    runs = [("normal", f"npz_logs_sampling_weights{seed}_learn{seed}_pool{seed}_forward_warmup2000_sample104_steps1000000_halfcheetah/*.npz")]
    for sh in (201, 202, 203):
        runs.append((f"shuffle{sh}", f"npz_logs_transplant_weights{seed}_learn{seed}_pool{seed}_forward_warmup2000_base104_shuffle{sh}_switch100_steps1000000_halfcheetah/*.npz"))
    for label, pat in runs:
        files = sorted(glob.glob(pat))
        if not files:
            lines.append(f"seed={seed} {label}: MISSING ({pat})")
            continue
        d = np.load(files[0]); t = d["timesteps"]; r = d["returns"]
        m = (t >= 500000) & (t <= 1000000)
        mean = r[m].mean()
        lines.append(f"seed={seed} {label}: 500k-1M mean {mean:,.1f} ({'rescued' if mean >= 4000 else 'collapsed'}, n_eval={int(m.sum())})")
        ax.plot(t, r, label=f"{label}: {mean:,.0f}")
    ax.axhline(4000, color="gray", linestyle="--")
    ax.set_title(f"collapsed seed {seed}")
    ax.set_xlabel("timesteps"); ax.legend(); ax.grid(alpha=.25)
axes[0].set_ylabel("eval return")
fig.tight_layout()
fig.savefig("plots_shuffle_permutations/shuffle_permutations_curves.png", dpi=200)
open("plots_shuffle_permutations/shuffle_permutations_summary.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
