import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.makedirs("plots_candidate_pair", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(14,6), sharey=True); lines=[]
for ax, seed in zip(axes, [22,24]):
    runs=[
        ("normal", f"npz_logs_sampling_weights{seed}_learn{seed}_pool{seed}_forward_warmup2000_sample104_steps1000000_halfcheetah/*.npz"),
        ("shuffle100", f"npz_logs_transplant_weights{seed}_learn{seed}_pool{seed}_forward_warmup2000_base104_shuffle201_switch100_steps1000000_halfcheetah/*.npz"),
    ]
    for label, pat in runs:
        files=glob.glob(pat)
        if not files:
            lines.append(f"seed={seed} {label}: MISSING"); continue
        d=np.load(files[0]); t=d["timesteps"]; r=d["returns"]
        m=(t>=500000)&(t<=1000000); mean=r[m].mean()
        lines.append(f"seed={seed} {label}: 500k-1M mean {mean:,.1f} ({'rescued' if mean>=4000 else 'collapsed'})")
        ax.plot(t,r,label=f"{label}: {mean:,.0f}")
    ax.axhline(4000,color="gray",linestyle="--"); ax.set_title(f"seed {seed}"); ax.set_xlabel("timesteps"); ax.legend(); ax.grid(alpha=.25)
axes[0].set_ylabel("eval return")
fig.tight_layout(); fig.savefig("plots_candidate_pair/candidate_pair_curves.png",dpi=200)
open("plots_candidate_pair/candidate_pair_summary.txt","w").write("\n".join(lines)+"\n")
print("\n".join(lines))
