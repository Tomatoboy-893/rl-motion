import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.makedirs("plots_ls100_shuffle", exist_ok=True)
fig, ax = plt.subplots(figsize=(10,6)); lines=[]
for label,pat in [
 ("baseline","npz_logs_sampling_weights2_learn2_pool2_intact_warmup100_sample104_steps500000_halfcheetah/*.npz"),
 ("shuffle100","npz_logs_transplant_weights2_learn2_pool2_intact_warmup100_base104_shuffle201_switch100_steps500000_halfcheetah/*.npz")]:
    files=glob.glob(pat)
    if not files:
        lines.append(f"{label}: MISSING"); continue
    d=np.load(files[0]); t=d["timesteps"]; r=d["returns"]
    m=(t>=300000)&(t<=500000); mean=r[m].mean()
    lines.append(f"{label}: 300k-500k mean {mean:,.1f}")
    ax.plot(t,r,label=f"{label}: {mean:,.0f}")
ax.axhline(4000,color="gray",linestyle="--"); ax.set_xlabel("timesteps"); ax.set_ylabel("eval return"); ax.legend(); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig("plots_ls100_shuffle/ls100_shuffle_curves.png",dpi=200)
open("plots_ls100_shuffle/ls100_shuffle_summary.txt","w").write("\n".join(lines)+"\n")
print("\n".join(lines))
