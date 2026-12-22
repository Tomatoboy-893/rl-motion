import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.makedirs("plots_seed_screen", exist_ok=True)
fig, ax = plt.subplots(figsize=(10,6)); lines=[]
for seed in range(20,27):
    pat=f"npz_logs_sampling_weights{seed}_learn{seed}_pool{seed}_forward_warmup2000_sample104_steps500000_halfcheetah/*.npz"
    files=glob.glob(pat)
    if not files:
        lines.append(f"seed={seed}: MISSING"); continue
    d=np.load(files[0]); t=d["timesteps"]; r=d["returns"]
    m=(t>=300000)&(t<=500000); mean=r[m].mean()
    lines.append(f"seed={seed}: 300k-500k mean {mean:,.1f} ({'rescued' if mean>=4000 else 'collapsed'})")
    ax.plot(t,r,label=f"seed{seed}: {mean:,.0f}")
ax.axhline(4000,color="gray",linestyle="--"); ax.set_xlabel("timesteps"); ax.set_ylabel("eval return"); ax.legend(); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig("plots_seed_screen/seed_screen_curves.png",dpi=200)
open("plots_seed_screen/seed_screen_summary.txt","w").write("\n".join(lines)+"\n")
print("\n".join(lines))
