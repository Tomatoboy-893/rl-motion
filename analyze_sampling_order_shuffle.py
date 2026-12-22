import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.makedirs("plots_shuffle", exist_ok=True)
fig, ax = plt.subplots(figsize=(10,6)); lines=[]
for switch in [100,1000]:
    pat=f"npz_logs_transplant_weights8_learn8_pool8_forward_warmup2000_base104_shuffle201_switch{switch}_halfcheetah/*.npz"
    files=glob.glob(pat)
    if not files:
        lines.append(f"base=104 shuffle=201 switch={switch}: MISSING"); continue
    d=np.load(files[0]); t=d["timesteps"]; r=d["returns"]
    m=(t>=500000)&(t<=1000000); mean=r[m].mean()
    lines.append(f"base=104 shuffle=201 switch={switch}: 500k-1M mean {mean:,.1f} ({'rescued' if mean>=4000 else 'collapsed'})")
    ax.plot(t,r,label=f"switch{switch}: {mean:,.0f}")
ax.axhline(4000,color="gray",linestyle="--"); ax.set_xlabel("timesteps"); ax.set_ylabel("eval return"); ax.legend(); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig("plots_shuffle/shuffle_curves.png",dpi=200)
open("plots_shuffle/shuffle_summary.txt","w").write("\n".join(lines)+"\n")
print("\n".join(lines))
