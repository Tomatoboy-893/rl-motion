import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
os.makedirs("plots_transplant", exist_ok=True)
fig, ax = plt.subplots(figsize=(10,6))
lines=[]
for base,donor,switch in [(101,104,100),(104,101,100),(101,104,1000),(104,101,1000)]:
    pat=f"npz_logs_transplant_weights8_learn8_pool8_forward_warmup2000_base{base}_donor{donor}_switch{switch}_halfcheetah/*.npz"
    files=glob.glob(pat)
    if not files:
        lines.append(f"base={base} donor={donor} switch={switch}: MISSING"); continue
    d=np.load(files[0]); t=d["timesteps"]; r=d["returns"]
    m=(t>=500000)&(t<=1000000); mean=r[m].mean() if m.any() else float("nan")
    verdict="rescued" if mean>=4000 else "collapsed"
    lines.append(f"base={base} donor={donor} switch={switch}: 500k-1M mean {mean:,.1f} ({verdict})")
    ax.plot(t,r,label=f"base{base} donor{donor} switch{switch}: {mean:,.0f}")
ax.axhline(4000,color="gray",linestyle="--"); ax.set_xlabel("timesteps"); ax.set_ylabel("eval return"); ax.legend(); ax.grid(alpha=.25)
fig.tight_layout(); fig.savefig("plots_transplant/transplant_curves.png",dpi=200)
open("plots_transplant/transplant_summary.txt","w").write("\n".join(lines)+"\n")
print("\n".join(lines))
