import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
arms=[(i,p) for i in (8,7) for p in (8,7)]
os.makedirs("plots_swap",exist_ok=True); lines=[]; plt.figure(figsize=(10,6))
for i,p in arms:
    label=f"init{i} pool{p}"
    path=f"./npz_logs_titration_swap_init{i}_pool{p}_halfcheetah/titration_swap_init{i}_pool{p}_halfcheetah_seed8.npz"
    if not os.path.exists(path): lines.append(f"{label}: missing"); continue
    d=np.load(path); t=d["timesteps"]; r=d["returns"]; m=(t>=500000)&(t<=1000000); mean=float(r[m].mean())
    lines.append(f"{label}: window500k-1M mean={mean:.1f} {'rescued' if mean>4000 else 'collapsed'}")
    plt.plot(t/1000,r,label=f"{label} ({mean:,.0f})")
plt.axhline(4000,color="gray",ls="--",lw=1); plt.xlabel("steps (k)"); plt.ylabel("eval return")
plt.title("init x pool swap ls=2000"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig("plots_swap/swap_curves.png",dpi=150)
open("plots_swap/swap_summary.txt","w").write("\n".join(lines)+"\n"); print("\n".join(lines))
