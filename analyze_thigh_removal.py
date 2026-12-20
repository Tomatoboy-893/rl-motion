import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
arms=[
 ("forward removal", "./npz_logs_content_forward_halfcheetah/content_forward_halfcheetah_seed8.npz"),
 ("random removal", "./npz_logs_content_random_halfcheetah/content_random_halfcheetah_seed8.npz"),
 ("thigh draw0", "./npz_logs_titration_thigh_draw0_halfcheetah/titration_thigh_draw0_halfcheetah_seed8.npz"),
 ("thigh draw1", "./npz_logs_titration_thigh_draw1_halfcheetah/titration_thigh_draw1_halfcheetah_seed8.npz"),
]
os.makedirs("plots_thigh",exist_ok=True); lines=[]; plt.figure(figsize=(10,6))
for label,path in arms:
    if not os.path.exists(path): lines.append(f"{label}: missing"); continue
    d=np.load(path); t=d["timesteps"]; r=d["returns"]; m=(t>=500000)&(t<=1000000); mean=float(r[m].mean())
    lines.append(f"{label}: window500k-1M mean={mean:.1f} {'rescued' if mean>4000 else 'collapsed'}")
    plt.plot(t/1000,r,label=f"{label} ({mean:,.0f})")
plt.axhline(4000,color="gray",ls="--",lw=1); plt.xlabel("steps (k)"); plt.ylabel("eval return")
plt.title("seed 8 thigh-velocity removal ls=2000"); plt.legend(); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig("plots_thigh/thigh_curves.png",dpi=150)
open("plots_thigh/thigh_summary.txt","w").write("\n".join(lines)+"\n"); print("\n".join(lines))
