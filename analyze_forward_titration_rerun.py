import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

arms = [
    ("f000 orig", "./npz_logs_content_forward_halfcheetah/content_forward_halfcheetah_seed8.npz"),
    ("f025 orig", "./npz_logs_titration_f025_halfcheetah/titration_f025_halfcheetah_seed8.npz"),
    ("f025 draw1", "./npz_logs_titration_f025_draw1_halfcheetah/titration_f025_draw1_halfcheetah_seed8.npz"),
    ("f050 orig", "./npz_logs_titration_f050_halfcheetah/titration_f050_halfcheetah_seed8.npz"),
    ("f050 draw1", "./npz_logs_titration_f050_draw1_halfcheetah/titration_f050_draw1_halfcheetah_seed8.npz"),
    ("f100 orig", "./npz_logs_titration_f100_halfcheetah/titration_f100_halfcheetah_seed8.npz"),
]
os.makedirs("plots_titration_rerun", exist_ok=True)
lines=[]
plt.figure(figsize=(10,6))
for label,path in arms:
    if not os.path.exists(path):
        lines.append(f"{label}: missing {path}"); continue
    d=np.load(path); t=d["timesteps"]; r=d["returns"]
    m=(t>=500000)&(t<=1000000); mean=float(r[m].mean())
    verdict="rescued" if mean>4000 else "collapsed"
    lines.append(f"{label}: window500k-1M mean={mean:.1f} {verdict}")
    plt.plot(t/1000,r,label=f"{label} ({mean:,.0f})")
plt.axhline(4000,color="gray",ls="--",lw=1)
plt.xlabel("steps (k)"); plt.ylabel("eval return")
plt.title("seed 8 forward titration rerun draw1 ls=2000")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("plots_titration_rerun/titration_rerun_curves.png",dpi=150)
open("plots_titration_rerun/titration_rerun_summary.txt","w").write("\n".join(lines)+"\n")
print("\n".join(lines))
