import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("plots_concentration", exist_ok=True)
fig, ax = plt.subplots(figsize=(10, 5))
lines = []
for order in ("concentrated", "dispersed"):
    for variant in (301, 302, 303, 304):
        pat = (f"npz_logs_concentration_{order}_variant{variant}"
               f"_steps1000000_halfcheetah/*.npz")
        files = sorted(glob.glob(pat))
        if not files:
            lines.append(f"{order} variant={variant}: MISSING")
            continue
        d = np.load(files[0]); t = d["timesteps"]; r = d["returns"]
        m = (t >= 500000) & (t <= 1000000)
        mean = r[m].mean()
        lines.append(f"{order} variant={variant}: 500k-1M mean {mean:,.1f} "
                     f"({'rescued' if mean >= 4000 else 'collapsed'}, "
                     f"n_eval={int(m.sum())})")
        ax.plot(t, r, label=f"{order}{variant}: {mean:,.0f}")
ax.axhline(4000, color="gray", linestyle="--")
ax.set_xlabel("timesteps"); ax.set_ylabel("eval return")
ax.set_title("collapsed seed 8: concentrated vs dispersed order")
ax.legend(); ax.grid(alpha=.25)
fig.tight_layout()
fig.savefig("plots_concentration/concentration_curves.png", dpi=200)
open("plots_concentration/concentration_summary.txt", "w").write(
    "\n".join(lines) + "\n")
print("\n".join(lines))
