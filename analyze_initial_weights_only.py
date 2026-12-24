import glob, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (1)初期値だけ変更 seed22/24 の正式判定（500k-1M平均、ライン4,000）
# 通常抽選・順番シャッフルと並べて、(1)と(3)のどちらでも反転したかを見る図にする。
os.makedirs("plots_initial_weights_only", exist_ok=True)
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
lines = []
for ax, seed in zip(axes, [22, 24]):
    runs = [
        ("normal (collapsed)", f"npz_logs_sampling_weights{seed}_learn{seed}_pool{seed}_forward_warmup2000_sample104_steps1000000_halfcheetah/*.npz"),
        ("shuffle first100", f"npz_logs_transplant_weights{seed}_learn{seed}_pool{seed}_forward_warmup2000_base104_shuffle201_switch100_steps1000000_halfcheetah/*.npz"),
        ("weights7 only", f"npz_logs_sampling_weights7_learn{seed}_pool{seed}_forward_warmup2000_sample104_steps1000000_halfcheetah/*.npz"),
    ]
    for label, pat in runs:
        files = sorted(glob.glob(pat))
        if not files:
            lines.append(f"seed={seed} {label}: MISSING ({pat})")
            continue
        d = np.load(files[0]); t = d["timesteps"]; r = d["returns"]
        m = (t >= 500000) & (t <= 1000000)
        if m.sum() == 0:
            lines.append(f"seed={seed} {label}: NO EVAL IN 500k-1M (max timestep {t.max()})")
            continue
        mean = r[m].mean()
        lines.append(f"seed={seed} {label}: 500k-1M mean {mean:,.1f} ({'rescued' if mean >= 4000 else 'collapsed'}, n_eval={int(m.sum())}, max_timestep={int(t.max())})")
        ax.plot(t, r, label=f"{label}: {mean:,.0f}")
    ax.axhline(4000, color="gray", linestyle="--")
    ax.set_title(f"collapsed seed {seed}")
    ax.set_xlabel("timesteps"); ax.legend(); ax.grid(alpha=.25)
axes[0].set_ylabel("eval return")
fig.tight_layout()
fig.savefig("plots_initial_weights_only/initial_weights_only_curves.png", dpi=200)
open("plots_initial_weights_only/initial_weights_only_summary.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
