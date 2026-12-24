"""Permutation test for the candidate order pattern, no training.

For each collapsed condition (seed 8/22/24), take the exact multiset of
initial-pool transitions selected in the first 100 updates by sample=104,
permute their order B times, and ask where the original collapsed order's
first-10-update features sit in that permutation distribution.
Features: mean reward, share vx>0, share reward bottom-decile (updates 1-10).
The 11-100 values are the mechanical mirror and are not tested separately.
Pools are recollected and fingerprint-checked via the companion script.
"""
import numpy as np

from analyze_order_timing_3conditions import batches, collect_pool, WARMUP

B = 2000


def first10(bs, rewards, next_vx):
    drawn = np.concatenate([b[b < WARMUP] for b in bs[:10]])
    bottom = rewards <= np.quantile(rewards, 0.1)
    return np.array([rewards[drawn].mean(), (next_vx[drawn] > 0).mean(),
                     bottom[drawn].mean()])


def main():
    names = ["u1_10_rew", "u1_10_vxpos", "u1_10_bot10"]
    for seed in (8, 22, 24):
        rewards, next_vx = collect_pool(seed)
        base = batches(104)
        obs = first10(base, rewards, next_vx)
        slots = [(i, j) for i, b in enumerate(base)
                 for j, idx in enumerate(b) if idx < WARMUP]
        values = np.array([base[i][j] for i, j in slots])
        rng = np.random.default_rng(12345)
        perm = np.empty((B, 3))
        for k in range(B):
            shuffled = values.copy()
            rng.shuffle(shuffled)
            bs = [b.copy() for b in base]
            for (i, j), v in zip(slots, shuffled):
                bs[i][j] = v
            perm[k] = first10(bs, rewards, next_vx)
        for j, name in enumerate(names):
            pct = float((perm[:, j] < obs[j]).mean() * 100)
            p_two = float(min((perm[:, j] <= obs[j]).mean(),
                              (perm[:, j] >= obs[j]).mean()) * 2)
            print(f"seed{seed} {name}: observed={obs[j]:.4f} "
                  f"perm_mean={perm[:, j].mean():.4f} "
                  f"perm_sd={perm[:, j].std():.4f} "
                  f"percentile={pct:.1f} p_two_sided={min(p_two, 1.0):.4f}")


if __name__ == "__main__":
    main()
