"""Warmup (learning_starts) data-quality analysis for HalfCheetah-v5.

For each seed, simulate uniform-random rollouts of lengths matching
learning_starts values (100 / 2000 / 5000 / 10000) and measure how much
forward-motion experience they contain. Compare against known outcomes
under ls=100 (SAC / senior ADR collapse seeds from the 10-seed and
seeds 10-19 blocks).

Note: the actual buffer contents from past training runs were not saved,
and the exact RNG stream cannot be replayed. This measures, per seed,
the distribution of random-action experience quality, not the exact
data each run saw.
"""
import csv
import os

import gymnasium as gym
import numpy as np

SEEDS = list(range(20))
LENGTHS = [100, 2000, 5000, 10000]
REPEATS = 5
OUT_DIR = "plots_warmup_quality"

# Known outcomes under ls=100 (500k-1M mean, collapse line 4000).
# Seeds 0-9: 3M block; seeds 10-19: 1M block.
SAC_COLLAPSED = {2, 4, 8, 14}
ADR_COLLAPSED = {6, 8, 9, 14, 18}


def rollout(env, length, rng):
    obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
    vx = []
    rewards = []
    for _ in range(length):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, _ = env.step(action)
        vx.append(obs[8])  # x-velocity
        rewards.append(reward)
        if terminated or truncated:
            obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
    return np.asarray(vx), np.asarray(rewards)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    env = gym.make("HalfCheetah-v5")
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        env.action_space.seed(seed)
        for length in LENGTHS:
            stats = []
            for _ in range(REPEATS):
                vx, rewards = rollout(env, length, rng)
                stats.append([
                    vx.mean(),
                    vx.max(),
                    (vx > 1.0).mean(),
                    (vx > 2.0).mean(),
                    rewards.mean(),
                    rewards.max(),
                ])
            m = np.mean(stats, axis=0)
            rows.append({
                "seed": seed,
                "length": length,
                "vx_mean": m[0],
                "vx_max": m[1],
                "frac_vx_gt1": m[2],
                "frac_vx_gt2": m[3],
                "reward_mean": m[4],
                "reward_max": m[5],
                "sac_collapsed_ls100": int(seed in SAC_COLLAPSED),
                "adr_collapsed_ls100": int(seed in ADR_COLLAPSED),
            })
            print(f"seed {seed} length {length}: vx_mean {m[0]:.3f} "
                  f"frac>1 {m[2]:.3f} frac>2 {m[3]:.3f}")

    csv_path = os.path.join(OUT_DIR, "warmup_quality.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    lines = []
    for length in LENGTHS:
        sub = [r for r in rows if r["length"] == length]
        for label, key in [("SAC", "sac_collapsed_ls100"),
                           ("ADR", "adr_collapsed_ls100")]:
            col = [r for r in sub if r[key]]
            ok = [r for r in sub if not r[key]]
            for metric in ["vx_mean", "frac_vx_gt1", "frac_vx_gt2",
                           "reward_mean"]:
                c = np.mean([r[metric] for r in col])
                o = np.mean([r[metric] for r in ok])
                lines.append(
                    f"length {length} {label} {metric}: "
                    f"collapsed {c:.4f} (n={len(col)}) vs "
                    f"ok {o:.4f} (n={len(ok)})")
    summary = "\n".join(lines)
    with open(os.path.join(OUT_DIR, "warmup_quality_summary.txt"), "w") as f:
        f.write(summary + "\n")
    print(summary)
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
