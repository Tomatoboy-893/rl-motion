"""Content x timing features, first 100 updates, 3 collapsed conditions.

Conditions (all: warmup 2000, forward-removed pool, sample=104):
  seed 8  normal collapsed 2,391 / shuffle201 rescued 10,344
  seed 22 normal collapsed 2,269 / shuffle201 rescued 10,032
  seed 24 normal collapsed 2,304 / shuffle201 rescued 7,738
(judgement window 500k-1M mean, line 4,000)
Reference range: seed 8 sample=100..103 (all rescued).

Features are exactly those fixed on 2026-12-23, before the seed 22/24
pair outcomes were known. No feature is added here, so this is a
validation of pre-fixed features, not a search for new ones:
- mean reward / mean next vx / share vx>0 / share reward top-decile /
  share reward bottom-decile, split into updates 1-10 and 11-100
- max/min of 5-update rolling mean of per-update mean reward,
  lag-1 autocorrelation of per-update mean reward (updates 1-100)
- mean first-occurrence update of reward top-decile transitions

Pools are recollected and must match known fingerprints before use.
No training; runs in minutes on keisanB.
Outputs order_timing_3conditions.csv next to this script's cwd.
"""
import csv

import numpy as np

WARMUP = 2000
VX_IDX = 8
FINGERPRINTS = {
    8: (3681.673564, 136.463879, -663.095304),
    22: (722.401037, -125.803350, -633.955784),
    24: (2196.693455, 71.017449, -728.540684),
}
FEATURE_NAMES = [
    "u1_10_rew", "u1_10_vx", "u1_10_vxpos", "u1_10_top10", "u1_10_bot10",
    "u11_100_rew", "u11_100_vx", "u11_100_vxpos", "u11_100_top10",
    "u11_100_bot10", "roll5max", "roll5min", "lag1", "top_first",
]


def collect_pool(seed):
    import gymnasium as gym

    env = gym.make("HalfCheetah-v5")
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    transitions = []
    for _ in range(WARMUP):
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        transitions.append((obs, action, reward, next_obs))
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
    env.close()
    vx = np.array([t[3][VX_IDX] for t in transitions])
    forward_idx = np.where(vx > 1.0)[0]
    keep_pool = np.where(vx <= 1.0)[0]
    draw_rng = np.random.default_rng(seed + 777)
    result = list(transitions)
    for i in forward_idx:
        result[i] = transitions[int(draw_rng.choice(keep_pool))]
    obs_sum = float(sum(float(np.sum(t[0])) for t in result))
    act_sum = float(sum(float(np.sum(t[1])) for t in result))
    rew_sum = float(sum(float(t[2]) for t in result))
    print(f"seed {seed} pool fingerprint obs_sum={obs_sum:.6f} "
          f"act_sum={act_sum:.6f} rew_sum={rew_sum:.6f}")
    for got, want in zip((obs_sum, act_sum, rew_sum), FINGERPRINTS[seed]):
        assert abs(got - want) < 1e-3, f"seed {seed} pool fingerprint mismatch"
    rewards = np.array([t[2] for t in result])
    next_vx = np.array([t[3][VX_IDX] for t in result])
    return rewards, next_vx


def batches(sample_seed, shuffle_seed=None, switch=100):
    rng = np.random.default_rng(sample_seed)
    bs = [rng.integers(0, WARMUP + u, size=256)
          for u in range(1, switch + 1)]
    if shuffle_seed is not None:
        slots = [(i, j) for i, b in enumerate(bs)
                 for j, idx in enumerate(b) if idx < WARMUP]
        values = np.array([bs[i][j] for i, j in slots])
        np.random.default_rng(shuffle_seed).shuffle(values)
        for (i, j), value in zip(slots, values):
            bs[i][j] = value
    return bs


def features(bs, rewards, next_vx):
    top = rewards >= np.quantile(rewards, 0.9)
    bottom = rewards <= np.quantile(rewards, 0.1)
    init = [b[b < WARMUP] for b in bs]

    def window(lo, hi):
        drawn = np.concatenate(init[lo:hi])
        return [rewards[drawn].mean(), next_vx[drawn].mean(),
                (next_vx[drawn] > 0).mean(), top[drawn].mean(),
                bottom[drawn].mean()]

    per_update_rew = np.array([rewards[b].mean() for b in init])
    roll5 = np.convolve(per_update_rew, np.ones(5) / 5, mode="valid")
    lag1 = np.corrcoef(per_update_rew[:-1], per_update_rew[1:])[0, 1]
    first = np.full(WARMUP, 999)
    for i, b in enumerate(init):
        for idx in np.unique(b):
            if first[idx] == 999:
                first[idx] = i + 1
    top_first = first[top & (first < 999)].mean()
    values = window(0, 10) + window(10, 100) + [
        roll5.max(), roll5.min(), lag1, top_first]
    return dict(zip(FEATURE_NAMES, [float(v) for v in values]))


def main():
    rows = {}
    for seed in (8, 22, 24):
        rewards, next_vx = collect_pool(seed)
        rows[f"seed{seed}_normal104"] = features(
            batches(104), rewards, next_vx)
        rows[f"seed{seed}_shuffle201"] = features(
            batches(104, shuffle_seed=201), rewards, next_vx)
        if seed == 8:
            for sample in (100, 101, 102, 103):
                rows[f"seed8_sample{sample}"] = features(
                    batches(sample), rewards, next_vx)

    with open("order_timing_3conditions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["condition"] + FEATURE_NAMES)
        for name, feats in rows.items():
            writer.writerow([name] + [f"{feats[k]:.6f}"
                                      for k in FEATURE_NAMES])

    print("\ncondition | " + " ".join(FEATURE_NAMES))
    for name, feats in rows.items():
        print(name + " | " + " ".join(f"{feats[k]:.4f}"
                                       for k in FEATURE_NAMES))

    print("\nnormal - shuffle, by collapsed condition "
          "(candidate needs same sign in all 3):")
    for k in FEATURE_NAMES:
        diffs = [rows[f"seed{s}_normal104"][k]
                 - rows[f"seed{s}_shuffle201"][k] for s in (8, 22, 24)]
        same_sign = all(d > 0 for d in diffs) or all(d < 0 for d in diffs)
        ref = [rows[f"seed8_sample{s}"][k] for s in (100, 101, 102, 103)]
        outside = not (min(ref) <= rows["seed8_normal104"][k] <= max(ref))
        print(f"{k}: diffs=" + " ".join(f"{d:+.4f}" for d in diffs)
              + f" same_sign_3of3={same_sign}"
              + f" seed8_normal_outside_rescued_range={outside}"
              + f" rescued_range=[{min(ref):.4f},{max(ref):.4f}]")
    print("\nwrote order_timing_3conditions.csv")


if __name__ == "__main__":
    main()
