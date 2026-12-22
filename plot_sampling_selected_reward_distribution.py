"""Early-batch composition for the buffer-sampling 5-seed runs.

Pre-registered 2026-12-21 (before results): windows = first
1/10/100/1000 updates; features over draws from the initial pool =
mean reward, mean next vx, share vx>0, share of pool top-decile
reward transitions, max duplicate count.

The pool is recollected with the same procedure as
run_buffer_sampling_seed.py and must match the smoke fingerprint
before any index sequence is joined to it. The saved
warmup_sac_ls2000_seed8.npz is a different pool (109 forward
transitions vs 91) and must not be used here.

Index sequences assume one update per step, first update at
upper_bound=2001 increasing by 1. Verify against the SB3 version
on keisanB before claiming exact index identity.
"""
import gymnasium as gym
import numpy as np

WARMUP = 2000
VX_IDX = 8
SAMPLES = [100, 101, 102, 103, 104]
WINDOWS = [1, 10, 100, 1000]
EXPECTED = (3681.673564, 136.463879, -663.095304)


def collect_pool():
    env = gym.make("HalfCheetah-v5")
    env.action_space.seed(8)
    obs, _ = env.reset(seed=8)
    rng = np.random.default_rng(8)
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
    draw_rng = np.random.default_rng(8 + 777)
    result = list(transitions)
    for i in forward_idx:
        result[i] = transitions[int(draw_rng.choice(keep_pool))]
    obs_sum = float(sum(float(np.sum(t[0])) for t in result))
    act_sum = float(sum(float(np.sum(t[1])) for t in result))
    rew_sum = float(sum(float(t[2]) for t in result))
    print(f"pool fingerprint obs_sum={obs_sum:.6f} act_sum={act_sum:.6f} "
          f"rew_sum={rew_sum:.6f}")
    for got, want in zip((obs_sum, act_sum, rew_sum), EXPECTED):
        assert abs(got - want) < 1e-3, "pool fingerprint mismatch"
    rewards = np.array([t[2] for t in result])
    next_vx = np.array([t[3][VX_IDX] for t in result])
    return rewards, next_vx


def early_batch_features(sample_seed, rewards, next_vx):
    top_decile = rewards >= np.quantile(rewards, 0.9)
    rng = np.random.default_rng(sample_seed)
    counts = np.zeros(WARMUP, dtype=int)
    rows = {}
    for update in range(1, max(WINDOWS) + 1):
        inds = rng.integers(0, WARMUP + update, size=256)
        init = inds[inds < WARMUP]
        np.add.at(counts, init, 1)
        if update in WINDOWS:
            drawn = np.repeat(np.arange(WARMUP), counts)
            rows[update] = (
                rewards[drawn].mean(),
                next_vx[drawn].mean(),
                (next_vx[drawn] > 0).mean(),
                top_decile[drawn].mean(),
                counts.max(),
            )
    return rows


def main():
    rewards, next_vx = collect_pool()
    print("sample window mean_rew mean_vx share_vx>0 share_top10 max_dup")
    for sample in SAMPLES:
        rows = early_batch_features(sample, rewards, next_vx)
        for window in WINDOWS:
            m_rew, m_vx, s_vx, s_top, max_dup = rows[window]
            print(f"{sample} {window} {m_rew:.4f} {m_vx:.4f} "
                  f"{s_vx:.4f} {s_top:.4f} {max_dup}")


if __name__ == "__main__":
    main()

def plot_selected():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rewards, next_vx = collect_pool()
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)
    bins = np.linspace(-2.5, 2.5, 51)
    for ax, window in zip(axes.flat, WINDOWS):
        ax.hist(rewards, bins=bins, density=True, histtype="step", linewidth=2.5, color="black", label="warmup pool")
        for sample in SAMPLES:
            rng = np.random.default_rng(sample)
            counts = np.zeros(WARMUP, dtype=int)
            for update in range(1, window + 1):
                inds = rng.integers(0, WARMUP + update, size=256)
                init = inds[inds < WARMUP]
                np.add.at(counts, init, 1)
            drawn = np.repeat(np.arange(WARMUP), counts)
            style = "--" if sample == 104 else "-"
            width = 2.5 if sample == 104 else 1.5
            ax.hist(rewards[drawn], bins=bins, density=True, histtype="step", linestyle=style, linewidth=width, label=f"sample={sample}")
        ax.set_title(f"first {window} updates")
        ax.set_xlabel("reward")
        ax.set_ylabel("density")
        ax.grid(alpha=0.25)
    axes[0,0].legend(fontsize=8)
    fig.suptitle("Reward distribution of selected warmup transitions (sample=104 collapsed)")
    fig.tight_layout()
    fig.savefig("plots_sampling/selected_reward_distribution.png", dpi=200)
    print("saved plots_sampling/selected_reward_distribution.png")

if __name__ == "__main__":
    import os
    os.makedirs("plots_sampling", exist_ok=True)
    plot_selected()
