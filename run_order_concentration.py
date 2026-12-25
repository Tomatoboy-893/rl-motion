"""Bidirectional manipulation of early good-data concentration, seed 8.

Candidate: good data (reward top-decile transitions) concentrated in
the first 10 updates causes collapse. Arms, same initial weights,
same forward-removed pool, same selected multiset in first 100 updates
(sample=104), only order differs:
  order=concentrated  top-decile selections moved into earliest slots
  order=dispersed     selections dealt round-robin so every update
                      gets a similar reward mix
variant=<int> shuffles within reward decile groups (concentrated) or
within each update (dispersed), giving distinct orders at the same
concentration level. 4 variants per arm.
Judgement: 500k-1M mean, collapse line 4,000.
Pre-fixed reading: concentrated collapses more than dispersed ->
candidate gains causal support; no difference -> candidate dropped;
reverse -> candidate sign was wrong. Correlated quantities (forward
velocity etc.) move with reward, so a positive result supports the
reward-defined manipulation, not reward alone as the ingredient.

Usage:
  python3 run_order_concentration.py check
  python3 run_order_concentration.py order=concentrated variant=301 smoke
  python3 run_order_concentration.py order=concentrated variant=301
"""
import copy
import os
import random
import sys

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.env_util import make_vec_env

SEED = 8
WARMUP = 2000
VX_IDX = 8
FINGERPRINT = (3681.673564, 136.463879, -663.095304)
ARGS = sys.argv[1:]
CHECK = "check" in ARGS
SMOKE = "smoke" in ARGS
ORDER = next((a.split("=", 1)[1] for a in ARGS if a.startswith("order=")), None)
VARIANT = next((int(a.split("=", 1)[1]) for a in ARGS
                if a.startswith("variant=")), 301)
TOTAL_STEPS = 10_000 if SMOKE else 1_000_000


def collect_pool():
    env = gym.make("HalfCheetah-v5")
    env.action_space.seed(SEED)
    obs, _ = env.reset(seed=SEED)
    rng = np.random.default_rng(SEED)
    transitions = []
    for _ in range(WARMUP):
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        transitions.append((obs, action, reward, next_obs,
                            terminated or truncated))
        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
    env.close()
    vx = np.array([t[3][VX_IDX] for t in transitions])
    forward = np.where(vx > 1.0)[0]
    keep = np.where(vx <= 1.0)[0]
    draw = np.random.default_rng(SEED + 777)
    result = list(transitions)
    for i in forward:
        result[i] = transitions[int(draw.choice(keep))]
    sums = (float(sum(float(np.sum(t[0])) for t in result)),
            float(sum(float(np.sum(t[1])) for t in result)),
            float(sum(float(t[2]) for t in result)))
    print(f"pool fingerprint obs_sum={sums[0]:.6f} act_sum={sums[1]:.6f} "
          f"rew_sum={sums[2]:.6f}")
    for got, want in zip(sums, FINGERPRINT):
        assert abs(got - want) < 1e-3, "pool fingerprint mismatch"
    return result


def base_batches():
    rng = np.random.default_rng(104)
    return [rng.integers(0, WARMUP + u, size=256) for u in range(1, 101)]


def manipulated_batches(order, variant, rewards):
    batches = [b.copy() for b in base_batches()]
    slots = [(i, j) for i, b in enumerate(batches)
             for j, idx in enumerate(b) if idx < WARMUP]
    values = np.array([batches[i][j] for i, j in slots])
    rng = np.random.default_rng(variant)
    decile = np.minimum((np.argsort(np.argsort(rewards)) * 10) // WARMUP, 9)
    if order == "concentrated":
        # Shuffle within each reward decile, then place deciles from
        # highest reward into the earliest slots.
        ordered = []
        for d in range(9, -1, -1):
            group = values[decile[values] == d].copy()
            rng.shuffle(group)
            ordered.append(group)
        new_values = np.concatenate(ordered)
        for (i, j), value in zip(slots, new_values):
            batches[i][j] = value
    elif order == "dispersed":
        # Sort selections by reward, deal round-robin across the 100
        # updates so each update receives a similar reward mix, then
        # shuffle within each update.
        order_idx = np.argsort(rewards[values])
        sorted_values = values[order_idx]
        per_update = [[] for _ in range(100)]
        # Slots per update vary slightly (non-initial slots excluded);
        # deal in slot order grouped by update round-robin.
        slot_updates = [i for i, _ in slots]
        counts = [slot_updates.count(u) for u in range(100)]
        # Greedy balanced assignment: repeatedly give the next highest
        # remaining selection to the update with fewest top selections
        # is complex; round-robin over updates with remaining capacity
        # achieves near-equal reward mix.
        remaining = counts.copy()
        assignment = [[] for _ in range(100)]
        u = 0
        for value in sorted_values[::-1]:
            while remaining[u] == 0:
                u = (u + 1) % 100
            assignment[u].append(value)
            remaining[u] -= 1
            u = (u + 1) % 100
        for update in range(100):
            vals = np.array(assignment[update])
            rng.shuffle(vals)
            positions = [j for i, j in slots if i == update]
            for j, value in zip(positions, vals):
                batches[update][j] = value
    else:
        raise ValueError(order)
    return batches


def concentration(batches, rewards):
    top = rewards >= np.quantile(rewards, 0.9)
    first10 = np.concatenate([b[b < WARMUP] for b in batches[:10]])
    return float(top[first10].mean()), float(rewards[first10].mean())


class OrderedReplayBuffer(ReplayBuffer):
    def __init__(self, *args, batches=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.sample_rng = np.random.default_rng(104)
        self.ordered_batches = batches
        self.update_count = 0

    def sample(self, batch_size, env=None):
        upper = self.buffer_size if self.full else self.pos
        base = self.sample_rng.integers(0, upper, size=batch_size)
        self.update_count += 1
        if self.update_count <= 100:
            inds = self.ordered_batches[self.update_count - 1]
        else:
            inds = base
        return self._get_samples(inds, env=env)


class EvalCallbackFixed(EvalCallback):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.episode_returns = []
        self.timesteps = []

    def _on_step(self):
        result = super()._on_step()
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            if self.last_mean_reward is not None:
                self.episode_returns.append(self.last_mean_reward)
                self.timesteps.append(self.num_timesteps + WARMUP)
        return result


def snapshot_rng():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state[0]); np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3] is not None:
        torch.cuda.set_rng_state_all(state[3])


def main():
    transitions = collect_pool()
    rewards = np.array([t[2] for t in transitions])
    if CHECK:
        top_share, mean_rew = concentration(base_batches(), rewards)
        print(f"normal sample104: u1_10_top10={top_share:.4f} "
              f"u1_10_rew={mean_rew:.4f}")
        for order in ("concentrated", "dispersed"):
            for variant in (301, 302, 303, 304):
                batches = manipulated_batches(order, variant, rewards)
                top_share, mean_rew = concentration(batches, rewards)
                print(f"{order} variant={variant}: "
                      f"u1_10_top10={top_share:.4f} u1_10_rew={mean_rew:.4f}")
        return

    assert ORDER in ("concentrated", "dispersed")
    batches = manipulated_batches(ORDER, VARIANT, rewards)
    top_share, mean_rew = concentration(batches, rewards)
    print(f"order={ORDER} variant={VARIANT} u1_10_top10={top_share:.4f} "
          f"u1_10_rew={mean_rew:.4f}")
    tag = f"concentration_{ORDER}_variant{VARIANT}_steps{TOTAL_STEPS}"
    save_dir = f"./npz_logs_{'smoke_' if SMOKE else ''}{tag}_halfcheetah"
    os.makedirs(save_dir, exist_ok=True)
    train_env = make_vec_env("HalfCheetah-v5", n_envs=1, seed=SEED)
    eval_env = gym.make("HalfCheetah-v5")
    eval_env.reset(seed=SEED + 1000)
    callback = EvalCallbackFixed(eval_env=eval_env, eval_freq=5000,
                                 n_eval_episodes=5, deterministic=True,
                                 render=False)
    model = SAC("MlpPolicy", train_env, batch_size=256, learning_starts=0,
                seed=SEED, verbose=0,
                replay_buffer_class=OrderedReplayBuffer,
                replay_buffer_kwargs={"batches": batches})
    state = snapshot_rng()
    donor_env = make_vec_env("HalfCheetah-v5", n_envs=1, seed=SEED)
    donor = SAC("MlpPolicy", donor_env, batch_size=256, learning_starts=0,
                seed=SEED, verbose=0)
    model.policy.load_state_dict(copy.deepcopy(donor.policy.state_dict()))
    if hasattr(model, "log_ent_coef") and hasattr(donor, "log_ent_coef"):
        with torch.no_grad():
            model.log_ent_coef.copy_(donor.log_ent_coef)
    donor_env.close(); del donor
    restore_rng(state)
    for obs, action, reward, next_obs, done in transitions:
        model.replay_buffer.add(np.array([obs]), np.array([next_obs]),
                                np.array([action]), np.array([reward]),
                                np.array([done]), [{}])
    assert model.replay_buffer.size() == WARMUP
    print(f"prefilled buffer size={model.replay_buffer.size()}")
    model.learn(total_timesteps=TOTAL_STEPS - WARMUP, callback=callback,
                progress_bar=True)
    path = f"{save_dir}/{tag}_halfcheetah_seed{SEED}.npz"
    np.savez(path, timesteps=np.array(callback.timesteps),
             returns=np.array(callback.episode_returns))
    print(f" Saved to {path}")
    print("=== CONCENTRATION DONE ===")


if __name__ == "__main__":
    main()
