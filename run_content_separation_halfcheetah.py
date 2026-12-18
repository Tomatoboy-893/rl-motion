"""Content separation: fixed warmup length, remove forward experience.

Design (pre-fixed):
- SAC, HalfCheetah-v5, warmup length 2000 random transitions collected
  with the same seeding as ls=2000 runs.
- Arm A (forward_removed): drop transitions with next_obs[8] (vx) > 1,
  replace each dropped one by resampling a non-forward transition from
  the same warmup pool, so buffer size stays 2000.
- Arm B (random_removed): drop the same count at random, replace the
  same way. Control for removal count.
- Prefill replay buffer, then learn with learning_starts=0 for
  1,000,000 - 2000 steps so total env steps match ls=2000 runs.
- Judgment: 500k-1M mean eval return (timesteps offset by 2000),
  collapse line 4000.
- Seeds: collapsed 2,4,8,14 (controls optional via seeds=).

Usage:
  python3 run_content_separation_halfcheetah.py arm=forward seeds=2,4,8,14
  python3 run_content_separation_halfcheetah.py arm=random seeds=2,4,8,14
  python3 run_content_separation_halfcheetah.py arm=forward smoke
"""
import os
import sys

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env

ARGS = sys.argv[1:]
SMOKE = "smoke" in ARGS
ARM = "forward"
SEEDS = [2, 4, 8, 14]
for a in ARGS:
    if a.startswith("arm="):
        ARM = a.split("=", 1)[1]
    elif a.startswith("seeds="):
        SEEDS = [int(x) for x in a.split("=", 1)[1].split(",") if x]
assert ARM in ("forward", "random")
WARMUP = 2000
TOTAL_STEPS = 10_000 if SMOKE else 1_000_000
SAVE_DIR = (f"./npz_logs_smoke_content_{ARM}" if SMOKE
            else f"./npz_logs_content_{ARM}_halfcheetah")
VX_IDX = 8
VX_THRESH = 1.0


class FixedUnifiedReturnCallback(EvalCallback):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.episode_returns = []
        self.timesteps = []

    def _on_step(self) -> bool:
        result = super()._on_step()
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            if self.last_mean_reward is not None:
                self.episode_returns.append(self.last_mean_reward)
                self.timesteps.append(self.num_timesteps + WARMUP)
        return result


def collect_warmup(seed):
    env = gym.make("HalfCheetah-v5")
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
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
    return transitions


def filter_transitions(transitions, seed):
    vx = np.array([t[3][VX_IDX] for t in transitions])
    forward_idx = np.where(vx > VX_THRESH)[0]
    keep_pool = np.where(vx <= VX_THRESH)[0]
    rng = np.random.default_rng(seed + 777)
    if ARM == "forward":
        drop_idx = forward_idx
    else:
        drop_idx = rng.choice(len(transitions), size=len(forward_idx),
                               replace=False)
    result = list(transitions)
    for i in drop_idx:
        j = int(rng.choice(keep_pool))
        result[i] = transitions[j]
    print(f"arm={ARM} dropped/replaced {len(drop_idx)} of {WARMUP} "
          f"(forward count in pool: {len(forward_idx)})")
    return result


def run_experiment(seed):
    os.makedirs(SAVE_DIR, exist_ok=True)
    transitions = filter_transitions(collect_warmup(seed), seed)
    train_env = make_vec_env("HalfCheetah-v5", n_envs=1, seed=seed)
    eval_env = gym.make("HalfCheetah-v5")
    eval_env.reset(seed=seed + 1000)
    callback = FixedUnifiedReturnCallback(
        eval_env=eval_env, eval_freq=5000, n_eval_episodes=5,
        deterministic=True, render=False)
    model = SAC("MlpPolicy", train_env, batch_size=256,
                learning_starts=0, seed=seed, verbose=0)
    for obs, action, reward, next_obs, done in transitions:
        model.replay_buffer.add(
            np.array([obs]), np.array([next_obs]), np.array([action]),
            np.array([reward]), np.array([done]), [{}])
    print(f"prefilled buffer size={model.replay_buffer.size()}")
    model.learn(total_timesteps=TOTAL_STEPS - WARMUP, callback=callback,
                progress_bar=True)
    train_env.close()
    eval_env.close()
    data = dict(timesteps=np.array(callback.timesteps),
                returns=np.array(callback.episode_returns))
    path = f"{SAVE_DIR}/content_{ARM}_halfcheetah_seed{seed}.npz"
    np.savez(path, **data)
    print(f" Saved to {path}")


if __name__ == "__main__":
    seeds = SEEDS[:1] if SMOKE else SEEDS
    for seed in seeds:
        print(f"\n=== content {ARM} seed {seed} ===")
        run_experiment(seed)
    print("=== CONTENT SEPARATION DONE ===")
