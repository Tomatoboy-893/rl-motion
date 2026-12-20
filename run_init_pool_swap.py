"""Forward-experience titration for seed 8.

Design (pre-fixed 2026-12-19):
- SAC, HalfCheetah-v5, seed 8, warmup length 2000 fixed, same pool
  collection as content separation (action_space seeded).
- Keep fraction f of forward transitions (next_obs vx > 1); drop the
  rest and replace each by resampling a non-forward transition.
- f=0 already measured: collapsed (window mean 1,931).
- New arms: f=0.25, 0.5, 1.0 (intact pool).
- Judgment: 500k-1M mean eval return, collapse line 4000.
- Reading: smallest f that rescues = dependence threshold for seed 8.
  If f=1.0 collapses, suspect procedure/pool, not content.

Usage:
  python3 run_forward_titration_seed8.py frac=0.25 smoke
  python3 run_forward_titration_seed8.py frac=0.25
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
FRAC = 0.25
DRAW = 1
INIT_SEED = 8
POOL_SEED = 8
for a in ARGS:
    if a.startswith("frac="):
        FRAC = float(a.split("=", 1)[1])
    if a.startswith("draw="):
        DRAW = int(a.split("=", 1)[1])
    if a.startswith("init="):
        INIT_SEED = int(a.split("=", 1)[1])
    if a.startswith("pool="):
        POOL_SEED = int(a.split("=", 1)[1])
assert FRAC in (0.25, 0.5, 1.0)
SEED = 8
WARMUP = 2000
TOTAL_STEPS = 10_000 if SMOKE else 1_000_000
TAG = f"swap_init{INIT_SEED}_pool{POOL_SEED}"
SAVE_DIR = (f"./npz_logs_smoke_titration_{TAG}" if SMOKE
            else f"./npz_logs_titration_{TAG}_halfcheetah")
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
    rng = np.random.default_rng(seed + 777 + DRAW * 100000)
    n_keep = len(forward_idx)
    keep_forward = set(rng.choice(forward_idx, size=n_keep,
                                   replace=False).tolist()) if n_keep else set()
    drop_idx = [i for i in forward_idx if i not in keep_forward]
    result = list(transitions)
    for i in drop_idx:
        j = int(rng.choice(keep_pool))
        result[i] = transitions[j]
    print(f"frac={FRAC} draw={DRAW} forward kept {n_keep} of {len(forward_idx)}, "
          f"dropped/replaced {len(drop_idx)} of {WARMUP}")
    return result


def run_experiment(seed):
    os.makedirs(SAVE_DIR, exist_ok=True)
    transitions = filter_transitions(collect_warmup(POOL_SEED), POOL_SEED)
    train_env = make_vec_env("HalfCheetah-v5", n_envs=1, seed=seed)
    eval_env = gym.make("HalfCheetah-v5")
    eval_env.reset(seed=seed + 1000)
    callback = FixedUnifiedReturnCallback(
        eval_env=eval_env, eval_freq=5000, n_eval_episodes=5,
        deterministic=True, render=False)
    model = SAC("MlpPolicy", train_env, batch_size=256,
                learning_starts=0, seed=INIT_SEED, verbose=0)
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
    path = f"{SAVE_DIR}/titration_{TAG}_halfcheetah_seed{seed}.npz"
    np.savez(path, **data)
    print(f" Saved to {path}")


if __name__ == "__main__":
    print(f"\n=== swap init={INIT_SEED} pool={POOL_SEED} ===")
    run_experiment(SEED)
    print("=== TITRATION DONE ===")
