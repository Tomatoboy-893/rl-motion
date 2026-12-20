"""Separate initial weights from learning randomness on the seed-8 pool.

Fixed condition: HalfCheetah-v5, pool seed 8, warmup 2000, forward
transitions (next vx > 1) removed/replaced with draw=0, judgment window
500k-1M mean, collapse line 4000.

Known cells:
  weights=8, learning RNG=8: 1,931 collapsed
  weights=7, learning RNG=7: 7,862 rescued

New cells:
  weights=7, learning RNG=8
  weights=8, learning RNG=7

The base model is created with seed=learning RNG so its post-construction
random state matches that side. A donor model is then created with
seed=weights, its policy weights are copied into the base model, and the
base random state is restored. Environment seed stays 8, as in swap v2.

Usage:
  python3 run_init_component_separation.py weights=7 learn=8 [smoke]
  python3 run_init_component_separation.py weights=8 learn=7 [smoke]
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
from stable_baselines3.common.env_util import make_vec_env

ARGS = sys.argv[1:]
SMOKE = "smoke" in ARGS
WEIGHTS_SEED = None
LEARN_SEED = None
for arg in ARGS:
    if arg.startswith("weights="):
        WEIGHTS_SEED = int(arg.split("=", 1)[1])
    elif arg.startswith("learn="):
        LEARN_SEED = int(arg.split("=", 1)[1])
assert WEIGHTS_SEED in (7, 8), "weights must be 7 or 8"
assert LEARN_SEED in (7, 8), "learn must be 7 or 8"
assert WEIGHTS_SEED != LEARN_SEED, "use the known diagonal cells for equal seeds"

POOL_SEED = 8
ENV_SEED = 8
WARMUP = 2000
TOTAL_STEPS = 10_000 if SMOKE else 1_000_000
TAG = f"component_weights{WEIGHTS_SEED}_learn{LEARN_SEED}_pool8_f000"
SAVE_DIR = (f"./npz_logs_smoke_{TAG}" if SMOKE
            else f"./npz_logs_{TAG}_halfcheetah")
VX_IDX = 8
VX_THRESH = 1.0
DRAW = 0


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


def remove_forward(transitions, seed):
    vx = np.array([t[3][VX_IDX] for t in transitions])
    forward_idx = np.where(vx > VX_THRESH)[0]
    keep_pool = np.where(vx <= VX_THRESH)[0]
    rng = np.random.default_rng(seed + 777 + DRAW * 100000)
    result = list(transitions)
    for i in forward_idx:
        result[i] = transitions[int(rng.choice(keep_pool))]
    print(f"pool={seed} draw={DRAW} forward kept 0 of {len(forward_idx)}, "
          f"dropped/replaced {len(forward_idx)} of {WARMUP}")
    return result


def snapshot_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": (torch.cuda.get_rng_state_all()
                       if torch.cuda.is_available() else None),
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def parameter_checksum(model):
    total = 0.0
    with torch.no_grad():
        for param in model.policy.parameters():
            total += float(param.detach().float().sum().cpu())
    return total


def build_model(train_env):
    # Base construction fixes the learning-side random state.
    model = SAC("MlpPolicy", train_env, batch_size=256,
                learning_starts=0, seed=LEARN_SEED, verbose=0)
    base_checksum = parameter_checksum(model)
    rng_state = snapshot_rng()

    donor_env = make_vec_env("HalfCheetah-v5", n_envs=1, seed=ENV_SEED)
    donor = SAC("MlpPolicy", donor_env, batch_size=256,
                learning_starts=0, seed=WEIGHTS_SEED, verbose=0)
    donor_checksum = parameter_checksum(donor)
    model.policy.load_state_dict(copy.deepcopy(donor.policy.state_dict()))
    if hasattr(model, "log_ent_coef") and hasattr(donor, "log_ent_coef"):
        with torch.no_grad():
            model.log_ent_coef.copy_(donor.log_ent_coef)
    copied_checksum = parameter_checksum(model)
    donor_env.close()
    del donor

    # Donor construction must not disturb the learning-side random sequence.
    restore_rng(rng_state)
    print(f"weights seed={WEIGHTS_SEED}, learning RNG seed={LEARN_SEED}")
    print(f"parameter checksum base={base_checksum:.6f} "
          f"donor={donor_checksum:.6f} copied={copied_checksum:.6f}")
    assert abs(copied_checksum - donor_checksum) < 1e-3
    assert abs(copied_checksum - base_checksum) > 1e-3
    return model


def run_experiment():
    os.makedirs(SAVE_DIR, exist_ok=True)
    transitions = remove_forward(collect_warmup(POOL_SEED), POOL_SEED)
    train_env = make_vec_env("HalfCheetah-v5", n_envs=1, seed=ENV_SEED)
    eval_env = gym.make("HalfCheetah-v5")
    eval_env.reset(seed=ENV_SEED + 1000)
    callback = FixedUnifiedReturnCallback(
        eval_env=eval_env, eval_freq=5000, n_eval_episodes=5,
        deterministic=True, render=False)
    model = build_model(train_env)
    for obs, action, reward, next_obs, done in transitions:
        model.replay_buffer.add(
            np.array([obs]), np.array([next_obs]), np.array([action]),
            np.array([reward]), np.array([done]), [{}])
    print(f"prefilled buffer size={model.replay_buffer.size()}")
    model.learn(total_timesteps=TOTAL_STEPS - WARMUP, callback=callback,
                progress_bar=True)
    train_env.close()
    eval_env.close()
    path = f"{SAVE_DIR}/{TAG}_halfcheetah_seed{ENV_SEED}.npz"
    np.savez(path, timesteps=np.array(callback.timesteps),
             returns=np.array(callback.episode_returns))
    print(f" Saved to {path}")


if __name__ == "__main__":
    print(f"\n=== component separation weights={WEIGHTS_SEED} "
          f"learn={LEARN_SEED} pool=8 forward-removed ===")
    run_experiment()
    print("=== COMPONENT SEPARATION DONE ===")
