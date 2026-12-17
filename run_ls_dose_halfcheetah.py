"""learning_starts dose-response runs (HalfCheetah-v5).

Usage:
  python3 run_ls_dose_halfcheetah.py method=adr ls=2000 seeds=6,9,18,8,14,5,7
  python3 run_ls_dose_halfcheetah.py method=sac ls=2000 seeds=2,4,8,14,5,7
  python3 run_ls_dose_halfcheetah.py method=adr ls=2000 smoke

Judgment (pre-fixed): 500k-1M mean eval return, collapse line 4000.
Saves to ./npz_logs_{method}_ls{ls}_halfcheetah/
"""
import os
import sys

import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_util import make_vec_env

from sac_adr_main import SACWithFixedPrior

ARGS = sys.argv[1:]
SMOKE = "smoke" in ARGS
METHOD = "adr"
LS = 2000
SEEDS = [6, 9, 18, 8, 14, 5, 7]
for a in ARGS:
    if a.startswith("method="):
        METHOD = a.split("=", 1)[1]
    elif a.startswith("ls="):
        LS = int(a.split("=", 1)[1])
    elif a.startswith("seeds="):
        SEEDS = [int(x) for x in a.split("=", 1)[1].split(",") if x]
TOTAL_STEPS = 10_000 if SMOKE else 1_000_000
SAVE_DIR = (f"./npz_logs_smoke_{METHOD}_ls{LS}" if SMOKE
            else f"./npz_logs_{METHOD}_ls{LS}_halfcheetah")


class WarmupRecorder(gym.Wrapper):
    """Record the first LS transitions (the actual warmup data)."""

    def __init__(self, env, limit):
        super().__init__(env)
        self.limit = limit
        self.obs_list = []
        self.act_list = []
        self.rew_list = []
        self.next_obs_list = []
        self._last_obs = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._last_obs = obs
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if len(self.obs_list) < self.limit and self._last_obs is not None:
            self.obs_list.append(np.asarray(self._last_obs))
            self.act_list.append(np.asarray(action))
            self.rew_list.append(reward)
            self.next_obs_list.append(np.asarray(obs))
        self._last_obs = obs
        return obs, reward, terminated, truncated, info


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
                self.timesteps.append(self.num_timesteps)
        return result


def run_experiment(seed):
    os.makedirs(SAVE_DIR, exist_ok=True)
    recorder_holder = {}

    def _make_env():
        env = gym.make("HalfCheetah-v5")
        recorder = WarmupRecorder(env, LS)
        recorder_holder["recorder"] = recorder
        return recorder

    train_env = make_vec_env(_make_env, n_envs=1, seed=seed)
    eval_env = gym.make("HalfCheetah-v5")
    eval_env.reset(seed=seed + 1000)
    callback = FixedUnifiedReturnCallback(
        eval_env=eval_env, eval_freq=5000, n_eval_episodes=5,
        deterministic=True, render=False)
    if METHOD == "adr":
        model = SACWithFixedPrior(
            "MlpPolicy", train_env, batch_size=256,
            beta_kl=0.01, beta_lr=1e-3, target_kl=1.0, prior_std=2.0,
            learning_starts=LS, seed=seed, verbose=0)
    else:
        model = SAC(
            "MlpPolicy", train_env, batch_size=256,
            learning_starts=LS, seed=seed, verbose=0)
    print(f"method={METHOD} learning_starts={model.learning_starts} "
          f"(expected {LS}) seed={seed}")
    assert model.learning_starts == LS
    model.learn(total_timesteps=TOTAL_STEPS, callback=callback,
                progress_bar=True)
    train_env.close()
    eval_env.close()
    data = dict(timesteps=np.array(callback.timesteps),
                returns=np.array(callback.episode_returns))
    for attr in ["pi_entropies", "alpha_logs", "kl_values", "beta_logs"]:
        if hasattr(model, attr):
            data[attr] = np.array(getattr(model, attr))
    path = f"{SAVE_DIR}/{METHOD}_ls{LS}_halfcheetah_seed{seed}.npz"
    np.savez(path, **data)
    print(f" Saved to {path}")
    recorder = recorder_holder.get("recorder")
    if recorder is not None and recorder.obs_list:
        wpath = f"{SAVE_DIR}/warmup_{METHOD}_ls{LS}_seed{seed}.npz"
        np.savez(
            wpath,
            obs=np.array(recorder.obs_list),
            actions=np.array(recorder.act_list),
            rewards=np.array(recorder.rew_list),
            next_obs=np.array(recorder.next_obs_list),
        )
        print(f" Saved warmup ({len(recorder.obs_list)} transitions) "
              f"to {wpath}")


if __name__ == "__main__":
    seeds = SEEDS[:1] if SMOKE else SEEDS
    for seed in seeds:
        print(f"\n=== {METHOD} ls={LS} seed {seed} {TOTAL_STEPS} steps ===")
        run_experiment(seed)
    print("=== LS DOSE RUNS DONE ===")
