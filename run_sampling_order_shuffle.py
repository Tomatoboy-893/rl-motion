"""Vary only replay-buffer sampling RNG, holding everything else fixed.

Fixed: HalfCheetah-v5, Pure SAC, weights seed 8, learning/action RNG
seed 8, environment seed 8, pool seed 8.
Modes:
  mode=intact  warmup=100   natural warmup pool, unmodified
  mode=forward warmup=2000  forward transitions (next vx > 1)
                            removed/replaced with draw=0
Judgment: 500k-1M mean, collapse line 4000.

SB3 ReplayBuffer.sample uses global np.random.randint, so seeded arms
use a subclass with its own Generator. Compare seeded arms with each
other (e.g. sample=100 vs sample=101): both leave the global NumPy RNG
untouched by sampling, so only minibatch index selection differs.
sample=standard keeps the SB3 global-RNG path and is NOT a clean
control for a seeded arm, because the two arms then also differ in
global-RNG consumption.

Usage:
  python3 run_buffer_sampling_seed.py warmup=100 mode=intact sample=100 [smoke]
  python3 run_buffer_sampling_seed.py warmup=100 mode=intact sample=101 [smoke]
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


class SeededReplayBuffer(ReplayBuffer):
    """ReplayBuffer whose minibatch indices use a dedicated RNG."""

    def __init__(self, *args, sample_seed=0, donor_seed=None,
                 switch_update=0, shuffle_seed=None, initial_size=2000, **kwargs):
        super().__init__(*args, **kwargs)
        self.sample_rng = np.random.default_rng(sample_seed)
        self.donor_rng = (None if donor_seed is None
                          else np.random.default_rng(donor_seed))
        self.sample_seed = sample_seed
        self.donor_seed = donor_seed
        self.switch_update = switch_update
        self.update_count = 0
        self.shuffle_seed = shuffle_seed
        self.shuffled_batches = None
        if shuffle_seed is not None and switch_update > 0:
            rng = np.random.default_rng(sample_seed)
            batches = [rng.integers(0, initial_size + u, size=256)
                       for u in range(1, switch_update + 1)]
            slots = [(i, j) for i, b in enumerate(batches)
                     for j, idx in enumerate(b) if idx < initial_size]
            values = np.array([batches[i][j] for i, j in slots])
            np.random.default_rng(shuffle_seed).shuffle(values)
            for (i, j), value in zip(slots, values):
                batches[i][j] = value
            self.shuffled_batches = batches

    def sample(self, batch_size, env=None):
        upper_bound = self.buffer_size if self.full else self.pos
        base_inds = self.sample_rng.integers(
            0, upper_bound, size=batch_size)
        self.update_count += 1
        if (self.shuffled_batches is not None
                and self.update_count <= self.switch_update):
            batch_inds = self.shuffled_batches[self.update_count - 1]
        elif (self.donor_rng is not None
                and self.update_count <= self.switch_update):
            batch_inds = self.donor_rng.integers(
                0, upper_bound, size=batch_size)
        else:
            batch_inds = base_inds
            if self.donor_rng is not None:
                # Keep donor sequence aligned if inspected later.
                self.donor_rng.integers(0, upper_bound, size=batch_size)
        return self._get_samples(batch_inds, env=env)

ARGS = sys.argv[1:]
SMOKE = "smoke" in ARGS
BASE_SEED = 8
WEIGHTS_SEED = 8
LEARN_SEED = 8
SAMPLE_SEED = None
DONOR_SEED = None
SWITCH_UPDATE = 0
SHUFFLE_SEED = None
WARMUP_ARG = 2000
MODE = "forward"
for arg in ARGS:
    if arg.startswith("sample="):
        value = arg.split("=", 1)[1]
        SAMPLE_SEED = None if value == "standard" else int(value)
    elif arg.startswith("warmup="):
        WARMUP_ARG = int(arg.split("=", 1)[1])
    elif arg.startswith("mode="):
        MODE = arg.split("=", 1)[1]
    elif arg.startswith("donor="):
        DONOR_SEED = int(arg.split("=", 1)[1])
    elif arg.startswith("switch="):
        SWITCH_UPDATE = int(arg.split("=", 1)[1])
    elif arg.startswith("shuffle="):
        SHUFFLE_SEED = int(arg.split("=", 1)[1])
for arg in ARGS:
    if arg.startswith("seed="):
        BASE_SEED = int(arg.split("=", 1)[1])
WEIGHTS_SEED = BASE_SEED
LEARN_SEED = BASE_SEED
assert MODE in ("forward", "intact"), "mode must be forward or intact"
assert WARMUP_ARG in (100, 2000), "warmup must be 100 or 2000"

POOL_SEED = BASE_SEED
ENV_SEED = BASE_SEED
WARMUP = WARMUP_ARG
TOTAL_STEPS = 10_000 if SMOKE else 1_000_000
for arg in ARGS:
    if arg.startswith("steps="):
        TOTAL_STEPS = 10_000 if SMOKE else int(arg.split("=", 1)[1])
SAMPLE_TAG = "standard" if SAMPLE_SEED is None else str(SAMPLE_SEED)
TAG = (f"transplant_weights{WEIGHTS_SEED}_learn{LEARN_SEED}_pool{POOL_SEED}_{MODE}_warmup{WARMUP}_"
       f"base{SAMPLE_TAG}_shuffle{SHUFFLE_SEED}_switch{SWITCH_UPDATE}_steps{TOTAL_STEPS}")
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
                learning_starts=0, seed=LEARN_SEED, verbose=0,
                **({} if SAMPLE_SEED is None else {
                    "replay_buffer_class": SeededReplayBuffer,
                    "replay_buffer_kwargs": {"sample_seed": SAMPLE_SEED, "donor_seed": DONOR_SEED, "switch_update": SWITCH_UPDATE, "shuffle_seed": SHUFFLE_SEED, "initial_size": WARMUP},
                }))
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
    print(f"weights seed={WEIGHTS_SEED}, learning RNG seed={LEARN_SEED}, "
          f"buffer sampling seed={SAMPLE_TAG}, mode={MODE}, warmup={WARMUP}")
    print(f"parameter checksum base={base_checksum:.6f} "
          f"donor={donor_checksum:.6f} copied={copied_checksum:.6f}")
    assert abs(copied_checksum - donor_checksum) < 1e-3
    # Here weights seed == learn seed (both 8), so base and donor start
    # from identical weights and their checksums must agree; requiring
    # them to differ (as in the weights!=learn component separation)
    # would crash every run. Only require a difference when the seeds
    # actually differ.
    if WEIGHTS_SEED != LEARN_SEED:
        assert abs(copied_checksum - base_checksum) > 1e-3
    return model


def run_experiment():
    os.makedirs(SAVE_DIR, exist_ok=True)
    transitions = collect_warmup(POOL_SEED)
    if MODE == "forward":
        transitions = remove_forward(transitions, POOL_SEED)
    else:
        print(f"pool={POOL_SEED} intact warmup={WARMUP}")
    # Pool fingerprint: identical across arms iff the initial pool is
    # truly the same. Compare this line between runs before reading
    # any outcome difference as a sampling effect.
    obs_sum = float(sum(float(np.sum(t[0])) for t in transitions))
    act_sum = float(sum(float(np.sum(t[1])) for t in transitions))
    rew_sum = float(sum(float(t[2]) for t in transitions))
    next_vx = np.array([t[3][VX_IDX] for t in transitions])
    print(f"pool fingerprint n={len(transitions)} obs_sum={obs_sum:.6f} "
          f"act_sum={act_sum:.6f} rew_sum={rew_sum:.6f} "
          f"next_vx>1 count={int((next_vx > VX_THRESH).sum())}")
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
    assert model.replay_buffer.size() == WARMUP
    model.learn(total_timesteps=TOTAL_STEPS - WARMUP, callback=callback,
                progress_bar=True)
    train_env.close()
    eval_env.close()
    path = f"{SAVE_DIR}/{TAG}_halfcheetah_seed{ENV_SEED}.npz"
    np.savez(path, timesteps=np.array(callback.timesteps),
             returns=np.array(callback.episode_returns))
    print(f" Saved to {path}")


if __name__ == "__main__":
    print(f"\n=== buffer sampling seed={SAMPLE_TAG} weights=8 "
          f"learn=8 pool=8 mode={MODE} warmup={WARMUP} ===")
    run_experiment()
    print("=== BUFFER SAMPLING DONE ===")
