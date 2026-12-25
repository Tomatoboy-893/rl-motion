"""Internal observation, first 100 updates, collapsed seed 8.

Orders: normal (collapsed 2,391), shuffle201 (rescued 10,344),
shuffle202 (rescued 6,240), shuffle203 (collapsed 2,387).
Judgement window for those outcomes: 500k-1M mean, line 4,000.

Primary measure fixed before running: mean absolute TD error over
updates 1-10. Secondary (descriptive only): critic loss, actor loss,
entropy coefficient, Q mean, parameter-change norm, each averaged
over updates 1-10 and 11-100.

Each order reruns only the first 100 environment steps after the
same prefilled forward-removed pool (fingerprint asserted), with the
same initial weights and learning RNG as the original runs.
No long training.
"""
import copy
import csv
import random

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.env_util import make_vec_env

SEED = 8
WARMUP = 2000
VX_IDX = 8
FINGERPRINT = (3681.673564, 136.463879, -663.095304)
ORDERS = [("normal", None, "collapsed"), ("shuffle201", 201, "rescued"),
          ("shuffle202", 202, "rescued"), ("shuffle203", 203, "collapsed")]


class SeededReplayBuffer(ReplayBuffer):
    def __init__(self, *args, sample_seed=104, switch_update=100,
                 shuffle_seed=None, initial_size=2000, **kwargs):
        super().__init__(*args, **kwargs)
        self.sample_rng = np.random.default_rng(sample_seed)
        self.switch_update = switch_update
        self.update_count = 0
        self.last_samples = None
        self.shuffled_batches = None
        if shuffle_seed is not None:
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
        upper = self.buffer_size if self.full else self.pos
        base = self.sample_rng.integers(0, upper, size=batch_size)
        self.update_count += 1
        if (self.shuffled_batches is not None
                and self.update_count <= self.switch_update):
            inds = self.shuffled_batches[self.update_count - 1]
        else:
            inds = base
        samples = self._get_samples(inds, env=env)
        self.last_samples = samples
        return samples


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
    for got, want in zip(sums, FINGERPRINT):
        assert abs(got - want) < 1e-3, "pool fingerprint mismatch"
    return result


def snapshot_rng():
    return (random.getstate(), np.random.get_state(),
            torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state[0]); np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if state[3] is not None:
        torch.cuda.set_rng_state_all(state[3])


def flat_params(model):
    return torch.cat([p.detach().float().cpu().flatten()
                      for p in model.policy.parameters()])


def td_error(model, samples):
    with torch.no_grad():
        next_actions, next_log_prob = model.actor.action_log_prob(
            samples.next_observations)
        next_q = torch.cat(model.critic_target(
            samples.next_observations, next_actions), dim=1)
        next_q = torch.min(next_q, dim=1, keepdim=True)[0]
        alpha = model.log_ent_coef.exp() if hasattr(model, "log_ent_coef") else 0.0
        target = samples.rewards + model.gamma * (1 - samples.dones) * (
            next_q - alpha * next_log_prob.reshape(-1, 1))
        current_q = torch.cat(model.critic(
            samples.observations, samples.actions), dim=1)
        current_q_min = torch.min(current_q, dim=1, keepdim=True)[0]
        return (float((current_q_min - target).abs().mean().cpu()),
                float(current_q_min.mean().cpu()))


def run_order(name, shuffle_seed, transitions):
    train_env = make_vec_env("HalfCheetah-v5", n_envs=1, seed=SEED)
    model = SAC("MlpPolicy", train_env, batch_size=256, learning_starts=0,
                seed=SEED, verbose=0,
                replay_buffer_class=SeededReplayBuffer,
                replay_buffer_kwargs={"sample_seed": 104,
                                      "shuffle_seed": shuffle_seed})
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

    logs = []
    original_train = model.train

    def train_with_log(gradient_steps, batch_size):
        before = flat_params(model)
        original_train(gradient_steps=gradient_steps, batch_size=batch_size)
        after = flat_params(model)
        values = dict(model.logger.name_to_value)
        td, q_mean = td_error(model, model.replay_buffer.last_samples)
        logs.append({
            "update": len(logs) + 1,
            "td_abs": td, "q_mean": q_mean,
            "critic_loss": float(values.get("train/critic_loss", np.nan)),
            "actor_loss": float(values.get("train/actor_loss", np.nan)),
            "ent_coef": float(values.get("train/ent_coef", np.nan)),
            "param_change": float((after - before).norm()),
        })

    model.train = train_with_log
    model.learn(total_timesteps=100)
    train_env.close()
    assert len(logs) == 100, f"{name}: {len(logs)} updates logged"
    return logs


def main():
    transitions = collect_pool()
    print("pool fingerprint ok")
    rows = []
    for name, shuffle_seed, outcome in ORDERS:
        logs = run_order(name, shuffle_seed, transitions)
        for row in logs:
            rows.append({"order": name, "outcome": outcome, **row})
        for lo, hi in ((0, 10), (10, 100)):
            part = logs[lo:hi]
            print(f"{name} ({outcome}) updates {lo+1}-{hi}: "
                  + " ".join(f"{k}={np.mean([r[k] for r in part]):.4f}"
                             for k in ("td_abs", "critic_loss", "actor_loss",
                                       "ent_coef", "q_mean", "param_change")))
    with open("internal_first100.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    print("wrote internal_first100.csv")


if __name__ == "__main__":
    main()
