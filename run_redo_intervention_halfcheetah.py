# 残課題2件目: 応答性喪失の因果の向きを介入で試す (ReDo 方式, Sokar et al. 2023)
#
# 問い: 崩壊したネットワークで観測される「seed 7 由来の状態への応答性喪失
# (休眠ユニットの分離)」は、崩壊を維持する原因か、それとも結果・マーカーか。
#
# 介入: 学習中、定期的に休眠ユニットを再初期化して可塑性を保ち続ける (ReDo)。
#   - redo アーム: 自分のバッファの状態で測った休眠ユニット (Sokar 定義, 相対閾値 0.1)
#     を対象に再初期化する。先行研究に忠実な形で、外部 (seed 7) の情報は使わない。
#   - random アーム (対照): 同じタイミング・同じ層・同じ個数だけ、ランダムに選んだ
#     ユニットを再初期化する。「休眠を狙った維持」と「単なる摂動」を分けるための対照。
# 読み分け (実行前に固定):
#   - redo だけが防ぐ -> 休眠を狙った維持が効いた。因果の一部として支持。
#   - 両方とも防ぐ -> 効果は摂動一般によるもの。休眠そのものは特定できない。
#   - 両方とも防げない -> ユニット休眠は維持原因ではない (マーカー/結果の読みが強まる)。
#   判定窓 500k-1M, ライン 4,000。redo の2本が両方とも崩壊した場合、random は
#   より弱い無標的の摂動であり結果が覆る見込みが薄いため、打ち切ってよい。
# 操作チェック: 各チェック時点で再初期化前の休眠率 (自バッファ上) を記録する。
#   redo アームで休眠率が本体より低く保たれていなければ介入が効いていない。
#
# 再初期化の手続き (ReDo): 休眠ユニットの入力側の重みは層の初期分布から引き直し、
# 出力側の重みは 0 にする。Adam のモーメントも該当する行・列を 0 に戻す。
# クリティックを触った場合はターゲットネットワークへ即時コピーする。
#
# 使い方:
#   python3 run_redo_intervention_halfcheetah.py smoke   # seed8/redo を 12k steps
#   python3 run_redo_intervention_halfcheetah.py         # 本番4本 (各1M)
# 出力: ./npz_logs_redo_halfcheetah/

import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

ENV_ID = "HalfCheetah-v5"
TOTAL_STEPS = 1_000_000
EVAL_FREQ = 5_000
N_EVAL_EPISODES = 5
CHECK_EVERY = 10_000      # 介入と休眠測定の間隔 (環境ステップ)
DORMANT_TAU = 0.1         # Sokar 定義の相対閾値 (測定と同じ)
BATCH = 4096              # 休眠測定に使うバッファ標本
OUT_DIR = Path("./npz_logs_redo_halfcheetah")

# (seed, arm) の実行順: redo を先に回し、両方崩壊なら random は打ち切り可
RUNS = [(8, "redo"), (2, "redo"), (8, "random"), (2, "random")]


# ---------------- 休眠測定と再初期化 ----------------

def layer_pairs_actor(actor):
    """アクターの (入力側Linear, [出力側Linear...]) の組。ReLU 層の順。"""
    latent = actor.latent_pi
    return [(latent[0], [latent[2]]), (latent[2], [actor.mu, actor.log_std])]


def layer_pairs_qnet(qnet):
    return [(qnet[0], [qnet[2]]), (qnet[2], [qnet[4]])]


def relu_modules_actor(actor):
    return [actor.latent_pi[1], actor.latent_pi[3]]


def relu_modules_qnet(qnet):
    return [qnet[1], qnet[3]]


def collect_activations(modules, forward_fn):
    """ReLU モジュールにフックを付け、forward 1回分の活性を集める。"""
    acts = [[] for _ in modules]
    handles = []

    def make_hook(i):
        def hook(module, inp, out):
            acts[i].append(out.detach())
        return hook

    for i, m in enumerate(modules):
        handles.append(m.register_forward_hook(make_hook(i)))
    try:
        with torch.no_grad():
            forward_fn()
    finally:
        for h in handles:
            h.remove()
    return [torch.cat(a, dim=0) for a in acts]


def dormant_units(activations, tau=DORMANT_TAU):
    """層ごとに休眠ユニットのインデックスと休眠率を返す (Sokar 相対定義)。"""
    out = []
    for act in activations:
        score = act.mean(dim=0)  # ReLU 出力は非負なので |.| は不要
        thr = tau * score.mean()
        idx = (score <= thr).nonzero(as_tuple=True)[0]
        out.append((idx, float(len(idx)) / score.numel()))
    return out


def _zero_opt_state(optimizer, param, rows=None, cols=None):
    if optimizer is None:
        return
    state = optimizer.state.get(param, {})
    for key in ("exp_avg", "exp_avg_sq"):
        if key in state:
            t = state[key]
            if rows is not None:
                t[rows] = 0
            if cols is not None:
                t[:, cols] = 0


@torch.no_grad()
def reset_units(pairs, dormant_idx_list, optimizer, generator):
    """pairs と休眠インデックスの組に従い再初期化する。戻り値は再初期化した総数。"""
    total = 0
    for (lin_in, lin_outs), idx in zip(pairs, dormant_idx_list):
        if len(idx) == 0:
            continue
        idx_list = idx.tolist()
        # 入力側: 同じ形の新規 Linear の初期分布から行を引き直す
        fresh = nn.Linear(lin_in.in_features, lin_in.out_features).to(
            lin_in.weight.device)
        lin_in.weight[idx_list] = fresh.weight[idx_list]
        if lin_in.bias is not None:
            lin_in.bias[idx_list] = fresh.bias[idx_list]
        _zero_opt_state(optimizer, lin_in.weight, rows=idx)
        if lin_in.bias is not None:
            _zero_opt_state(optimizer, lin_in.bias, rows=idx)
        # 出力側: 該当する列を 0 にする
        for lin_out in lin_outs:
            lin_out.weight[:, idx_list] = 0
            _zero_opt_state(optimizer, lin_out.weight, cols=idx)
        total += len(idx_list)
    return total


class ReDoCallback(BaseCallback):
    """CHECK_EVERY ごとに休眠を測り、arm に応じて再初期化する。"""

    def __init__(self, arm, seed):
        super().__init__()
        self.arm = arm
        self.rng = np.random.default_rng(10_000 + seed)
        self.log = {k: [] for k in (
            "check_steps", "dorm_actor", "dorm_critic",
            "reset_actor", "reset_critic")}

    def _buffer_batch(self):
        model = self.model
        buf = model.replay_buffer
        n = buf.pos if not buf.full else buf.buffer_size
        idx = self.rng.integers(0, n, size=min(BATCH, n))
        obs = torch.as_tensor(
            buf.observations[idx, 0], dtype=torch.float32,
            device=model.device)
        act = torch.as_tensor(
            buf.actions[idx, 0], dtype=torch.float32, device=model.device)
        return obs, act

    def _on_step(self):
        if self.num_timesteps % CHECK_EVERY != 0:
            return True
        model = self.model
        buf = model.replay_buffer
        n = buf.pos if not buf.full else buf.buffer_size
        if n < BATCH:
            return True
        policy = model.policy
        obs, act = self._buffer_batch()

        # --- アクター ---
        a_pairs = layer_pairs_actor(policy.actor)
        a_acts = collect_activations(
            relu_modules_actor(policy.actor),
            lambda: policy.actor.latent_pi(obs))
        a_dorm = dormant_units(a_acts)
        # --- クリティック (qf ごと) ---
        obs_act = torch.cat([obs, act], dim=1)
        c_pairs, c_dorm = [], []
        for qnet in policy.critic.q_networks:
            c_pairs.append(layer_pairs_qnet(qnet))
            acts = collect_activations(
                relu_modules_qnet(qnet), lambda q=qnet: q(obs_act))
            c_dorm.append(dormant_units(acts))

        dorm_actor = float(np.mean([f for _, f in a_dorm]))
        dorm_critic = float(np.mean(
            [f for per in c_dorm for _, f in per]))

        def choose(dorm_list, acts_list):
            """arm に応じて再初期化対象のインデックス列を決める。"""
            chosen = []
            for (idx, _), act_t in zip(dorm_list, acts_list):
                if self.arm == "redo":
                    chosen.append(idx)
                else:  # random: 同じ個数をランダムに選ぶ
                    n_units = act_t.shape[1]
                    k = len(idx)
                    sel = self.rng.choice(n_units, size=k, replace=False) \
                        if k > 0 else np.array([], dtype=int)
                    chosen.append(torch.as_tensor(
                        np.sort(sel), device=act_t.device))
            return chosen

        gen = None
        n_ra = reset_units(a_pairs, choose(a_dorm, a_acts),
                           policy.actor.optimizer, gen)
        n_rc = 0
        for pairs, dorm_list, qnet in zip(
                c_pairs, c_dorm, policy.critic.q_networks):
            acts = collect_activations(
                relu_modules_qnet(qnet), lambda q=qnet: q(obs_act))
            n_rc += reset_units(pairs, choose(dorm_list, acts),
                                policy.critic.optimizer, gen)
        if n_rc > 0:
            policy.critic_target.load_state_dict(policy.critic.state_dict())

        self.log["check_steps"].append(self.num_timesteps)
        self.log["dorm_actor"].append(dorm_actor)
        self.log["dorm_critic"].append(dorm_critic)
        self.log["reset_actor"].append(n_ra)
        self.log["reset_critic"].append(n_rc)
        print(f"  [redo:{self.arm}] {self.num_timesteps} steps: "
              f"dorm_actor={dorm_actor:.3f} dorm_critic={dorm_critic:.3f} "
              f"reset actor={n_ra} critic={n_rc}", flush=True)
        return True


# ---------------- 評価 ----------------

class EvalCallback(BaseCallback):
    def __init__(self, seed):
        super().__init__()
        self.eval_env = gym.make(ENV_ID)
        self.eval_env.reset(seed=seed + 999)
        self.timesteps_log, self.returns_log = [], []

    def _run_eval(self):
        rets = []
        for _ in range(N_EVAL_EPISODES):
            obs, _ = self.eval_env.reset()
            done, ep_ret = False, 0.0
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = self.eval_env.step(action)
                ep_ret += float(reward)
                done = terminated or truncated
            rets.append(ep_ret)
        return float(np.mean(rets))

    def _on_step(self):
        if self.num_timesteps % EVAL_FREQ == 0:
            r = self._run_eval()
            self.timesteps_log.append(self.num_timesteps)
            self.returns_log.append(r)
        return True


def run_one(seed, arm, total_steps):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    env = gym.make(ENV_ID)
    model = SAC("MlpPolicy", env, seed=seed, verbose=0)
    redo_cb = ReDoCallback(arm, seed)
    eval_cb = EvalCallback(seed)
    t0 = time.time()
    model.learn(total_timesteps=total_steps, callback=[redo_cb, eval_cb])
    elapsed = time.time() - t0
    out = OUT_DIR / f"pure_sac_halfcheetah_seed{seed}_redo{arm}.npz"
    np.savez(
        out,
        timesteps=np.array(eval_cb.timesteps_log),
        returns=np.array(eval_cb.returns_log),
        **{k: np.array(v) for k, v in redo_cb.log.items()},
    )
    tail = np.array(eval_cb.returns_log)
    ts = np.array(eval_cb.timesteps_log)
    m = ts >= 500_000
    verdict = float(tail[m].mean()) if m.any() else float("nan")
    print(f"done seed{seed} {arm}: {elapsed/60:.1f} min, "
          f"500k-1M mean = {verdict:.1f} -> {out}", flush=True)
    env.close()
    eval_cb.eval_env.close()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        print("smoke: seed8 redo, 12k steps (checks at 10k)", flush=True)
        run_one(8, "redo", 12_000)
        print("SMOKE OK", flush=True)
        return
    for seed, arm in RUNS:
        print(f"=== seed {seed} arm {arm} ===", flush=True)
        run_one(seed, arm, TOTAL_STEPS)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
