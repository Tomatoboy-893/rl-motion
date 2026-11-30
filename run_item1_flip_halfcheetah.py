#!/usr/bin/env python3
"""
項目1: 反転介入（50k バッファ移植＋序盤前進アシスト）
================================================================

位置づけ（2026-11-30 設計確定・ユーザー承認済み）
--------------------------------------------------
未解決6項目の最後、項目1（引き金そのもの）に答える介入。
項目5（項目2・5結果_統合再走_2026-11-30.md）で、序盤データの
分岐は 10–50k で起き、候補は (1) 前進の掴み方（x速度）、
(2) 歩容の形（後腿関節角）、(3) 行動の大きさ、と特定された。
本スクリプトは2つの介入を実装する。

設計メモ: 項目1設計_反転介入_2026-11-30.md

案1: 50k 分岐のバッファ移植（--make-state50 → --transplant）
------------------------------------------------------------
第1段で seeds 8・7 × 両手法の 50k 状態（モデル＋バッファ）を
保存し、第2段で「モデルはそのまま、バッファだけ相手シードの
ものに差し替えて」50k→500k を継続する。条件は手法ごとに4つ。
- own    : seed 8 モデル＋seed 8 バッファ（分岐の対照）
- donor  : seed 8 モデル＋seed 7 バッファ（健全なデータで救えるか）
- poison : seed 7 モデル＋seed 8 バッファ（這いのデータで倒れるか）
- own7   : seed 7 モデル＋seed 7 バッファ（分岐の対照）

先輩版の β の手当て: 項目4・ステップ3の先輩版の継続では、ロード
後に β が分岐値のまま動かなかった（SB3 の保存・読み込みでは
モデル直付けのオプティマイザ状態が正しく復元されないことがある。
ステップ3の docstring にも記録済み）。本スクリプトでは元の条件
（β は適応する）に戻すため、ロード後に β オプティマイザを読み
込んだ log_beta へ作り直す（Adam、lr=1e-3）。作り直しの前に、
既存オプティマイザが読み込んだ log_beta を指しているかの同一性
チェックをログに出す。β の値そのものは保存状態から復元する。

案2: 序盤だけ前進アシスト（--assist）
--------------------------------------
seed 8 ペアを 0 から回し直し、最初の 50k ステップだけ報酬に
r' = r + 1.0 * v_x（v_x は観測 index 8）を足す。50k 以降は通常
の報酬。記録は項目5と同じ序盤データ集計（報酬はボーナス適用前
で集計し、ボーナス量は別キーで記録）。

判定（設計メモで事前に固定）
----------------------------
- 移植: 最終窓 450–500k の評価平均。donor ≥ 4,000 で「データで
  救済」、poison < 4,000 で「データで崩壊」。前提チェックとして
  own < 4,000 かつ own7 ≥ 4,000。
- アシスト: 最終窓 450–500k の評価平均 ≥ 4,000 で救済。前提
  チェックとして、アシスト期間（10–50k 窓）の x速度平均が健全
  seed 7 の同窓水準（SAC 1.074 / 先輩版 1.816、項目2＋5再走の
  実測）に達していること。

条件（従来と同一）
------------------
- 環境: HalfCheetah-v5 / batch_size=256
- pure_sac   : PureSACWithLogging（sac_models.py）
- fixed_prior: SACWithFixedPrior（sac_adr_main.py）
  prior_std=2.0 / target_kl=1.0 / beta_kl=0.01 / beta_lr=1e-3
- 評価: 5,000 steps ごとに 5 エピソード（決定論的）。
  train seed = seed、eval seed = seed+1000。
- プローブ記録: ステップ2の CriticProbeCallback をそのまま使う。

使い方（keisanB の rl-motion 直下で）
-------------------------------------
# 試し回し（前景。状態作り3本＋移植3本＋アシスト1本の小規模版）
python3 run_item1_flip_halfcheetah.py --smoke

# 本番・案1（状態作り4本＋移植8本。約11時間）
nohup python3 -u run_item1_flip_halfcheetah.py --plan-transplant > item1_transplant_result.txt 2>&1 &

# 本番・案2（アシスト2本。約3時間）
nohup python3 -u run_item1_flip_halfcheetah.py --plan-assist > item1_assist_result.txt 2>&1 &

# 全部（案1→案2。約14時間）
nohup python3 -u run_item1_flip_halfcheetah.py --plan-item1 > item1_result.txt 2>&1 &

出力
----
保存先は ./npz_logs_item1_halfcheetah/。
- 状態: state50k/{algo}_halfcheetah_seed{seed}_state_50k.zip と
  state50k/{algo}_halfcheetah_seed{seed}_state_50k_replay_buffer.pkl
- 第1段の npz: {algo}_halfcheetah_seed{seed}_item1state.npz
- 移植の npz: {algo}_halfcheetah_seed{nets}_item1_{own|donor|poison|own7}.npz
  （timesteps は 50k から 500k の絶対値）
- アシストの npz: {algo}_halfcheetah_seed8_item1_assist.npz
  （項目5の data_* キーと assist_bonus_mean を追加で含む）
"""

import argparse
import functools
import os

import numpy as np
import torch

import gymnasium as gym
from stable_baselines3.common.env_util import make_vec_env

from sac_models import PureSACWithLogging
from sac_adr_main import SACWithFixedPrior
from run_critic_probe_halfcheetah import (
    CriticProbeCallback,
    FixedUnifiedReturnCallback,
)

SAVE_DIR = "./npz_logs_item1_halfcheetah"
STATE_DIR = os.path.join(SAVE_DIR, "state50k")
STATE_STEPS = 50_000
CONTINUE_STEPS = 450_000
ASSIST_UNTIL = 50_000
ASSIST_LAMBDA = 1.0
DATA_WINDOW = 1000
STATE_SEEDS = [("pure_sac", 8), ("pure_sac", 7),
               ("fixed_prior", 8), ("fixed_prior", 7)]
# (条件名, モデルのシード, バッファのシード)
TRANSPLANT_CONDITIONS = [
    ("own", 8, 8),
    ("donor", 8, 7),
    ("poison", 7, 8),
    ("own7", 7, 7),
]


def _state_zip_path(algo_type, seed, state_steps):
    return os.path.join(
        STATE_DIR,
        f"{algo_type}_halfcheetah_seed{seed}_state_{state_steps // 1000}k.zip",
    )


def _state_buffer_path(algo_type, seed, state_steps):
    return os.path.join(
        STATE_DIR,
        f"{algo_type}_halfcheetah_seed{seed}_state_{state_steps // 1000}k_replay_buffer.pkl",
    )


def _build_model(algo_type, train_env, seed, batch_size=256):
    """既存ランと同一のモデル構築（ステップ2・3と同じ）。"""
    if algo_type == "pure_sac":
        return PureSACWithLogging(
            "MlpPolicy", train_env, batch_size=batch_size, seed=seed, verbose=0
        )
    elif algo_type == "fixed_prior":
        return SACWithFixedPrior(
            "MlpPolicy",
            train_env,
            batch_size=batch_size,
            beta_kl=0.01,
            beta_lr=1e-3,
            target_kl=1.0,
            prior_std=2.0,
            seed=seed,
            verbose=0,
        )
    raise ValueError(f"unknown algo_type: {algo_type}")


def _model_class(algo_type):
    if algo_type == "pure_sac":
        return PureSACWithLogging
    if algo_type == "fixed_prior":
        return SACWithFixedPrior
    raise ValueError(f"unknown algo_type: {algo_type}")


def _save_npz(file_path, model, eval_callback, probe_callback, log_starts,
              extra=None):
    """ステップ2・3と同じキーの npz を保存する（extra で追加キーを足せる）。"""
    def _slice(attr):
        values = list(getattr(model, attr))
        return np.array(values[log_starts.get(attr, 0):])

    save_dict = {
        "timesteps": np.array(eval_callback.timesteps),
        "returns": np.array(eval_callback.episode_returns),
        "pi_entropies": _slice("pi_entropies"),
        "alpha_logs": _slice("alpha_logs"),
        "probe_timesteps": np.array(probe_callback.probe_timesteps),
        "q1_mean": np.array(probe_callback.q1_mean),
        "q2_mean": np.array(probe_callback.q2_mean),
        "target_q_mean": np.array(probe_callback.target_q_mean),
        "next_log_prob_mean": np.array(probe_callback.next_log_prob_mean),
        "q_std": np.array(probe_callback.q_std),
        "td_abs_mean": np.array(probe_callback.td_abs_mean),
        "td_std": np.array(probe_callback.td_std),
        "critic_loss_probe": np.array(probe_callback.critic_loss_probe),
        "critic_grad_norm": np.array(probe_callback.critic_grad_norm),
        "actor_grad_norm": np.array(probe_callback.actor_grad_norm),
        "dormant_frac_qf0": np.array(probe_callback.dormant_frac_qf0),
        "dormant_frac_qf1": np.array(probe_callback.dormant_frac_qf1),
    }
    if hasattr(model, "kl_values"):
        save_dict["kl_values"] = _slice("kl_values")
    if hasattr(model, "beta_logs"):
        save_dict["beta_logs"] = _slice("beta_logs")
    if extra:
        save_dict.update(extra)
    np.savez(file_path, **save_dict)
    print(f" Saved to {file_path}")
    print(f" probe points: {len(probe_callback.probe_timesteps)}")


def _print_branch_state(model, algo_type, label):
    """分岐点の状態を表示する（読み込みが正しいかの確認用）。"""
    n_buf = None
    try:
        n_buf = int(model.replay_buffer.size())
    except Exception:
        pass
    alpha = None
    try:
        alpha = float(torch.exp(model.log_ent_coef.detach()).item())
    except Exception:
        pass
    msg = f" [item1] {label}: num_timesteps={model.num_timesteps:,}  buffer={n_buf}  alpha={alpha}"
    if algo_type == "fixed_prior":
        beta = None
        try:
            beta = float(torch.exp(model.log_beta.detach()).item())
        except Exception:
            pass
        msg += f"  beta={beta}"
    print(msg)


def _load_model(algo_type, zip_path, train_env):
    """保存状態を読み込む。先輩版は読み込み専用サブクラス経由（ステップ3と
    同じ理由）＋ β オプティマイザの同一性チェックと作り直しを行う。"""
    if algo_type == "fixed_prior":
        class _LoadableFixedPrior(SACWithFixedPrior):
            def __init__(self, *args, beta_kl=0.01, beta_lr=1e-3,
                         target_kl=1.0, prior_std=2.0, **kwargs):
                super().__init__(*args, beta_kl=beta_kl, beta_lr=beta_lr,
                                 target_kl=target_kl, prior_std=prior_std,
                                 **kwargs)

        model = _LoadableFixedPrior.load(zip_path, env=train_env)
        # β オプティマイザが、読み込んだ log_beta を指しているかを確認し、
        # 元の条件（β は適応する）に戻すため作り直す（項目1設計メモ参照）。
        try:
            params = model.beta_optimizer.param_groups[0]["params"]
            attached = len(params) == 1 and params[0] is model.log_beta
        except Exception as e:
            attached = f"確認失敗: {e}"
        print(f" [item1] β オプティマイザの同一性チェック（作り直し前）: {attached}")
        model.beta_optimizer = torch.optim.Adam([model.log_beta], lr=1e-3)
        print(" [item1] β オプティマイザを読み込んだ log_beta へ作り直した（Adam, lr=1e-3）")
        return model
    return _model_class(algo_type).load(zip_path, env=train_env)


# ---------------------------------------------------------------------------
# 案2: 前進アシスト＋序盤データ記録のラッパー
# ---------------------------------------------------------------------------
class ForwardAssistRecorder(gym.Wrapper):
    """最初の assist_until ステップだけ報酬に λ * v_x（観測 index 8）を
    足し、項目5と同じ序盤データの集計を行う（集計はボーナス適用前の
    報酬で行い、ボーナス量は窓ごとに別に記録する）。"""

    def __init__(self, env, assist_until=ASSIST_UNTIL,
                 assist_lambda=ASSIST_LAMBDA, window=DATA_WINDOW):
        super().__init__(env)
        self.assist_until = int(assist_until)
        self.assist_lambda = float(assist_lambda)
        self.window = int(window)
        self.step_count = 0
        self._ep_return = 0.0
        self._ep_length = 0
        self.first_episodes_return = []
        self.first_episodes_length = []
        self.first_episodes_end_step = []
        self.windows = []
        self._reset_acc()

    def _reset_acc(self):
        self._n = 0
        self._obs_sum = None
        self._obs_sumsq = None
        self._act_sum = None
        self._act_sumsq = None
        self._act_abs_sum = None
        self._rew_sum = 0.0
        self._rew_sumsq = 0.0
        self._bonus_sum = 0.0
        self._ep_returns = []

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._ep_return = 0.0
        self._ep_length = 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        obs_f = np.asarray(obs, dtype=np.float64).ravel()
        act_f = np.asarray(action, dtype=np.float64).ravel()
        rew = float(np.asarray(reward).ravel()[0])
        bonus = 0.0
        if self.step_count < self.assist_until:
            bonus = self.assist_lambda * float(obs_f[8])
        if self._obs_sum is None:
            self._obs_sum = np.zeros_like(obs_f)
            self._obs_sumsq = np.zeros_like(obs_f)
            self._act_sum = np.zeros_like(act_f)
            self._act_sumsq = np.zeros_like(act_f)
            self._act_abs_sum = np.zeros_like(act_f)
        self._n += 1
        self._obs_sum += obs_f
        self._obs_sumsq += obs_f ** 2
        self._act_sum += act_f
        self._act_sumsq += act_f ** 2
        self._act_abs_sum += np.abs(act_f)
        self._rew_sum += rew
        self._rew_sumsq += rew ** 2
        self._bonus_sum += bonus
        self.step_count += 1
        self._ep_return += rew
        self._ep_length += 1
        if terminated or truncated:
            self._ep_returns.append(self._ep_return)
            if len(self.first_episodes_return) < 200:
                self.first_episodes_return.append(self._ep_return)
                self.first_episodes_length.append(self._ep_length)
                self.first_episodes_end_step.append(self.step_count)
            self._ep_return = 0.0
            self._ep_length = 0
        if self.step_count % self.window == 0:
            self._flush_window()
        return obs, rew + bonus, terminated, truncated, info

    def _flush_window(self):
        n = max(self._n, 1)
        obs_mean = self._obs_sum / n
        obs_var = np.maximum(self._obs_sumsq / n - obs_mean ** 2, 0.0)
        act_mean = self._act_sum / n
        act_var = np.maximum(self._act_sumsq / n - act_mean ** 2, 0.0)
        rew_mean = self._rew_sum / n
        rew_var = max(self._rew_sumsq / n - rew_mean ** 2, 0.0)
        self.windows.append({
            "end_step": self.step_count,
            "obs_mean": obs_mean,
            "obs_std": np.sqrt(obs_var),
            "act_mean": act_mean,
            "act_std": np.sqrt(act_var),
            "act_abs_mean": self._act_abs_sum / n,
            "rew_mean": rew_mean,
            "rew_std": float(np.sqrt(rew_var)),
            "ep_return_mean": (float(np.mean(self._ep_returns))
                               if self._ep_returns else float("nan")),
            "ep_count": len(self._ep_returns),
            "assist_bonus_mean": self._bonus_sum / n,
        })
        self._reset_acc()

    def finalize(self):
        if self._n > 0:
            self._flush_window()


def _find_assist_recorder(vec_env):
    try:
        env = vec_env.envs[0]
    except Exception:
        return None
    seen = 0
    while env is not None and seen < 20:
        if isinstance(env, ForwardAssistRecorder):
            return env
        env = getattr(env, "env", None)
        seen += 1
    return None


def _recorder_extra(recorder):
    """記録ラッパーの窓データを npz 用の辞書にする（項目2＋5再走と同じキー）。"""
    if recorder is None:
        print(" [item1] WARNING: 記録ラッパーが見つかりません（data_* キーは空）")
        return {}
    recorder.finalize()
    w = recorder.windows
    return {
        "data_window_end": np.array([x["end_step"] for x in w]),
        "obs_mean": np.array([x["obs_mean"] for x in w]),
        "obs_std": np.array([x["obs_std"] for x in w]),
        "act_mean": np.array([x["act_mean"] for x in w]),
        "act_std": np.array([x["act_std"] for x in w]),
        "act_abs_mean": np.array([x["act_abs_mean"] for x in w]),
        "rew_mean": np.array([x["rew_mean"] for x in w]),
        "rew_std": np.array([x["rew_std"] for x in w]),
        "train_ep_return_mean": np.array([x["ep_return_mean"] for x in w]),
        "train_ep_count": np.array([x["ep_count"] for x in w]),
        "assist_bonus_mean": np.array([x["assist_bonus_mean"] for x in w]),
        "first_episodes_return": np.array(recorder.first_episodes_return),
        "first_episodes_length": np.array(recorder.first_episodes_length),
        "first_episodes_end_step": np.array(recorder.first_episodes_end_step),
    }


# ---------------------------------------------------------------------------
# 案1 第1段: 50k 状態の作り直し
# ---------------------------------------------------------------------------
def make_state50(algo_type, seed, state_steps=STATE_STEPS, batch_size=256,
                 probe_every=5000, tag=""):
    os.makedirs(STATE_DIR, exist_ok=True)
    checkpoint_dir = os.path.join(SAVE_DIR, "checkpoints_state")
    os.makedirs(checkpoint_dir, exist_ok=True)

    train_env = make_vec_env("HalfCheetah-v5", n_envs=1, seed=seed)
    eval_env = gym.make("HalfCheetah-v5")
    eval_env.reset(seed=seed + 1000)

    eval_callback = FixedUnifiedReturnCallback(
        eval_env=eval_env, eval_freq=5000, n_eval_episodes=5,
        deterministic=True, render=False,
    )
    probe_callback = CriticProbeCallback(
        algo_type=algo_type, seed=seed, save_dir=SAVE_DIR,
        checkpoint_dir=checkpoint_dir, batch_size=batch_size,
        probe_every=probe_every, checkpoint_every=100000,
    )
    model = _build_model(algo_type, train_env, seed, batch_size=batch_size)

    print(f"[{algo_type.upper()}] ITEM1 make-state50 Seed {seed} "
          f"(0 -> {state_steps:,} steps)...")
    model.learn(total_timesteps=state_steps,
                callback=[eval_callback, probe_callback], progress_bar=True)

    zip_path = _state_zip_path(algo_type, seed, state_steps)
    buffer_path = _state_buffer_path(algo_type, seed, state_steps)
    model.save(zip_path)
    print(f" [item1] model saved: {zip_path}")
    try:
        model.save_replay_buffer(buffer_path)
        print(f" [item1] replay buffer saved: {buffer_path}")
    except Exception as e:
        train_env.close()
        eval_env.close()
        raise RuntimeError(f"バッファの保存に失敗しました: {e}")

    _print_branch_state(model, algo_type, "make-state50 終了時点")

    npz_path = os.path.join(
        SAVE_DIR, f"{algo_type}_halfcheetah_seed{seed}_item1state{tag}.npz"
    )
    _save_npz(npz_path, model, eval_callback, probe_callback, log_starts={})

    train_env.close()
    eval_env.close()
    return zip_path, buffer_path


# ---------------------------------------------------------------------------
# 案1 第2段: バッファ移植して継続
# ---------------------------------------------------------------------------
def transplant(algo_type, nets_seed, data_seed, state_steps=STATE_STEPS,
               continue_steps=CONTINUE_STEPS, batch_size=256,
               probe_every=5000, tag=""):
    cond = {(8, 8): "own", (8, 7): "donor",
            (7, 8): "poison", (7, 7): "own7"}[(nets_seed, data_seed)]
    os.makedirs(SAVE_DIR, exist_ok=True)
    checkpoint_dir = os.path.join(SAVE_DIR, f"checkpoints_{cond}")
    os.makedirs(checkpoint_dir, exist_ok=True)

    zip_path = _state_zip_path(algo_type, nets_seed, state_steps)
    buffer_path = _state_buffer_path(algo_type, data_seed, state_steps)
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"状態ファイルがありません: {zip_path}（先に --make-state50 を実行してください）")
    if not os.path.exists(buffer_path):
        raise FileNotFoundError(f"バッファがありません: {buffer_path}（先に --make-state50 を実行してください）")

    train_env = make_vec_env("HalfCheetah-v5", n_envs=1, seed=nets_seed)
    eval_env = gym.make("HalfCheetah-v5")
    eval_env.reset(seed=nets_seed + 1000)

    model = _load_model(algo_type, zip_path, train_env)
    model.load_replay_buffer(buffer_path)
    _print_branch_state(
        model, algo_type,
        f"読み込み直後（条件 {cond}: モデル seed {nets_seed}＋バッファ seed {data_seed}）")

    log_starts = {
        attr: len(getattr(model, attr, []))
        for attr in ("pi_entropies", "alpha_logs", "kl_values", "beta_logs")
    }

    eval_callback = FixedUnifiedReturnCallback(
        eval_env=eval_env, eval_freq=5000, n_eval_episodes=5,
        deterministic=True, render=False,
    )
    probe_callback = CriticProbeCallback(
        algo_type=algo_type, seed=nets_seed, save_dir=SAVE_DIR,
        checkpoint_dir=checkpoint_dir, batch_size=batch_size,
        probe_every=probe_every, checkpoint_every=100000,
    )

    print(f"[{algo_type.upper()}] ITEM1 transplant condition={cond} "
          f"(nets seed {nets_seed} + buffer seed {data_seed}, "
          f"{state_steps:,} -> {state_steps + continue_steps:,} steps)...")
    model.learn(total_timesteps=continue_steps,
                callback=[eval_callback, probe_callback],
                progress_bar=True, reset_num_timesteps=False)

    npz_path = os.path.join(
        SAVE_DIR,
        f"{algo_type}_halfcheetah_seed{nets_seed}_item1_{cond}{tag}.npz",
    )
    _save_npz(npz_path, model, eval_callback, probe_callback,
              log_starts=log_starts)

    train_env.close()
    eval_env.close()
    return npz_path


# ---------------------------------------------------------------------------
# 案2: 序盤前進アシスト
# ---------------------------------------------------------------------------
def assist(algo_type, seed=8, total_timesteps=500_000,
           assist_until=ASSIST_UNTIL, assist_lambda=ASSIST_LAMBDA,
           batch_size=256, probe_every=5000, tag=""):
    os.makedirs(SAVE_DIR, exist_ok=True)
    checkpoint_dir = os.path.join(SAVE_DIR, "checkpoints_assist")
    os.makedirs(checkpoint_dir, exist_ok=True)

    train_env = make_vec_env(
        "HalfCheetah-v5", n_envs=1, seed=seed,
        wrapper_class=functools.partial(
            ForwardAssistRecorder, assist_until=assist_until,
            assist_lambda=assist_lambda, window=DATA_WINDOW),
    )
    eval_env = gym.make("HalfCheetah-v5")
    eval_env.reset(seed=seed + 1000)

    eval_callback = FixedUnifiedReturnCallback(
        eval_env=eval_env, eval_freq=5000, n_eval_episodes=5,
        deterministic=True, render=False,
    )
    probe_callback = CriticProbeCallback(
        algo_type=algo_type, seed=seed, save_dir=SAVE_DIR,
        checkpoint_dir=checkpoint_dir, batch_size=batch_size,
        probe_every=probe_every, checkpoint_every=100000,
    )
    model = _build_model(algo_type, train_env, seed, batch_size=batch_size)

    print(f"[{algo_type.upper()}] ITEM1 assist Seed {seed} "
          f"(0 -> {total_timesteps:,} steps, assist until {assist_until:,} "
          f"lambda={assist_lambda})...")
    model.learn(total_timesteps=total_timesteps,
                callback=[eval_callback, probe_callback], progress_bar=True)

    recorder = _find_assist_recorder(train_env)
    npz_path = os.path.join(
        SAVE_DIR, f"{algo_type}_halfcheetah_seed{seed}_item1_assist{tag}.npz"
    )
    _save_npz(npz_path, model, eval_callback, probe_callback, log_starts={},
              extra=_recorder_extra(recorder))

    train_env.close()
    eval_env.close()
    return npz_path


# ---------------------------------------------------------------------------
# 実行計画
# ---------------------------------------------------------------------------
def run_plan_transplant(state_steps=STATE_STEPS,
                        continue_steps=CONTINUE_STEPS):
    for algo_type, seed in STATE_SEEDS:
        zip_path = _state_zip_path(algo_type, seed, state_steps)
        buffer_path = _state_buffer_path(algo_type, seed, state_steps)
        if os.path.exists(zip_path) and os.path.exists(buffer_path):
            print(f" [item1] 状態は保存済みのため作り直しを省略: {algo_type} seed {seed}")
            continue
        make_state50(algo_type, seed, state_steps=state_steps)
    for algo_type in ("pure_sac", "fixed_prior"):
        for cond, nets_seed, data_seed in TRANSPLANT_CONDITIONS:
            print(f"\n==========================================")
            print(f" ITEM1 TRANSPLANT: {algo_type} | condition: {cond}")
            print(f"==========================================")
            transplant(algo_type, nets_seed, data_seed,
                       state_steps=state_steps, continue_steps=continue_steps)


def run_plan_assist():
    for algo_type in ("pure_sac", "fixed_prior"):
        print(f"\n==========================================")
        print(f" ITEM1 ASSIST: {algo_type} | seed 8")
        print(f"==========================================")
        assist(algo_type, seed=8)


def run_plan_item1():
    run_plan_transplant()
    run_plan_assist()
    print("=== ITEM1 PLAN DONE ===")


def run_smoke():
    print("=== ITEM1 SMOKE ===")
    make_state50("pure_sac", 8, state_steps=4_000, probe_every=1000, tag="_smoke")
    make_state50("pure_sac", 7, state_steps=4_000, probe_every=1000, tag="_smoke")
    make_state50("fixed_prior", 8, state_steps=4_000, probe_every=1000, tag="_smoke")
    transplant("pure_sac", 8, 7, state_steps=4_000, continue_steps=2_000,
               probe_every=1000, tag="_smoke")
    transplant("pure_sac", 8, 8, state_steps=4_000, continue_steps=2_000,
               probe_every=1000, tag="_smoke")
    transplant("fixed_prior", 8, 8, state_steps=4_000, continue_steps=2_000,
               probe_every=1000, tag="_smoke")
    assist("pure_sac", seed=8, total_timesteps=6_000, assist_until=4_000,
           probe_every=1000, tag="_smoke")
    print("=== SMOKE DONE ===")


def main():
    parser = argparse.ArgumentParser(
        description="項目1: 反転介入（50k バッファ移植＋序盤前進アシスト）"
    )
    parser.add_argument("--algo", choices=["pure_sac", "fixed_prior"],
                        default="pure_sac")
    parser.add_argument("--nets-seed", type=int, default=8)
    parser.add_argument("--data-seed", type=int, default=8)
    parser.add_argument("--state-steps", type=int, default=STATE_STEPS)
    parser.add_argument("--continue-steps", type=int, default=CONTINUE_STEPS)
    parser.add_argument("--make-state50", action="store_true",
                        help="案1 第1段: 50k 状態（モデル＋バッファ）を作る")
    parser.add_argument("--transplant", action="store_true",
                        help="案1 第2段: モデルとバッファのシードを指定して移植・継続")
    parser.add_argument("--assist", action="store_true",
                        help="案2: 序盤前進アシストで seed 8 を回し直す")
    parser.add_argument("--plan-transplant", action="store_true",
                        help="案1 全部（状態作り4本＋移植8本）")
    parser.add_argument("--plan-assist", action="store_true",
                        help="案2 全部（アシスト2本）")
    parser.add_argument("--plan-item1", action="store_true",
                        help="案1＋案2 の全部")
    parser.add_argument("--smoke", action="store_true",
                        help="試し回し（小規模で全経路を通す）")
    args = parser.parse_args()

    print("=== 項目1: 反転介入（50k バッファ移植＋序盤前進アシスト） ===")
    print("注意: ほかの学習プロセスが動いている間は起動しないでください。")

    if args.smoke:
        run_smoke()
        return
    if args.plan_transplant:
        run_plan_transplant(state_steps=args.state_steps,
                            continue_steps=args.continue_steps)
        return
    if args.plan_assist:
        run_plan_assist()
        return
    if args.plan_item1:
        run_plan_item1()
        return
    if args.make_state50:
        make_state50(args.algo, args.nets_seed, state_steps=args.state_steps)
        return
    if args.transplant:
        transplant(args.algo, args.nets_seed, args.data_seed,
                   state_steps=args.state_steps,
                   continue_steps=args.continue_steps)
        return
    if args.assist:
        assist(args.algo, seed=8)
        return
    parser.error("--make-state50 / --transplant / --assist / --plan-transplant / --plan-assist / --plan-item1 / --smoke のいずれかを指定してください")


if __name__ == "__main__":
    main()
