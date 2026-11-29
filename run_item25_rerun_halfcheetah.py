#!/usr/bin/env python3
"""
項目2＋5: 統合再走（α の偏りの内訳 ＋ 序盤データの記録）
================================================================

位置づけ（2026-11-29 設計確定）
--------------------------------
未解決6項目の項目2（α の偏りの符号を決める要因）と項目5（序盤データの
偏りの具体像）を、1回の再走に統合して実施する。設計メモ:
項目2・5設計_統合再走_2026-11-29.md

項目2の測定
-----------
α の更新は ent_coef_loss = -(log α * (log_prob + target_entropy).detach())
で決まり、target_entropy = -6。α の駆動項は D = E[log π] - 6。
log π は恒等的に E[log π] = -H_gauss + C と分解できる
（H_gauss: tanh 前ガウスのエントロピー、C: tanh 圧縮の補正項
 C = -E[Σ log(1 - tanh^2(u))] >= 0）。
5,000 steps ごとにバッファの1バッチで、現在のアクターから
get_action_dist_params を1回呼んで同じサンプルから
E[log π] / E[ガウス log 確率] / H_gauss / C / D / 現在の α を記録する。
健全性チェック: E[ガウス log 確率] ≈ -H_gauss（モンテカルロ誤差内）。

項目5の測定
-----------
学習環境に透明なラッパーを付け、全ステップの観測・行動・報酬を
1,000 steps 窓で集計する（平均・標準偏差、|行動| の平均、窓内に
完了した訓練エピソード数とリターン平均）。最初の200エピソードは
個別にも記録する。ラッパーは読み取りのみで乱数を使わない。

条件（既存ラン・ステップ2と完全に同一。アルゴリズムには触れない）
------------------------------------------------------------------
- 環境: HalfCheetah-v5 / batch_size=256
- pure_sac   : PureSACWithLogging（sac_models.py）
- fixed_prior: SACWithFixedPrior（sac_adr_main.py、先輩の設定そのまま）
- 評価: 5,000 steps ごとに 5 エピソード（決定論的）。
  train seed = seed、eval seed = seed+1000。
- 標本: seed 8 ペア（両手法とも崩壊）＋ seed 7 ペア（両手法とも健全）
- 0 -> 500,000 steps

再現の検証（事前に固定）
------------------------
seed 8 ペアの 500k 時点の評価が、ステップ2・3で再現された値
（SAC 2,130.80 / 先輩版 1,883.85）と一致すれば、追加記録が学習を
乱していない証拠になる。

乱数保護
--------
分解プローブはステップ2と同じスナップショット／復元＋assert を使う
（run_critic_probe_halfcheetah から import）。序盤データのラッパーは
乱数を使わない。

使い方（keisanB の rl-motion 直下で）
-------------------------------------
# 試し回し（4本とも 10,000 steps。記録キー・乱数復元・保存の確認）
python3 run_item25_rerun_halfcheetah.py --smoke

# 本番（4本を順に、約6〜7.5時間の見込み）
python3 run_item25_rerun_halfcheetah.py --plan-item25

# 1本だけ
python3 run_item25_rerun_halfcheetah.py --algo pure_sac --seed 8

出力
----
- npz: ./npz_logs_item25_halfcheetah/{algo}_halfcheetah_seed{seed}_item25.npz
  既存キー（timesteps / returns / pi_entropies / alpha_logs /
  先輩版のみ kl_values / beta_logs）に加え、
  分解プローブ（decomp_timesteps / elogp / egauss_logp / h_gauss /
  neg_jac / alpha_term / alpha_at_probe）と
  序盤データ（data_window_end / obs_mean / obs_std / act_mean / act_std /
  act_abs_mean / rew_mean / rew_std / train_ep_return_mean /
  train_ep_count / first_episodes_return / first_episodes_length /
  first_episodes_end_step）
- チェックポイント: ./npz_logs_item25_halfcheetah/checkpoints/
  {algo}_halfcheetah_seed{seed}_item25_{N}k.zip（100k ごと＋最終）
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
    FixedUnifiedReturnCallback,
    _snapshot_rng,
    _restore_rng,
    _check_rng_restored,
)
from stable_baselines3.common.callbacks import BaseCallback

SAVE_DIR = "./npz_logs_item25_halfcheetah"
PLAN = [("pure_sac", 8), ("pure_sac", 7), ("fixed_prior", 8), ("fixed_prior", 7)]
DATA_WINDOW = 1000
FIRST_EPISODES_KEEP = 200


# ---------------------------------------------------------------------------
# 項目5: 序盤データの記録ラッパー（読み取りのみ、乱数を使わない）
# ---------------------------------------------------------------------------
class EarlyDataRecorder(gym.Wrapper):
    """全ステップの観測・行動・報酬を窓ごとに集計する透明なラッパー。"""

    def __init__(self, env, window=DATA_WINDOW):
        super().__init__(env)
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
        self.step_count += 1
        self._ep_return += rew
        self._ep_length += 1
        if terminated or truncated:
            self._ep_returns.append(self._ep_return)
            if len(self.first_episodes_return) < FIRST_EPISODES_KEEP:
                self.first_episodes_return.append(self._ep_return)
                self.first_episodes_length.append(self._ep_length)
                self.first_episodes_end_step.append(self.step_count)
            self._ep_return = 0.0
            self._ep_length = 0
        if self.step_count % self.window == 0:
            self._flush_window()
        return obs, reward, terminated, truncated, info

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
        })
        self._reset_acc()

    def finalize(self):
        """最終窓（window 未満の端数）があれば閉じる。"""
        if self._n > 0:
            self._flush_window()


def _find_recorder(vec_env):
    """VecEnv の中から EarlyDataRecorder を探す（ラッパーの重なり順に依らない）。"""
    try:
        env = vec_env.envs[0]
    except Exception:
        return None
    seen = 0
    while env is not None and seen < 20:
        if isinstance(env, EarlyDataRecorder):
            return env
        env = getattr(env, "env", None)
        seen += 1
    return None


# ---------------------------------------------------------------------------
# 項目2: 分解プローブのコールバック
# ---------------------------------------------------------------------------
class AlphaDecompProbeCallback(BaseCallback):
    """5,000 steps ごとに、α の駆動項 D = E[log π] + target_entropy と
    その分解（H_gauss / tanh 補正 C）をバッファの1バッチで測る。"""

    def __init__(self, batch_size=256, probe_every=5000, verbose=0):
        super().__init__(verbose)
        self.batch_size = batch_size
        self.probe_every = probe_every
        self.decomp_timesteps = []
        self.elogp = []
        self.egauss_logp = []
        self.h_gauss = []
        self.neg_jac = []
        self.alpha_term = []
        self.alpha_at_probe = []

    def _on_step(self) -> bool:
        steps = self.num_timesteps
        if steps > 0 and steps % self.probe_every == 0:
            self._probe(steps)
        return True

    def _probe(self, steps):
        model = self.model
        try:
            if model.replay_buffer.size() < self.batch_size:
                return
        except Exception:
            pass
        rng_state = _snapshot_rng(model)
        try:
            with torch.no_grad():
                replay_data = model.replay_buffer.sample(self.batch_size)
                obs = replay_data.observations
                # 第3返り値は SB3 2.8 では辞書（latent_pi はネットワークの
                # 中間特徴で、行動サンプルではない）。サンプルは平均と
                # 標準偏差から再パラメータ化で自分で引く。
                mean, log_std, _kwargs = model.actor.get_action_dist_params(obs)
                std = torch.exp(log_std)
                latent = mean + std * torch.randn_like(mean)
                # ガウス部分の log 確率（サンプル latent に対する値）
                gauss_logp = (
                    -0.5 * ((latent - mean) / std) ** 2
                    - log_std
                    - 0.5 * np.log(2.0 * np.pi)
                ).sum(dim=-1)
                # tanh 圧縮のヤコビアン項 Σ log(1 - tanh^2(u))（負の値）
                jac = torch.log(1.0 - torch.tanh(latent) ** 2 + 1e-6).sum(dim=-1)
                logp = gauss_logp - jac
                # tanh 前ガウスのエントロピー（解析値、次元合計）
                h_gauss = (0.5 * np.log(2.0 * np.pi * np.e) + log_std).sum(dim=-1)
                row = {
                    "elogp": float(logp.mean().item()),
                    "egauss_logp": float(gauss_logp.mean().item()),
                    "h_gauss": float(h_gauss.mean().item()),
                    "neg_jac": float(-jac.mean().item()),
                    "alpha": float(torch.exp(model.log_ent_coef.detach()).item()),
                }
                row["alpha_term"] = row["elogp"] + float(model.target_entropy)
        finally:
            _restore_rng(rng_state, model)
            _check_rng_restored(rng_state)
        self.decomp_timesteps.append(steps)
        self.elogp.append(row["elogp"])
        self.egauss_logp.append(row["egauss_logp"])
        self.h_gauss.append(row["h_gauss"])
        self.neg_jac.append(row["neg_jac"])
        self.alpha_term.append(row["alpha_term"])
        self.alpha_at_probe.append(row["alpha"])
        print(
            f" [item25-probe] {steps:>7,}: E[logp] {row['elogp']:7.3f}  "
            f"H_gauss {row['h_gauss']:6.3f}  C {row['neg_jac']:6.3f}  "
            f"D {row['alpha_term']:+.4f}  alpha {row['alpha']:.4f}"
        )


# ---------------------------------------------------------------------------
# チェックポイント保存（100k ごと＋最終。ステップ2と同じ流儀）
# ---------------------------------------------------------------------------
class CheckpointCallback(BaseCallback):
    def __init__(self, algo_type, seed, checkpoint_dir, checkpoint_every=100000,
                 verbose=0):
        super().__init__(verbose)
        self.algo_type = algo_type
        self.seed = seed
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_every = checkpoint_every

    def _save(self, steps):
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        path = os.path.join(
            self.checkpoint_dir,
            f"{self.algo_type}_halfcheetah_seed{self.seed}_item25_{steps // 1000}k.zip",
        )
        try:
            self.model.save(path)
            print(f" [item25] checkpoint saved: {path}")
        except Exception as e:
            print(f" [item25] WARNING: チェックポイント保存に失敗: {e}")

    def _on_step(self) -> bool:
        steps = self.num_timesteps
        if steps > 0 and steps % self.checkpoint_every == 0:
            self._save(steps)
        return True

    def _on_training_end(self) -> None:
        if self.num_timesteps % self.checkpoint_every != 0:
            self._save(self.num_timesteps)


# ---------------------------------------------------------------------------
# 1本の実行
# ---------------------------------------------------------------------------
def run_experiment(algo_type, seed, total_timesteps=500_000, batch_size=256,
                   probe_every=5000, checkpoint_every=100000,
                   data_window=DATA_WINDOW, tag=""):
    os.makedirs(SAVE_DIR, exist_ok=True)
    checkpoint_dir = os.path.join(SAVE_DIR, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    train_env = make_vec_env(
        "HalfCheetah-v5", n_envs=1, seed=seed,
        wrapper_class=functools.partial(EarlyDataRecorder, window=data_window),
        wrapper_kwargs={},
    )
    eval_env = gym.make("HalfCheetah-v5")
    eval_env.reset(seed=seed + 1000)

    eval_callback = FixedUnifiedReturnCallback(
        eval_env=eval_env, eval_freq=5000, n_eval_episodes=5,
        deterministic=True, render=False,
    )
    probe_callback = AlphaDecompProbeCallback(
        batch_size=batch_size, probe_every=probe_every)
    ckpt_callback = CheckpointCallback(
        algo_type, seed, checkpoint_dir, checkpoint_every=checkpoint_every)

    if algo_type == "pure_sac":
        model = PureSACWithLogging(
            "MlpPolicy", train_env, batch_size=batch_size, seed=seed, verbose=0)
    elif algo_type == "fixed_prior":
        model = SACWithFixedPrior(
            "MlpPolicy", train_env, batch_size=batch_size,
            beta_kl=0.01, beta_lr=1e-3, target_kl=1.0, prior_std=2.0,
            seed=seed, verbose=0)
    else:
        raise ValueError(f"unknown algo_type: {algo_type}")

    print(f"[{algo_type.upper()}] Starting Seed {seed} "
          f"(item25 rerun, {total_timesteps:,} steps, batch_size={batch_size})...")
    model.learn(total_timesteps=total_timesteps,
                callback=[eval_callback, probe_callback, ckpt_callback],
                progress_bar=True)

    recorder = _find_recorder(train_env)
    train_env.close()
    eval_env.close()

    save_dict = {
        "timesteps": np.array(eval_callback.timesteps),
        "returns": np.array(eval_callback.episode_returns),
        "pi_entropies": np.array(model.pi_entropies),
        "alpha_logs": np.array(model.alpha_logs),
        "decomp_timesteps": np.array(probe_callback.decomp_timesteps),
        "elogp": np.array(probe_callback.elogp),
        "egauss_logp": np.array(probe_callback.egauss_logp),
        "h_gauss": np.array(probe_callback.h_gauss),
        "neg_jac": np.array(probe_callback.neg_jac),
        "alpha_term": np.array(probe_callback.alpha_term),
        "alpha_at_probe": np.array(probe_callback.alpha_at_probe),
    }
    if algo_type == "fixed_prior":
        save_dict.update({
            "kl_values": np.array(model.kl_values),
            "beta_logs": np.array(model.beta_logs),
        })
    if recorder is not None:
        recorder.finalize()
        wins = recorder.windows
        save_dict.update({
            "data_window_end": np.array([w["end_step"] for w in wins]),
            "obs_mean": np.array([w["obs_mean"] for w in wins]),
            "obs_std": np.array([w["obs_std"] for w in wins]),
            "act_mean": np.array([w["act_mean"] for w in wins]),
            "act_std": np.array([w["act_std"] for w in wins]),
            "act_abs_mean": np.array([w["act_abs_mean"] for w in wins]),
            "rew_mean": np.array([w["rew_mean"] for w in wins]),
            "rew_std": np.array([w["rew_std"] for w in wins]),
            "train_ep_return_mean": np.array([w["ep_return_mean"] for w in wins]),
            "train_ep_count": np.array([w["ep_count"] for w in wins]),
            "first_episodes_return": np.array(recorder.first_episodes_return),
            "first_episodes_length": np.array(recorder.first_episodes_length),
            "first_episodes_end_step": np.array(recorder.first_episodes_end_step),
        })
    else:
        print(" [item25] WARNING: EarlyDataRecorder が見つかりませんでした"
              "（序盤データは保存されません）")

    file_path = os.path.join(
        SAVE_DIR, f"{algo_type}_halfcheetah_seed{seed}_item25{tag}.npz")
    np.savez(file_path, **save_dict)
    print(f" Saved to {file_path}")
    print(f" decomp points: {len(probe_callback.decomp_timesteps)} "
          f"(every {probe_every} steps)")
    return file_path


def main():
    parser = argparse.ArgumentParser(
        description="項目2＋5: 統合再走（HalfCheetah-v5）")
    parser.add_argument("--algo", choices=["pure_sac", "fixed_prior"],
                        default="pure_sac")
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--total-steps", type=int, default=500_000)
    parser.add_argument("--probe-every", type=int, default=5000)
    parser.add_argument("--checkpoint-every", type=int, default=100000)
    parser.add_argument("--plan-item25", action="store_true",
                        help="計画の4本（SAC 8 → SAC 7 → 先輩版 8 → 先輩版 7）を順に回す")
    parser.add_argument("--smoke", action="store_true",
                        help="試し回し: 4本とも 10,000 steps")
    args = parser.parse_args()

    print("=== 項目2＋5: 統合再走 ===")
    print("注意: ほかの学習プロセスが動いている間は起動しないでください。")

    if args.smoke:
        print("=== SMOKE MODE (4 runs x 10,000 steps) ===")
        for algo_type, seed in PLAN:
            run_experiment(algo_type, seed, total_timesteps=10_000,
                           probe_every=1000, checkpoint_every=5000,
                           tag="_smoke")
        print("=== SMOKE DONE ===")
        return

    if args.plan_item25:
        for algo_type, seed in PLAN:
            print(f"\n==========================================")
            print(f" Running: {algo_type} | Seed: {seed} | {args.total_steps:,} steps")
            print(f"==========================================")
            run_experiment(algo_type, seed, total_timesteps=args.total_steps,
                           probe_every=args.probe_every,
                           checkpoint_every=args.checkpoint_every)
    else:
        run_experiment(args.algo, args.seed, total_timesteps=args.total_steps,
                       probe_every=args.probe_every,
                       checkpoint_every=args.checkpoint_every)


if __name__ == "__main__":
    main()
