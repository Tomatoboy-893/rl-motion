"""
donor prior の分離ラン（HalfCheetah-v5）

問い
----
donor prior で seed 6 が救済された（500k–1M 平均 7,833、ライン
4,000）のは、事前分布のどの部分が効いたからか。donor prior は
ゼロ事前分布から 2 点同時に変わっているため、この実験だけでは
分離できていない。

  1. 中心の移動：全 6 次元で平均がプラス側へ
     [+0.743, +0.227, +0.124, +0.499, +0.533, +0.121]
  2. 幅の変化：標準偏差が一律 2.0 から次元ごとに
     [2.031, 1.666, 1.756, 1.841, 1.891, 1.744] へ

このスクリプトは 2 要素を 1 つずつだけ donor にして、応答した
seed 6 で回す最小構成である。

設計
----
- 手法: 先輩版 ADR（SACWithFixedPrior）＋ 事前分布の差し替えのみ。
  KL 項・β の自動調整・KL 目標は donor 本ランと同一。
- 条件は donor 本ランと無変更: batch_size=256、beta_kl=0.01、
  beta_lr=1e-3、target_kl=1.0（次元あたり、合計 6.0）、
  learning_starts=100、target_entropy=auto。
- アーム（各 1M steps、seed 6 のみ）:
  - mean_only: 平均だけ donor、広さは 2.0 一律。
  - width_only: 平均はゼロ、広さだけ donor。
- 各アーム n=1。seed 6 1 本での切り分けであり、有意差の主張は
  しない。seed 8 は donor 丸ごとでも救済されなかったため対象外。
- donor の値は keisanB 上の ./donor_prior_seed7.npz から読む
  （転記ミスを避けるため、数値はハードコードしない）。

判定（事前に固定、判定窓 500k–1M の評価リターンの平均、ライン 4,000）
------------------------------------------------------------------------
- mean_only だけが 4,000 超え → 中心の移動が主因。
- width_only だけが 4,000 超え → 幅の変化が主因。
- 両方とも 4,000 超え → どちらか一方で十分で、この 2 本では
  分離できない（ReDo 介入の redo／random と同じ構造の留保）。
- 両方とも 4,000 未満 → 救済には平均と幅の両方が要るか、seed 6 が
  分岐の境界近くにいて donor 丸ごとの摂動で反転したかのどちらか。
  どちらか一方だけでは donor の効果は再現できない。

所要時間の見通し（実測からの換算）
----------------------------------
1M steps は約 2.9 時間/ラン。2 ランで約 5.7 時間の見込み。

使い方
------
  python3 run_donor_separation_halfcheetah.py            # 本番（2アーム）
  python3 run_donor_separation_halfcheetah.py smoke      # mean_only で 10k steps
  python3 run_donor_separation_halfcheetah.py arm=width_only  # 指定アームだけ
事前に ./donor_prior_seed7.npz があること（donor 本ランで作成済み）。
保存: ./npz_logs_donor_sep_halfcheetah/
集計: python3 analyze_donor_separation.py

注意：donor 本ランの残り（seed 9・対照 7）が keisanB で走っている
間は起動しないこと。先に ps でプロセスが無いことを確認する。
"""

import os
import sys

import numpy as np
import gymnasium as gym
import torch

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

from sac_adr_main import SACWithFixedPrior

SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"

ARMS = ["mean_only", "width_only"]
for _arg in sys.argv[1:]:
    if _arg.startswith("arm="):
        ARMS = [_arg[len("arm="):]]
        if ARMS[0] not in ("mean_only", "width_only"):
            raise ValueError(f"unknown arm: {ARMS[0]} "
                             "(mean_only / width_only)")
SEED = 6  # donor に応答したシードのみ
TOTAL_STEPS = 10_000 if SMOKE else 1_000_000
DONOR_PATH = "./donor_prior_seed7.npz"
SAVE_DIR = "./npz_logs_smoke_donor_sep" if SMOKE \
    else "./npz_logs_donor_sep_halfcheetah"


class SACWithDonorPrior(SACWithFixedPrior):
    """事前分布の平均と広さを指定値に差し替えた先輩版 ADR。
    KL の計算式・β の自動調整は親クラスそのまま（ガウス同士の KL）。"""

    def __init__(self, *args, donor_mean, donor_std, **kwargs):
        super().__init__(*args, **kwargs)
        self.prior_mean = torch.as_tensor(
            donor_mean, dtype=torch.float32, device=self.device)
        self.prior_log_std = torch.log(torch.as_tensor(
            donor_std, dtype=torch.float32, device=self.device))


class FixedUnifiedReturnCallback(EvalCallback):
    """評価周期のタイミングでのみ重複なくデータを保存する修正コールバック
    （既存スクリプトと同じもの）"""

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


def run_experiment(arm, seed, prior_mean, prior_std,
                   total_timesteps=TOTAL_STEPS, batch_size=256):
    os.makedirs(SAVE_DIR, exist_ok=True)

    train_env = make_vec_env("HalfCheetah-v5", n_envs=1, seed=seed)
    eval_env = gym.make("HalfCheetah-v5")
    eval_env.reset(seed=seed + 1000)

    callback = FixedUnifiedReturnCallback(
        eval_env=eval_env,
        eval_freq=5000,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )

    model = SACWithDonorPrior(
        "MlpPolicy",
        train_env,
        batch_size=batch_size,
        beta_kl=0.01,          # β の初期値（先輩の設定）
        beta_lr=1e-3,          # β の自動調整の学習率（先輩の設定）
        target_kl=1.0,         # KL の目標値（1次元あたり。内部で×行動次元）
        prior_std=2.0,         # 親クラスの初期化用。直後に指定値で上書きされる
        donor_mean=prior_mean,
        donor_std=prior_std,
        seed=seed,
        verbose=0,
    )

    print(f"[FIXED_PRIOR + donor-sep:{arm}] Starting Seed {seed} "
          f"(batch_size={batch_size})...")
    model.learn(total_timesteps=total_timesteps, callback=callback,
                progress_bar=True)

    train_env.close()
    eval_env.close()

    t = np.array(callback.timesteps)
    r = np.array(callback.episode_returns)

    file_path = f"{SAVE_DIR}/fixed_prior_donorsep_{arm}_seed{seed}.npz"
    np.savez(
        file_path,
        timesteps=t,
        returns=r,
        pi_entropies=np.array(model.pi_entropies),
        alpha_logs=np.array(model.alpha_logs),
        kl_values=np.array(model.kl_values),
        beta_logs=np.array(model.beta_logs),
    )
    print(f" Saved to {file_path}")


def arm_prior(arm, donor_mean, donor_std):
    """アームごとの事前分布（平均・広さ）を返す。"""
    if arm == "mean_only":
        return donor_mean, np.full_like(donor_std, 2.0)
    if arm == "width_only":
        return np.zeros_like(donor_mean), donor_std
    raise ValueError(f"unknown arm: {arm}")


if __name__ == "__main__":
    if not os.path.exists(DONOR_PATH):
        raise FileNotFoundError(
            f"{DONOR_PATH} がありません。donor 本ランで作成済みのはずです。")
    donor = np.load(DONOR_PATH)
    donor_mean = donor["donor_mean"]
    donor_std = donor["donor_std"]
    print("Donor prior (from seed 7 policy):")
    for d in range(len(donor_mean)):
        print(f"  dim {d}: mean {donor_mean[d]:+.3f}, std {donor_std[d]:.3f}")
    if donor_std.min() <= 0.05:
        raise ValueError("donor std に極端に小さい次元があります。"
                         "build_donor_prior.py の出力を確認してください。")

    if SMOKE:
        print("=== SMOKE MODE (10,000 steps, seed 6, mean_only) ===")
        m, s = arm_prior("mean_only", donor_mean, donor_std)
        run_experiment("mean_only", SEED, m, s, total_timesteps=10_000)
        print("=== SMOKE DONE ===")
    else:
        for arm in ARMS:
            m, s = arm_prior(arm, donor_mean, donor_std)
            print(f"\n==========================================")
            print(f" Running: fixed_prior + donor-sep:{arm} | Seed: {SEED} "
                  f"| BS: 256 | HalfCheetah-v5 | {TOTAL_STEPS} steps")
            print(f"==========================================")
            run_experiment(arm, SEED, m, s)
        print("=== DONOR SEPARATION RUNS DONE ===")
