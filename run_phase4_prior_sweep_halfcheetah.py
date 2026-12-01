"""
フェーズ4：事前分布の広さの掃引（HalfCheetah-v5、先輩版 ADR、1M steps）
====================================================================

位置づけ
--------
教授の指示（2026-11-18）「Pure SAC で初期の事前分布を色々試す」への対応。
先輩版の全ランは事前分布が共通（prior_std=2.0 の正規分布）だったため、
広さの効果はこれまでの標本では検定できていない。項目1（2026-12-01）で
「引き金は序盤約50kのデータ側」と分かった今、事前分布の広さが
序盤のデータ循環と崩壊の出方にどう効くかを問う。

問い
----
先輩版 ADR の事前分布の「広さ」を変えると、這い型への崩壊の出方は変わるか。

設計（2026-12-02 にユーザーと確定）
------------------------------------
- 振るのは prior_std だけ：新規アーム {0.5, 1.0}。
  2.0 は既存データ（seed 10〜19 の 1M ラン、崩壊 2/10）をベースラインに
  使うため回し直さない。Pure SAC アームも回さない（既存データで足りる）。
- ラプラス分布アームは入れない（2026-12-02 決定）。ガウス分布のみ。
- シード：seed 10〜19 の 10 本（2.0 の 1M ベースラインと同一シードで
  ペア比較になる）。
- 尺度：1M steps（3M の掃引はしない。12/12 レビューと 1/19 本稿に
  間に合わせるため）。
- 条件は先輩版の設定を無変更：batch_size=256、beta_kl=0.01、
  beta_lr=1e-3、target_kl=1.0（次元あたり、合計 6.0）。
  KL 目標はアームごとに変えない。
- 評価：5,000 steps ごとに 5 エピソード（決定論的方策）。既存ランと同一。
- 初期分布の記録はしない。初期方策の分布は prior_std に依存せず、
  seed 10〜19 分は記録済み（./npz_logs_initdist_halfcheetah/）。
- 保存先は新規フォルダ ./npz_logs_phase4_halfcheetah/ とし、
  既存の npz とは混ぜない。ファイル名に prior のタグ（0p5 / 1p0）を付ける。

判定の線引き（走らせる前に固定する。結果を見てから動かさない）
------------------------------------------------------------------
seed 10〜19 拡張と同じ枠組み：
- 最終区間 = 500k〜1M steps の評価点の平均。
- 這い型（崩壊）= 4,000 未満 / 判定保留 = 4,000〜7,000 / 健全 = 7,000 以上。
- 主指標はアームごとの崩壊率（這い型の本数／10）。平均・IQM は併記するが、
  10 シードでは 95%CI が大きく重なる前提で、平均だけでの優劣判定はしない。
- 診断：KL（目標 6.0 への張り付き）、β の終盤水準と生存、エントロピー、
  α の 100–500k 水準。崩壊した本は H2（β 生存）かどうかも分類する。
- あるアームで KL が目標に届かない・β が死ぬなどの異常が出ても、
  目標は途中で変えず、異常としてそのまま記録する（異常自体が所見）。

留保
----
1M 窓での崩壊は 3M での崩壊の代理指標である。seed 10〜19 の 3M ランは
存在しないため、1M と 3M の対応はこの標本では検証できない。

実行順序
--------
シードを外側のループにし、1 シードごとに prior 0.5 → 1.0 の順で回す。
途中で止めても両アームのシード数が揃った状態で残るための配慮
（拡張ランと同じ）。

所要時間の見通し（概算）
------------------------
1M steps は 1 本あたり約 2.5〜3 時間（先輩版の実測ペース）。
20 本（2 アーム × 10 シード）で約 50〜60 時間＝約 2.1〜2.5 日。

使い方
------
試し回し（フォアグラウンド）:
    python3 run_phase4_prior_sweep_halfcheetah.py smoke
本ラン:
    nohup python3 -u run_phase4_prior_sweep_halfcheetah.py > phase4_result.txt 2>&1 &
"""

import os
import sys

import numpy as np
import gymnasium as gym

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

from sac_adr_main import SACWithFixedPrior

SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"

SEEDS = range(10, 20)
PRIOR_STDS = [0.5, 1.0]
TOTAL_STEPS = 1_000_000

SAVE_DIR = "./npz_logs_phase4_halfcheetah"
SMOKE_DIR = "./npz_logs_smoke_phase4"


def prior_tag(prior_std):
    return f"{prior_std:.1f}".replace(".", "p")


class FixedUnifiedReturnCallback(EvalCallback):
    """評価周期（eval_freq）のタイミングでのみ重複なくデータを保存する修正コールバック
    （run_halfcheetah_seeds10_19_1m.py と同じもの）"""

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


def run_experiment(prior_std, seed, total_timesteps=TOTAL_STEPS, batch_size=256):
    save_dir = SMOKE_DIR if SMOKE else SAVE_DIR
    os.makedirs(save_dir, exist_ok=True)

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

    model = SACWithFixedPrior(
        "MlpPolicy",
        train_env,
        batch_size=batch_size,
        beta_kl=0.01,          # β の初期値（先輩の設定）
        beta_lr=1e-3,          # β の自動調整の学習率（先輩の設定）
        target_kl=1.0,         # KL の目標値（1次元あたり。内部で×行動次元）
        prior_std=prior_std,   # 事前分布の σ（このアームの値だけを変える）
        seed=seed,
        verbose=0,
    )

    print(f"[FIXED_PRIOR prior_std={prior_std}] Starting Seed {seed} "
          f"(batch_size={batch_size})...")
    model.learn(total_timesteps=total_timesteps, callback=callback,
                progress_bar=True)

    train_env.close()
    eval_env.close()

    t = np.array(callback.timesteps)
    r = np.array(callback.episode_returns)

    file_path = (f"{save_dir}/fixed_prior_halfcheetah_seed{seed}"
                 f"_prior{prior_tag(prior_std)}.npz")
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


if __name__ == "__main__":
    if SMOKE:
        # 試し回し: seed 10 で両アームを 10,000 steps ずつ（保存先は smoke 用）
        print("=== SMOKE MODE (10,000 steps, seed 10, prior 0.5 and 1.0) ===")
        for p in PRIOR_STDS:
            run_experiment(p, 10, total_timesteps=10_000, batch_size=256)
        print("=== SMOKE DONE ===")
    else:
        for seed in SEEDS:
            for p in PRIOR_STDS:
                print(f"\n==========================================")
                print(f" Running: fixed_prior prior_std={p} | Seed: {seed} "
                      f"| BS: 256 | HalfCheetah-v5 | {TOTAL_STEPS} steps")
                print(f"==========================================")
                run_experiment(p, seed, total_timesteps=TOTAL_STEPS,
                               batch_size=256)
        print("=== PHASE4 PLAN DONE ===")
