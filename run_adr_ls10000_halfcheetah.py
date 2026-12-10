"""
ADR（先輩版）＋ learning_starts=10000 の検証ラン（HalfCheetah-v5）

問い
----
上野先輩の提案（learning_starts を 100 → 10,000 に延ばし、序盤の
ランダム行動データを増やしてから更新を始める）は、Pure SAC 向けに
用意されていた（run_ueno_suggestions_halfcheetah.py）。
卒論の主語は ADR なので、同じ介入が ADR の崩壊にも届くかを直接測る。
ADR の崩壊も決定要因は「最初の約50kで前進経験がデータ循環に入るか」
であり、序盤のデータ供給と更新タイミングを変える介入が届くかどうかは
未検証。

設計
----
- 手法: 先輩版 ADR（SACWithFixedPrior、ゼロ事前分布、prior_std=2.0、
  target_kl=1.0/次元、beta_kl=0.01、beta_lr=1e-3）に
  learning_starts=10000 を加えたもの。他の設定は先輩版のまま。
- シード: ADR でだけ崩壊した 6・9、全手法で崩壊する 8、対照 7。
  ベースライン（learning_starts=100 の先輩版で同じシードが崩壊／
  成功した結果）は既存ランで取得済み。
- 各 1M steps。評価は 5,000 steps ごと 5 エピソード（決定論的）。
- 注意: learning_starts の間、SB3 は一様ランダムな行動でデータを
  集める。介入は「初期データの供給」と「更新の遅延」の両方を
  同時に変えるため、効いてもどちらが効いたかはこの実験では
  分けられない。

判定（事前に固定）
------------------
- 判定窓: 500k–1M の評価リターンの平均。ライン: 4,000。
- 読み分け:
  - seed 6・9 が救済され対照 7 が維持 → 序盤のデータ供給／更新
    タイミングは ADR の分岐にも届く。
  - seed 6・9 が救済されない → warm-up 延長は ADR の崩壊にも
    届かない（項目1の「データ量ではなく前進経験の中身」という
    読みと整合）。
  - seed 8 の成否は参考情報（全手法で崩壊する型）。

使い方
------
  python3 run_adr_ls10000_halfcheetah.py            # 本番（4ラン）
  python3 run_adr_ls10000_halfcheetah.py smoke      # seed 6 で 10k steps
  python3 run_adr_ls10000_halfcheetah.py seeds=6,9  # 指定シードだけ
保存: ./npz_logs_adr_ls10000_halfcheetah/
"""

import os
import sys

import numpy as np
import gymnasium as gym

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

from sac_adr_main import SACWithFixedPrior

SMOKE = "smoke" in sys.argv[1:]

SEEDS = [6, 9, 8, 7]  # ADR でだけ崩壊した 6・9、全手法で崩壊する 8、対照 7
for _arg in sys.argv[1:]:
    if _arg.startswith("seeds="):
        SEEDS = [int(x) for x in _arg[len("seeds="):].split(",") if x]
TOTAL_STEPS = 10_000 if SMOKE else 1_000_000
SAVE_DIR = ("./npz_logs_smoke_adr_ls10000" if SMOKE
            else "./npz_logs_adr_ls10000_halfcheetah")
LEARNING_STARTS = 10_000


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


def run_experiment(seed, total_timesteps=TOTAL_STEPS, batch_size=256):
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

    model = SACWithFixedPrior(
        "MlpPolicy",
        train_env,
        batch_size=batch_size,
        beta_kl=0.01,          # β の初期値（先輩の設定）
        beta_lr=1e-3,          # β の自動調整の学習率（先輩の設定）
        target_kl=1.0,         # KL の目標値（1次元あたり。内部で×行動次元）
        prior_std=2.0,         # ゼロ事前分布の広さ（先輩の設定）
        learning_starts=LEARNING_STARTS,
        seed=seed,
        verbose=0,
    )
    print(f"learning_starts = {model.learning_starts} "
          f"(expected {LEARNING_STARTS})")
    assert model.learning_starts == LEARNING_STARTS

    print(f"[FIXED_PRIOR + ls10000] Starting Seed {seed} "
          f"(batch_size={batch_size})...")
    model.learn(total_timesteps=total_timesteps, callback=callback,
                progress_bar=True)

    train_env.close()
    eval_env.close()

    t = np.array(callback.timesteps)
    r = np.array(callback.episode_returns)

    file_path = f"{SAVE_DIR}/fixed_prior_ls10000_halfcheetah_seed{seed}.npz"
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
        print("=== SMOKE MODE (10,000 steps, seed 6) ===")
        run_experiment(6, total_timesteps=10_000)
        print("=== SMOKE DONE ===")
    else:
        for seed in SEEDS:
            print(f"\n==========================================")
            print(f" Running: fixed_prior + ls10000 | Seed: {seed} "
                  f"| BS: 256 | HalfCheetah-v5 | {TOTAL_STEPS} steps")
            print(f"==========================================")
            run_experiment(seed)
        print("=== ADR LS10000 RUNS DONE ===")
