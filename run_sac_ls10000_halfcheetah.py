"""
Pure SAC ＋ learning_starts=10000 の検証ラン（HalfCheetah-v5）

問い
----
先輩版 ADR ＋ ls10000 では、崩壊していた5シード（6・9・18・8・14）
すべてが救済され、対照2本（5・7）も維持された（2026-12-11 確定）。
同じ介入が Pure SAC でも効くかで、ADR の寄与を分離する。
- SAC でも全救済 → 効いたのは序盤データ供給／更新タイミングという
  データ側の条件であり、ADR の分布制御は崩壊の決定要因ではない。
- SAC では一部／全部が崩壊のまま → ADR＋ls10000 の組み合わせに
  固有の効果がある。

設計
----
- 手法: Pure SAC（PureSACWithLogging）に learning_starts=10000。
  他の設定は既存の Pure SAC ランと同じ。
- シード: SAC で崩壊した 2・4（SAC のみ）、8・14（両手法）、
  対照 5・7。ADR 版と対照を揃える。
- 各 1M steps。評価は 5,000 steps ごと 5 エピソード（決定論的）。

判定（事前に固定）
------------------
- 判定窓: 500k–1M の評価リターンの平均。ライン: 4,000。
- 読み分け:
  - 崩壊4本すべて救済＋対照維持 → ls10000 の効果は手法に依らない
    データ側の条件。ADR の寄与は崩壊防止には無い。
  - 一部のみ救済 → 効果は部分的で、手法との相互作用がある。
  - 救済なし → ADR＋ls10000 の組み合わせ固有の効果。

使い方
------
  python3 run_sac_ls10000_halfcheetah.py            # 本番（6ラン）
  python3 run_sac_ls10000_halfcheetah.py smoke      # seed 2 で 10k steps
  python3 run_sac_ls10000_halfcheetah.py seeds=2,4  # 指定シードだけ
保存: ./npz_logs_sac_ls10000_halfcheetah/
"""

import os
import sys

import numpy as np
import gymnasium as gym

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

from sac_models import PureSACWithLogging

SMOKE = "smoke" in sys.argv[1:]

SEEDS = [2, 4, 8, 14, 5, 7]  # SAC崩壊 2・4・8・14、対照 5・7
for _arg in sys.argv[1:]:
    if _arg.startswith("seeds="):
        SEEDS = [int(x) for x in _arg[len("seeds="):].split(",") if x]
TOTAL_STEPS = 10_000 if SMOKE else 1_000_000
SAVE_DIR = ("./npz_logs_smoke_sac_ls10000" if SMOKE
            else "./npz_logs_sac_ls10000_halfcheetah")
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

    model = PureSACWithLogging(
        "MlpPolicy",
        train_env,
        batch_size=batch_size,
        learning_starts=LEARNING_STARTS,
        seed=seed,
        verbose=0,
    )
    print(f"learning_starts = {model.learning_starts} "
          f"(expected {LEARNING_STARTS})")
    assert model.learning_starts == LEARNING_STARTS

    print(f"[PURE_SAC + ls10000] Starting Seed {seed} "
          f"(batch_size={batch_size})...")
    model.learn(total_timesteps=total_timesteps, callback=callback,
                progress_bar=True)

    train_env.close()
    eval_env.close()

    t = np.array(callback.timesteps)
    r = np.array(callback.episode_returns)

    file_path = f"{SAVE_DIR}/pure_sac_ls10000_halfcheetah_seed{seed}.npz"
    np.savez(
        file_path,
        timesteps=t,
        returns=r,
        pi_entropies=np.array(model.pi_entropies),
        alpha_logs=np.array(model.alpha_logs),
    )
    print(f" Saved to {file_path}")


if __name__ == "__main__":
    if SMOKE:
        print("=== SMOKE MODE (10,000 steps, seed 2) ===")
        run_experiment(2, total_timesteps=10_000)
        print("=== SMOKE DONE ===")
    else:
        for seed in SEEDS:
            print(f"\n==========================================")
            print(f" Running: pure_sac + ls10000 | Seed: {seed} "
                  f"| BS: 256 | HalfCheetah-v5 | {TOTAL_STEPS} steps")
            print(f"==========================================")
            run_experiment(seed)
        print("=== SAC LS10000 RUNS DONE ===")
