"""
上野先輩の提案の検証ラン（HalfCheetah-v5、Pure SAC のみ）
====================================================

位置づけ
----
2026-12-08、上野先輩から出た提案を検証する実験です。提案の中身は2つで、
どちらも SB3 の SAC の設定値です。

  (1) 初期のランダム行動を増やす: learning_starts を既定の 100 から
      10,000 に増やす（2,000 から試してもよい、という留保つき）
  (2) 目標エントロピーを上げる: target_entropy を既定（auto = -6、
      行動次元 6 のため）から -3.0 に引き上げる

問い
----
崩壊したシード（這い型）で、この設定変更が崩壊を防ぐか。
対照として、崩壊しなかったシードで設定変更が悪さをしないかも見る。

比較の枠組み（実行前に固定）
------------------------------------------------------------------
- 手法: Pure SAC のみ（先輩版は今回入れない。設定は SAC のもので、
  まず素の SAC で効くかを見る）
- アーム:
    ls10000 : learning_starts=10000, target_entropy=auto(-6)
    te_m3   : learning_starts=100,   target_entropy=-3.0
    both    : learning_starts=10000, target_entropy=-3.0
    （ls2000 : learning_starts=2000 は任意アーム。引数で追加できる）
  ベースライン（既定のまま）は既存ランの結果を使う（再走しない）
- シード: 崩壊した seed 8 と seed 2、それに崩壊しなかった seed 7（対照）
- 長さ: 1M steps。判定窓は 500k-1M の評価平均（seed 10〜19 拡張と同じ枠）
    4,000 以上 = 崩壊を防げた / 4,000 未満 = 防げなかった
  あわせて「這い帯域（約 2,640）から一度でも抜けたか」も記録する
- 評価: 5,000 steps ごとに 5 エピソード（決定論的方策）。既存ランと同一
- 保存: ./npz_logs_uenosuggest_halfcheetah/
    pure_sac_halfcheetah_seed{seed}_{arm}.npz
  npz のキーは既存ランと同一（timesteps / returns / pi_entropies /
  alpha_logs）なので、既存の集計・作図がそのまま使える

所要時間の見通し（実測からの換算）
------------------------------------------------------------------
本実験の実測では SAC 3M steps が約7時間/シードだったので、
1M steps は約2.3時間/ラン。3アーム×3シード=9ランで約21時間の見込み。
実行順序はシードを外側にし、途中で止めても各シードのアーム数が
揃った状態で残るようにしてある。

使い方
----
  python3 run_ueno_suggestions_halfcheetah.py            # 本番（9ラン）
  python3 run_ueno_suggestions_halfcheetah.py smoke      # 10k steps
  python3 run_ueno_suggestions_halfcheetah.py ls2000     # 任意アーム追加
  python3 run_ueno_suggestions_halfcheetah.py ls10000    # 1アームだけ（te_m3 / both も可）
"""

import os
import sys

import numpy as np
import gymnasium as gym

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

from sac_models import PureSACWithLogging

SMOKE = len(sys.argv) > 1 and sys.argv[1] == "smoke"
ADD_LS2000 = len(sys.argv) > 1 and sys.argv[1] == "ls2000"
ONLY_ARM = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in (
    "ls10000", "te_m3", "both") else None

ARMS = {
    "ls10000": dict(learning_starts=10_000, target_entropy="auto"),
    "te_m3": dict(learning_starts=100, target_entropy=-3.0),
    "both": dict(learning_starts=10_000, target_entropy=-3.0),
}
if ADD_LS2000:
    ARMS["ls2000"] = dict(learning_starts=2_000, target_entropy="auto")
if ONLY_ARM:
    ARMS = {ONLY_ARM: ARMS[ONLY_ARM]}

SEEDS = [8, 2, 7]  # 崩壊した 8・2 と、対照の 7
TOTAL_STEPS = 10_000 if SMOKE else 1_000_000
SAVE_DIR = "./npz_logs_smoke_uenosuggest" if SMOKE else "./npz_logs_uenosuggest_halfcheetah"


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


def run_experiment(arm_name, arm_kwargs, seed):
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
        batch_size=256,
        seed=seed,
        verbose=0,
        **arm_kwargs,
    )

    print(f"[pure_sac/{arm_name}] Starting Seed {seed} "
          f"(learning_starts={arm_kwargs['learning_starts']}, "
          f"target_entropy={arm_kwargs['target_entropy']})...")
    model.learn(total_timesteps=TOTAL_STEPS, callback=callback, progress_bar=True)

    train_env.close()
    eval_env.close()

    t = np.array(callback.timesteps)
    r = np.array(callback.episode_returns)
    file_path = f"{SAVE_DIR}/pure_sac_halfcheetah_seed{seed}_{arm_name}.npz"
    np.savez(
        file_path,
        timesteps=t,
        returns=r,
        pi_entropies=np.array(model.pi_entropies),
        alpha_logs=np.array(model.alpha_logs),
    )
    print(f" Saved to {file_path}")


if __name__ == "__main__":
    for seed in SEEDS:
        for arm_name, arm_kwargs in ARMS.items():
            run_experiment(arm_name, arm_kwargs, seed)
    print("All runs finished.")
