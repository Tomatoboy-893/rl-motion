"""
他環境での ADR 対 SAC（Humanoid / Ant / Walker2d、両手法 learning_starts=10000）

問い
----
HalfCheetah では ADR の分布制御（KL・β・エントロピー維持）は設計通り
働くが、最終性能・崩壊率・立ち上がりのいずれにも優位が示されなかった。
失敗が分布側で起きる環境では ADR が性能で勝てるのかを測る。
Humanoid は行動17次元で探索の分散が支配的になりやすく、分布側が
律速になる候補。甲野先生の「HalfCheetah 固有の話ではないか」への
回答にもなる。

設計
----
- 環境: env= 引数で選ぶ。Humanoid-v5（勝ち候補、行動17次元、転倒終了）、
  Ant-v5（予測が割れている。Gemini は勝ち、こちらは無効〜負けと予測。
  行動8次元、転倒終了）、Walker2d-v5（負け候補の対照、行動6次元、
  転倒終了）。いずれも HalfCheetah の這い滞留とは構造が違う。
- 手法: 先輩版 ADR（SACWithFixedPrior、ゼロ事前分布、prior_std=2.0、
  target_kl=1.0/次元（合計は行動次元分）、beta_kl=0.01、beta_lr=1e-3）と
  Pure SAC（PureSACWithLogging）。両手法とも learning_starts=10000 に
  そろえ、序盤データ条件の差を消して分布制御そのものの効果を見る。
- シード: 0–4 の5本を両手法で対応させる（計10ラン、各1M steps）。
- 評価: 5,000 steps ごと5エピソード（決定論的）。
- 順序: seed ごとに ADR → SAC と交互に回し、途中で止めても
  対応のあるペアが残るようにする。

判定（事前に固定）
------------------
- 主指標1（最終水準）: 500k–1M の評価リターン平均。シード対応の
  勝敗と平均差、両手法の平均・中央値・IQM。
- 主指標2（立ち上がり）: 0–500k と 0–1M の AUC（評価曲線下面積）。
  シード対応の勝敗と平均差。
- 副指標: KL・β・エントロピーの終端値（分布制御が Humanoid でも
  設計通り働くかの確認）。低水準に張り付いたランの本数（記述のみ。
  崩壊ラインは事前に引かない）。
- 読み分け:
  - ADR が最終水準・立ち上がりの両方で対応勝ち越し → 分布側が
    律速になる環境では ADR が性能で勝てる。ADR の有効範囲が広がる。
  - 互角または SAC 優位 → 分布制御は Humanoid でも性能に届かない。
    限界の主張が複数環境に広がる。
  - 片方だけ ADR 優位 → 水準と立ち上がりで効果が分かれる。
    どちらが優位かをそのまま報告し、総合優位とは言わない。
- n=5 の対応比較なので、統計的有意性の主張はしない。点推定と
  勝敗の向きまで。

使い方
------
  python3 run_humanoid_adr_vs_sac_ls10000.py env=humanoid        # 本番（10ラン）
  python3 run_humanoid_adr_vs_sac_ls10000.py env=ant smoke       # ADR seed 0 で 10k
  python3 run_humanoid_adr_vs_sac_ls10000.py env=walker2d seeds=0,1
保存: ./npz_logs_{env}_adr_vs_sac_ls10000/
"""

import os
import sys

import numpy as np
import gymnasium as gym

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

from sac_adr_main import SACWithFixedPrior
from sac_models import PureSACWithLogging

SMOKE = "smoke" in sys.argv[1:]

SEEDS = [0, 1, 2, 3, 4]
for _arg in sys.argv[1:]:
    if _arg.startswith("seeds="):
        SEEDS = [int(x) for x in _arg[len("seeds="):].split(",") if x]
TOTAL_STEPS = 10_000 if SMOKE else 1_000_000
ENV_MAP = {"humanoid": "Humanoid-v5", "ant": "Ant-v5",
           "walker2d": "Walker2d-v5"}
ENV_KEY = "humanoid"
for _arg in sys.argv[1:]:
    if _arg.startswith("env="):
        ENV_KEY = _arg[len("env="):]
assert ENV_KEY in ENV_MAP, f"env must be one of {list(ENV_MAP)}"
ENV_ID = ENV_MAP[ENV_KEY]
SAVE_DIR = (f"./npz_logs_smoke_{ENV_KEY}_adr_vs_sac" if SMOKE
            else f"./npz_logs_{ENV_KEY}_adr_vs_sac_ls10000")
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


def run_experiment(method, seed, total_timesteps=TOTAL_STEPS, batch_size=256):
    os.makedirs(SAVE_DIR, exist_ok=True)

    train_env = make_vec_env(ENV_ID, n_envs=1, seed=seed)
    eval_env = gym.make(ENV_ID)
    eval_env.reset(seed=seed + 1000)

    callback = FixedUnifiedReturnCallback(
        eval_env=eval_env,
        eval_freq=5000,
        n_eval_episodes=5,
        deterministic=True,
        render=False,
    )

    if method == "adr":
        model = SACWithFixedPrior(
            "MlpPolicy",
            train_env,
            batch_size=batch_size,
            beta_kl=0.01,
            beta_lr=1e-3,
            target_kl=1.0,
            prior_std=2.0,
            learning_starts=LEARNING_STARTS,
            seed=seed,
            verbose=0,
        )
    else:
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

    print(f"[{method} + ls10000] Starting Seed {seed} "
          f"(batch_size={batch_size})...")
    model.learn(total_timesteps=total_timesteps, callback=callback,
                progress_bar=True)

    train_env.close()
    eval_env.close()

    t = np.array(callback.timesteps)
    r = np.array(callback.episode_returns)

    file_path = f"{SAVE_DIR}/{method}_ls10000_{ENV_KEY}_seed{seed}.npz"
    payload = dict(
        timesteps=t,
        returns=r,
        pi_entropies=np.array(model.pi_entropies),
        alpha_logs=np.array(model.alpha_logs),
    )
    if method == "adr":
        payload["kl_values"] = np.array(model.kl_values)
        payload["beta_logs"] = np.array(model.beta_logs)
    np.savez(file_path, **payload)
    print(f" Saved to {file_path}")


if __name__ == "__main__":
    if SMOKE:
        print("=== SMOKE MODE (10,000 steps, ADR seed 0) ===")
        run_experiment("adr", 0, total_timesteps=10_000)
        print("=== SMOKE DONE ===")
    else:
        for seed in SEEDS:
            for method in ("adr", "sac"):
                print(f"\n==========================================")
                print(f" Running: {method} + ls10000 | Seed: {seed} "
                      f"| BS: 256 | {ENV_ID} | {TOTAL_STEPS} steps")
                print(f"==========================================")
                run_experiment(method, seed)
        print(f"=== {ENV_KEY.upper()} ADR VS SAC LS10000 RUNS DONE ===")
