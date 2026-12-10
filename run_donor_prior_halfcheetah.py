"""
donor prior 版 ADR の検証ラン（HalfCheetah-v5）

問い
----
ADR の事前分布の中身を変えると、崩壊は防げるか。
先輩版 ADR の事前分布は「平均ゼロ・広さ 2.0 のガウス分布」
（引き寄せ先は無動作）で、その引き寄せは序盤の前進経験という
崩壊の決定要因に届かないことが分かっている。
ここでは引き寄せ先を「成功したラン（seed 7）の方策の行動分布」
（donor prior、build_donor_prior.py で抽出）に変え、ADR の他の
仕組み（KL 項・β の自動調整・KL 目標）を一切変えずに、
崩壊したシードが救えるかを見る。

設計
----
- 手法: 先輩版 ADR（SACWithFixedPrior）＋ donor prior。
  prior_mean / prior_log_std を donor の値に差し替える以外の変更なし。
- 条件は先輩版の設定を無変更: batch_size=256、beta_kl=0.01、
  beta_lr=1e-3、target_kl=1.0（次元あたり、合計 6.0）、
  learning_starts=100、target_entropy=auto。
- シード: 先輩版で崩壊した 6・8・9 と、対照の 7。
  ベースライン（平均ゼロの事前分布で同じシードが崩壊／健全だった
  結果）は既存ランで取得済みのため、回し直しはしない。
- 各 1M steps。評価は 5,000 steps ごと 5 エピソード（決定論的）。

判定（事前に固定）
------------------
- 判定窓: 500k–1M の評価リターンの平均。ライン: 4,000。
- 読み分け:
  - 崩壊 3 本中 2 本以上が 4,000 を超え、対照 seed 7 が 4,000 を
    維持する → 事前分布の中身はデータの循環に届く。第 2 段階
    （seeds 10–19 で崩壊率をガウス版と比較）へ進む価値がある。
  - 崩壊が 0〜1 本しか救えない → 状態非依存の事前分布は、形でも
    中身でも崩壊の決定要因に届かないことが実測で閉じる。

所要時間の見通し（実測からの換算）
----------------------------------
1M steps は約 2.3 時間/ラン。4 ランで約 9 時間の見込み。
実行順序は崩壊シード（8・6・9）を先にし、対照 7 を最後にする。

使い方
------
  python3 run_donor_prior_halfcheetah.py          # 本番（4ラン）
  python3 run_donor_prior_halfcheetah.py smoke    # seed 8 で 10k steps
  python3 run_donor_prior_halfcheetah.py seeds=9,7  # 指定シードだけ（再走用）
  python3 run_donor_prior_halfcheetah.py donor=8 seeds=7
      # donor の出所を seed 8（崩壊した方策）に変えた対照実験
      # （2026-12-10 の yk ミーティングでの先生の提案）。
      # ./donor_prior_seed8.npz を読み、出力は
      # ./npz_logs_donor8_halfcheetah/ に分ける（donor=7 の結果と混ぜない）。
事前に build_donor_prior.py を実行し ./donor_prior_seed{donor}.npz を
作っておくこと。
保存: ./npz_logs_donor_halfcheetah/（donor=8 のときは npz_logs_donor8_halfcheetah/）
"""

import os
import sys

import numpy as np
import gymnasium as gym
import torch

from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback

from sac_adr_main import SACWithFixedPrior

SMOKE = "smoke" in sys.argv[1:]

SEEDS = [8, 6, 9, 7]  # 先輩版で崩壊した 8・6・9 と、対照の 7
DONOR_SEED = 7
for _arg in sys.argv[1:]:
    if _arg.startswith("seeds="):
        SEEDS = [int(x) for x in _arg[len("seeds="):].split(",") if x]
    if _arg.startswith("donor="):
        DONOR_SEED = int(_arg[len("donor="):])
TOTAL_STEPS = 10_000 if SMOKE else 1_000_000
DONOR_PATH = f"./donor_prior_seed{DONOR_SEED}.npz"
if DONOR_SEED == 7:
    SAVE_DIR = "./npz_logs_smoke_donor" if SMOKE else "./npz_logs_donor_halfcheetah"
    FILE_PREFIX = "fixed_prior_donor_halfcheetah"
else:
    SAVE_DIR = (f"./npz_logs_smoke_donor{DONOR_SEED}" if SMOKE
                else f"./npz_logs_donor{DONOR_SEED}_halfcheetah")
    FILE_PREFIX = f"fixed_prior_donor{DONOR_SEED}_halfcheetah"


class SACWithDonorPrior(SACWithFixedPrior):
    """事前分布の平均と広さを donor の値に差し替えた先輩版 ADR。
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


def run_experiment(seed, donor_mean, donor_std,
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
        prior_std=2.0,         # 親クラスの初期化用。直後に donor 値で上書きされる
        donor_mean=donor_mean,
        donor_std=donor_std,
        seed=seed,
        verbose=0,
    )

    print(f"[FIXED_PRIOR + donor] Starting Seed {seed} "
          f"(batch_size={batch_size})...")
    model.learn(total_timesteps=total_timesteps, callback=callback,
                progress_bar=True)

    train_env.close()
    eval_env.close()

    t = np.array(callback.timesteps)
    r = np.array(callback.episode_returns)

    file_path = f"{SAVE_DIR}/{FILE_PREFIX}_seed{seed}.npz"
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
    if not os.path.exists(DONOR_PATH):
        raise FileNotFoundError(
            f"{DONOR_PATH} がありません。先に build_donor_prior.py を"
            "実行してください。")
    donor = np.load(DONOR_PATH)
    donor_mean = donor["donor_mean"]
    donor_std = donor["donor_std"]
    print(f"Donor prior (from seed {DONOR_SEED} policy):")
    for d in range(len(donor_mean)):
        print(f"  dim {d}: mean {donor_mean[d]:+.3f}, std {donor_std[d]:.3f}")
    if donor_std.min() <= 0.05:
        raise ValueError("donor std に極端に小さい次元があります。"
                         "build_donor_prior.py の出力を確認してください。")

    if SMOKE:
        print("=== SMOKE MODE (10,000 steps, seed 8) ===")
        run_experiment(8, donor_mean, donor_std, total_timesteps=10_000)
        print("=== SMOKE DONE ===")
    else:
        for seed in SEEDS:
            print(f"\n==========================================")
            print(f" Running: fixed_prior + donor | Seed: {seed} "
                  f"| BS: 256 | HalfCheetah-v5 | {TOTAL_STEPS} steps")
            print(f"==========================================")
            run_experiment(seed, donor_mean, donor_std)
        print("=== DONOR PRIOR RUNS DONE ===")
