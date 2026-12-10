"""
donor prior の抽出（HalfCheetah-v5）

問い
----
ADR の事前分布を「平均ゼロ・広さ 2.0 のガウス分布」から
「成功したランの方策の行動分布」に変えると、崩壊は防げるか。
その検証（run_donor_prior_halfcheetah.py）に先立ち、donor となる
事前分布そのものを既存チェックポイントから作るのがこのスクリプト。

donor の出所
------------
- 先輩版（FixedPrior）seed 7 の critic-probe チェックポイント（1000k）。
  seed 7 は全ての再走で崩壊しなかった側のシードであり、このチェック
  ポイントは硬直性測定（項目：応答性喪失）でも seed 7 由来の参照に
  使われたもの。
- パス: ./npz_logs_critic_probe_halfcheetah/checkpoints/
        fixed_prior_halfcheetah_seed7_criticprobe_1000k.zip

抽出方法
--------
1. donor 方策を HalfCheetah-v5 で 50,000 steps 走らせる（方策自身が
   訪れる状態の列が得られる）。
2. 各状態でアクターの分布パラメータ（μ, log σ）を取り、ADR の KL が
   tanh 前のガウス分布に対して定義されていることに合わせて、
   tanh 前の行動 a = μ + σ・ε（ε は標準正規の乱数）を記録する。
3. 全サンプルについて関節（次元）ごとに平均と標準偏差を計算し、
   それを donor prior N(μ_d, diag(σ_d^2)) とする。

安全確認
--------
- ロールアウト中のエピソードリターンの平均を出力する。donor が本当に
  「走れている方策」なら数千以上の水準になるはずで、這い水準
  （約 2,600）付近ならチェックポイントの取り違え等を疑い、
  そのまま学習に進まないこと。

使い方
------
  python3 build_donor_prior.py           # 本番（50,000 steps）
  python3 build_donor_prior.py --smoke   # 試し（2,000 steps、保存しない）
出力: ./donor_prior_seed{donor_seed}.npz（donor_mean, donor_std, メタ情報）
  ※ 出力名は donor_seed ごとに分かれる。seed 8 の抽出で seed 7 の
     donor ファイルを上書きしないための仕様（2026-12-10 修正）。
"""

import argparse
import os

import numpy as np
import gymnasium as gym
import torch

from sac_adr_main import SACWithFixedPrior

CKPT_DIR = "./npz_logs_critic_probe_halfcheetah/checkpoints"


class _LoadableFixedPrior(SACWithFixedPrior):
    """先輩版は必須引数にデフォルトが無く SB3 の load が再構築に失敗する
    ため、読み込み専用のデフォルト付きサブクラスを使う
    （eval_rigidity_checkpoints.py と同じパターン）。"""

    def __init__(self, *args, beta_kl=0.01, beta_lr=1e-3,
                 target_kl=1.0, prior_std=2.0, **kwargs):
        super().__init__(*args, beta_kl=beta_kl, beta_lr=beta_lr,
                         target_kl=target_kl, prior_std=prior_std, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--donor-seed", type=int, default=7)
    parser.add_argument("--ckpt-steps", type=int, default=1_000_000)
    args = parser.parse_args()

    n_steps = 2_000 if args.smoke else args.steps
    ckpt = os.path.join(
        CKPT_DIR,
        f"fixed_prior_halfcheetah_seed{args.donor_seed}"
        f"_criticprobe_{args.ckpt_steps // 1000}k.zip")
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"チェックポイントがありません: {ckpt}")

    load_env = gym.make("HalfCheetah-v5")
    model = _LoadableFixedPrior.load(ckpt, env=load_env)
    model.set_env(load_env)
    device = model.device
    print(f"Loaded donor checkpoint: {ckpt} (device={device})")

    env = gym.make("HalfCheetah-v5")
    obs, _ = env.reset(seed=12345)

    pre_tanh_actions = []
    ep_returns = []
    ep_ret = 0.0
    with torch.no_grad():
        for _ in range(n_steps):
            obs_t = torch.as_tensor(
                obs, dtype=torch.float32, device=device).unsqueeze(0)
            mean, log_std, _ = model.actor.get_action_dist_params(obs_t)
            log_std = torch.clamp(log_std, -20.0, 2.0)
            std = torch.exp(log_std)
            a_pre = mean + std * torch.randn_like(mean)
            pre_tanh_actions.append(a_pre.squeeze(0).cpu().numpy())
            action = torch.tanh(a_pre).squeeze(0).cpu().numpy()
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_ret += float(reward)
            if terminated or truncated:
                ep_returns.append(ep_ret)
                ep_ret = 0.0
                obs, _ = env.reset()
    env.close()
    load_env.close()

    acts = np.stack(pre_tanh_actions)  # (n_steps, act_dim)
    donor_mean = acts.mean(axis=0)
    donor_std = acts.std(axis=0)
    mean_ret = float(np.mean(ep_returns)) if ep_returns else float("nan")

    print(f"\nRollout: {n_steps} steps, {len(ep_returns)} episodes, "
          f"mean episodic return = {mean_ret:.1f}")
    print(" (donor が走れている方策なら数千以上、這い水準は約 2,600)")
    print("\n dim | donor mean | donor std | (既存の事前分布: mean 0, std 2.0)")
    for d in range(acts.shape[1]):
        print(f"  {d}  |   {donor_mean[d]:+.3f}   |   {donor_std[d]:.3f}")
    print(f"\n donor std min = {donor_std.min():.3f}")
    if donor_std.min() <= 0.05:
        print("警告: donor std が極端に小さい次元があります。"
              "引き寄せが強すぎる可能性があるため、学習に進む前に相談してください。")

    if args.smoke:
        print("\n=== SMOKE DONE (保存しません) ===")
        return

    out_path = f"./donor_prior_seed{args.donor_seed}.npz"
    np.savez(out_path, donor_mean=donor_mean, donor_std=donor_std,
             n_samples=n_steps, donor_seed=args.donor_seed,
             ckpt_steps=args.ckpt_steps,
             rollout_mean_return=mean_ret)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
