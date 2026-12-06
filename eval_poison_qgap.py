# -*- coding: utf-8 -*-
"""
poison 調査フェーズB: poison のクリティックは、分岐後ずっと「健全な行動」を
「這い行動」より高く評価し続けていたか（Qギャップの時系列）。学習はしない。

背景:
  フェーズA（analyze_poison_probe.py）で、poison では TD誤差が跳ねず、Qの
  ばらつきと勾配が健全側と同水準で推移することが分かった。残る問いは
  「評価の向き」: 這いバッファで学び続けたクリティックが、seed 7由来の状態で
  這い行動の方を好むようになってはいなかったか。

方法（項目3の測定法をそのまま使う）:
  - 状態: 50k 時点の健全方策（seed 7）と這い方策（seed 8）を新しい環境で
    確率的に走らせ、各 4,096 状態を集める（環境シードは全条件で共通）。
  - 行動: 各状態に対し、健全方策・這い方策それぞれの決定論的（平均）行動。
  - 評価: 対象クリティックの Qmin で
      gap = Q(健全な行動) - Q(這い行動)
    を状態セットごとに平均する。gap > 0 なら健全な行動を好んでいる。

対象クリティック:
  - poison: ./npz_logs_item1_halfcheetah/checkpoints_poison/ の
    {algo}_halfcheetah_seed7_criticprobe_{100k..500k}.zip
  - 分岐点 (50k): state50k の seed 7 モデル自身
  - 対照 own7: checkpoints_own7/ の同時点チェックポイント

読み分け（実行前に固定）:
  - poison の gap（seed 7由来の状態）が全時点で正を保てば、「這いデータがクリティック
    の評価の向きを反転させることはなかった」が確定する。フェーズAの
    「無害に処理されていた」という読みと合わせて、poison の原因は
    『這いデータは低報酬で自己整合的であり、方策を這いへ引く勾配を生まない。
    かつ健全な方策が自分の前進データを供給し続けた』で確定する。
  - どこかの時点で gap が 0 以下に沈むなら、その時点と回復の有無が
    「何が起こっていたか」の主対象になる。

出力: ./plots_poison_qgap/
  - poison_qgap_summary.csv / poison_qgap_summary.txt
  - poison_qgap.png（gap の時系列、poison vs own7、状態セット別）

使い方（keisanB の rl-motion 直下で）:
  python3 eval_poison_qgap.py            # 両手法
  python3 eval_poison_qgap.py --algo pure_sac
"""

import argparse
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import gymnasium as gym
import torch
from stable_baselines3.common.env_util import make_vec_env  # noqa: F401

from sac_models import PureSACWithLogging
from sac_adr_main import SACWithFixedPrior

ITEM1_DIR = "./npz_logs_item1_halfcheetah"
STATE_DIR = os.path.join(ITEM1_DIR, "state50k")
OUT_DIR = "./plots_poison_qgap"
N_STATES = 4096
ENV_SEED = 12345
CKPT_STEPS = [100_000, 200_000, 300_000, 400_000, 500_000]


class _LoadableFixedPrior(SACWithFixedPrior):
    """先輩版は必須引数にデフォルトが無く SB3 の load が再構築に失敗する
    ため、項目1・ステップ3と同じ読み込み専用サブクラスを使う。"""

    def __init__(self, *args, beta_kl=0.01, beta_lr=1e-3,
                 target_kl=1.0, prior_std=2.0, **kwargs):
        super().__init__(*args, beta_kl=beta_kl, beta_lr=beta_lr,
                         target_kl=target_kl, prior_std=prior_std, **kwargs)


def load_any(algo, path, env):
    if not os.path.exists(path):
        raise FileNotFoundError(f"ファイルがありません: {path}")
    cls = _LoadableFixedPrior if algo == "fixed_prior" else PureSACWithLogging
    model = cls.load(path, env=env)
    model.set_env(env)
    return model


def state_zip(algo, seed):
    return os.path.join(
        STATE_DIR, f"{algo}_halfcheetah_seed{seed}_state_50k.zip")


def ckpt_zip(algo, cond, steps):
    return os.path.join(
        ITEM1_DIR, f"checkpoints_{cond}",
        f"{algo}_halfcheetah_seed7_criticprobe_{steps // 1000}k.zip")


def collect_states(model, n_states, env_seed):
    """方策を確率的に走らせ、訪れた状態を集める（項目3と同じ方法）。"""
    env = gym.make("HalfCheetah-v5")
    obs_list = []
    obs, _ = env.reset(seed=env_seed)
    while len(obs_list) < n_states:
        action, _ = model.predict(obs, deterministic=False)
        obs_list.append(np.asarray(obs, dtype=np.float32))
        obs, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            obs, _ = env.reset()
    env.close()
    return np.array(obs_list)


def batch_actions(model, states):
    """状態の配列に対して決定論的（平均）行動をまとめて計算する。"""
    acts = []
    for s in states:
        a, _ = model.predict(s, deterministic=True)
        acts.append(np.asarray(a, dtype=np.float32))
    return np.array(acts)


def q_min(model, states, actions):
    critic = model.critic
    device = model.device
    with torch.no_grad():
        obs_t = torch.as_tensor(states, dtype=torch.float32, device=device)
        act_t = torch.as_tensor(actions, dtype=torch.float32, device=device)
        out = critic(obs_t, act_t)
        q1, q2 = out[0], out[1]
        qmin = torch.minimum(q1, q2).squeeze(-1)
    return qmin.cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["pure_sac", "fixed_prior"],
                        default=None, help="省略時は両手法")
    args = parser.parse_args()
    algos = [args.algo] if args.algo else ["pure_sac", "fixed_prior"]

    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    plot_data = {}  # (algo, cond) -> {state_set: (steps[], gaps[])}

    for algo in algos:
        env = make_vec_env("HalfCheetah-v5", n_envs=1, seed=0)
        # 行動と状態の出所（50k 時点の方策ペア）
        healthy_pol = load_any(algo, state_zip(algo, 7), env)
        crawl_pol = load_any(algo, state_zip(algo, 8), env)
        states = {
            "seed7_states": collect_states(healthy_pol, N_STATES, ENV_SEED),
            "seed8_states": collect_states(crawl_pol, N_STATES, ENV_SEED),
        }
        actions = {}
        for sname, ss in states.items():
            actions[(sname, "seed7")] = batch_actions(healthy_pol, ss)
            actions[(sname, "seed8")] = batch_actions(crawl_pol, ss)

        critics = [("poison", 50_000, state_zip(algo, 7))]
        for st in CKPT_STEPS:
            critics.append(("poison", st, ckpt_zip(algo, "poison", st)))
            critics.append(("own7", st, ckpt_zip(algo, "own7", st)))

        for cond, steps, path in critics:
            if not os.path.exists(path):
                print(f"WARNING: チェックポイントがありません: {path}")
                continue
            model = load_any(algo, path, env)
            for sname, ss in states.items():
                q_h = q_min(model, ss, actions[(sname, "seed7")])
                q_c = q_min(model, ss, actions[(sname, "seed8")])
                gap = float(np.mean(q_h - q_c))
                rows.append({
                    "algo": algo, "cond": cond, "steps": steps,
                    "state_set": sname,
                    "q_seed7_act_mean": float(np.mean(q_h)),
                    "q_seed8_act_mean": float(np.mean(q_c)),
                    "gap_mean": gap,
                })
                key = (algo, cond)
                plot_data.setdefault(key, {}).setdefault(
                    sname, ([], []))
                plot_data[key][sname][0].append(steps)
                plot_data[key][sname][1].append(gap)
            print(f"done: {algo} {cond} {steps // 1000}k")
        env.close()

    # ---- CSV ----
    csv_path = os.path.join(OUT_DIR, "poison_qgap_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"saved: {csv_path}")

    # ---- テキスト要約 ----
    lines = ["poison Q-gap summary: gap = mean Qmin(healthy actions)"
             " - mean Qmin(crawl actions)"]
    for r in rows:
        lines.append(
            f"{r['algo']},{r['cond']},{r['steps'] // 1000}k,{r['state_set']},"
            f"gap={r['gap_mean']:+.2f} "
            f"(Q_seed7act={r['q_seed7_act_mean']:.1f}, "
            f"Q_seed8act={r['q_seed8_act_mean']:.1f})")
    txt = "\n".join(lines) + "\n"
    txt_path = os.path.join(OUT_DIR, "poison_qgap_summary.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"saved: {txt_path}")
    print(txt)

    # ---- 図 ----
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, sname in zip(axes, ["seed7_states", "seed8_states"]):
        for (algo, cond), per in sorted(plot_data.items()):
            if sname not in per:
                continue
            xs, ys = per[sname]
            style = "-" if cond == "poison" else "--"
            color = "tab:purple" if cond == "poison" else "tab:blue"
            marker = "o" if algo == "pure_sac" else "s"
            ax.plot(np.array(xs) / 1000.0, ys, style, color=color,
                    marker=marker, lw=1.4, label=f"{cond} ({algo})")
        ax.axhline(0.0, color="gray", lw=0.8)
        ax.set_title(f"Q gap on {sname}")
        ax.set_xlabel("steps (k)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("gap = Q(healthy act) - Q(crawl act)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Poison critic Q-gap over continuation (item 1 checkpoints)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    png_path = os.path.join(OUT_DIR, "poison_qgap.png")
    fig.savefig(png_path, dpi=110)
    print(f"saved: {png_path}")


if __name__ == "__main__":
    main()
