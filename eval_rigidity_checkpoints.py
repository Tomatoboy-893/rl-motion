# -*- coding: utf-8 -*-
"""
硬直性（モデル自体の膠着）のオフライン測定: 既存チェックポイントを使う
====================================================================

背景（2026-12-06 のミーティング総括より）:
  学習が進むほど各ユニットの重みがゼロ方向に潰れ、学習率が維持されても
  ネットワークが動かなくなる、という「モデル自体の硬直性」が、固着の所在が
  50k→500k の間にデータ側からネットワーク側へ移ることの「中身」の第一候補
  になった。文献上の対応物は休眠ニューロン現象（Sokar et al., ICML 2023,
  arXiv:2302.12902）と可塑性の喪失（Dohare et al., Nature 2024,
  doi:10.1038/s41586-024-07711-7）。

このスクリプトが測るもの（学習はしない。再走もしない）:
  ステップ2（クリティック記録つき再走、2026-11-23 完了）のチェックポイント
  は 100k ごとに保存済みで、200k のものも含まれているはず。
  それを読み込み、以下を測る。
  - アクター（方策）とクリティックの各隠れ層について、休眠ユニットの割合。
    Sokar et al. の定義に倣い、ユニット i のスコアを
        s_i = E|h_i| / (層内の E|h| の平均)
    とし、s_i < 0.1 のユニットを休眠とする（dormant_rel）。
    あわせて、ステップ2の in-run 測定と比較できるよう、平均 |活性| < 1e-3
    の割合（dormant_abs）も出す。
  - 重みノルム（L2）。アクター全体・クリティック全体と、層ごと。
  - 比較軸: 崩壊 seed 8 vs seed 7 × SAC / 先輩版 ADR。
    時点は 100k / 200k / 500k / 1000k（50k のチェックポイントは存在しない。
    checkpoint_every=100k のため。50k が要る場合は 0→50k の短い再走が別途要る）。

状態セット（活性を測る入力）:
  既定では poison 調査フェーズB（eval_poison_qgap.py）と同じ方法で、
  項目1の 50k 時点の方策ペア（state50k）から seed 7 由来・seed 8 由来の
  状態を各 4,096 件集め、両方のセットで測る。状態セットを固定することで、
  時点・シード間の比較が「入力分布の違い」に汚染されない。
  --states-from own を付けると、測定対象のチェックポイント自身の方策から
  状態を集める（Sokar 流の「自分の訪れた分布」での測定）。

読み分け（実行前に固定）:
  - seed 8 のアクター休眠率が時点とともに伸び、200k 時点で seed 7 との差が
    3 ポイント以上なら「硬直性が 200k までに分離」を支持する。
  - 分離が 100k 時点で既に 3 ポイント以上なら「硬直は序盤から」の読みに変わる。
  - どの時点でも分離が 3 ポイント未満なら「休眠率では硬直は判別できない」
    という結果（否定ではなく、この指標では分離しない、という確定）。
  - 重みノルムは判定の閾値を置かず、seed 8 / seed 7 の推移の向きだけを報告する。
  - 注意: 各セル n=1（手法×シードで各1本）のため、有意差の主張はできない。
    読みは「2手法で同型か」「時点とともに広がるか」のパターンで行う。
  - 整合性チェック: クリティックの dormant_abs は、ステップ2の in-run 測定
    （500k–1M 区間平均: SAC 8 約3.7%/3.8%、SAC 7 約3.5%/2.6%、
    先輩版 8 約5.6%/5.0%、先輩版 7 約4.1%/3.1%）と概ね合うはず。
    in-run 値は区間平均なので、500k 時点の値と厳密には一致しない。

出力: ./plots_rigidity_checkpoints/
  - rigidity_checkpoints_summary.csv（1行=チェックポイント×状態セット×層）
  - rigidity_checkpoints_summary.txt（要約表＋読み分けの判定）
  - rigidity_checkpoints.png（休眠率の時系列、アクター／クリティック×状態セット）

使い方（keisanB の rl-motion 直下で）:
  # まず在庫確認（200k チェックポイントと state50k があるか）
  ls npz_logs_critic_probe_halfcheetah/checkpoints/ | grep -E "200k"
  ls npz_logs_item1_halfcheetah/state50k/
  # 試し回し（1チェックポイントだけ。構造の確認用）
  python3 eval_rigidity_checkpoints.py --smoke 2>&1 | tee rigidity_smoke.txt
  # 本番（全16チェックポイント。学習なし・数分〜十数分の見込み）
  python3 eval_rigidity_checkpoints.py 2>&1 | tee rigidity_checkpoints_log.txt

既知の注意:
  - アクター勾配ノルムはステップ2で「100k 以降すべて 1.0000」という
    測定上のアーティファクトが疑われたため、このスクリプトでは測らない。
    硬直性の代理量は休眠率と重みノルムに絞る。
  - SB3 の内部構造が想定と違う場合、該当する層は NaN で記録し警告だけ出す
    （ベストエフォート。1つの層の失敗で全体を止めない）。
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
import torch.nn as nn
from stable_baselines3.common.env_util import make_vec_env  # noqa: F401

from sac_models import PureSACWithLogging
from sac_adr_main import SACWithFixedPrior

CRITIC_PROBE_DIR = "./npz_logs_critic_probe_halfcheetah"
CKPT_DIR = os.path.join(CRITIC_PROBE_DIR, "checkpoints")
ITEM1_DIR = "./npz_logs_item1_halfcheetah"
STATE_DIR = os.path.join(ITEM1_DIR, "state50k")
OUT_DIR = "./plots_rigidity_checkpoints"

N_STATES = 4096
ENV_SEED = 12345
CKPT_STEPS = [100_000, 200_000, 500_000, 1_000_000]
RUNS = [("pure_sac", 7), ("pure_sac", 8),
        ("fixed_prior", 7), ("fixed_prior", 8)]
DORMANT_SCORE_THRESH = 0.1   # Sokar et al. の定義
DORMANT_ABS_THRESH = 1e-3    # ステップ2の in-run 測定と同じ絶対閾値
SEPARATION_POINTS = 3.0      # 読み分けの目安（実行前に固定。記述的な目安）

# 標本追加時の群分け（10シード本実験の確定結果に基づく。ただし再走ランの
# 成否は再走側 npz のリターンで必ず再確認してから読むこと）
COLLAPSED_SEEDS = {"pure_sac": {2, 4, 8}, "fixed_prior": {6, 8, 9}}
CONTROL_SEEDS = {"pure_sac": {5, 7}, "fixed_prior": {5, 7}}

# ステップ2の in-run 測定（500k–1M 区間平均）との整合性チェック用
INRUN_CRITIC_DORMANT = {
    ("pure_sac", 8): (3.7, 3.8),
    ("pure_sac", 7): (3.5, 2.6),
    ("fixed_prior", 8): (5.6, 5.0),
    ("fixed_prior", 7): (4.1, 3.1),
}


class _LoadableFixedPrior(SACWithFixedPrior):
    """先輩版は必須引数にデフォルトが無く SB3 の load が再構築に失敗する
    ため、項目1・ステップ3・poison フェーズBと同じ読み込み専用サブクラスを使う。"""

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


def ckpt_zip(algo, seed, steps):
    return os.path.join(
        CKPT_DIR,
        f"{algo}_halfcheetah_seed{seed}_criticprobe_{steps // 1000}k.zip")


def state_zip(algo, seed):
    return os.path.join(
        STATE_DIR, f"{algo}_halfcheetah_seed{seed}_state_50k.zip")


def collect_states(model, n_states, env_seed):
    """方策を確率的に走らせ、訪れた状態を集める（項目3・poison フェーズBと同じ方法）。"""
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


# ---------------------------------------------------------------------------
# 活性の測定（ReLU フック。構造に依存しないよう named_modules で探す）
# ---------------------------------------------------------------------------
def find_relu_paths(module):
    """モジュール配下の全 nn.ReLU のドットパスを返す（例: latent_pi.1）。"""
    return [name for name, m in module.named_modules()
            if isinstance(m, nn.ReLU)]


def preceding_linear_weight(module, relu_path):
    """ReLU の直前の Linear の重み L2 ノルム。見つからなければ NaN。
    例: latent_pi.1（ReLU）の直前は latent_pi.0（Linear）。"""
    parts = relu_path.split(".")
    try:
        idx = int(parts[-1])
    except ValueError:
        return float("nan")
    if idx == 0:
        return float("nan")
    lin_path = ".".join(parts[:-1] + [str(idx - 1)])
    modules = dict(module.named_modules())
    lin = modules.get(lin_path)
    if not isinstance(lin, nn.Linear):
        return float("nan")
    return float(lin.weight.detach().norm(2).item())


def measure_layer_stats(model, states, chunk=1024):
    """アクターとクリティックの各 ReLU 層について、ユニットごとの平均 |活性| から
    休眠率を出す。states は (N, obs_dim) の float32 配列。

    返すのは {(net, relu_path): {n_units, dormant_rel, dormant_abs,
    mean_act, weight_l2}}。net は "actor" / "critic"。
    構造が想定外の層は NaN で返す（止めない）。
    """
    device = model.device
    states_t = torch.as_tensor(states, dtype=torch.float32, device=device)
    results = {}

    def run_and_collect(root, forward_fn):
        # root 配下の ReLU だけにフックを付け、forward_fn で順伝播する。
        relu_paths = find_relu_paths(root)
        sums = {p: None for p in relu_paths}
        counts = {p: 0 for p in relu_paths}
        handles = []

        def make_hook(path):
            def hook(module, inputs, output):
                a = output.detach().abs()
                a = a.reshape(a.shape[0], -1).sum(dim=0)
                if sums[path] is None:
                    sums[path] = a
                else:
                    sums[path] = sums[path] + a
                counts[path] += output.shape[0]
            return hook

        modules = dict(root.named_modules())
        for p in relu_paths:
            handles.append(modules[p].register_forward_hook(make_hook(p)))
        try:
            with torch.no_grad():
                for i in range(0, len(states_t), chunk):
                    forward_fn(states_t[i:i + chunk])
        finally:
            for h in handles:
                h.remove()
        return sums, counts

    # -- アクター: 決定論的（平均）行動を出す過程で latent_pi が走る --
    def actor_forward(obs_chunk):
        mean, _log_std, _kw = model.actor.get_action_dist_params(obs_chunk)
        return torch.tanh(mean)

    actor_sums, actor_counts = run_and_collect(model.actor, actor_forward)
    for path, s in actor_sums.items():
        results[("actor", path)] = _summarize_layer(
            s, actor_counts[path], model.actor, path)

    # -- クリティック: 決定論的行動に対する Q を出す過程で qf0/qf1 が走る --
    def critic_forward(obs_chunk):
        mean, _log_std, _kw = model.actor.get_action_dist_params(obs_chunk)
        act = torch.tanh(mean)
        return model.critic(obs_chunk, act)

    critic_sums, critic_counts = run_and_collect(model.critic, critic_forward)
    for path, s in critic_sums.items():
        results[("critic", path)] = _summarize_layer(
            s, critic_counts[path], model.critic, path)

    return results


def _summarize_layer(sum_abs, n, root, relu_path):
    """ユニットごとの平均 |活性| から休眠率を出す。"""
    if sum_abs is None or n == 0:
        return {"n_units": 0, "dormant_rel": float("nan"),
                "dormant_abs": float("nan"), "mean_act": float("nan"),
                "weight_l2": preceding_linear_weight(root, relu_path)}
    per_unit = (sum_abs / float(n)).cpu().numpy()
    layer_mean = float(np.mean(per_unit)) if per_unit.size else float("nan")
    if not np.isfinite(layer_mean) or layer_mean <= 0:
        dormant_rel = 1.0 if per_unit.size else float("nan")
    else:
        score = per_unit / layer_mean
        dormant_rel = float(np.mean(score < DORMANT_SCORE_THRESH))
    return {
        "n_units": int(per_unit.size),
        "dormant_rel": dormant_rel,
        "dormant_abs": float(np.mean(per_unit < DORMANT_ABS_THRESH)),
        "mean_act": layer_mean,
        "weight_l2": preceding_linear_weight(root, relu_path),
    }


def weight_norm_total(module):
    total = 0.0
    for p in module.parameters():
        total += float(p.detach().norm(2).item()) ** 2
    return float(np.sqrt(total))


def print_structure_once(model, algo, seed, steps):
    """最初のチェックポイントで ReLU の配置を出し、SB3 の構造を確認できるようにする。"""
    print(f"[structure] {algo} seed{seed} {steps // 1000}k:")
    print(f"  actor ReLU: {find_relu_paths(model.actor)}")
    print(f"  critic ReLU: {find_relu_paths(model.critic)}")


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="硬直性のオフライン測定（既存チェックポイント使用・学習なし）")
    parser.add_argument("--algo", choices=["pure_sac", "fixed_prior"],
                        default=None, help="省略時は両手法")
    parser.add_argument("--seed", type=int, default=None,
                        help="省略時は 7 と 8")
    parser.add_argument("--seeds", type=int, nargs="+", default=None,
                        help="複数シードをまとめて測る（標本追加用）。"
                             "例: --seeds 2 4 5 6 7 8 9")
    parser.add_argument("--steps", type=int, nargs="+", default=None,
                        help="省略時は 100k/200k/500k/1000k")
    parser.add_argument("--states-from", choices=["state50k", "own"],
                        default="state50k",
                        help="状態セットの出所（既定: 項目1の50k方策ペア）")
    parser.add_argument("--out-prefix", default="rigidity_checkpoints",
                        help="出力ファイル名の接頭辞（標本追加時は "
                             "rigidity_multi にして n=1 の結果と分ける）")
    parser.add_argument("--smoke", action="store_true",
                        help="試し回し: pure_sac seed 8 の 200k だけ測る")
    args = parser.parse_args()

    if args.smoke:
        runs = [("pure_sac", 8)]
        steps_list = [200_000]
    elif args.seeds:
        algos = [args.algo] if args.algo else ["pure_sac", "fixed_prior"]
        runs = [(a, s) for a in algos for s in args.seeds]
        steps_list = args.steps if args.steps else CKPT_STEPS
    else:
        runs = [(a, s) for (a, s) in RUNS
                if (args.algo is None or a == args.algo)
                and (args.seed is None or s == args.seed)]
        steps_list = args.steps if args.steps else CKPT_STEPS

    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    headline = {}  # (algo, seed, steps, state_set) -> {actor/critic dormant_rel 平均}
    structure_printed = False

    for algo in sorted({a for a, _ in runs}):
        env = make_vec_env("HalfCheetah-v5", n_envs=1, seed=0)
        # 状態セットの用意（state50k モードのみ。own モードは対象ごとに集める）
        state_sets = {}
        if args.states_from == "state50k":
            for sname, sseed in [("seed7_states", 7), ("seed8_states", 8)]:
                path = state_zip(algo, sseed)
                if not os.path.exists(path):
                    print(f"WARNING: 状態収集用の 50k モデルがありません: {path}"
                          f"（{sname} は測りません）")
                    continue
                pol = load_any(algo, path, env)
                state_sets[sname] = collect_states(pol, N_STATES, ENV_SEED)
                print(f"[states] {algo} {sname}: {len(state_sets[sname])} states")
        env.close()

        for (a, seed) in runs:
            if a != algo:
                continue
            env = make_vec_env("HalfCheetah-v5", n_envs=1, seed=0)
            for steps in steps_list:
                path = ckpt_zip(a, seed, steps)
                if not os.path.exists(path):
                    print(f"WARNING: チェックポイントがありません: {path}")
                    continue
                model = load_any(a, path, env)
                model.policy.eval()
                if not structure_printed:
                    print_structure_once(model, a, seed, steps)
                    structure_printed = True
                actor_wn = weight_norm_total(model.actor)
                critic_wn = weight_norm_total(model.critic)

                sets_here = state_sets
                if args.states_from == "own":
                    sets_here = {"own_states": collect_states(
                        model, N_STATES, ENV_SEED)}

                for sname, states in sets_here.items():
                    stats = measure_layer_stats(model, states)
                    for net in ("actor", "critic"):
                        layer_vals = [v for (n, _), v in stats.items()
                                      if n == net]
                        vals_rel = [v["dormant_rel"] for v in layer_vals
                                    if np.isfinite(v["dormant_rel"])]
                        headline.setdefault(
                            (a, seed, steps, sname), {})[net] = (
                            float(np.mean(vals_rel)) if vals_rel
                            else float("nan"))
                    for (net, layer), v in sorted(stats.items()):
                        rows.append({
                            "algo": a, "seed": seed, "steps": steps,
                            "state_set": sname, "net": net, "layer": layer,
                            "n_units": v["n_units"],
                            "dormant_rel": v["dormant_rel"],
                            "dormant_abs": v["dormant_abs"],
                            "mean_act": v["mean_act"],
                            "weight_l2": v["weight_l2"],
                            "actor_w_norm": actor_wn,
                            "critic_w_norm": critic_wn,
                        })
                print(f"done: {a} seed{seed} {steps // 1000}k "
                      f"(actor_w={actor_wn:.1f} critic_w={critic_wn:.1f})")
            env.close()

    if not rows:
        print("測定できた行がありません。チェックポイントの在庫を確認してください。")
        return

    # ---- CSV ----
    csv_path = os.path.join(OUT_DIR, f"{args.out_prefix}_summary.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"saved: {csv_path}")

    # ---- テキスト要約＋読み分け ----
    lines = []
    lines.append("硬直性オフライン測定（既存チェックポイント）")
    lines.append("休眠率 dormant_rel: Sokar 定義（層内平均に対するスコア < 0.1）。"
                 " dormant_abs: 平均|活性| < 1e-3（ステップ2の in-run 測定と同じ定義）。")
    lines.append("重みノルム: アクター全体・クリティック全体の L2 ノルム。")
    lines.append("")
    lines.append("== 要約表: 層平均の dormant_rel（%）と重みノルム ==")
    lines.append("algo,seed,steps,state_set,actor_dorm_rel%,critic_dorm_rel%,"
                 "actor_w,critic_w")
    wnorm = {}
    for r in rows:
        wnorm[(r["algo"], r["seed"], r["steps"])] = (
            r["actor_w_norm"], r["critic_w_norm"])
    for key in sorted(headline):
        a, seed, steps, sname = key
        h = headline[key]
        aw, cw = wnorm.get((a, seed, steps), (float("nan"), float("nan")))
        lines.append(
            f"{a},{seed},{steps // 1000}k,{sname},"
            f"{h.get('actor', float('nan')) * 100:.2f},"
            f"{h.get('critic', float('nan')) * 100:.2f},"
            f"{aw:.1f},{cw:.1f}")
    lines.append("")
    lines.append("== 読み分け（実行前に固定した目安: 分離 = 崩壊群の平均 - 対照群の平均 が 3 ポイント以上）==")
    lines.append("群分けは10シード本実験の確定結果（COLLAPSED_SEEDS / CONTROL_SEEDS）。"
                 "再走ランの成否は再走側 npz で再確認してから読むこと。")
    for net in ("actor", "critic"):
        for sname in sorted({k[3] for k in headline}):
            for steps in sorted({k[2] for k in headline}):
                vals = {}
                for a in sorted({k[0] for k in headline}):
                    col = [headline[(a, s, steps, sname)][net] * 100
                           for s in sorted(COLLAPSED_SEEDS.get(a, set()))
                           if (a, s, steps, sname) in headline
                           and np.isfinite(headline[(a, s, steps, sname)].get(net, float("nan")))]
                    ctl = [headline[(a, s, steps, sname)][net] * 100
                           for s in sorted(CONTROL_SEEDS.get(a, set()))
                           if (a, s, steps, sname) in headline
                           and np.isfinite(headline[(a, s, steps, sname)].get(net, float("nan")))]
                    if col and ctl:
                        vals[a] = (float(np.mean(col)) - float(np.mean(ctl)),
                                   len(col), len(ctl))
                if vals:
                    desc = ", ".join(
                        f"{a}: {d:+.2f}pt (崩壊n={nc}, 対照n={nt})"
                        for a, (d, nc, nt) in vals.items())
                    flag = "分離あり" if any(d >= SEPARATION_POINTS for d, _, _ in vals.values()) else "分離なし"
                    lines.append(f"{net} {sname} {steps // 1000}k: {desc} → {flag}")
    lines.append("")
    lines.append("== 整合性チェック: クリティック dormant_abs（500k 時点）と"
                 " ステップ2の in-run 測定（500k–1M 区間平均）==")
    for (a, seed), (ref0, ref1) in sorted(INRUN_CRITIC_DORMANT.items()):
        vals = [r["dormant_abs"] * 100 for r in rows
                if r["algo"] == a and r["seed"] == seed
                and r["steps"] == 500_000 and r["net"] == "critic"
                and np.isfinite(r["dormant_abs"])]
        got = f"{np.mean(vals):.2f}%" if vals else "測定なし"
        lines.append(f"{a} seed{seed}: 今回 500k 時点 {got} / "
                     f"in-run 区間平均 qf0 {ref0}% / qf1 {ref1}%")
    lines.append("")
    n_seeds = len({k[1] for k in headline})
    lines.append(f"留保: 今回の測定シード数は {n_seeds}（群ごとの n は読み分け行に記載）。"
                 "標本が少ないため有意差の主張はできない。50k 時点は"
                 "チェックポイントが存在しないため測れていない。")
    txt = "\n".join(lines) + "\n"
    txt_path = os.path.join(OUT_DIR, f"{args.out_prefix}_summary.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"saved: {txt_path}")
    print(txt)

    # ---- 図 ----
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    panels = [("actor", "seed7_states"), ("actor", "seed8_states"),
              ("critic", "seed7_states"), ("critic", "seed8_states")]
    base_colors = {"pure_sac": "tab:red", "fixed_prior": "tab:blue"}
    markers = {"pure_sac": "o", "fixed_prior": "s"}
    measured_runs = sorted({(k[0], k[1]) for k in headline})
    for ax, (net, sname) in zip(axes.flat, panels):
        for (a, seed) in measured_runs:
            xs, ys = [], []
            for steps in CKPT_STEPS:
                v = headline.get((a, seed, steps, sname), {}).get(net)
                if v is not None and np.isfinite(v):
                    xs.append(steps / 1000.0)
                    ys.append(v * 100)
            if xs:
                collapsed = seed in COLLAPSED_SEEDS.get(a, set())
                ax.plot(xs, ys, marker=markers[a], color=base_colors[a],
                        lw=1.4, alpha=1.0 if collapsed else 0.45,
                        linestyle="-" if collapsed else "--",
                        label=f"{a} seed{seed}" + (" (collapsed)" if collapsed else ""))
        ax.set_title(f"{net} dormant_rel on {sname}")
        ax.set_xlabel("steps (k)")
        ax.set_ylabel("dormant units (%)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle("Rigidity offline measurement (existing checkpoints, Sokar dormant fraction)")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    png_path = os.path.join(OUT_DIR, f"{args.out_prefix}.png")
    fig.savefig(png_path, dpi=110)
    print(f"saved: {png_path}")


if __name__ == "__main__":
    main()
