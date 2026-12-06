# -*- coding: utf-8 -*-
"""
poison 調査フェーズA: 項目1の移植npz（プローブ系列）から「紫で何が起こって
いるか」を読む。再学習は一切しない。既存npzを読むだけ。

対象: ./npz_logs_item1_halfcheetah/ の移植npz 8本
  {pure_sac|fixed_prior}_halfcheetah_seed{7|8}_item1_{own|donor|poison|own7}.npz
  （timesteps は 50k〜500k の絶対値、プローブは 5k ごと）

見る系列（すべて probe_timesteps 軸）:
  - dormant_frac_qf0/qf1 の平均 … クリティック隠れ層の休眠率（硬直性の目安）
  - td_abs_mean … バッファのバッチに対するTD誤差（クリティックがそのデータに
    フィットできているか。poison序盤のバッチは這いデータが大半）
  - q_std … Q値のばらつき（評価の信号の強さ）
  - critic_loss_probe / critic_grad_norm / actor_grad_norm … 学習が生きているか

比較の軸:
  - poison vs own7（同じ seed 7 のネット、バッファだけ違う）← 本命の対
  - donor vs own（同じ seed 8 のネット、バッファだけ違う）

出力: ./plots_poison_probe/
  - poison_probe_panels_pure_sac.png / poison_probe_panels_fixed_prior.png
  - poison_probe_summary.txt（50k〜500kを100kごとの数値表）

使い方（keisanB の rl-motion 直下で）:
  python3 analyze_poison_probe.py
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOG_DIR = "./npz_logs_item1_halfcheetah"
OUT_DIR = "./plots_poison_probe"

ALGOS = ["pure_sac", "fixed_prior"]
# 条件名 -> (ネットのシード, 色, ラベル)
CONDS = [
    ("own", 8, "tab:red", "own (model 8, buffer 8)"),
    ("donor", 8, "tab:green", "donor (model 8, buffer 7)"),
    ("poison", 7, "tab:purple", "poison (model 7, buffer 8)"),
    ("own7", 7, "tab:blue", "own7 (model 7, buffer 7)"),
]

PANELS = [
    ("dormant", "dormant frac (critic, mean of qf0/qf1)"),
    ("td_abs_mean", "TD |error| mean (probe batch)"),
    ("q_std", "Q std (probe batch)"),
    ("critic_loss_probe", "critic loss (probe)"),
    ("critic_grad_norm", "critic grad norm"),
    ("actor_grad_norm", "actor grad norm"),
]

SUMMARY_KEYS = ["dormant", "td_abs_mean", "q_std",
                "critic_grad_norm", "actor_grad_norm"]
SUMMARY_STEPS = [50_000, 100_000, 200_000, 300_000, 400_000, 500_000]


def load_npz(algo, nets_seed, cond):
    path = os.path.join(
        LOG_DIR, f"{algo}_halfcheetah_seed{nets_seed}_item1_{cond}.npz")
    if not os.path.exists(path):
        print(f"WARNING: npz がありません: {path}")
        return None
    return np.load(path)


def series(d, key):
    if key == "dormant":
        return (np.asarray(d["dormant_frac_qf0"], dtype=float)
                + np.asarray(d["dormant_frac_qf1"], dtype=float)) / 2.0
    return np.asarray(d[key], dtype=float)


def value_at(d, key, step):
    t = np.asarray(d["probe_timesteps"], dtype=float)
    v = series(d, key)
    if len(t) == 0:
        return float("nan")
    idx = int(np.argmin(np.abs(t - step)))
    return float(v[idx])


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = {}  # (algo, cond) -> npz
    for algo in ALGOS:
        for cond, nets_seed, _color, _label in CONDS:
            d = load_npz(algo, nets_seed, cond)
            if d is not None:
                data[(algo, cond)] = d

    # ---- 図: 手法ごとに 6 パネル × 4 条件 ----
    for algo in ALGOS:
        fig, axes = plt.subplots(3, 2, figsize=(13, 11))
        for ax, (key, title) in zip(axes.ravel(), PANELS):
            for cond, _seed, color, label in CONDS:
                d = data.get((algo, cond))
                if d is None:
                    continue
                t = np.asarray(d["probe_timesteps"], dtype=float) / 1000.0
                ax.plot(t, series(d, key), color=color, lw=1.2, label=label)
            ax.set_title(title)
            ax.set_xlabel("steps (k)")
            ax.grid(alpha=0.3)
        axes.ravel()[0].legend(fontsize=8)
        fig.suptitle(f"Item 1 transplant probe series ({algo}): "
                     "50k branch, 450k continuation")
        fig.tight_layout(rect=[0, 0, 1, 0.97])
        out = os.path.join(OUT_DIR, f"poison_probe_panels_{algo}.png")
        fig.savefig(out, dpi=110)
        plt.close(fig)
        print(f"saved: {out}")

    # ---- 数値サマリ ----
    lines = []
    lines.append("poison probe summary (values at nearest probe point)")
    lines.append("dormant = mean(dormant_frac_qf0, dormant_frac_qf1)")
    for algo in ALGOS:
        lines.append("")
        lines.append(f"== {algo} ==")
        for key in SUMMARY_KEYS:
            lines.append(f"-- {key}")
            lines.append("cond," + ",".join(str(s // 1000) + "k"
                                           for s in SUMMARY_STEPS))
            for cond, _seed, _c, _l in CONDS:
                d = data.get((algo, cond))
                if d is None:
                    lines.append(f"{cond},(missing)")
                    continue
                vals = [value_at(d, key, s) for s in SUMMARY_STEPS]
                lines.append(cond + "," + ",".join(f"{v:.4f}" for v in vals))
    txt = "\n".join(lines) + "\n"
    out_txt = os.path.join(OUT_DIR, "poison_probe_summary.txt")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write(txt)
    print(f"saved: {out_txt}")
    print(txt)


if __name__ == "__main__":
    main()
