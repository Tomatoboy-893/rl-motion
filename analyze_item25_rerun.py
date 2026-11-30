#!/usr/bin/env python3
"""
項目2＋5 統合再走の集計
========================
./npz_logs_item25_halfcheetah/ の4本を読み、次を出す。

1. 再現の検証: 500k 時点の評価リターンと、ステップ2・3で再現された
   参照値（seed 8: SAC 2,130.80 / 先輩版 1,883.85）との照合。
2. 項目2: 窓ごとの D（= E[log π] + target_entropy）と分解
   （E[log π] / H_gauss / C=neg_jac）の平均、および手法内での
   崩壊−健全の差 ΔD = -ΔH + ΔC の内訳。
   健全性チェックとして |E[ガウス log 確率] + H_gauss| も出す
   （同一サンプルのモンテカルロ誤差の範囲なら小さいはず）。
3. 項目5: 窓ごとの序盤データ統計（訓練エピソードのリターン平均、
   |行動| 平均、観測の x 速度（index 2）の平均、報酬平均）と、
   最初の50エピソードのリターン平均。

使い方:
    python3 analyze_item25_rerun.py
"""

import os

import numpy as np

DIR = "./npz_logs_item25_halfcheetah"
RUNS = [("pure_sac", 8), ("pure_sac", 7), ("fixed_prior", 8), ("fixed_prior", 7)]
LABEL = {("pure_sac", 8): "SAC seed8（崩壊）", ("pure_sac", 7): "SAC seed7（健全）",
         ("fixed_prior", 8): "先輩版 seed8（崩壊）", ("fixed_prior", 7): "先輩版 seed7（健全）"}
REF_AT_500K = {("pure_sac", 8): 2130.80, ("fixed_prior", 8): 1883.85}
ITEM2_WINDOWS = [(0, 100_000), (100_000, 300_000), (300_000, 500_000)]
ITEM5_WINDOWS = [(0, 10_000), (10_000, 50_000), (50_000, 100_000),
                 (100_000, 300_000), (300_000, 500_000)]


def load(algo, seed):
    path = os.path.join(DIR, f"{algo}_halfcheetah_seed{seed}_item25.npz")
    if not os.path.exists(path):
        print(f" ファイルなし: {path}")
        return None
    return np.load(path)


def win_mean(ts, values, lo, hi):
    mask = (ts > lo) & (ts <= hi)
    if mask.sum() == 0:
        return float("nan")
    return float(values[mask].mean())


def main():
    data = {}
    for algo, seed in RUNS:
        d = load(algo, seed)
        if d is not None:
            data[(algo, seed)] = d

    print("=== 1. 再現の検証（評価リターン） ===")
    for key in RUNS:
        d = data.get(key)
        if d is None:
            continue
        ts, r = d["timesteps"], d["returns"]
        at500 = float(r[ts == 500_000][0]) if (ts == 500_000).any() else float("nan")
        w = win_mean(ts, r, 400_000, 500_000)
        ref = REF_AT_500K.get(key)
        ref_txt = (f" 参照値 {ref:,.2f}（差 {at500 - ref:+,.2f}）"
                   if ref is not None else "")
        print(f" {LABEL[key]}: 500k 時点 = {at500:,.2f} / "
              f"400-500k 平均 = {w:,.1f}{ref_txt}")

    print("\n=== 2. 項目2: α の駆動項 D と分解 ===")
    print(" D = E[log π] + target_entropy = -H_gauss + C - 6")
    for key in RUNS:
        d = data.get(key)
        if d is None:
            continue
        sane = np.abs(d["egauss_logp"] + d["h_gauss"])
        print(f" {LABEL[key]}: 健全性チェック |E[gauss logp] + H_gauss| "
              f"平均 = {sane.mean():.4f}（小さいほど整合）")
    for lo, hi in ITEM2_WINDOWS:
        print(f"\n 窓 {lo // 1000}k-{hi // 1000}k:")
        vals = {}
        for key in RUNS:
            d = data.get(key)
            if d is None:
                continue
            ts = d["decomp_timesteps"]
            vals[key] = {
                "D": win_mean(ts, d["alpha_term"], lo, hi),
                "elogp": win_mean(ts, d["elogp"], lo, hi),
                "H": win_mean(ts, d["h_gauss"], lo, hi),
                "C": win_mean(ts, d["neg_jac"], lo, hi),
            }
            v = vals[key]
            print(f"  {LABEL[key]}: D = {v['D']:+.4f}  E[logp] = {v['elogp']:+.3f}  "
                  f"H = {v['H']:.3f}  C = {v['C']:.3f}")
        for algo in ("pure_sac", "fixed_prior"):
            c, h = (algo, 8), (algo, 7)
            if c in vals and h in vals:
                dD = vals[c]["D"] - vals[h]["D"]
                mH = -(vals[c]["H"] - vals[h]["H"])
                dC = vals[c]["C"] - vals[h]["C"]
                name = "SAC" if algo == "pure_sac" else "先輩版"
                print(f"  [{name}] 崩壊-健全: ΔD = {dD:+.4f} = "
                      f"(-ΔH) {mH:+.4f} + (ΔC) {dC:+.4f}")

    print("\n=== 3. 項目5: 序盤データの統計 ===")
    for key in RUNS:
        d = data.get(key)
        if d is None or "data_window_end" not in d:
            continue
        fe = d["first_episodes_return"]
        if fe.size:
            print(f" {LABEL[key]}: 最初の50エピソードのリターン平均 = "
                  f"{fe[:50].mean():,.1f}（n={min(50, fe.size)}）")
    for lo, hi in ITEM5_WINDOWS:
        print(f"\n 窓 {lo // 1000}k-{hi // 1000}k:")
        for key in RUNS:
            d = data.get(key)
            if d is None or "data_window_end" not in d:
                continue
            ends = d["data_window_end"]
            mask = (ends > lo) & (ends <= hi)
            if mask.sum() == 0:
                continue
            ep_ret = d["train_ep_return_mean"][mask]
            ep_cnt = d["train_ep_count"][mask]
            ok = ep_cnt > 0
            ep_mean = (float(np.average(ep_ret[ok], weights=ep_cnt[ok]))
                       if ok.any() else float("nan"))
            act_abs = float(d["act_abs_mean"][mask].mean())
            # HalfCheetah の観測: index 8 が x 速度（index 2 は後腿の関節角度）
            xvel = float(d["obs_mean"][mask][:, 8].mean())
            bthigh = float(d["obs_mean"][mask][:, 2].mean())
            rew = float(d["rew_mean"][mask].mean())
            print(f"  {LABEL[key]}: 訓練epリターン = {ep_mean:,.1f}  "
                  f"|行動| = {act_abs:.3f}  x速度 = {xvel:.3f}  "
                  f"後腿関節角 = {bthigh:.3f}  報酬 = {rew:.3f}")


if __name__ == "__main__":
    main()
