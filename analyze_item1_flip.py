#!/usr/bin/env python3
"""
項目1（反転介入）の集計
========================
./npz_logs_item1_halfcheetah/ の npz を読み、設計メモ
（項目1設計_反転介入_2026-11-30.md）で事前に固定した判定を行う。

1. 状態作りの再現確認: 50k 評価を項目2＋5再走（item25）の軌跡と照合
2. 案1 移植: 最終窓（450-500k）平均 vs ライン 4,000
   - donor（seed8 モデル＋seed7 バッファ）≥ 4,000 → データで救済
   - poison（seed7 モデル＋seed8 バッファ）< 4,000 → データで崩壊
   - 前提: own < 4,000 かつ own7 ≥ 4,000
   - 先輩版は β の開始・終了水準も出す（凍結していないかの確認）
3. 案2 アシスト: 最終窓（450-500k）平均 vs 4,000
   - 前提: アシスト期間（10-50k 窓）の x速度が健全 seed 7 の同窓
     水準（SAC 1.074 / 先輩版 1.816、item25 実測）に達していること

使い方:
    python3 analyze_item1_flip.py
"""

import os

import numpy as np

IN_DIR = "./npz_logs_item1_halfcheetah"
ITEM25_DIR = "./npz_logs_item25_halfcheetah"
LINE = 4000.0
WIN_LO, WIN_HI = 450_000, 500_000
ALGOS = [("pure_sac", "SAC"), ("fixed_prior", "先輩版")]
CONDS = [("own", 8), ("donor", 8), ("poison", 7), ("own7", 7)]
# item25 実測: 10-50k 窓の x速度（健全 seed 7 / 崩壊 seed 8）
XVEL_REF = {"pure_sac": (1.074, 0.701), "fixed_prior": (1.816, 0.755)}


def load(path):
    if not os.path.exists(path):
        print(f" ファイルなし: {path}")
        return None
    return np.load(path)


def final_window_mean(d):
    ts = np.asarray(d["timesteps"], dtype=float)
    ret = np.asarray(d["returns"], dtype=float)
    m = (ts >= WIN_LO) & (ts <= WIN_HI)
    if m.sum() == 0:
        return float("nan"), 0
    return float(ret[m].mean()), int(m.sum())


def eval_at(d, step):
    ts = np.asarray(d["timesteps"], dtype=float)
    ret = np.asarray(d["returns"], dtype=float)
    m = ts <= step
    if m.sum() == 0:
        return float("nan")
    return float(ret[m][-1])


def check_states():
    print("=== 1. 状態作りの再現確認（50k 評価 vs item25） ===")
    for algo, label in ALGOS:
        for seed in (8, 7):
            d = load(os.path.join(
                IN_DIR, f"{algo}_halfcheetah_seed{seed}_item1state.npz"))
            ref = load(os.path.join(
                ITEM25_DIR, f"{algo}_halfcheetah_seed{seed}_item25.npz"))
            if d is None or ref is None:
                continue
            v, r = eval_at(d, 50_000), eval_at(ref, 50_000)
            print(f" {label} seed{seed}: 状態作り = {v:,.2f} / "
                  f"item25 = {r:,.2f}（差 {v - r:+.2f}）")
    print()


def check_transplant():
    print("=== 2. 案1 移植の判定（最終窓 450-500k 平均、ライン 4,000） ===")
    for algo, label in ALGOS:
        vals = {}
        for cond, nets in CONDS:
            d = load(os.path.join(
                IN_DIR, f"{algo}_halfcheetah_seed{nets}_item1_{cond}.npz"))
            if d is None:
                continue
            mean, n = final_window_mean(d)
            vals[cond] = mean
            mark = "救済側" if mean >= LINE else "崩壊側"
            print(f" {label} {cond}（モデル seed{nets}）: {mean:,.1f}（n={n}）→ {mark}")
            if algo == "fixed_prior" and "beta_logs" in d:
                b = np.asarray(d["beta_logs"], dtype=float)
                if len(b) >= 200:
                    head, tail = b[:100].mean(), b[-100:].mean()
                    warn = "（差がほぼ 0。凍結の疑い）" if abs(tail - head) < 1e-4 else ""
                    print(f"    β: 開始100平均 = {head:.4f} / 終了100平均 = {tail:.4f}{warn}")
        if all(k in vals for k in ("own", "donor", "poison", "own7")):
            ok = vals["own"] < LINE <= vals["own7"]
            print(f" → 前提チェック（own < 4,000 ≤ own7）: {'OK' if ok else 'NG（読みを一段下げる）'}")
            print(f" → donor 判定: {'データで救済' if vals['donor'] >= LINE else '救済なし'} / "
                  f"poison 判定: {'データで崩壊' if vals['poison'] < LINE else '崩壊せず'}")
        print()


def check_assist():
    print("=== 3. 案2 アシストの判定（最終窓 450-500k 平均、ライン 4,000） ===")
    for algo, label in ALGOS:
        d = load(os.path.join(IN_DIR, f"{algo}_halfcheetah_seed8_item1_assist.npz"))
        if d is None:
            continue
        mean, n = final_window_mean(d)
        print(f" {label} seed8 アシスト: {mean:,.1f}（n={n}）→ "
              f"{'救済' if mean >= LINE else '救済なし'}")
        if "data_window_end" in d:
            ends = np.asarray(d["data_window_end"], dtype=float)
            xvel = np.asarray(d["obs_mean"], dtype=float)[:, 8]
            m = (ends > 10_000) & (ends <= 50_000)
            if m.sum() > 0:
                v = float(xvel[m].mean())
                ref7, ref8 = XVEL_REF[algo]
                reached = v >= ref7
                print(f"    アシスト期間（10-50k）の x速度 = {v:.3f} "
                      f"（健全 seed7 水準 {ref7:.3f} / 無アシスト seed8 {ref8:.3f}）"
                      f" → {'到達' if reached else '未到達'}")
                if not reached and mean < LINE:
                    print("    → アシスト不足の可能性があり、引き金の反証にはならない")
                elif reached and mean < LINE:
                    print("    → 前進経験は届いたが救済なし。前進の発見だけでは十分条件にならない")
            if "assist_bonus_mean" in d:
                b = np.asarray(d["assist_bonus_mean"], dtype=float)
                if m.sum() > 0:
                    print(f"    同期間のボーナス平均 = {float(b[m].mean()):.3f}"
                          f"（λ=1.0 のため x速度とほぼ一致するはず）")
        print()


def main():
    check_states()
    check_transplant()
    check_assist()


if __name__ == "__main__":
    main()
