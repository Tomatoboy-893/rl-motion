"""
donor を seed 8（崩壊した方策）に変えた対照実験の集計と作図

背景
----
donor prior 本実験（donor = seed 7 の方策）では、ADR でだけ崩壊した
seed 6・9 が救済され、全手法で崩壊する seed 8 は救済されなかった。
2026-12-10 の yk ミーティングで先生から「seed 8 で（donor を）作ったら
どうなるか見てみる」と提案があり、対照として崩壊した方策の行動分布を
事前分布にした場合を測る。

設計（run_donor_prior_halfcheetah.py donor=8 で実行）
----------------------------------------------------
- donor: 先輩版 seed 8 の critic-probe 1000k チェックポイントの方策が
  出した行動の周辺分布（build_donor_prior.py --donor-seed 8 で抽出）。
- 学習側シードと問い:
  - seed 7（本命）: ゼロ事前分布でも seed 7 由来 donor でも成功した
    対照。この seed が這い内容の事前分布で引きずり落とされるか。
  - seed 6（整合性チェック）: ゼロ事前分布で崩壊し、seed 7 由来 donor
    で救済された seed。這い内容でも救済されるなら「中身」ではなく
    「donor に変えること自体（摂動一般）」の読みが強まる。
  - seed 8（自己 donor）: 救済は期待しない側の確認。

判定（事前に固定）
------------------
- 判定窓: 500k–1M の評価リターンの平均。ライン: 4,000。
- seed 7 が 4,000 未満 → 這い内容の事前分布は成功シードを引きずり
  落とせる。事前分布の中身は分岐を両方向に動かす。
- seed 7 が 4,000 以上かつ seed 6 が 4,000 未満 → 這い内容は対照を
  落とさず、救済もしない。中身の効果は非対称（前進側の偏りだけが
  効く）か、這い行動の周辺分布がゼロ事前分布に近く実質無情報
  （抽出値と見比べて判断）。
- seed 6 が 4,000 以上 → どちらの donor でも救済されることになり、
  中身固有の読みは弱まり、摂動一般の読みが強まる。

使い方
------
  python3 analyze_donor8_prior.py

出力:
  plots_donor8/donor8_curves.png
  plots_donor8/donor8_summary.txt
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NEW_DIR = "./npz_logs_donor8_halfcheetah"
OUT_DIR = "./plots_donor8"
LINE = 4000.0
SEEDS = [7, 6, 8]
ROLES = {7: "control (primary)", 6: "rescued by seed-7 donor",
         8: "self-donor"}


def window_mean(t, r, lo=500_000, hi=1_000_000):
    m = (t >= lo) & (t <= hi)
    return float(r[m].mean()) if m.any() else float("nan")


def series_window_mean(values, frac_lo=0.5):
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return float("nan")
    return float(v[int(len(v) * frac_lo):].mean())


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    lines = ["donor8 prior summary: window 500k-1M mean, line 4000",
             "donor: action marginal of the collapsed seed 8 policy "
             "(senior ADR, critic-probe 1000k checkpoint)",
             "baseline: seed 7 succeeded under zero prior and under "
             "seed-7 donor (8,388); seed 6 collapsed under zero prior, "
             "rescued by seed-7 donor (7,833); seed 8 collapsed under "
             "all priors tried"]
    results = {}

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()

    for ax, seed in zip(axes, SEEDS):
        path = f"{NEW_DIR}/fixed_prior_donor8_halfcheetah_seed{seed}.npz"
        if not os.path.exists(path):
            lines.append(f"seed {seed} ({ROLES[seed]}): MISSING ({path})")
            ax.set_title(f"seed {seed}: missing")
            continue
        d = np.load(path)
        t, r = d["timesteps"], d["returns"]
        wm = window_mean(t, r)
        kl = series_window_mean(d["kl_values"])
        beta_end = float(np.asarray(d["beta_logs"])[-1])
        ent = series_window_mean(d["pi_entropies"])
        results[seed] = wm

        if seed == 7:
            verdict = "control kept" if wm >= LINE else "DRAGGED DOWN"
        elif seed == 6:
            verdict = ("RESCUED by crawl donor (content story weakens)"
                       if wm >= LINE else "still collapsed (consistent)")
        else:
            verdict = ("RESCUED (unexpected)" if wm >= LINE
                       else "still collapsed (expected)")
        lines.append(
            f"seed {seed} ({ROLES[seed]}): 500k-1M mean = {wm:,.1f} -> "
            f"{verdict} | KL(2nd half) = {kl:.2f} (target 6.0), "
            f"beta_end = {beta_end:.3f}, entropy(2nd half) = {ent:.2f}")

        ax.plot(t / 1000, r, lw=1.0)
        ax.axhline(LINE, color="gray", ls="--", lw=0.8)
        ax.set_title(f"seed {seed} ({ROLES[seed]}): {wm:,.0f}")
        ax.set_xlabel("steps (k)")
        ax.set_ylabel("eval return")
        ax.grid(alpha=0.3)

    lines.append("")
    s7 = results.get(7)
    s6 = results.get(6)
    if s7 is not None and s7 < LINE:
        lines.append("READING (pre-fixed): a crawl-content prior dragged "
                     "a successful seed down -> prior content steers the "
                     "early fork in both directions.")
    elif s6 is not None and s6 >= LINE:
        lines.append("READING (pre-fixed): seed 6 was rescued by the "
                     "crawl donor as well -> the rescue is not specific "
                     "to successful-run content; the generic-perturbation "
                     "reading gains weight.")
    elif s7 is not None and s7 >= LINE:
        lines.append("READING (pre-fixed): the crawl-content prior "
                     "neither dragged the control down nor rescued -> "
                     "the content effect is asymmetric, or the crawl "
                     "action marginal is too close to the zero prior to "
                     "carry information (compare extracted values).")
    else:
        lines.append("READING (pre-fixed): primary seed 7 missing -> "
                     "no verdict yet.")

    fig.suptitle("ADR with donor prior from collapsed seed 8 policy")
    fig.tight_layout()
    fig.savefig(f"{OUT_DIR}/donor8_curves.png", dpi=150)

    text = "\n".join(lines)
    with open(f"{OUT_DIR}/donor8_summary.txt", "w") as f:
        f.write(text + "\n")
    print(text)
    print(f"\nSaved {OUT_DIR}/donor8_curves.png and donor8_summary.txt")


if __name__ == "__main__":
    main()
