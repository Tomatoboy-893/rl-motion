#!/usr/bin/env python3
"""フェーズ4集計スクリプト（事前分布の広さの掃引 / HalfCheetah-v5、1M steps）

keisanB のリポジトリ直下で実行する想定:
    python3 analyze_phase4_prior_sweep.py > phase4_summary.txt 2>&1

読み込む npz (シード別、seed 10〜19):
    新規アーム: npz_logs_phase4_halfcheetah/fixed_prior_halfcheetah_seed{}_prior{0p5|1p0}.npz
    ベースライン (prior_std=2.0、既存ラン):
        npz_logs_fixed_prior_halfcheetah/fixed_prior_halfcheetah_seed{}.npz
各 npz に timesteps / returns / pi_entropies / alpha_logs / kl_values /
beta_logs が入っている前提。無いファイルは警告して読み飛ばす。

出力 (./plots_phase4_halfcheetah/ 以下):
    summary_per_seed.csv      シード別の最終区間平均・AUC・崩壊／保留フラグ
    distribution_per_seed.csv シード別のエントロピー・α・KL・β の区間平均
    fig_curves_by_seed.png    アームごとに10シード全曲線 + 平均
    fig_mean_curves.png       3アームの平均曲線 (mean ± std の帯)
    fig_final_window.png      シード別 最終区間平均の棒グラフ (3アーム)
    fig_distribution_curves.png エントロピー・α・β の全シード曲線 (アームごと)
標準出力にも集計表を出す。

判定の線引き (走らせる前に固定。結果を見てから動かさない):
    最終区間 = 500k〜1M steps の評価点
    崩壊     = 最終区間平均 < 4,000
    判定保留 = 4,000 <= 最終区間平均 < 7,000
    健全     = 最終区間平均 >= 7,000
    主指標   = アームごとの崩壊率 (這い型の本数 / 10)
    平均・IQM は併記のみ (10 シードでは CI が大きく重なる前提)
    IQM      = rliable 方式 (中央50%の重み付き平均)
    CI       = ブートストラップ (10,000回) の百分位法
    AUC      = 評価系列の台形積分 (NumPy 2.x / 1.x 両対応)

この集計は 1M の別枠であり、3M の 10 シード集計には混ぜない。
"""

import os
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEEDS = list(range(10, 20))
TOTAL_STEPS = 1_000_000
FINAL_FROM = 500_000
COLLAPSE_LINE = 4_000.0
HEALTHY_LINE = 7_000.0
OUTDIR = "./plots_phase4_halfcheetah"

ARMS = {
    "prior0.5": "./npz_logs_phase4_halfcheetah/fixed_prior_halfcheetah_seed{}_prior0p5.npz",
    "prior1.0": "./npz_logs_phase4_halfcheetah/fixed_prior_halfcheetah_seed{}_prior1p0.npz",
    "prior2.0": "./npz_logs_fixed_prior_halfcheetah/fixed_prior_halfcheetah_seed{}.npz",
}
ARM_COLORS = {"prior0.5": "#55A868", "prior1.0": "#C44E52", "prior2.0": "#DD8452"}

_trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")


def iqm(x):
    xs = np.sort(np.asarray(x, dtype=float))
    n = len(xs)
    w = []
    for i in range(n):
        lo, hi = i / n, (i + 1) / n
        w.append(max(0.0, min(hi, 0.75) - max(lo, 0.25)))
    w = np.array(w)
    return float((w * xs).sum() / w.sum())


def boot_ci(x, fn, reps=10_000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    vals = [fn(rng.choice(x, size=len(x), replace=True)) for _ in range(reps)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def load_arm(pattern):
    out = {}
    for s in SEEDS:
        path = pattern.format(s)
        if not os.path.exists(path):
            print(f"[warn] not found: {path}")
            continue
        try:
            d = np.load(path)
            ts, rw = np.asarray(d["timesteps"]), np.asarray(d["returns"])
        except Exception as e:  # noqa: BLE001
            print(f"[warn] failed to load {path}: {e}")
            continue
        out[s] = (ts, rw)
    return out


WINDOWS = [
    ("0-100k", 0, 100_000),
    ("100-500k", 100_000, 500_000),
    ("500k-1M", 500_000, 1_000_000),
]
DIST_KEYS = ["pi_entropies", "alpha_logs", "kl_values", "beta_logs"]


def window_slice(n, lo, hi, total_steps=TOTAL_STEPS):
    i0 = int(round(lo / total_steps * n))
    i1 = int(round(hi / total_steps * n))
    return slice(max(0, i0), min(n, i1))


def window_means(arr):
    if arr is None or len(arr) == 0:
        return [float("nan")] * len(WINDOWS)
    return [float(np.nanmean(arr[window_slice(len(arr), lo, hi)]))
            for _, lo, hi in WINDOWS]


def load_series(pattern):
    out = {}
    for s in SEEDS:
        path = pattern.format(s)
        if not os.path.exists(path):
            continue
        try:
            d = np.load(path)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] failed to load {path}: {e}")
            continue
        out[s] = {k: np.asarray(d[k], dtype=float) for k in DIST_KEYS if k in d.files}
    return out


def downsample(arr, blocks=300):
    if arr is None or len(arr) == 0:
        return np.full(blocks, np.nan)
    arr = np.asarray(arr, dtype=float)
    if len(arr) <= blocks:
        x = np.linspace(0, len(arr) - 1, blocks)
        return np.interp(x, np.arange(len(arr)), arr)
    chunks = np.array_split(arr, blocks)
    return np.array([float(np.nanmean(c)) if len(c) else np.nan for c in chunks])


def classify(final_mean):
    if final_mean < COLLAPSE_LINE:
        return "collapsed"
    if final_mean < HEALTHY_LINE:
        return "hold"
    return "healthy"


def seed_stats(ts, rw):
    fw = rw[ts >= FINAL_FROM]
    m500 = ts <= 500_000
    fm = float(fw.mean())
    return dict(
        final_mean=fm,
        final_min=float(fw.min()),
        final_max=float(fw.max()),
        final_std=float(fw.std()),
        auc_500k=float(_trapz(rw[m500], ts[m500])),
        auc_1m=float(_trapz(rw, ts)),
        status=classify(fm),
    )


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    data = {name: load_arm(pat) for name, pat in ARMS.items()}
    stats = {name: {s: seed_stats(*data[name][s]) for s in data[name]}
             for name in ARMS}

    # ---- CSV ----
    csv_path = os.path.join(OUTDIR, "summary_per_seed.csv")
    with open(csv_path, "w") as f:
        f.write("arm,seed,final_mean,final_min,final_max,final_std,"
                "auc_0_500k,auc_0_1m,status\n")
        for name in ARMS:
            for s in sorted(stats[name]):
                st = stats[name][s]
                f.write(f"{name},{s},{st['final_mean']:.2f},{st['final_min']:.2f},"
                        f"{st['final_max']:.2f},{st['final_std']:.2f},"
                        f"{st['auc_500k']:.6e},{st['auc_1m']:.6e},{st['status']}\n")

    # ---- シード別表 (3アーム横並び) ----
    print("\n=== Final-window (500k-1M) per seed, by prior_std arm ===")
    print(f"{'seed':>4} | {'prior0.5':>10} | {'prior1.0':>10} | "
          f"{'prior2.0':>10} | status (0.5/1.0/2.0)")
    common = sorted(set.intersection(*[set(stats[n]) for n in ARMS]))
    for s in common:
        vals = [stats[n][s]["final_mean"] for n in ARMS]
        sts = "/".join(stats[n][s]["status"][:4] for n in ARMS)
        print(f"{s:>4} | {vals[0]:>10.1f} | {vals[1]:>10.1f} | "
              f"{vals[2]:>10.1f} | {sts}")

    # ---- アーム別集計 (主指標は崩壊率) ----
    print("\n=== Aggregates by arm (1M frame only; do NOT mix into 3M) ===")
    for name in ARMS:
        x = np.array([stats[name][s]["final_mean"] for s in sorted(stats[name])])
        ilo, ihi = boot_ci(x, iqm)
        mlo, mhi = boot_ci(x, lambda v: float(np.mean(v)))
        auc500 = np.array([stats[name][s]["auc_500k"] for s in sorted(stats[name])])
        auc1m = np.array([stats[name][s]["auc_1m"] for s in sorted(stats[name])])
        n_col = sum(1 for s in sorted(stats[name])
                    if stats[name][s]["status"] == "collapsed")
        n_hold = sum(1 for s in sorted(stats[name])
                     if stats[name][s]["status"] == "hold")
        print(f"{name}: n={len(x)}")
        print(f"  COLLAPSED = {n_col}/{len(x)} | hold = {n_hold}/{len(x)}  <- primary")
        print(f"  mean   = {x.mean():,.1f} (95%CI {mlo:,.0f} - {mhi:,.0f})")
        print(f"  median = {np.median(x):,.1f}")
        print(f"  IQM    = {iqm(x):,.1f} (95%CI {ilo:,.0f} - {ihi:,.0f})")
        print(f"  healthy-only mean = "
              f"{x[x >= HEALTHY_LINE].mean() if (x >= HEALTHY_LINE).any() else float('nan'):,.1f}")
        print(f"  AUC(0-500k) mean = {auc500.mean():.4e} | "
              f"AUC(0-1M) mean = {auc1m.mean():.4e}")

    # ---- 分布側の集計 ----
    series = {name: load_series(pat) for name, pat in ARMS.items()}
    dist = {}
    for name in ARMS:
        dist[name] = {}
        for s, dd in series[name].items():
            dist[name][s] = {k: window_means(dd.get(k)) for k in DIST_KEYS}

    dist_csv = os.path.join(OUTDIR, "distribution_per_seed.csv")
    win_names = [w[0] for w in WINDOWS]
    with open(dist_csv, "w") as f:
        cols = ["arm", "seed", "status"]
        for key, short in [("pi_entropies", "ent"), ("alpha_logs", "alpha"),
                           ("kl_values", "kl"), ("beta_logs", "beta")]:
            cols += [f"{short}_{w}" for w in win_names]
        f.write(",".join(cols) + "\n")
        for name in ARMS:
            for s in sorted(dist[name]):
                row = [name, str(s), stats[name][s]["status"]]
                for key in DIST_KEYS:
                    row += [f"{v:.4f}" for v in dist[name][s][key]]
                f.write(",".join(row) + "\n")

    print("\n=== Distribution (final window 500k-1M means, by status group) ===")
    for name in ARMS:
        for group in ["collapsed", "healthy", "hold"]:
            seeds_g = [s for s in sorted(dist[name])
                       if stats[name][s]["status"] == group]
            if not seeds_g:
                continue
            ent = np.array([dist[name][s]["pi_entropies"][-1] for s in seeds_g])
            alp = np.array([dist[name][s]["alpha_logs"][-1] for s in seeds_g])
            kl = np.array([dist[name][s]["kl_values"][-1] for s in seeds_g])
            be = np.array([dist[name][s]["beta_logs"][-1] for s in seeds_g])
            print(f"{name} {group:>9} (n={len(seeds_g)}): "
                  f"entropy = {np.nanmean(ent):.2f} ± {np.nanstd(ent):.2f}, "
                  f"alpha = {np.nanmean(alp):.4f} ± {np.nanstd(alp):.4f}, "
                  f"KL = {np.nanmean(kl):.3f} ± {np.nanstd(kl):.3f}, "
                  f"beta = {np.nanmean(be):.4f} ± {np.nanstd(be):.4f}")

    # ---- 崩壊本の H2 チェック (β 生存か) ----
    print("\n=== Collapsed runs: beta-survival (H2) check ===")
    print("H2 if KL(500k-1M) is near the 6.0 target and beta tail is alive (>0.01).")
    any_col = False
    for name in ARMS:
        for s in sorted(dist[name]):
            if stats[name][s]["status"] != "collapsed":
                continue
            any_col = True
            kl = dist[name][s]["kl_values"][-1]
            be = dist[name][s]["beta_logs"][-1]
            verdict = "H2 (beta alive)" if (kl > 5.0 and be > 0.01) else "CHECK (possible H1 / anomaly)"
            print(f"{name} seed {s}: KL(500k-1M) = {kl:.3f}, "
                  f"beta(500k-1M) = {be:.4f} -> {verdict}")
    if not any_col:
        print("(no collapsed runs in any arm)")

    # ---- 図1: アームごとに全シード曲線 + 平均 ----
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
    for ax, name in zip(axes, ARMS):
        series_list = [data[name][s] for s in sorted(data[name])]
        if not series_list:
            continue
        maxlen = max(len(rw) for _, rw in series_list)
        mat = np.full((len(series_list), maxlen), np.nan)
        ts0 = series_list[0][0]
        for i, (_, rw) in enumerate(series_list):
            mat[i, :len(rw)] = rw
        for ts, rw in series_list:
            ax.plot(ts / 1e6, rw, lw=0.7, alpha=0.45, color=ARM_COLORS[name])
        with np.errstate(all="ignore"):
            mean_curve = np.nanmean(mat, axis=0)
        ax.plot(ts0 / 1e6, mean_curve, lw=2.2, color=ARM_COLORS[name], label="mean")
        ax.axhline(COLLAPSE_LINE, color="crimson", ls="--", lw=1.0)
        ax.set_xlabel("Steps (M)")
        ax.set_title(f"ADR {name} (seeds 10-19, 1M)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Eval return")
    fig.suptitle("Phase 4: prior-width sweep, learning curves by seed")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig_curves_by_seed.png"), dpi=200)
    plt.close(fig)

    # ---- 図2: 3アームの平均曲線 ----
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for name in ARMS:
        series_list = [data[name][s] for s in sorted(data[name])]
        if not series_list:
            continue
        maxlen = max(len(rw) for _, rw in series_list)
        mat = np.full((len(series_list), maxlen), np.nan)
        ts0 = series_list[0][0]
        for i, (_, rw) in enumerate(series_list):
            mat[i, :len(rw)] = rw
        with np.errstate(all="ignore"):
            mu = np.nanmean(mat, axis=0)
            sd = np.nanstd(mat, axis=0)
        ax.plot(ts0 / 1e6, mu, lw=2.0, color=ARM_COLORS[name], label=f"ADR {name}")
        ax.fill_between(ts0 / 1e6, mu - sd, mu + sd,
                        color=ARM_COLORS[name], alpha=0.18)
    ax.axhline(COLLAPSE_LINE, color="crimson", ls="--", lw=1.0,
               label="collapse threshold (4,000)")
    ax.set_xlabel("Steps (M)")
    ax.set_ylabel("Eval return (mean ± std over 10 seeds)")
    ax.set_title("Phase 4: prior-width sweep (HalfCheetah-v5, seeds 10-19, 1M)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig_mean_curves.png"), dpi=200)
    plt.close(fig)

    # ---- 図3: シード別 最終区間平均 ----
    fig, ax = plt.subplots(figsize=(10, 4.6))
    xs = np.arange(len(SEEDS))
    wdt = 0.27
    for j, name in enumerate(ARMS):
        vals = [stats[name][s]["final_mean"] if s in stats[name] else np.nan
                for s in SEEDS]
        offs = xs + (j - 1) * wdt
        ax.bar(offs, vals, wdt, label=f"ADR {name}", color=ARM_COLORS[name])
        for x, v in zip(offs, vals):
            if np.isfinite(v):
                ax.annotate(f"{v:,.0f}", (x, v), textcoords="offset points",
                            xytext=(0, 3), ha="center", fontsize=6.5)
    ax.axhline(COLLAPSE_LINE, color="crimson", ls="--", lw=1.2,
               label="collapse threshold (4,000)")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"seed {i}" for i in SEEDS])
    ax.set_ylabel("Final-window mean return (500k-1M)")
    ax.set_title("Phase 4: final-window means by seed and prior width")
    ax.legend(fontsize=8)
    ax.set_ylim(0, 16000)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig_final_window.png"), dpi=200)
    plt.close(fig)

    # ---- 図4: エントロピー・α・β の全シード曲線 ----
    fig, axes = plt.subplots(3, 3, figsize=(14, 9), sharex=True)
    xgrid = np.linspace(0, 1.0, 300)
    for col, name in enumerate(ARMS):
        for row, (key, ylabel) in enumerate(
                [("pi_entropies", "Policy entropy"),
                 ("alpha_logs", "alpha"),
                 ("beta_logs", "beta")]):
            ax = axes[row][col]
            healthy_curves, collapsed_curves, hold_curves = [], [], []
            for s in sorted(series[name]):
                if key not in series[name][s]:
                    continue
                curve = downsample(series[name][s][key])
                st = stats[name][s]["status"]
                c = "crimson" if st == "collapsed" else (
                    "orange" if st == "hold" else ARM_COLORS[name])
                ax.plot(xgrid, curve, lw=0.8, color=c,
                        alpha=0.35 if st == "collapsed" else 0.55)
                (collapsed_curves if st == "collapsed"
                 else hold_curves if st == "hold"
                 else healthy_curves).append(curve)
            for curves, lab, c in [(healthy_curves, "healthy mean", ARM_COLORS[name]),
                                   (hold_curves, "hold mean", "orange"),
                                   (collapsed_curves, "collapsed mean", "crimson")]:
                if curves:
                    ax.plot(xgrid, np.nanmean(np.array(curves), axis=0),
                            lw=2.2, color=c, label=lab)
            if row == 0:
                ax.set_title(f"ADR {name}")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
            if row == 2:
                ax.set_xlabel("Steps (M)")
    fig.suptitle("Phase 4: entropy / alpha / beta trajectories by seed "
                 "(red = collapsed, orange = hold)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "fig_distribution_curves.png"), dpi=200)
    plt.close(fig)

    print(f"\nSaved: {csv_path}, {dist_csv} and 4 figures in {OUTDIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
