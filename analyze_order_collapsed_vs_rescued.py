"""Compare collapsed vs rescued orders on the 14 pre-fixed features.

Orders (warmup 2000, forward-removed pool, sample=104, first 100 updates):
  collapsed: seed8/22/24 normal, seed8 shuffle203
  rescued:   shuffle201/202/203 for seed22/24, shuffle201/202 for seed8
Features are exactly the 14 fixed on 2026-12-23. No new feature is added.
Within each seed the pool and selected multiset are identical across
normal/shuffle, so values are comparable within seed; across seeds only
the direction (collapsed above/below rescued range) is compared.
No training.
"""
import csv
from analyze_order_timing_3conditions import (
    FEATURE_NAMES, batches, collect_pool, features)

OUTCOMES = {
    8: {"normal": "collapsed", 201: "rescued", 202: "rescued", 203: "collapsed"},
    22: {"normal": "collapsed", 201: "rescued", 202: "rescued", 203: "rescued"},
    24: {"normal": "collapsed", 201: "rescued", 202: "rescued", 203: "rescued"},
}

rows = {}
for seed in (8, 22, 24):
    rewards, next_vx = collect_pool(seed)
    rows[(seed, "normal")] = features(batches(104), rewards, next_vx)
    for sh in (201, 202, 203):
        rows[(seed, sh)] = features(batches(104, shuffle_seed=sh), rewards, next_vx)

with open("order_collapsed_vs_rescued.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["seed", "order", "outcome"] + FEATURE_NAMES)
    for (seed, order), feats in rows.items():
        w.writerow([seed, order, OUTCOMES[seed][order]]
                   + [f"{feats[k]:.6f}" for k in FEATURE_NAMES])

print("\nfeature | collapsed orders vs rescued range, per seed")
for k in FEATURE_NAMES:
    parts = []
    for seed in (8, 22, 24):
        rescued = [rows[(seed, sh)][k] for sh in (201, 202, 203)
                   if OUTCOMES[seed][sh] == "rescued"]
        collapsed = [(o, rows[(seed, o)][k]) for o in ("normal", 201, 202, 203)
                     if OUTCOMES[seed][o] == "collapsed"]
        lo, hi = min(rescued), max(rescued)
        desc = ",".join(
            f"{o}={v:.4f}({'above' if v > hi else 'below' if v < lo else 'inside'})"
            for o, v in collapsed)
        parts.append(f"seed{seed} rescued[{lo:.4f},{hi:.4f}] {desc}")
    print(f"{k}: " + " | ".join(parts))
print("\nwrote order_collapsed_vs_rescued.csv")
