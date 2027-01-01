"""Missed test objects at a score threshold of 0.25 from results/paired_localization.csv.

An object is matched if a prediction of the same class reaches an IoU of 0.50 in one-to-one matching.
"""
from pathlib import Path

import pandas as pd

d = pd.read_csv(Path(__file__).resolve().parents[1] / "results/paired_localization.csv")
d = d[d.threshold == 0.25]
drone = d.category == "Drone"
small = d.scale == "small"
for name, q in (("all objects", d), ("small objects", d[small]), ("drones", d[drone]), ("small drones", d[drone & small])):
    miss = 100 - 100 * q.groupby("seed")[["native_match", "sger_match"]].mean()
    n, s = miss.mean()
    only = q.groupby("seed").apply(lambda x: (int(((x.sger_match == 1) & (x.native_match == 0)).sum()), int(((x.native_match == 1) & (x.sger_match == 0)).sum())), include_groups=False)
    print(f"{name:14s} missed: D-FINE-S {n:.1f}%  SGER {s:.1f}%  ({100 * (s - n) / n:+.0f}%)   matched only by (SGER, D-FINE-S) per seed: {only.to_dict()}")
