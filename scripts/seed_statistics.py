"""Three-seed mean, sample SD, and paired mean gain for the manuscript comparison.

Usage: python scripts/seed_statistics.py [--out summary.csv]
Only seeds 0, 42, and 2026 are included. Missing, duplicate, or unexpected
comparison rows raise an error rather than silently changing the cohort.
"""
import argparse
import csv
import math
import statistics
from pathlib import Path

SEEDS = (0, 42, 2026)
MODELS = ("D-FINE-S", "SGER")
METRICS = ("AP50_95", "AP50", "AP75", "APs", "APm", "APl")


def summarize(path):
    with Path(path).open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] in MODELS]
    indexed = {}
    for row in rows:
        key = (row["model"], int(row["seed"]))
        if key[1] not in SEEDS or key in indexed:
            raise ValueError(f"Unexpected or duplicate comparison row: {key}")
        indexed[key] = row
    expected = {(model, seed) for model in MODELS for seed in SEEDS}
    if set(indexed) != expected:
        raise ValueError(f"Missing comparison rows: {sorted(expected - set(indexed))}")
    result = []
    for metric in METRICS:
        values = {model: [float(indexed[model, seed][metric]) for seed in SEEDS] for model in MODELS}
        if not all(math.isfinite(v) for vv in values.values() for v in vv):
            raise ValueError(f"Nonfinite value for {metric}")
        baseline, sger = (values[m] for m in MODELS)
        result.append(dict(metric=metric, seed_count=len(SEEDS),
                           baseline_mean=statistics.mean(baseline), baseline_sd=statistics.stdev(baseline),
                           sger_mean=statistics.mean(sger), sger_sd=statistics.stdev(sger),
                           gain_pp=statistics.mean(b - a for a, b in zip(baseline, sger))))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="optional CSV of unrounded calculated summaries")
    args = parser.parse_args()
    result = summarize(Path(__file__).resolve().parents[1] / "results/test_metrics.csv")
    print("Seeds: 0, 42, 2026; mean ± sample SD; gains in percentage points")
    for r in result:
        print(f"{r['metric']:8s} D-FINE-S {r['baseline_mean']:.3f} ± {r['baseline_sd']:.3f}  "
              f"SGER {r['sger_mean']:.3f} ± {r['sger_sd']:.3f}  gain {r['gain_pp']:+.3f} pp")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result[0])); writer.writeheader(); writer.writerows(result)


if __name__ == "__main__":
    main()
