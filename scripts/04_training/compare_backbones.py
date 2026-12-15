"""Compare two backbones on the same main experiment (thesis: Results, backbone check).

Reads the runs_table.csv that summarise_runs.py wrote for each backbone (primary protocol, main runs) and compares them.

  1. For every source dataset and arm: mean +- SD of each metric for both backbones, the difference (b - a) and an exact two-sided permutation test
     (every split of the pooled seeds into two groups of the original sizes; Monte Carlo if there are more than 200,000 splits).
  2. The effect of the harmonisation (arm B - arm A, paired by seed) in each backbone, and the difference of that effect between the backbones
     (same permutation test on the paired differences).

The seeds are independent trainings, so the comparison between backbones is unpaired.  Differences below 0.03 are not used to rank models (thesis rule),
and the training is not exactly repeatable (a run differs by up to 0.05 from its repetition): read the sizes of the differences before the p-values.

Usage:
  python compare_backbones.py --table-a results/04_training/summary_8seeds/runs_table.csv --label-a B0 --table-b results/04_training/summary_b3/runs_table.csv --label-b B3 --out results/04_training/backbones
Writes backbone_report.txt and backbone_results.csv.
"""
import argparse, itertools, platform, sys, datetime
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--table-a", required=True); ap.add_argument("--label-a", default="B0"); ap.add_argument("--table-b", required=True); ap.add_argument("--label-b", default="B3")
ap.add_argument("--out", default="results/04_training/backbones"); ap.add_argument("--n-mc", type=int, default=100000)
args = ap.parse_args()
METRICS = ["val_auc", "internal_auc", "external_auc", "drop", "internal_sens90", "external_sens90", "external_ece", "finetune_gain", "train_minutes", "peak_gpu_gb"]
ARM_METRICS = ["internal_auc", "external_auc", "drop"]
rng = np.random.RandomState(0)

def perm_p(x, y):
    """Exact (or Monte Carlo) two-sided permutation p-value of the difference of means."""
    x, y = np.asarray(x, float), np.asarray(y, float); n, m = len(x), len(y); pool = np.concatenate([x, y]); obs = abs(y.mean() - x.mean())
    from math import comb
    if comb(n + m, n) <= 200000:
        idx = np.array(list(itertools.combinations(range(n + m), n))); stat = []
        for ix in idx:
            mask = np.zeros(n + m, bool); mask[list(ix)] = True; stat.append(abs(pool[~mask].mean() - pool[mask].mean()))
        stat = np.array(stat)
    else:
        stat = np.array([(lambda p: abs(p[n:].mean() - p[:n].mean()))(rng.permutation(pool)) for _ in range(args.n_mc)])
    return float(np.mean(stat >= obs - 1e-12))

def load(path):
    d = pd.read_csv(path); d = d[d["permuted"] == False] if "permuted" in d else d
    return d

A, B = load(args.table_a), load(args.table_b); rows = []; out = []
P = lambda s="": out.append(s)
P(f"# command: {' '.join(sys.argv)}"); P(f"# run at {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__}")
P(f"{args.label_a}: {len(A)} runs from {args.table_a}"); P(f"{args.label_b}: {len(B)} runs from {args.table_b}\n")
P("=" * 100); P(f"1. {args.label_b} against {args.label_a}, by source dataset and arm (mean +- SD over seeds; difference = {args.label_b} - {args.label_a}; exact permutation p)"); P("=" * 100)
for (source, arm), ga in A.groupby(["source", "arm"]):
    gb = B[(B.source == source) & (B.arm == arm)]
    if gb.empty: continue
    P(f"\nmodels trained on {source}, arm {arm}: {len(ga)} seeds of {args.label_a}, {len(gb)} seeds of {args.label_b}")
    P(f"  {'metric':18s} {args.label_a:>16s} {args.label_b:>16s} {'difference':>11s} {'p':>8s}")
    for m in METRICS:
        if m not in ga or m not in gb or ga[m].isna().all() or gb[m].isna().all(): continue
        x, y = ga[m].values, gb[m].values; p = perm_p(x, y)
        P(f"  {m:18s} {x.mean():8.3f} +- {x.std(ddof=1):.3f} {y.mean():8.3f} +- {y.std(ddof=1):.3f} {y.mean() - x.mean():+11.3f} {p:8.4f}")
        rows.append(dict(table="backbone", source=source, arm=arm, metric=m, mean_a=x.mean(), sd_a=x.std(ddof=1), mean_b=y.mean(), sd_b=y.std(ddof=1), diff=y.mean() - x.mean(), p=p))
P(); P("=" * 100); P(f"2. Effect of the harmonisation (arm B - arm A, same seed) in each backbone, and its difference between backbones"); P("=" * 100)
def arm_effect(D, source, m):
    a = D[(D.source == source) & (D.arm == "A")].set_index("seed")[m]; b = D[(D.source == source) & (D.arm == "B")].set_index("seed")[m]
    s = sorted(set(a.index) & set(b.index)); return (b.loc[s] - a.loc[s]).values
for source in sorted(set(A.source) & set(B.source)):
    P(f"\nmodels trained on {source}")
    P(f"  {'measure':14s} {args.label_a + ' (B - A)':>18s} {args.label_b + ' (B - A)':>18s} {'difference':>11s} {'p':>8s}")
    for m in ARM_METRICS:
        x, y = arm_effect(A, source, m), arm_effect(B, source, m)
        if len(x) < 2 or len(y) < 2: continue
        p = perm_p(x, y)
        P(f"  {m:14s} {x.mean():+10.3f} (n={len(x)}) {y.mean():+10.3f} (n={len(y)}) {y.mean() - x.mean():+11.3f} {p:8.4f}")
        rows.append(dict(table="arm_effect", source=source, arm="B-A", metric=m, mean_a=x.mean(), sd_a=x.std(ddof=1), mean_b=y.mean(), sd_b=y.std(ddof=1), diff=y.mean() - x.mean(), p=p))
P(); P("A negative arm effect on the drop means that the harmonisation lowers the drop; the test of section 1 covers the architecture, the test of section 2 asks whether the harmonisation behaves differently in the two backbones.")
Path(args.out).mkdir(parents=True, exist_ok=True); (Path(args.out) / "backbone_report.txt").write_text("\n".join(out) + "\n", encoding="utf-8"); pd.DataFrame(rows).to_csv(Path(args.out) / "backbone_results.csv", index=False)
print("\n".join(out)); print("\nreport:", Path(args.out) / "backbone_report.txt")