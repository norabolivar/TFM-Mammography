"""Fine-tuning on a little target data (thesis: Results, "Fine-tuning on a little target data").

Reads the runs_table.csv that summarise_runs.py wrote and reports, for every source dataset and arm, the AUC-ROC on the 90% of the target patients that were not used
to fine-tune, before (zero-shot) and after fine-tuning, the change (mean over seeds, 95% t interval, exact two-sided sign-flip p-value, seeds with a gain) and the
difference of the change between arm B and arm A (paired by seed).  The sign-flip test compares the observed mean with the means obtained by giving each seed
difference a random sign: with n seeds the smallest possible p-value is 2 / 2^n (0.0078 with eight seeds).

Usage:
  python finetune_analysis.py --runs-table results/04_training/summary_8seeds/runs_table.csv --label B0 --out results/04_training/finetune_b0
Writes finetune_report.txt and finetune_results.csv.
"""
import argparse, platform, sys, datetime
from itertools import product
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ap = argparse.ArgumentParser(); ap.add_argument("--runs-table", required=True); ap.add_argument("--label", default=""); ap.add_argument("--out", default="results/04_training/finetune")
args = ap.parse_args()

def flip(d):
    d = np.asarray(d, float); n = len(d)
    if n < 2: return float(d.mean()), float("nan"), float("nan"), float("nan")
    signs = np.array(list(product([-1, 1], repeat=n))); p = float(np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12))
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half), p

M = pd.read_csv(args.runs_table)
if "permuted" in M: M = M[M["permuted"] == False]
M = M.dropna(subset=["rest_zero_shot_auc", "rest_finetuned_auc"]); out, rows = [], []; P = lambda s="": out.append(s)
P(f"# command: {' '.join(sys.argv)}"); P(f"# run at {datetime.datetime.now():%Y-%m-%d %H:%M:%S} | python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__}")
P(f"{len(M)} runs with a fine-tuning result {('(' + args.label + ')') if args.label else ''}\n")
P("=" * 100); P("1. Change in AUC-ROC on the other 90% of the target patients (after fine-tuning minus before)"); P("=" * 100)
P(f"  {'source':8s} {'arm':3s} {'seeds':>5s} {'before':>7s} {'after':>7s} {'change':>8s} {'95% t interval':>18s} {'exact p':>8s} {'seeds with a gain':>18s}")
for (source, arm), g in M.groupby(["source", "arm"]):
    d = (g.rest_finetuned_auc - g.rest_zero_shot_auc).values; m, lo, hi, p = flip(d)
    P(f"  {source:8s} {arm:3s} {len(g):5d} {g.rest_zero_shot_auc.mean():7.3f} {g.rest_finetuned_auc.mean():7.3f} {m:+8.3f} [{lo:+.3f}, {hi:+.3f}] {p:8.4f} {int((d > 0).sum()):>10d} of {len(d)}")
    rows.append(dict(table="change", source=source, arm=arm, seeds=len(g), before=g.rest_zero_shot_auc.mean(), after=g.rest_finetuned_auc.mean(), change=m, lo=lo, hi=hi, p=p, seeds_with_gain=int((d > 0).sum())))
P(); P("=" * 100); P("2. Difference of the change between arm B and arm A (same seed)"); P("=" * 100)
P(f"  {'source':8s} {'B - A':>8s} {'95% t interval':>18s} {'exact p':>8s}")
for source, g in M.groupby("source"):
    a = g[g.arm == "A"].set_index("seed"); b = g[g.arm == "B"].set_index("seed"); s = sorted(set(a.index) & set(b.index))
    if len(s) < 2: continue
    d = ((b.loc[s].rest_finetuned_auc - b.loc[s].rest_zero_shot_auc) - (a.loc[s].rest_finetuned_auc - a.loc[s].rest_zero_shot_auc)).values; m, lo, hi, p = flip(d)
    P(f"  {source:8s} {m:+8.3f} [{lo:+.3f}, {hi:+.3f}] {p:8.4f}")
    rows.append(dict(table="B_minus_A", source=source, arm="B-A", seeds=len(s), change=m, lo=lo, hi=hi, p=p))
Path(args.out).mkdir(parents=True, exist_ok=True); (Path(args.out) / "finetune_report.txt").write_text("\n".join(out) + "\n", encoding="utf-8"); pd.DataFrame(rows).to_csv(Path(args.out) / "finetune_results.csv", index=False)
print("\n".join(out)); print("\nreport:", Path(args.out) / "finetune_report.txt")
