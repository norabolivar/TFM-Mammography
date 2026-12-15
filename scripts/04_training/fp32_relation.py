#!/usr/bin/env python3
"""
Relation between the float32 repetitions of the evaluation and the external result.  Thesis: "Results", section "Numerical precision of the evaluation".

PURPOSE
  In the EfficientNet-B3 runs some batches of predict() gave non-finite outputs in float16 and were computed again in float32 (run_info.json, field
  fp32_fallback_batches).  This script counts the repeated batches per condition and asks whether, among the networks of one condition (same source dataset
  and arm, different seeds), the number of repeated batches is related to the external AUC-ROC.
METHOD
  Spearman rank correlation between fp32_fallback_batches and the external AUC-ROC, computed separately for each (source dataset, arm) over its seeds.
  Ties get the average rank.  The two-sided p-value is exact: the ranks of one variable are permuted in all n! ways (n <= 9) or in 200,000 random ways (n > 9,
  seed 0) and the p-value is the share of permutations whose |rho| is at least as large as the observed one.  If one of the two variables is constant
  (for example, no repeated batch in any seed) the correlation is not defined and it is reported as such.
INPUTS
  --runs-dir  folder written by run_grid.py (one subfolder per run, with metrics.json and run_info.json)
  --out       report folder (default: the runs folder)
OUTPUTS (in --out)
  fp32_relation_report.txt, fp32_relation_results.csv
USAGE
  python scripts/04_training/fp32_relation.py --runs-dir results/04_training/b3/runs_main --out results/04_training/b3/fp32
"""
import argparse, itertools, json, math, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--runs-dir", required=True); ap.add_argument("--out", default=None)
args = ap.parse_args()
out = Path(args.out) if args.out else Path(args.runs_dir); out.mkdir(parents=True, exist_ok=True)
log = open(out / "fp32_relation_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
P("# command: " + " ".join(sys.argv)); P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)

rows = []
for d in sorted(Path(args.runs_dir).iterdir()):
    mj, ij = d / "metrics.json", d / "run_info.json"
    if not (d.is_dir() and mj.exists() and ij.exists()): continue
    m, info = json.load(open(mj)), json.load(open(ij)); a = info["args"]
    if a.get("permute_labels"): continue
    rows.append(dict(run=d.name, source=a["source_dataset"], arm=a["arm"], seed=a["seed"], arch=info.get("arch", "not recorded"),
                     fp32_batches=info.get("fp32_fallback_batches", np.nan), external_auc=m["external"]["auc"] if "external" in m else np.nan))
R = pd.DataFrame(rows)
if R.empty: P("no finished runs found in", args.runs_dir); sys.exit(0)
P("\nruns read: %d; architectures: %s" % (len(R), ", ".join(sorted(set(R.arch.astype(str))))))
if R.fp32_batches.isna().any(): P("WARNING: %d runs have no fp32_fallback_batches field (written by train.py with the fallback); they are excluded." % R.fp32_batches.isna().sum())
R = R.dropna(subset=["fp32_batches", "external_auc"])

def spearman(x, y):
    rx, ry = pd.Series(x).rank(method="average").to_numpy(), pd.Series(y).rank(method="average").to_numpy()
    if rx.std() == 0 or ry.std() == 0: return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])
def perm_p(x, y):
    rho = spearman(x, y)
    if np.isnan(rho): return np.nan, np.nan, "not defined"
    n = len(x)
    if n <= 9: perms = itertools.permutations(range(n)); kind = "exact, %d permutations" % math.factorial(n)
    else:
        rng = np.random.default_rng(0); perms = (rng.permutation(n) for _ in range(200000)); kind = "200,000 random permutations"
    y = np.asarray(y, float); cnt = tot = 0
    for p in perms:
        r = spearman(x, y[list(p)]); tot += 1
        if abs(r) >= abs(rho) - 1e-12: cnt += 1
    return rho, cnt / tot, kind

res = []
P("\nOne row per condition (source dataset, arm); n = number of seeds")
for (src, arm), g in R.groupby(["source", "arm"]):
    g = g.sort_values("seed"); rho, p, kind = perm_p(g.fp32_batches.to_numpy(), g.external_auc.to_numpy())
    res.append(dict(source=src, arm=arm, n=len(g), networks_with_repeats=int((g.fp32_batches > 0).sum()), repeated_batches_total=int(g.fp32_batches.sum()),
                    min_batches=int(g.fp32_batches.min()), max_batches=int(g.fp32_batches.max()), ties_in_batches=int(len(g) - g.fp32_batches.nunique()),
                    spearman_rho=rho, p_two_sided=p, p_method=kind))
    P("\n%s, arm %s (n = %d)" % (src, arm, len(g))); P(g[["run", "seed", "fp32_batches", "external_auc"]].round(4).to_string(index=False))
    P("  networks with at least one repeated batch: %d of %d; repeated batches in total: %d" % (res[-1]["networks_with_repeats"], len(g), res[-1]["repeated_batches_total"]))
    P("  Spearman rho = %s, two-sided p = %s (%s)" % ("%.3f" % rho if not np.isnan(rho) else "not defined", "%.3f" % p if not np.isnan(p) else "-", kind))
    if res[-1]["ties_in_batches"]: P("  note: %d tied values in the number of repeated batches (average ranks)" % res[-1]["ties_in_batches"])
pd.DataFrame(res).to_csv(out / "fp32_relation_results.csv", index=False)
P("\nreading: rho is +1 if the networks with more repeated batches always have the higher external AUC-ROC, -1 if the lower, and about 0 if the two orders are unrelated.")
P("With n = 8 only large correlations can be told from zero (|rho| of about 0.74 or more at p < 0.05).")