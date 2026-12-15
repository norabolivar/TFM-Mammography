#!/usr/bin/env python3
"""
Score the blinded orientation review.  Thesis: "Orientation".

PURPOSE
  Compares the reviewer's answers (chest wall left / right / unclear) with the pixel-based estimate used in arm B, with the CSV/header side and with the
  stage 2 detector.  The sample was stratified by type of disagreement, so besides the accuracy inside each type the script gives a population
  estimate: sum over types of (population share x accuracy), with a conservative 95% lower bound (Clopper-Pearson per type).  Rule of the protocol: the pixel-based estimate is
  accepted for arm B if its accuracy is at least 98%; otherwise the rule changes only through a documented amendment.
INPUTS
  --answers   answers.csv downloaded from review.html (code, answer in L/R/U)
  --key       blind_key/key.csv      --strata   blind_key/strata.csv
OUTPUTS (in --out, default: the folder of the answers file)
  blind_review_scores.txt   everything printed
USAGE
  python scripts/03_processing/score_blind_review.py --answers results/03_processing/review/blind/answers.csv --key results/03_processing/review/blind_key/key.csv --strata results/03_processing/review/blind_key/strata.csv
"""
import argparse, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import beta

ap = argparse.ArgumentParser()
ap.add_argument("--answers", required=True); ap.add_argument("--key", required=True); ap.add_argument("--strata", required=True); ap.add_argument("--out", default=None)
args = ap.parse_args()
out = Path(args.out) if args.out else Path(args.answers).parent
log = open(out / "blind_review_scores.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
P("# command: " + " ".join(sys.argv))
P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)

a = pd.read_csv(args.answers).fillna(""); k = pd.read_csv(args.key); st = pd.read_csv(args.strata)
d = k.merge(a[["code", "answer"]], on="code", how="left"); d["answer"] = d.answer.fillna("").astype(str).str.upper().str.strip()
P(f"images in the key: {len(d)} | answered: {int((d.answer != '').sum())} | unanswered: {int((d.answer == '').sum())} | unclear: {int((d.answer == 'U').sum())}")
r = d[d.answer.isin(["L", "R"])].copy()
for name, col in (("final pixel estimate", "chest_final"), ("CSV / header side", "side"), ("stage 2 detector", "chest_stage2")): r[name] = r[col] == r.answer

def wilson(c, n, z=1.96):
    if n == 0: return (float("nan"), float("nan"))
    p = c / n; den = 1 + z * z / n; mid = (p + z * z / (2 * n)) / den; half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, mid - half), min(1.0, mid + half))

P("\naccuracy inside each type (sample), Wilson 95% interval:")
rows = []
for (ds, t), g in r.groupby(["dataset", "type"]):
    row = dict(dataset=ds, type=t, reviewed=len(g))
    for name in ("final pixel estimate", "CSV / header side", "stage 2 detector"):
        c = int(g[name].sum()); lo, hi = wilson(c, len(g)); row[name] = "%d/%d = %.1f%% [%.1f, %.1f]" % (c, len(g), 100 * c / len(g), 100 * lo, 100 * hi)
    rows.append(row)
P(pd.DataFrame(rows).to_string(index=False))

P("\npopulation estimate per dataset (types weighted by their population size):")
P("  point estimate = sum over types of (population share x accuracy in the sample).")
P("  lower bound = 1 - sum over types of (population share x one-sided 95% Clopper-Pearson upper bound of the error rate of the type); a type that was")
P("  reviewed in full has no sampling error. The bound is conservative: it adds the bounds of the types, and with no errors it is about 3 / (sample size).")
def upper_err(x, n, N):
    """One-sided 95% upper bound of the error rate of a type: exact if every image of the type was reviewed."""
    if n >= N: return x / N
    return 1.0 if x >= n else float(beta.ppf(0.95, x + 1, n - x))
for ds, g in r.groupby("dataset"):
    s_ = st[st.dataset == ds].set_index("type"); N = s_.N_population.sum(); res = {}
    for name in ("final pixel estimate", "CSV / header side", "stage 2 detector"):
        est, ub = 0.0, 0.0
        for t, gg in g.groupby("type"):
            w = s_.loc[t, "N_population"] / N; x = int((~gg[name]).sum()); est += w * (1 - x / len(gg)); ub += w * upper_err(x, len(gg), s_.loc[t, "N_population"])
        res[name] = est; P("  %-7s %-22s point %.1f%% | lower bound %.1f%%" % (ds, name, 100 * est, 100 * (1 - ub)))
    P("  -> %s: the pixel-based estimate %s the 98%% rule on the point estimate (%.1f%%)" % (ds, "meets" if res["final pixel estimate"] >= 0.98 else "does NOT meet", 100 * res["final pixel estimate"]))
P("\nimages where the final pixel estimate disagrees with the reviewer (look at them):")
P(r[~r["final pixel estimate"]][["code", "dataset", "id", "type", "answer", "chest_final", "side", "chest_stage2"]].to_string(index=False) or "none")
P("\nreport:", out / "blind_review_scores.txt")