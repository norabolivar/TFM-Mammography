#!/usr/bin/env python3
"""
How much of the label can age and breast density predict?  TOMPEI-CMMD, CMMD1 main cohort.  Thesis: "Acquisition and demographic signatures".

PURPOSE
  In CMMD1 benign breasts are younger than malignant ones, so a model can predict part of the label from image features that reflect age
  (parenchymal pattern, density) without learning the lesion.  This script gives the reference AUC that any CMMD1 result has to be read
  against, and the counts per age band that decide which age strata are large enough to analyse.

INPUTS
  --manifest   tompei_manifest.csv (build_tompei_manifest.py); needs use, breast, pid, label, age_f, density_cat, split
  --seed, --boot   random seed (default 42) and bootstrap repetitions (default 500)
OUTPUTS (next to the manifest, or in --out)
  age_density_report.txt   everything printed

METHOD
  One row per breast (the main cohort, 698 breasts). Logistic regression on age, density, or both; patient-level 5-fold cross-validation
  (StratifiedGroupKFold); 95% interval from a bootstrap over patients.
HOW TO READ IT
  An age-only AUC well above 0.5 means age is a confounder: report it next to the CNN results, and show age-stratified results and the
  correlation of the CNN score with age.  Age is a clinical risk factor (not an artefact), so it is reported and not removed.
USAGE
  python check_age_density_baseline.py --manifest <tompei_manifest.csv>
"""
import argparse, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--out", default=None)
ap.add_argument("--seed", type=int, default=42); ap.add_argument("--boot", type=int, default=500)
args = ap.parse_args()
out = Path(args.out) if args.out else Path(args.manifest).parent; out.mkdir(exist_ok=True, parents=True)
log = open(out / "age_density_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
def H(t): P("\n" + "=" * 72 + "\n" + t + "\n" + "=" * 72)
P("# command: " + " ".join(sys.argv))
P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)

m = pd.read_csv(args.manifest)
# One row per breast of the main cohort: both views of a breast share its label and its age, so images would count a breast twice.
b = m[m["use"]].drop_duplicates("breast").dropna(subset=["age_f", "density_cat"]).reset_index(drop=True)
b["label_name"] = np.where(b.label == 1, "malignant", "benign")
P(f"breasts in the main cohort: {len(b)} | benign {int((b.label == 0).sum())} | malignant {int((b.label == 1).sum())} | patients {b.pid.nunique()}")

H("1. Age and density by class")
P(b.groupby("label_name").age_f.describe().round(1).to_string())
P("density categories (1 fatty ... 4 extremely dense) by class:"); P(pd.crosstab(b.density_cat, b.label_name).to_string())

H("2. Cross-validated AUC from age and density")
sets = {"age": ["age_f"], "density": ["density_cat"], "age+density": ["age_f", "density_cat"]}
rng = np.random.RandomState(args.seed)
for name, cols in sets.items():
    oof = np.zeros(len(b))                         # out-of-fold predictions (a patient is never in the training part of its own fold)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=args.seed).split(b, b.label, b.pid):
        oof[te] = LogisticRegression(max_iter=1000).fit(b.loc[tr, cols], b.label[tr]).predict_proba(b.loc[te, cols])[:, 1]
    ids = b.pid.unique(); ix = {i: np.where(b.pid == i)[0] for i in ids}; bs = []
    for _ in range(args.boot):                     # bootstrap over patients
        s = np.concatenate([ix[i] for i in rng.choice(ids, len(ids))])
        if b.label[s].nunique() == 2: bs.append(roc_auc_score(b.label[s], oof[s]))
    P(f"{name:12s} CV AUC {roc_auc_score(b.label, oof):.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")

H("3. Counts per age band (decides which strata are large enough: about 10 cases of each class)")
b["band"] = pd.cut(b.age_f, [0, 39, 49, 59, 120], labels=["<40", "40-49", "50-59", "60+"])
P("whole main cohort:"); P(pd.crosstab(b.band, b.label_name).to_string())
if "split" in b: P("\nby partition:"); P(pd.crosstab([b.split, b.band], b.label_name).to_string())
P("\nreport:", out / "age_density_report.txt")
