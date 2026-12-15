#!/usr/bin/env python3
"""
Do image dimensions predict the label?  CBIS-DDSM only.  Thesis: "Acquisition and demographic signatures".

PURPOSE
  A model should learn the lesion, not the film format. This script measures how much of the label can be predicted from the image
  size alone: (1) a decomposition (which dimension carries the signal, how the malignant and BWC-only shares vary with size), and
  (2) cross-validated models on width, height and aspect ratio, alone and with view and side.

INPUTS
  --manifest        manifest.csv of audit_cbis_full.py run with --dicom-root (needs rows, cols, mal, patient, split, view, side, bwc_all)
  --drop-bwc-only   drop the images whose only lesions are benign-without-callback; shows how much of the signal is the BWC rule
  --boot, --seed    bootstrap repetitions (default 500) and random seed (default 42)

OUTPUTS (next to the manifest, or in --out)
  size_features_report[_nobwc].txt   everything printed
  size_features[_nobwc].csv          the table of AUCs

METHOD
  Patient-level 5-fold cross-validation on train_clean + val_clean (StratifiedGroupKFold, so images of a patient never cross folds);
  then fit on those and evaluate on test_official. Logistic regression (monotonic in size) and gradient boosting (can pick up
  format groups). 95% intervals come from a bootstrap over PATIENTS.
HOW TO READ IT
  Target: AUC near 0.5. Judge the cross-validated interval first (more images); with 8 AUCs one test interval can brush 0.5 by chance.
  An interval clearly above 0.5 means size is a residual shortcut.  Compare the two runs (with and without --drop-bwc-only).
USAGE
  python check_size_features.py --manifest <manifest.csv>
  python check_size_features.py --manifest <manifest.csv> --drop-bwc-only
"""
import argparse, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--out", default=None)
ap.add_argument("--seed", type=int, default=42); ap.add_argument("--boot", type=int, default=500)
ap.add_argument("--drop-bwc-only", action="store_true")
args = ap.parse_args()
out = Path(args.out) if args.out else Path(args.manifest).parent; out.mkdir(exist_ok=True, parents=True)
tag = "_nobwc" if args.drop_bwc_only else ""
log = open(out / f"size_features_report{tag}.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
def H(t): P("\n" + "=" * 72 + "\n" + t + "\n" + "=" * 72)
P("# command: " + " ".join(sys.argv))
P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)

m = pd.read_csv(args.manifest)
if "rows" not in m or "cols" not in m: sys.exit("manifest has no rows/cols: rerun audit_cbis_full.py with --dicom-root")
if args.drop_bwc_only:
    n0 = len(m); m = m[m.bwc_all.astype(int) == 0].copy()
    P(f"dropped {n0 - len(m)} BWC-only images ({n0} -> {len(m)}); malignant fraction now {m.mal.mean():.3f}")
m["aspect"] = m.cols / m.rows                                    # width / height: the format of the film or crop
m["view_mlo"] = (m.view == "MLO").astype(int); m["side_right"] = (m.side == "RIGHT").astype(int)

# ---------------------------------------------------------------- 1 decomposition
H("1. Which dimension carries the signal")
# Single-feature AUC. An AUC below 0.5 only means the relation runs the other way (larger = benign); the strength is max(AUC, 1 - AUC).
for c in ["rows", "cols", "aspect"]:
    a = roc_auc_score(m.mal, m[c]); P(f"{c}: AUC {a:.3f} ({'larger = malignant' if a >= .5 else 'larger = benign'})")
P("distinct heights:", m.rows.nunique(), "| most common:", m.rows.value_counts().head(5).to_dict())
# Quintiles of width and height: malignant share and (if present) the share of BWC-only images. A large change of the BWC-only share
# across sizes means image format is a proxy for the contributing site and for the BWC label.
m["cols_q"] = pd.qcut(m.cols, 5, duplicates="drop"); m["rows_q"] = pd.qcut(m.rows, 5, duplicates="drop")
agg = dict(n=("mal", "size"), malignant=("mal", "mean"))
if "bwc_all" in m: agg["bwc_only"] = ("bwc_all", "mean")
for q in ("cols_q", "rows_q"):
    P(f"\nby quintile of {q[:-2]}:"); P(m.groupby(q, observed=True).agg(**agg).round(3).to_string())

# ---------------------------------------------------------------- 2 models
H("2. Cross-validated prediction from size")
sets = {"size": ["rows", "cols", "aspect"], "size+view+side": ["rows", "cols", "aspect", "view_mlo", "side_right"]}
dev = m[m.split.isin(["train_clean", "val_clean"])].reset_index(drop=True)
test = m[m.split == "test_official"].reset_index(drop=True)
P(f"development images {len(dev)} ({dev.patient.nunique()} patients) | test images {len(test)} ({test.patient.nunique()} patients)")
models = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
          "boosting": lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=100, random_state=args.seed)}

def boot_ci(y, p, g, seed=0):
    """95% interval of the AUC from a bootstrap over patients (all images of a patient are resampled together)."""
    r = np.random.RandomState(seed); ids = np.unique(g); ix = {i: np.where(g == i)[0] for i in ids}; o = []
    for _ in range(args.boot):
        s = np.concatenate([ix[i] for i in r.choice(ids, len(ids))])
        if len(np.unique(y[s])) == 2: o.append(roc_auc_score(y[s], p[s]))
    return np.percentile(o, [2.5, 97.5])

rows = []
for sn, cols in sets.items():
    for mn, mk in models.items():
        oof = np.zeros(len(dev))                                  # out-of-fold predictions: every image is predicted by a model that never saw its patient
        for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=args.seed).split(dev, dev.mal, dev.patient):
            oof[b] = mk().fit(dev.loc[a, cols], dev.mal[a]).predict_proba(dev.loc[b, cols])[:, 1]
        lo, hi = boot_ci(dev.mal.values, oof, dev.patient.values)
        pt = mk().fit(dev[cols], dev.mal).predict_proba(test[cols])[:, 1]    # then fit on all development images and evaluate on the official test set
        tlo, thi = boot_ci(test.mal.values, pt, test.patient.values)
        rows.append(dict(features=sn, model=mn, cv_auc=roc_auc_score(dev.mal, oof), cv_lo=lo, cv_hi=hi,
                         test_auc=roc_auc_score(test.mal, pt), test_lo=tlo, test_hi=thi))
        P(f"{sn:15s} {mn:9s} CV AUC {rows[-1]['cv_auc']:.3f} [{lo:.3f}, {hi:.3f}] | test AUC {rows[-1]['test_auc']:.3f} [{tlo:.3f}, {thi:.3f}]")
pd.DataFrame(rows).to_csv(out / f"size_features{tag}.csv", index=False)
P("\nreport:", out / f"size_features_report{tag}.txt")
