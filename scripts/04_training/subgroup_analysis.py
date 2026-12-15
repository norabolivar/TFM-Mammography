#!/usr/bin/env python3
"""
Descriptive subgroup analysis of the trained models.  Thesis: "Results", fairness and subgroup reporting (Section on ethics, commitment 2).

PURPOSE
  AUC-ROC of every run inside subgroups of the images, from the saved predictions (predictions_internal_test.csv and predictions_external.csv),
  so that no model has to be run again.  The subgroups are defined by the variables each dataset records:
    CBIS-DDSM : breast density (1 fatty ... 4 extremely dense), lesion type (mass, calcification, both) and subtlety (lowest rating of the
                abnormalities of the image: 1-2 subtle, 3, 4-5 obvious)
    CMMD1     : age band (<40, 40-49, >=50; 60 and over has only 6 benign breasts, so it is merged), finding type (from the polygon labels of the
                breast: mass = mass / fibroadenoma / lipoma, calcification, both, other = distortion / focal asymmetry) and breast density
  Neither dataset records race or ethnicity, so no claim about race can be made (Section on ethics).
  The analysis is DESCRIPTIVE: the groups are small.  A group with fewer than --min-per-class images of either class gets no AUC-ROC.
INPUTS
  --runs-dir               folder(s) written by run_grid.py (primary protocol; permuted-label controls and BWC runs are skipped by default)
  --cbis-manifest          manifests/cbis/manifest.csv (frozen; columns img, density)
  --cbis-abnormalities     abnormalities.csv written by audit_cbis_full.py (columns img, kind, subtlety); default manifests/cbis/abnormalities.csv
  --tompei-manifest        manifests/tompei/tompei_manifest.csv (frozen; columns image_id, breast, age_f, density_cat, lesion_types)
  --out                    report folder        --min-per-class  (default 10)        --n-boot  (default 300)        --seed
OUTPUTS (in --out)
  subgroup_results.csv     one row per run, set, variable and group (AUC-ROC with a patient-level bootstrap interval)
  subgroup_report.txt      per source dataset and set: mean AUC-ROC over seeds [min-max over seeds] and the typical half-width of the sampling interval, arm A against arm B
READING NOTES
  mean [min-max] over seeds shows the training randomness; "+-" is the mean half-width of the patient-level bootstrap interval of one run and shows the
  sampling uncertainty of the group.  Differences between groups smaller than +- are not evidence of a difference.
USAGE
  python scripts/04_training/subgroup_analysis.py --runs-dir results/04_training/runs_576 --cbis-manifest manifests/cbis/manifest.csv --cbis-abnormalities results/01_audit/cbis/abnormalities.csv --tompei-manifest manifests/tompei/tompei_manifest.csv --out results/04_training/subgroups
"""
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import tfm_eval as ev

ap = argparse.ArgumentParser()
ap.add_argument("--runs-dir", nargs="+", required=True); ap.add_argument("--cbis-manifest", required=True); ap.add_argument("--cbis-abnormalities", default="manifests/cbis/abnormalities.csv")
ap.add_argument("--tompei-manifest", required=True); ap.add_argument("--out", default="results/04_training/subgroups")
ap.add_argument("--min-per-class", type=int, default=10); ap.add_argument("--n-boot", type=int, default=300); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--include-bwc-runs", action="store_true", help="also read runs made with --include-bwc (they are skipped by default)")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
log = open(out / "subgroup_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
P("# command: " + " ".join(sys.argv)); P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)

# ---------------------------------------------------------------- subgroup variables, one row per image
DENS = {1: "1 fatty", 2: "2 scattered", 3: "3 heterogeneous", 4: "4 extremely dense"}
if not Path(args.cbis_abnormalities).exists(): sys.exit("abnormalities.csv not found: %s (written by audit_cbis_full.py; pass --cbis-abnormalities)" % args.cbis_abnormalities)
cb = pd.read_csv(args.cbis_manifest, usecols=["img", "density"]).rename(columns={"img": "id"})
ab = pd.read_csv(args.cbis_abnormalities)
miss = [c for c in ("img", "kind", "subtlety") if c not in ab.columns]
if miss: sys.exit("abnormalities.csv lacks columns %s; found %s" % (miss, list(ab.columns)[:20]))
t = ab.groupby("img").agg(kinds=("kind", lambda s: "+".join(sorted(set(s)))), subtlety=("subtlety", "min")).reset_index().rename(columns={"img": "id"})
cb = cb.merge(t, on="id", how="left")
cb["density_g"] = cb.density.map(lambda x: DENS.get(int(x)) if pd.notna(x) else np.nan)
cb["lesion_type"] = cb.kinds.map({"mass": "mass", "calc": "calcification", "calc+mass": "mass+calcification"})
cb["subtlety_g"] = pd.cut(cb.subtlety, [0, 2, 3, 5], labels=["1-2 subtle", "3", "4-5 obvious"]).astype(object)
CB = cb.set_index("id")[["density_g", "lesion_type", "subtlety_g"]].rename(columns={"density_g": "density", "subtlety_g": "subtlety"})

tm = pd.read_csv(args.tompei_manifest, usecols=["image_id", "breast", "age_f", "density_cat", "lesion_types"]).rename(columns={"image_id": "id"})
bt = tm.dropna(subset=["lesion_types"]).groupby("breast").lesion_types.first()          # the polygons exist on the MLO view only: the finding type belongs to the breast
def finding(types):
    if pd.isna(types): return np.nan
    tok = {x.strip().lower() for x in str(types).split("+")}; M, C, O = {"mass", "fa", "lipoma"}, {"calc"}, {"dist", "fad"}
    if tok & O: return "distortion / asymmetry / other"
    if tok & M and tok & C: return "mass+calcification"
    return "mass" if tok & M else ("calcification" if tok & C else "distortion / asymmetry / other")
tm["finding_type"] = tm.breast.map(bt).map(finding)
tm["age_band"] = np.select([tm.age_f < 40, tm.age_f < 50, tm.age_f >= 50], ["<40", "40-49", ">=50"], default="")
tm["age_band"] = tm.age_band.replace("", np.nan)
tm["density"] = tm.density_cat.map(lambda x: DENS.get(int(x)) if pd.notna(x) else np.nan)
TM = tm.set_index("id")[["age_band", "finding_type", "density"]]
VARS = {"cbis": CB, "tompei": TM}

# ---------------------------------------------------------------- runs
rows, nruns = [], 0
for rd in args.runs_dir:
    for d in sorted(Path(rd).iterdir()):
        ij = d / "run_info.json"
        if not (d.is_dir() and ij.exists() and (d / "metrics.json").exists()): continue
        info = json.load(open(ij)); a = info["args"]
        if a["permute_labels"] or (a.get("include_bwc") and not args.include_bwc_runs): continue
        nruns += 1
        for sname, fname in (("internal", "predictions_internal_test.csv"), ("external", "predictions_external.csv")):
            pr = pd.read_csv(d / fname); ds = pr.patient.iloc[0].split(":")[0]
            pr = pr.join(VARS[ds], on="id")
            for var in list(VARS[ds].columns) + [None]:
                groups = [("all", pr)] if var is None else [(g, x) for g, x in pr.groupby(var)]
                for g, x in groups:
                    npos, nneg = int((x.label == 1).sum()), int((x.label == 0).sum())
                    if min(npos, nneg) >= args.min_per_class: auc, lo, hi = ev.boot_auc(x.label.values, x.prob.values, x.patient.values, args.n_boot, args.seed)
                    else: auc = lo = hi = np.nan
                    rows.append(dict(run=d.name, source=a["source_dataset"], arm=a["arm"], seed=a["seed"], set=sname, dataset=ds, variable=var or "all", group=g, n=len(x), n_malignant=npos, n_benign=nneg,
                                     n_patients=x.patient.nunique(), auc=auc, auc_lo=lo, auc_hi=hi))
R = pd.DataFrame(rows)
if R.empty: P("no finished primary-protocol runs found"); sys.exit(0)
R.to_csv(out / "subgroup_results.csv", index=False)
P(f"\n{nruns} runs read | groups with fewer than {args.min_per_class} images of either class get no AUC-ROC (shown as '-')")

def cell(g):
    if g.auc.notna().sum() == 0: return "-"
    return "%.3f [%.3f-%.3f] +-%.3f" % (g.auc.mean(), g.auc.min(), g.auc.max(), ((g.auc_hi - g.auc_lo) / 2).mean())
for (src, sname, ds), g in R.groupby(["source", "set", "dataset"]):
    P("\n" + "=" * 100 + f"\nmodels trained on {src}; {sname} set = {ds} images (AUC-ROC mean [min-max over seeds] +- mean bootstrap half-width)\n" + "=" * 100)
    tab = []
    for (var, grp), gg in g.groupby(["variable", "group"], sort=False):
        a_, b_ = gg[gg.arm == "A"], gg[gg.arm == "B"]
        diff = (b_.groupby("seed").auc.mean() - a_.groupby("seed").auc.mean()).dropna()
        tab.append(dict(variable=var, group=grp, images=int(gg.n.iloc[0]), malignant=int(gg.n_malignant.iloc[0]), benign=int(gg.n_benign.iloc[0]), seeds=gg.seed.nunique(),
                        arm_A=cell(a_), arm_B=cell(b_), B_minus_A=("%+.3f" % diff.mean()) if len(diff) else "-"))
    P(pd.DataFrame(tab).to_string(index=False))
P("\nThese are descriptive: differences between groups that are smaller than the +- values are not evidence of a difference, and the groups with '-' are too small to report.")
P("No variable in either dataset records race or ethnicity: this analysis says nothing about it.")
P("\nreport:", out / "subgroup_report.txt")