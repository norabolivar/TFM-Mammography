#!/usr/bin/env python3
"""TOMPEI-CMMD clinical workbook audit.  Thesis: "Audit of the TOMPEI-CMMD clinical data".

PURPOSE
  Reads the clinical workbook of TOMPEI-CMMD (one row per breast), cross-checks its two sheets, counts breasts, lesions and
  classes, defines the cohort for the benign-versus-malignant task, and builds a patient-level split of CMMD1 (TOMPEI has no
  official split).

INPUTS
  --xlsx       TOMPEI-CMMD_clinical_data_v01_20250121.xlsx.  Sheets 'Imaging Diagnosis Details Sheet' (2-row header) and
               'Lesion Details Sheet' (3-row header) are read BY COLUMN POSITION; the script stops if the header is not the
               expected one.
  --polygons   optional tompei_polygons.csv (audit_tompei.py): compares polygons with the lesion counts of the workbook
  --folds      number of patient folds (default 5): fold 0 = test, fold 1 = validation, the rest = training

OUTPUTS (in --out)
  tompei_clinical_report.txt   everything printed (source of the numbers quoted in the thesis)
  tompei_breasts.csv           one row per breast: part (CMMD1/CMMD2), class, cohort, label, age, density, split, fold

USAGE
  python audit_tompei_clinical.py --xlsx TOMPEI-CMMD_clinical_data_v01_20250121.xlsx --out <dir>

DECISIONS ENCODED HERE
  * classes: Benign, Malignant, Invisible (malignant but lesion not identifiable), Normal (no identifiable lesion), Exclusion
  * main cohort = Benign + Malignant breasts (a lesion is identifiable, as in CBIS-DDSM); label malignant = 1; only CMMD1 is used
  * split: patients (never breasts or images) are stratified by patient-level class, seed 42, so both breasts of a woman stay together
  * age is constant within a patient; missing values are filled from the patient's other row
LIMITS
  * the split was built from the workbook alone; images were joined afterwards (build_tompei_manifest.py checks it still holds)
  * the 265 CMMD1 patients with no identifiable lesion are labelled in the original CMMD release per patient; that label was not
    compared here
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ap = argparse.ArgumentParser()
ap.add_argument("--xlsx", required=True)
ap.add_argument("--out", default="tompei_out")
ap.add_argument("--polygons", default=None)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--folds", type=int, default=5, help="CMMD1 patients: fold 0 = test, fold 1 = validation, rest = train")
args = ap.parse_args()
out = Path(args.out); out.mkdir(exist_ok=True, parents=True)
log = open(out / "tompei_clinical_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
def H(t): P("\n" + "=" * 72 + "\n" + t + "\n" + "=" * 72)

# Run banner: the first lines of every report say what was run, when, and with which library versions,
# so a report can be traced back to the exact command and environment that produced it.
import platform, sys, time
P("# command: " + " ".join(sys.argv))
P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)

# ---------------------------------------------------------------- load (by position)
# Sheets are read by column position, not by name: the workbook has multi-row headers. The header check below stops the
# script if the layout is not the expected one.
ID = r"^D[12]-\d+$"
a = pd.read_excel(args.xlsx, sheet_name="Imaging Diagnosis Details Sheet", header=None)
b = pd.read_excel(args.xlsx, sheet_name="Lesion Details Sheet", header=None)
if str(a.iloc[0, 0]).strip() != "ID" or str(a.iloc[0, 3]).strip() != "classification" or str(a.iloc[0, 5]).strip() != "Breast density":
    sys.exit("unexpected header in the imaging sheet: column positions must be checked")
a, b = a[a[0].astype(str).str.match(ID)], b[b[0].astype(str).str.match(ID)]
d = pd.DataFrame({n: a[i].to_numpy() for n, i in dict(id=0, side=1, age=2, cls=3, excl=4, density=5, birads=21).items()})
d["age"], d["birads"] = pd.to_numeric(d.age), pd.to_numeric(d.birads)
LC = {5: "b_FA", 6: "b_lipoma", 7: "b_other_mass", 8: "b_calc", 9: "b_FAD", 10: "b_dist",
      11: "m_mass", 12: "m_calc", 13: "m_FAD", 14: "m_dist", 15: "invisible"}
l = pd.DataFrame({"id": b[0].to_numpy(), "side": b[1].to_numpy(), "cls_l": b[2].to_numpy(),
                  "nles": pd.to_numeric(b[3]).to_numpy(), "rev_lr": b[18].to_numpy()})
for k, v in LC.items(): l[v] = pd.to_numeric(b[k], errors="coerce").fillna(0).to_numpy()
d = d.merge(l, on=["id", "side"], how="outer", indicator=True)
d["part"] = d.id.str[:2].map({"D1": "CMMD1", "D2": "CMMD2"})
d["breast"] = d.id + "_" + d.side
d["age_f"] = d.groupby("id").age.transform("max")             # age is missing on some rows but constant per patient
BL, ML = ["b_FA", "b_lipoma", "b_other_mass", "b_calc", "b_FAD", "b_dist"], ["m_mass", "m_calc", "m_FAD", "m_dist"]

# ---------------------------------------------------------------- 1 counts
H("1. Counts (one row per breast; classification is per breast)")
# Cross-checks between the two sheets and the structure: breasts per patient, class pairs, and where the Normal breasts come from
# (contralateral breast of a lesion patient, both breasts normal, or the only breast listed for the patient).
P("sheet merge:", d._merge.value_counts().to_dict(), "| classification disagrees between sheets:", int((d.cls != d.cls_l).sum()))
P(f"breasts {len(d)} | patients {d.id.nunique()} | duplicated breasts {int(d.breast.duplicated().sum())}")
P(d.groupby("part").agg(patients=("id", "nunique"), breasts=("breast", "size")).to_string())
P("classification by part:"); P(pd.crosstab(d.part, d.cls))
P("breasts per patient by part (2 = both breasts listed):"); P(pd.crosstab(d.part, d.groupby("id").side.transform("nunique")) .div([1, 2], axis=1).round(0).astype(int))
P("class pairs in patients with two breasts:"); two = d[d.groupby("id").side.transform("nunique") == 2]
P(two.groupby("id").cls.agg(lambda s: "+".join(sorted(s))).value_counts().to_string())
d["n_b"] = d.groupby("id").side.transform("nunique"); cls_of = d.groupby("id").cls.agg(list)
def situation(r):
    if r.n_b == 1: return "only breast listed for the patient"
    o = list(cls_of[r.id]); o.remove(r.cls)
    return "other breast Normal" if o[0] == "Normal" else "other breast has a finding"
nm = d[d.cls == "Normal"].copy(); nm["situation"] = nm.apply(situation, axis=1)
P("Normal breasts by situation (contralateral breast of a lesion patient, or no lesion anywhere):"); P(pd.crosstab(nm.part, nm.situation))

# ---------------------------------------------------------------- 2 lesions
H("2. Lesions (README states 1,385 breasts with lesions, 255 benign and 1,515 malignant lesions)")
# Lesion counts reproduce the README totals (255 benign, 1,515 malignant) only when the 3 lesions of Exclusion breasts are left out.
# These are lesion counts, not breast counts: nine benign lesions sit inside malignant breasts.
P("breasts with at least one lesion:", int((d.nles > 0).sum()), "| lesions:", int(d.nles.sum()))
P("lesion count per breast:", d.nles.value_counts().sort_index().to_dict())
P("nles equals the sum of the lesion-type columns in all breasts:", bool((d[BL + ML].sum(axis=1) == d.nles).all()))
ne = d[d.cls != "Exclusion"]                                  # the README totals leave out the Exclusion breasts
P(f"without Exclusion breasts: benign lesions {int(ne[BL].sum().sum())} (of which in malignant breasts: {int(d[d.cls == 'Malignant'][BL].sum().sum())}) | malignant lesions {int(ne[ML].sum().sum())}")
P(f"lesions in the {int((d.cls == 'Exclusion').sum())} Exclusion breasts: {int(d[d.cls == 'Exclusion'].nles.sum())}")
P("lesions by type and breast class:"); P(d.groupby("cls")[BL + ML + ["invisible"]].sum().T.astype(int).to_string())
P("so the lesion counts above are NOT breast counts: breasts with a lesion by class:", d[d.nles > 0].cls.value_counts().to_dict())

# the same figures for each part (only CMMD1 is used for the task; CMMD2 holds almost only malignant breasts)
for part, g in d.groupby("part"):
    gn = g[g.cls != "Exclusion"]
    P(f"\n{part}: breasts {len(g)} | with a lesion {int((g.nles > 0).sum())} | lesions {int(g.nles.sum())} (without Exclusion breasts: benign {int(gn[BL].sum().sum())}, of which in malignant breasts {int(g[g.cls == 'Malignant'][BL].sum().sum())}; malignant {int(gn[ML].sum().sum())})")
    P(f"  lesion count per breast: {g.nles.value_counts().sort_index().to_dict()}")
    P("  lesions by type and breast class:"); P(g.groupby('cls')[BL + ML].sum().T.astype(int).to_string())

# ---------------------------------------------------------------- 3 labels and cohort
H("3. Labels and the cohort for a benign-vs-malignant task")
# Cohort definition. Main = Benign + Malignant breasts. Invisible = malignant on pathology, lesion not identifiable.
# Normal = no identifiable lesion. Exclusion = image or case problems (reasons are listed).
P("Normal = no identifiable lesion in the image (README: 'normal' or 'benign with no identifiable lesion location').")
P("Invisible = malignant by pathology, lesion not identifiable. Exclusion = image/clinical problem.")
def pcls(s):
    s = set(s)
    return ("Malignant" if "Malignant" in s else "Invisible" if "Invisible" in s else "Benign" if "Benign" in s
            else "Normal only" if s == {"Normal"} else "Exclusion/other")
pt = d.groupby("id").cls.agg(pcls).rename("pcls").reset_index(); pt["part"] = pt.id.str[:2].map({"D1": "CMMD1", "D2": "CMMD2"})
P("patient-level class (any malignant > invisible > benign > normal only):"); P(pd.crosstab(pt.part, pt.pcls))
n1 = int(((pt.part == "CMMD1") & (pt.pcls == "Normal only")).sum()); t1 = int((pt.part == "CMMD1").sum())
P(f"CMMD1 patients with no identifiable lesion in any breast: {n1} of {t1} ({n1/t1:.1%}); CMMD1 original labels are per patient,")
P("so these patients carry a benign/malignant label without a visible lesion (inference: mostly benign; check against the original CMMD file).")
d["cohort"] = d.cls.map({"Benign": "main", "Malignant": "main", "Invisible": "sens_invisible", "Normal": "no_lesion", "Exclusion": "excluded_quality"})
d["label"] = d.cls.map({"Benign": 0, "Malignant": 1, "Invisible": 1})
P("proposed cohorts (main = Benign + Malignant breasts, i.e. a lesion is identifiable, as in CBIS-DDSM):"); P(pd.crosstab(d.part, d.cohort))
mm = d[d.cohort == "main"]
P("malignant fraction of the main cohort by part:", mm.groupby("part").label.mean().round(3).to_dict())
P("exclusion reasons:", d[d.cls == "Exclusion"].excl.value_counts().to_dict(), "| exclusion breasts that still have a lesion:", int(((d.cls == "Exclusion") & (d.nles > 0)).sum()))

# ---------------------------------------------------------------- 4 variables for subgroups
H("4. Subgroup variables (age and density; BI-RADS is never a model input)")
# Age (constant within a patient, filled from the other breast) and breast density mapped to the 1-4 scale of CBIS-DDSM
# (assumed: fatty = 1 ... extremely dense = 4). BI-RADS is shown for description only.
P("age missing on the row:", int(d.age.isna().sum()), "| after filling from the patient's other row:", int(d.age_f.isna().sum()))
P("rows with missing age by part:", d[d.age.isna()].part.value_counts().to_dict())
P("age (filled) by part and class, main cohort:"); P(mm.groupby(["part", "cls"]).age_f.describe().round(1).to_string())
P("age differs by label (confounder: age correlates with density and with malignancy; report it, do not hide it).")
dm = {"fatty": 1, "scattered": 2, "heterogeneous dense": 3, "extremely dense": 4}
d["density_cat"] = d.density.map(dm)                        # same 1-4 scale as CBIS-DDSM (assumed: fatty=1 ... extremely dense=4)
P("density (1 fatty ... 4 extremely dense) by part and class, row %:"); P(pd.crosstab([d.part, d.cls], d.density_cat.fillna(0).astype(int), normalize="index").round(3).to_string())
P("density, all breasts, by part (0 = missing), row %:"); P(pd.crosstab(d.part, d.density_cat.fillna(0).astype(int), normalize="index").round(3).to_string())
P("BI-RADS by class:"); P(pd.crosstab(d.birads.fillna(-1), d.cls).to_string())

# ---------------------------------------------------------------- 5 notes
H("5. Laterality notes")
# The workbook flags breasts whose left/right was reversed in the original CMMD release: known orientation errors, used later to
# validate the pixel-based orientation estimate.
rv = d[d.rev_lr.notna()]
P(f"breasts noted 'Reversed left and right': {len(rv)} | by part {rv.part.value_counts().to_dict()} | by class {rv.cls.value_counts().to_dict()}")
P("ids:", ", ".join(rv.breast))

# ---------------------------------------------------------------- 6 coverage by polygons (optional)
H("6. Coverage by TOMPEI polygons")
if args.polygons:
    pg = pd.read_csv(args.polygons)
    les = d[d.nles > 0].groupby("id").nles.sum()
    pc = pg.groupby("pid").size()
    P(f"patients with lesions in the sheet: {len(les)} | patients with polygons: {len(pc)} | in both: {len(set(les.index) & set(pc.index))}")
    P(f"lesions in the sheet: {int(les.sum())} | polygons: {len(pg)} | patients with equal counts: {int((les.reindex(pc.index) == pc).sum())}")
    P("patients with polygons but no lesion in the sheet:", sorted(set(pc.index) - set(les.index))[:10])
else:
    P("skipped (pass --polygons from audit_tompei.py)")

# ---------------------------------------------------------------- 7 split (no official split exists)
H("7. Patient-level split of CMMD1 (a patient never appears in two partitions)")
# TOMPEI has no official split. Patients are assigned to partitions, stratified by patient-level class.
p1 = pt[pt.part == "CMMD1"].reset_index(drop=True)
p1["fold"] = -1
for k, (_, vi) in enumerate(StratifiedKFold(args.folds, shuffle=True, random_state=args.seed).split(p1, p1.pcls)):
    p1.loc[vi, "fold"] = k
p1["split"] = np.select([p1.fold == 0, p1.fold == 1], ["test", "val"], "train")
d = d.merge(p1[["id", "fold", "split"]], on="id", how="left")
d["split"] = d.split.fillna("not_used_cmmd2"); d["fold"] = d.fold.fillna(-1).astype(int)
mm = d[d.cohort == "main"]
P(mm[mm.part == "CMMD1"].groupby("split").agg(breasts=("breast", "size"), patients=("id", "nunique"), malignant=("label", "sum"),
                                              malignant_frac=("label", "mean")).round(3).to_string())
P("all-class patients per partition (stratified by patient-level class):"); P(pd.crosstab(p1.split, p1.pcls).to_string())
# Hanley and McNeil (1982) standard error of an AUC: shows how imprecise results on a small partition will be.
def hm_se(A, npos, nneg):                                    # Hanley and McNeil (1982) standard error of an AUC
    q1, q2 = A / (2 - A), 2 * A * A / (1 + A)
    return ((A * (1 - A) + (npos - 1) * (q1 - A * A) + (nneg - 1) * (q2 - A * A)) / (npos * nneg)) ** 0.5
for name, t in (("CMMD1 test partition", mm[(mm.part == "CMMD1") & (mm.split == "test")]), ("whole CMMD1 main cohort", mm[mm.part == "CMMD1"])):
    pos, neg = int(t.label.sum()), int((1 - t.label).sum())
    P(f"Hanley-McNeil standard error of an AUC of 0.80 on the {name} ({pos} malignant, {neg} benign breasts): {hm_se(0.8, pos, neg):.3f}")
P(f"seed={args.seed}, folds={args.folds}; expect few benign breasts in test: read the counts above before trusting any test interval")
d[["id", "side", "breast", "part", "cls", "cohort", "label", "nles", "age_f", "density_cat", "birads", "excl", "rev_lr", "split", "fold"]
  ].to_csv(out / "tompei_breasts.csv", index=False)
P("\nwritten:", out / "tompei_breasts.csv", out / "tompei_clinical_report.txt")
