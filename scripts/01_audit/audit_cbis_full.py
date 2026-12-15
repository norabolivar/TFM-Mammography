#!/usr/bin/env python3
"""
  CBIS-DDSM audit and frozen manifest.
  An audit of the CBIS-DDSM metadata and official split is done.

PURPOSE
  - Reads and checks the four official CSV files (mass/calcification x train/test)
  - Measures the leakage between the official training and test sets
  - Optionally inspects the DICOM files and the ROI masks
  - Writes the image-level manifest (one row per unique mammogram, with the cleaned split) that every later step uses.

INPUTS
  --csv-dir      Folder with CSVs {mass,calc}_case_description_{train,test}_set.csv
  --dicom-root   Optional.
                 Obtain from TCIA download
                 Layout: <root>/<first component of the CSV path>/**/*.dcm.
                 In the copy used her,e the calcification TEST subset sits under a second folder name (P_00038_LEFT_CC.dcm, no Mass-/Calc- prefix)
                 both names are resolved (standard name first).
  --mask-pixels  also read the mask pixels (area, border contact); slower
  --same-woman   patient ids that are one woman, e.g. P_01138=P_01136; merged before the overlap check and the split

OUTPUTS (in --out)
  audit_report.txt   everything printed; every number quoted in the thesis comes from this file
  manifest.csv       one row per unique mammogram: patient, breast, side, view, label (mal), BWC flags, split, fold and, with
                     --dicom-root, path / rows / cols / bits / second_convention
  abnormalities.csv  one row per abnormality row of the official CSVs, plus mask status and mask area

USAGE
  python audit_cbis_full.py --csv-dir <csv dir> --out <dir> --dicom-root <cbis dicom dir> --mask-pixels --same-woman P_01138=P_01136

DECISIONS ENCODED HERE
  * image label = malignant if ANY lesion on the image is malignant (the breast label follows the same rule)
  * cleaned split: the official test set is kept untouched (comparable with published results); training patients that also
    appear in the official test set are removed (split = excluded_overlap); validation = fold 0 of an 8-fold patient-grouped,
    label-stratified split of the remaining training patients (seed 42)
  * "benign without callback" (BWC) is only flagged here (bwc_all / bwc_any); the rule applied to it is a protocol decision
LIMITS
  * repeated exams of one woman under different patient ids are not found here (see check_duplicates.py and --same-woman)
  * column names are those of the TCIA CSVs after lower-casing and replacing spaces by underscores
"""
import argparse, re, sys
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ap = argparse.ArgumentParser()
ap.add_argument("--csv-dir", default=".")
ap.add_argument("--out", default="audit_out")
ap.add_argument("--dicom-root", default=None)
ap.add_argument("--mask-pixels", action="store_true", help="read mask pixels (slower)")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--same-woman", nargs="*", default=[], help="patient ids that are one woman, e.g. P_01138=P_01136 (merged into the second id)")
ap.add_argument("--folds", type=int, default=8, help="fold 0 becomes validation (1/folds of train_clean)")
args = ap.parse_args()

out = Path(args.out); out.mkdir(exist_ok=True, parents=True)
log = open(out / "audit_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
def H(t): P("\n" + "=" * 72 + "\n" + t + "\n" + "=" * 72)

# Run banner: the first lines of every report say what was run, when, and with which library versions,
# so a report can be traced back to the exact command and environment that produced it.
import platform, sys, time
P("# command: " + " ".join(sys.argv))
P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)

# ---------------------------------------------------------------- load
# Read one official CSV. Column names are normalised (lower case, underscores) so the mass and calcification files share one schema.
def load(kind, split):
    d = pd.read_csv(Path(args.csv_dir) / f"{kind}_case_description_{split}_set.csv")
    d.columns = [c.strip().lower().replace(" ", "_") for c in d.columns]
    d["kind"], d["src"] = kind, split
    return d
df = pd.concat([load(k, s) for k in ("mass", "calc") for s in ("train", "test")], ignore_index=True)
df = df.rename(columns={"breast_density": "density", "left_or_right_breast": "csv_side", "image_view": "csv_view"})
expected = ["patient_id", "pathology", "csv_side", "csv_view", "image_file_path",
            "cropped_image_file_path", "roi_mask_file_path", "subtlety", "assessment", "abnormality_type"]
miss = [c for c in expected if c not in df.columns]
if miss: sys.exit(f"Missing columns {miss}; found {list(df.columns)}")
df["patient_orig"] = df.patient_id
if args.same_woman:
    mp = dict(x.split("=") for x in args.same_woman)
    df["patient_id"] = df.patient_id.replace(mp)
    print(f"patient ids merged: {mp} | rows affected: {int((df.patient_id != df.patient_orig).sum())}")
for c in ("image_file_path", "cropped_image_file_path", "roi_mask_file_path"):
    df[c] = df[c].astype(str).str.strip()

# Ids used everywhere below, parsed from the image path (the CSV columns are only cross-checked against them):
#   img    = one view of one breast = one mammogram (e.g. P_00016_LEFT_CC)
#   breast = patient + side
#   mal/bwc = lesion-level flags (malignant; benign without callback)
RX = re.compile(r"(P_\d+)_(LEFT|RIGHT)_(CC|MLO)")
par = df.image_file_path.map(lambda s: RX.search(s).groups() if RX.search(s) else (None,) * 3)
df[["p_path", "side", "view"]] = pd.DataFrame(par.tolist(), index=df.index)
df["img"] = df.p_path + "_" + df.side + "_" + df.view          # one view of one breast
df["breast"] = df.patient_id + "_" + df.side                    # patient + side
df["mal"] = (df.pathology == "MALIGNANT").astype(int)
df["bwc"] = (df.pathology == "BENIGN_WITHOUT_CALLBACK").astype(int)

# ---------------------------------------------------------------- 1 counts and path sanity
H("1. Counts and path sanity")
# Sanity checks: row counts per file, ids in the paths against the CSV columns, and mammograms listed in both the mass and the
# calcification file of one split (the 3,103 listings quoted in the literature count those twice; the unique count is 3,032).
P("pathology values:", df.pathology.value_counts().to_dict())
P("path parse failures:", int(df.img.isna().sum()))
P("patient_id != id in path:", int((df.p_path != df.patient_orig).sum()),
  "| side mismatch:", int((df.side != df.csv_side.str.upper()).sum()),
  "| view mismatch:", int((df.view != df.csv_view.str.upper()).sum()))
for s in ("train", "test"):
    d = df[df.src == s]
    P(f"{s}: abnormality rows {len(d)} (mass {int((d.kind=='mass').sum())}, calc {int((d.kind=='calc').sum())}) | "
      f"unique images {d.img.nunique()} | breasts {d.breast.nunique()} | patients {d.patient_id.nunique()} | "
      f"images in both mass and calc files {int((d.groupby('img').kind.nunique() > 1).sum())}")
P("overall: patients", df.patient_id.nunique(), "| breasts", df.breast.nunique(), "| images", df.img.nunique())

# per-image table (one row per unique mammogram)
# One row per unique mammogram. The label is malignant if any lesion on it is malignant; BWC flags are kept so the BWC rule
# can be chosen later without recomputing anything.
g = df.groupby("img")
m = g.agg(patient=("patient_id", "first"), breast=("breast", "first"), side=("side", "first"), view=("view", "first"),
          mal=("mal", "max"), n_abn=("pathology", "size"), n_kinds=("kind", "nunique"), n_src=("src", "nunique"),
          src=("src", "first"), bwc_any=("bwc", "max"), bwc_all=("bwc", "min"),
          density=("density", "first")).reset_index()
m["orig_split"] = np.where(m.n_src == 2, "both", m.src)
m["breast_label"] = m.groupby("breast").mal.transform("max")

# ---------------------------------------------------------------- 2 overlap
H("2. Train/test overlap")
# The official split was drawn per lesion type, so the same image, breast or patient can sit on both sides.
# Three levels, most to least severe: identical image, same breast, same patient.
tr, te = df[df.src == "train"], df[df.src == "test"]
ov_p, ov_b, ov_i = (set(tr[k]) & set(te[k]) for k in ("patient_id", "breast", "img"))
n_te = te.img.nunique()
P(f"patients in both: {len(ov_p)} of {te.patient_id.nunique()} test patients")
P(f"breasts in both: {len(ov_b)} | identical images in both: {len(ov_i)} ({len(ov_i)/n_te:.1%} of {n_te} test images)")
P(f"test images from overlapping patients: {te[te.patient_id.isin(ov_p)].img.nunique()} ({te[te.patient_id.isin(ov_p)].img.nunique()/n_te:.1%})")
P(f"train images lost if those patients are removed: {tr[tr.patient_id.isin(ov_p)].img.nunique()} of {tr.img.nunique()}")
both = m[m.orig_split == "both"]
P(f"identical images: {both.patient.nunique()} patients, {both.breast.nunique()} breasts, {len(both)} images;",
  "views:", both.view.value_counts().to_dict())
sh = m[m.breast.isin(ov_b)]
P("views per shared breast (across splits):", sh.groupby("breast").img.nunique().value_counts().to_dict())
P("shared breasts with identical image:", both.breast.nunique(), "| shared breast, different views only:", len(ov_b) - both.breast.nunique())
pl = df.groupby(["img", "src"]).mal.max().unstack().dropna()
P(f"label agreement on identical images: {int((pl.train == pl.test).sum())}/{len(pl)}")
bl = df.groupby(["breast", "src"]).mal.max().unstack().dropna()
P(f"breast-level label agreement on shared breasts: {int((bl.train == bl.test).sum())}/{len(bl)}")
P("same type of lesion in train and test for shared patients (mass/calc):",
  pd.crosstab(df[df.patient_id.isin(ov_p)].src, df[df.patient_id.isin(ov_p)].kind).to_dict())

# ---------------------------------------------------------------- 3 labels
H("3. Labels")
# Label consistency and class balance (the identical images are counted as test, as in the official split).
P("images with benign AND malignant lesions on the same image:", int((df.groupby("img").mal.nunique() > 1).sum()))
P("breasts whose views get different image-level labels:", int((m.groupby("breast").mal.nunique() > 1).sum()))
P("images whose only lesions are BENIGN_WITHOUT_CALLBACK:", int(m.bwc_all.sum()),
  "| images with at least one BWC lesion:", int(m.bwc_any.sum()))
P("image-level malignant fraction by original split:")
P(m.groupby("orig_split").mal.agg(n="size", malignant="sum", frac="mean").round(3))
P("breast-level label count (breasts):", m.drop_duplicates("breast").breast_label.value_counts().to_dict())

# ---------------------------------------------------------------- 4 structure
H("4. Structure (not complete exams: only images with a retained abnormality)")
# CBIS-DDSM keeps only the views that carry a retained abnormality, so patients have 1 to 4 mammograms and many breasts have one view.
P("images per patient:", m.groupby("patient").img.nunique().value_counts().sort_index().to_dict())
P("views per breast:", m.groupby("breast").img.nunique().value_counts().sort_index().to_dict())
P("breasts per patient:", m.groupby("patient").breast.nunique().value_counts().sort_index().to_dict())
P("images with >1 abnormality:", int((m.n_abn > 1).sum()), "| images with both mass and calc:", int((m.n_kinds > 1).sum()))
P("view x side counts:", m.groupby(["side", "view"]).size().to_dict())

# ---------------------------------------------------------------- 5 subgroup metadata
H("5. Subgroup metadata (abnormality rows)")
# Variables available for subgroup analysis. BI-RADS assessment is reported for description only: it is a radiologist's judgement
# of the same lesion and must never be a model input.
for c in ("density", "abnormality_type", "subtlety", "assessment"):
    P(f"\n{c} by original split, nulls included:")
    P(pd.crosstab(df[c].fillna("NA"), df.src))
    P(f"{c} by pathology:")
    P(pd.crosstab(df[c].fillna("NA"), df.pathology))
P("\nno patient age column in CBIS-DDSM; no race/ethnicity.")

# ---------------------------------------------------------------- 6 DICOM and masks (optional)
H("6. DICOM headers and masks")
# Optional (needs --dicom-root): size, bit depth, pixel spacing and ROI mask status. A mask is the file whose size equals the full
# image; 'roi_ok' = the ROI column points to it, 'swapped' = only the cropped column does, 'no_fullsize' = neither does.
if not args.dicom_root:
    P("skipped (pass --dicom-root)")
else:
    import pydicom
    root, cache, fallback_used = Path(args.dicom_root), {}, set()
    @lru_cache(None)
    def files(path):
        # Standard name first (e.g. Calc-Test_P_00038_LEFT_CC), then the second convention found in the
        # calcification test subset of this download (P_00038_LEFT_CC.dcm, a folder despite the extension).
        comp = str(path).split("/")[0].strip()
        for name in (comp, re.sub(r"^(Mass|Calc)-(Training|Test)_", "", comp) + ".dcm"):
            d = root / name
            if d.exists():
                if name != comp: fallback_used.add(comp)
                return tuple(sorted(d.rglob("*.dcm")))
        return ()
    def hdr(f):
        if f not in cache:
            ds = pydicom.dcmread(f, stop_before_pixels=True)
            sp = ds.get("PixelSpacing", ds.get("ImagerPixelSpacing"))
            cache[f] = dict(dims=(int(ds.Rows), int(ds.Columns)), photo=str(ds.get("PhotometricInterpretation")),
                            bits=ds.get("BitsStored"), spacing=None if sp is None else tuple(round(float(x), 4) for x in sp))
        return cache[f]
    first = df.drop_duplicates("img")
    full, rows = {}, []
    for _, r in first.iterrows():
        fs = files(r.image_file_path)
        if fs:
            full[r.img] = hdr(fs[0]); rows.append(dict(img=r.img, path=str(fs[0].relative_to(root)), **full[r.img]))
    ih = pd.DataFrame(rows)
    P(f"full images found: {len(ih)} of {df.img.nunique()}")
    if len(ih):
        P("unique image sizes:", ih.dims.nunique(), "| most common:", ih.dims.value_counts().head(8).to_dict())
        P("PhotometricInterpretation:", ih.photo.value_counts().to_dict(), "| BitsStored:", ih.bits.value_counts().to_dict())
        P("PixelSpacing missing:", int(ih.spacing.isna().sum()), "| distinct spacings:", ih.spacing.nunique(),
          ih.spacing.value_counts().head(5).to_dict())
    res = []
    for i, r in df.iterrows():
        fd = full.get(r.img); fdims = fd["dims"] if fd else None
        rf, cf = files(r.roi_mask_file_path), files(r.cropped_image_file_path)
        rfull = [f for f in rf if hdr(f)["dims"] == fdims]; cfull = [f for f in cf if hdr(f)["dims"] == fdims]
        st = ("missing" if not fd or not (rf or cf) else "roi_ok" if rfull else "swapped" if cfull else "no_fullsize")
        e = dict(idx=i, mask_status=st, n_roi_fullsize=len(rfull), n_roi_files=len(rf), n_crop_files=len(cf))
        if args.mask_pixels and st in ("roi_ok", "swapped"):
            a = pydicom.dcmread((rfull or cfull)[0]).pixel_array
            ys, xs = np.nonzero(a)
            e.update(mask_frac=float((a > 0).mean()),
                     mask_touches_border=bool(len(ys) and (ys.min() == 0 or xs.min() == 0 or ys.max() == a.shape[0] - 1 or xs.max() == a.shape[1] - 1)))
        res.append(e)
    df = df.join(pd.DataFrame(res).set_index("idx"))
    P("mask status (roi column has a full-size array = roi_ok; only the cropped column has it = swapped):")
    P(pd.crosstab(df.mask_status, df.kind))
    P("rows whose roi folder has more than one full-size array (ambiguous):", int((df.n_roi_fullsize > 1).sum()))
    P("folders resolved through the second naming convention (no 'Calc-Test_' style prefix):", len(fallback_used))
    if "mask_frac" in df:
        P("empty masks:", int((df.mask_frac == 0).sum()), "| masks touching image border:", int(df.mask_touches_border.sum()))
        P("mask area fraction of image:", df.mask_frac.describe().round(5).to_dict())

# ---------------------------------------------------------------- 7 manifest
H("7. Frozen manifest (cleaned official split)")
# Cleaned official split used by every later step: test_official untouched; training patients that also appear in the official test
# set are excluded (excluded_overlap); validation = fold 0 of a patient-grouped, label-stratified split of the rest.
# Do NOT regenerate the split after the manifest has been frozen (hash stored with the seed and this script version).
# Split assignment (see the section header above).
m["split"] = "train_clean"
m.loc[m.orig_split.isin(["test", "both"]), "split"] = "test_official"
m.loc[(m.orig_split == "train") & m.patient.isin(ov_p), "split"] = "excluded_overlap"
tc = m[m.split == "train_clean"]
m["fold"] = -1
for k, (_, vi) in enumerate(StratifiedGroupKFold(args.folds, shuffle=True, random_state=args.seed)
                            .split(tc, tc.mal, groups=tc.patient)):
    m.loc[tc.index[vi], "fold"] = k
m.loc[(m.split == "train_clean") & (m.fold == 0), "split"] = "val_clean"
trv = set(m[m.split.isin(["train_clean", "val_clean"])].patient)
tes = set(m[m.split == "test_official"].patient)
P("patients shared between train_clean/val_clean and test_official (must be 0):", len(trv & tes))
P("patients shared between train_clean and val_clean (must be 0):",
  len(set(m[m.split == "train_clean"].patient) & set(m[m.split == "val_clean"].patient)))
P(m.groupby("split").agg(images=("img", "size"), patients=("patient", "nunique"), malignant_frac=("mal", "mean"),
                        bwc_any=("bwc_any", "sum")).round(3))
P(f"seed={args.seed}, folds={args.folds}; test_official images = {int((m.split=='test_official').sum())} (published figure: 645)")
if args.dicom_root and len(ih):                       # image-level source info, needed by the dataset-building script
    i2 = ih.set_index("img")
    m["path"] = m.img.map(i2.path)                    # relative to --dicom-root; one source folder per image
    m["rows"], m["cols"] = m.img.map(i2.dims.str[0]), m.img.map(i2.dims.str[1])
    m["bits"], m["photo"] = m.img.map(i2.bits), m.img.map(i2.photo)
    m["second_convention"] = m.path.str.match(r"^P_\d+")   # folder without the Mass-/Calc- prefix
    P(f"manifest rows without a source image: {int(m.path.isna().sum())} | resolved through the second naming convention: {int(m.second_convention.sum())}")
m.to_csv(out / "manifest.csv", index=False)
df.to_csv(out / "abnormalities.csv", index=False)
P(f"\nwritten: {out/'manifest.csv'}, {out/'abnormalities.csv'}, {out/'audit_report.txt'}")
