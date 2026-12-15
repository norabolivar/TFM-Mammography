#!/usr/bin/env python3
"""TOMPEI-CMMD image-level manifest (counterpart of the CBIS-DDSM manifest.csv).  Thesis: "Cohorts, labels and partitions".

PURPOSE
  Joins the DICOM index to the breast table (labels, cohort, split) and to the lesion polygons, flags image-level QC problems, and
  writes one row per DICOM image.  The breast-level split is INHERITED, not recomputed: every main-cohort breast has both views.

INPUTS
  --index       tompei_images_index.csv (index_tompei_dicom.py)
  --breasts     tompei_breasts.csv (audit_tompei_clinical.py)
  --json-root   optional; lesion polygon files named D1-0001_MLO_R_AnnotationFile.json (patient, view and side come from the name)

OUTPUTS (in --out)
  tompei_manifest.csv           one row per image: image_id, path, patient, breast, side, view, class, cohort, label, split, use,
                                age, density, polygon info, size, bits, QC flags
  tompei_manifest_report.txt    everything printed

split VALUES
  train / val / test       main cohort of CMMD1 (Benign + Malignant breasts)
  sens_invisible, excluded_no_lesion, excluded_quality, excluded_cmmd2   kept in the file with the reason they are not used
  use = True only for the first group.  BI-RADS is stored for description only and is never a model input.
LIMITS
  * polygon coordinates are checked against the image grid; registration on the tissue needs an overlay check
  * polygons exist for the MLO view only
"""
import argparse, json, re
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--index", required=True)
ap.add_argument("--breasts", required=True)
ap.add_argument("--json-root", default=None)
ap.add_argument("--out", default="tompei_out")
args = ap.parse_args()
out = Path(args.out); out.mkdir(exist_ok=True, parents=True)
log = open(out / "tompei_manifest_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
def H(t): P("\n" + "=" * 72 + "\n" + t + "\n" + "=" * 72)

# Run banner: the first lines of every report say what was run, when, and with which library versions,
# so a report can be traced back to the exact command and environment that produced it.
import platform, sys, time
P("# command: " + " ".join(sys.argv))
P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)

# ---------------------------------------------------------------- 1 join images to breasts
H("1. Images joined to the workbook")
# Image-level join. Breast-level fields come from tompei_breasts.csv (never from the index): the index only supplies what the DICOM
# header says. A non-zero count of images missing from the workbook, or of side mismatches, would stop the pipeline here.
DC = ["path", "pid", "sop", "lat", "view_raw", "view", "view_code", "orient0", "age_hdr", "rows", "cols", "photo", "bits", "spacing", "maker"]
ix = pd.read_csv(args.index)
ix = ix[[c for c in DC if c in ix.columns]].copy()          # keep only DICOM-derived columns; breast fields come from --breasts
for c in ("view_code", "orient0", "age_hdr"):
    if c not in ix: ix[c] = np.nan                           # absent if the index was made by an older version of the script
ix["path"] = ix.path.str.replace("\\", "/", regex=False)
ix["image_id"] = ix.path.map(lambda p: Path(p).stem)         # file name stem (UUID): unique and stable if the folder moves
ix["breast"] = ix.pid + "_" + ix.lat
br = pd.read_csv(args.breasts).rename(columns={"split": "wb_split"})
m = ix.merge(br, on="breast", how="left", indicator=True)
P(f"images {len(m)} | unique image_id {m.image_id.nunique()} | images not in the workbook: {int((m._merge != 'both').sum())}")
P(f"workbook side differs from header side: {int((m.side != m.lat).sum())} | duplicated (patient, side, view): {int(m.duplicated(['pid', 'lat', 'view']).sum())}")
# Role of each image: only the main cohort of CMMD1 gets a train/val/test split (inherited from its patient); every other image
# stays in the manifest with the reason it is not used.
role = np.select([m.part != "CMMD1", m.cohort == "main", m.cohort == "sens_invisible", m.cohort == "no_lesion"],
                 ["excluded_cmmd2", "main", "sens_invisible", "excluded_no_lesion"], "excluded_quality")
m["split"] = np.where(role == "main", m.wb_split, role)
m["use"] = m.split.isin(["train", "val", "test"])
m["label_name"] = m.label.map({0.0: "benign", 1.0: "malignant"})
P("images by part:", m.groupby("part").size().to_dict())
P("images by split:", m.split.value_counts().to_dict())
d1 = m[m.part == "CMMD1"]
P(f"CMMD1 images in TOMPEI: {len(d1)} (the thesis quotes 2,214 for the original CMMD1); by cohort: {d1.cohort.value_counts().to_dict()}")
P(f"CMMD1 patients: {d1.pid.nunique()} | breasts: {d1.breast.nunique()}")

# ---------------------------------------------------------------- 2 main cohort completeness and split
H("2. Main cohort (CMMD1 Benign + Malignant) completeness and partitions")
# The split is inherited: every main-cohort breast has both views, so nothing changes the partitions. Checks that all workbook
# main-cohort breasts have images and that no patient is in two partitions.
wb_main = br[(br.part == "CMMD1") & (br.cohort == "main")]
got = set(m[m.cohort.eq("main") & m.part.eq("CMMD1")].breast)
P(f"workbook main-cohort breasts: {len(wb_main)} | with images: {len(got & set(wb_main.breast))} | without images: {len(set(wb_main.breast) - got)}")
mm = m[m.use]
P("views per main-cohort breast:", mm.groupby("breast").view.agg(lambda s: "+".join(sorted(s))).value_counts().to_dict())
sp = {k: set(v.pid) for k, v in mm.groupby("split")}
P("patients shared between partitions (must be 0): train/val", len(sp["train"] & sp["val"]), "| train/test", len(sp["train"] & sp["test"]),
  "| val/test", len(sp["val"] & sp["test"]))
t = mm.groupby("split").agg(images=("image_id", "size"), breasts=("breast", "nunique"), patients=("pid", "nunique"), malignant_frac=("label", "mean")).round(3)
P(t.to_string())
P("benign / malignant breasts per partition:"); P(pd.crosstab(mm.drop_duplicates("breast").split, mm.drop_duplicates("breast").label_name).to_string())
P("images with sens_invisible / no_lesion / quality exclusion in CMMD1:", d1[~d1.use].split.value_counts().to_dict(),
  "| sensitivity analysis on Invisible breasts possible with", int(d1[d1.split == "sens_invisible"].breast.nunique()), "breast(s)")

# ---------------------------------------------------------------- 3 image-level QC flags
H("3. Image-level QC flags")
# QC flags. A flag count of 0 only means something when the column it depends on exists; otherwise the line says NOT CHECKED
# (rerun index_tompei_dicom.py after updating it).
mode = lambda s: s.astype(str).mode().iloc[0]
exp = m.lat.map({"R": "P", "L": "A"})
flags = {
    "bits_not_8": m.bits != 8,
    "size_not_mode": (m.rows != m.rows.mode().iloc[0]) | (m.cols != m.cols.mode().iloc[0]),
    "spacing_not_mode": m.spacing.astype(str) != mode(m.spacing),
    "orientation_contradicts_side": m.orient0.isin(["A", "P"]) & (m.orient0 != exp),
    "age_header_differs": (m.age_hdr - m.age_f).abs() > 1,
    "reversed_lr_note": m.rev_lr.notna(),
}
na = {"orientation_contradicts_side": m.orient0.isna().all(), "age_header_differs": m.age_hdr.isna().all()}
for k, v in flags.items():
    P(f"{k}: NOT CHECKED (column missing, rerun index_tompei_dicom.py)" if na.get(k) else f"{k}: {int(v.sum())} images, {int((v & m.use).sum())} in the main cohort")
m["qc_flags"] = pd.concat(flags, axis=1).apply(lambda r: ";".join(k for k, x in r.items() if x), axis=1)
P("images with bits != 8:"); P(m[flags["bits_not_8"]][["image_id", "pid", "view", "bits", "cohort", "split"]].to_string() if flags["bits_not_8"].any() else "none")
P("orientation tag missing (older index or absent):", int(m.orient0.isna().sum()), "| view code missing:", int(m.view_code.isna().sum()))

# ---------------------------------------------------------------- 4 polygons
H("4. Lesion polygons (JSON)")
# File names encode patient, view and side, which gives an exact join key. Checks polygon counts against the workbook and that
# vertices fall inside the image grid (a few vertices just outside the border are expected from annotation overshoot).
m["polygon_json"], m["n_polygons"], m["poly_labels"], m["lesion_types"], m["poly_vertices_outside"] = np.nan, np.nan, np.nan, np.nan, np.nan
if not args.json_root:
    P("skipped (pass --json-root)")
else:
    RX = re.compile(r"^(D[12]-\d+)_(CC|MLO)_([LR])_AnnotationFile\.json$")
    root, rows, bad = Path(args.json_root), [], []
    for f in sorted(root.rglob("*.json")):
        mt = RX.match(f.name)
        if not mt: bad.append(f.name); continue
        data = json.load(open(f, encoding="utf-8"))
        pts = [np.array([[q["x"], q["y"]] for q in it["cgPoints"]], float) for it in data]
        rows.append(dict(pid=mt[1], view=mt[2], lat=mt[3], json=str(f.relative_to(root)).replace("\\", "/"), n_poly=len(data),
                         labels=";".join(str(it.get("label")).strip() for it in data),
                         types="+".join(sorted({str(it.get("label")).strip() for it in data})), pts=pts))
    pj = pd.DataFrame(rows)
    P(f"json files {len(pj)} | names that do not match the pattern: {len(bad)} {bad[:5]} | views: {pj.view.value_counts().to_dict()}")
    k = pj.merge(m[["pid", "view", "lat", "image_id", "rows", "cols", "breast", "nles", "cohort", "part"]], on=["pid", "view", "lat"], how="left")
    P(f"json matched to an image: {int(k.image_id.notna().sum())} of {len(k)} | unmatched: {k[k.image_id.isna()].json.head(5).tolist()}")
    P(f"polygons per file equal to the workbook lesion count: {int((k.n_poly == k.nles).sum())} of {len(k)} | different: {k[k.n_poly != k.nles][['json', 'n_poly', 'nles']].head(5).values.tolist()}")
    P("breasts with a JSON by cohort:", k.drop_duplicates("breast").cohort.value_counts().to_dict())
    P("polygon labels (all polygons):", pd.Series([x for s in pj.labels for x in s.split(";")]).value_counts().to_dict())
    def outside(r):
        if pd.isna(r.rows): return np.nan
        a = np.concatenate(r.pts); return int(((a[:, 0] < 0) | (a[:, 0] >= r.cols) | (a[:, 1] < 0) | (a[:, 1] >= r.rows)).sum())
    k["outside"] = k.apply(outside, axis=1)
    nv = sum(len(a) for p in pj.pts for a in p)
    P(f"vertices outside the image: {int(k.outside.sum())} of {nv} | files with any: {int((k.outside > 0).sum())} (coordinates are in the pixel grid of the DICOM size {int(m.cols.mode().iloc[0])}x{int(m.rows.mode().iloc[0])}; registration still needs the overlay check)")
    key = k.dropna(subset=["image_id"]).set_index("image_id")
    for col, src in (("polygon_json", "json"), ("n_polygons", "n_poly"), ("poly_labels", "labels"), ("lesion_types", "types"), ("poly_vertices_outside", "outside")):
        m[col] = m.image_id.map(key[src])
    c1 = m[m.use & m.polygon_json.notna()]
    P("CMMD1 main-cohort breasts by lesion types (polygon labels, whitespace stripped) and label:"); P(pd.crosstab(c1.lesion_types, c1.label_name).to_string())

# ---------------------------------------------------------------- 5 write
H("5. Output")
# Columns written: see the docstring. birads is kept for description only.
cols = ["image_id", "path", "pid", "breast", "side", "view", "part", "cls", "cohort", "label", "label_name", "split", "fold", "use", "nles",
        "age_f", "density_cat", "birads", "excl", "rev_lr", "polygon_json", "n_polygons", "poly_labels", "lesion_types", "poly_vertices_outside",
        "rows", "cols", "bits", "photo", "spacing", "orient0", "view_code", "age_hdr", "qc_flags"]
m[cols].to_csv(out / "tompei_manifest.csv", index=False)
P(f"written {out / 'tompei_manifest.csv'} ({len(m)} rows, {int(m.use.sum())} usable for the task) and {out / 'tompei_manifest_report.txt'}")
P("birads is stored for description only and is never a model input.")
