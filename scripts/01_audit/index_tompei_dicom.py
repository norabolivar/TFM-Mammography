#!/usr/bin/env python3
"""Index of the TOMPEI-CMMD DICOM images and join to the breast table.  Thesis: "TOMPEI-CMMD images and annotations".

PURPOSE
  Reads the header of every DICOM file (pixel data are not loaded), derives patient, side and view, joins the images to the breast
  table of audit_tompei_clinical.py, and reports what joins and what does not.

INPUTS
  --dicom-root   TOMPEI images, layout <patient>/<study>/<series>/<uuid>.dcm (file names carry no information)
  --breasts      tompei_breasts.csv from audit_tompei_clinical.py
  --dump         number of files whose complete header is written to tompei_header_dump.txt (default 3)

OUTPUTS (in --out)
  tompei_dicom_report.txt     everything printed
  tompei_images_index.csv     one row per DICOM file with header fields and the joined breast fields
  tompei_header_dump.txt      all non-pixel tags of the first --dump files (to look for tags the script does not use)

USAGE
  python index_tompei_dicom.py --dicom-root <tompei images dir> --breasts <tompei_breasts.csv> --out <dir>

HOW THE FIELDS ARE DERIVED
  patient = PatientID; side = ImageLaterality; view = ViewCodeSequence (no ViewPosition tag exists): SNOMED 399162004 = cranio-caudal,
  399368009 = medio-lateral oblique. PatientOrientation (A/P) and PatientAge are stored for cross-checks only.
LIMITS
  * the split is NOT changed here; build_tompei_manifest.py inherits it
  * header agreement is metadata agreeing with metadata; whether the pixels are oriented as labelled is checked by process_dataset.py
"""
import argparse, re
from pathlib import Path
import pandas as pd
import pydicom

ap = argparse.ArgumentParser()
ap.add_argument("--dicom-root", required=True)
ap.add_argument("--breasts", required=True)
ap.add_argument("--out", default="tompei_out")
ap.add_argument("--dump", type=int, default=3)
args = ap.parse_args()
out = Path(args.out); out.mkdir(exist_ok=True, parents=True)
log = open(out / "tompei_dicom_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
def H(t): P("\n" + "=" * 72 + "\n" + t + "\n" + "=" * 72)

# Run banner: the first lines of every report say what was run, when, and with which library versions,
# so a report can be traced back to the exact command and environment that produced it.
import platform, sys, time
P("# command: " + " ".join(sys.argv))
P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | pandas " + pd.__version__ + " | pydicom " + pydicom.__version__)

# View from the DICOM headers. TOMPEI files have no ViewPosition tag, so the view comes from ViewCodeSequence (code meaning stored
# in the file), then from series description and comments as fallbacks.
def view_of(ds):
    """CC or MLO from ViewPosition first, then the view code, series description and comments; '' if none."""
    c = [ds.get("ViewPosition")] + [getattr(i, "CodeMeaning", None) for i in (ds.get("ViewCodeSequence") or [])]
    c += [ds.get("SeriesDescription"), ds.get("ImageComments")]
    for x in c:
        v = str(x or "").upper()
        if "MLO" in v or "OBLIQUE" in v: return "MLO"
        if "CC" in v or "CRANIO" in v: return "CC"
    return ""

def seq0(ds, attr):
    """Attribute of the first ViewCodeSequence item ('' if absent)."""
    s_ = ds.get("ViewCodeSequence")
    return str(getattr(s_[0], attr, "")) if s_ else ""

# ---------------------------------------------------------------- 1 read headers
H("1. DICOM headers")
# Reads every header without the pixel data. File names are UUIDs: patient comes from the header, side from ImageLaterality,
# view from ViewCodeSequence. Also reports sizes, bit depths, pixel spacing, orientation tag against side, images per breast.
root = Path(args.dicom_root)
files = sorted(root.rglob("*.dcm"))
if not files: raise SystemExit("no .dcm files under " + str(root))
dump, rows = open(out / "tompei_header_dump.txt", "w", encoding="utf-8"), []
for n, f in enumerate(files):
    ds = pydicom.dcmread(f, stop_before_pixels=True, force=True)
    rel = f.relative_to(root)
    if n < args.dump:
        dump.write(f"## {rel}\n" + "".join(f"{e.keyword or e.tag}: {str(e.value)[:100]}\n" for e in ds) + "\n")
    sp = ds.get("PixelSpacing", ds.get("ImagerPixelSpacing"))
    rows.append(dict(path=str(rel), folder=rel.parts[0], pid=str(ds.get("PatientID", "") or rel.parts[0]).strip(),
                     sop=str(ds.get("SOPInstanceUID", "")), lat=str(ds.get("ImageLaterality", ds.get("Laterality", "")) or "").strip().upper()[:1],
                     view_raw=str(ds.get("ViewPosition", "")), view=view_of(ds), view_code=seq0(ds, "CodeValue"),
                     view_meaning=seq0(ds, "CodeMeaning")[:40], orient0=str((ds.get("PatientOrientation") or [""])[0]),
                     age_hdr=pd.to_numeric(re.sub(r"\D", "", str(ds.get("PatientAge", "") or "")), errors="coerce"), rows=int(ds.get("Rows", 0)), cols=int(ds.get("Columns", 0)),
                     photo=str(ds.get("PhotometricInterpretation", "")), bits=ds.get("BitsStored"),
                     spacing=None if sp is None else tuple(round(float(v), 4) for v in sp),
                     maker=str(ds.get("Manufacturer", "")), model=str(ds.get("ManufacturerModelName", "")),
                     series_desc=str(ds.get("SeriesDescription", ""))[:60], comments=str(ds.get("ImageComments", ""))[:60]))
ix = pd.DataFrame(rows)
ix["part"] = ix.pid.str[:2].map({"D1": "CMMD1", "D2": "CMMD2"})
ix["breast"] = ix.pid + "_" + ix.lat
P(f"files {len(ix)} | patients {ix.pid.nunique()} | by part: {ix.groupby('part').size().to_dict()} | PatientID != folder: {int((ix.pid != ix.folder).sum())}")
P("ImageLaterality:", ix.lat.replace("", "MISSING").value_counts().to_dict())
P("ViewPosition raw (top 10):", ix.view_raw.replace("", "MISSING").value_counts().head(10).to_dict())
P("view used:", ix.view.replace("", "MISSING").value_counts().to_dict(), "| rows with raw view != used view:", int(((ix.view_raw.str.upper() != ix.view) & (ix.view_raw != "")).sum()))
P("view code (first ViewCodeSequence item) vs view used:"); P(pd.crosstab(ix.view_code.replace("", "MISSING"), ix.view.replace("", "MISSING")).to_string())
P("meaning stored with each code:", ix.groupby("view_code").view_meaning.first().to_dict())
exp = ix.lat.map({"R": "P", "L": "A"})
P("PatientOrientation first value (as displayed: A = chest wall on the left, P = on the right) vs ImageLaterality:")
P(pd.crosstab(ix.orient0.replace("", "MISSING"), ix.lat.replace("", "MISSING")).to_string())
P("images whose orientation contradicts the side (L expects A, R expects P):", int((ix.orient0.isin(["A", "P"]) & (ix.orient0 != exp)).sum()))
P("duplicate SOPInstanceUID:", int(ix.sop.duplicated().sum()))
P("sizes (top 8):", ix[["rows", "cols"]].value_counts().head(8).to_dict(), "| distinct:", ix[["rows", "cols"]].drop_duplicates().shape[0])
P("photometric:", ix.photo.value_counts().to_dict(), "| bits:", ix.bits.value_counts().to_dict(), "| spacing missing:", int(ix.spacing.isna().sum()),
  "| distinct spacings:", ix.spacing.nunique())
P("manufacturer/model:", ix.groupby(["maker", "model"]).size().to_dict())
P("series description (top 5):", ix.series_desc.value_counts().head(5).to_dict(), "| image comments (top 5):", ix.comments.value_counts().head(5).to_dict())
P("(see tompei_header_dump.txt for every tag: look for the breast class tag the README says is in the image names)")
P("images per patient:", ix.groupby("pid").size().value_counts().sort_index().to_dict())
P("images per breast (patient + header side):", ix.groupby("breast").size().value_counts().sort_index().to_dict())
P("views per breast:", ix.groupby("breast").view.agg(lambda s: "+".join(sorted(s))).value_counts().to_dict())

# ---------------------------------------------------------------- 2 join to the workbook
H("2. Join to the workbook (patient + header side)")
# Join to the breast table by patient + header side. Reports images without a workbook breast, workbook breasts without images
# (and which classes they are), images per breast by cohort, and the agreement of the header age with the workbook age.
br = pd.read_csv(args.breasts)
j = ix.merge(br, on="breast", how="left", indicator=True, suffixes=("", "_wb"))
um = j[j._merge == "left_only"]
P(f"images whose breast is not in the workbook: {len(um)} (breasts: {um.breast.nunique()})")
nb = br[~br.breast.isin(ix.breast)]
P(f"workbook breasts without any image: {len(nb)}")
P(pd.crosstab([nb.part, nb.cls], nb.cohort.fillna("NA")).to_string() if len(nb) else "none")
pairs = um.groupby("pid").lat.first().rename("dicom_side").to_frame().join(nb.groupby("id").side.agg(",".join).rename("workbook_side_without_images"), how="inner")
P(f"patients with an image side that the workbook lacks AND a workbook side with no image (suspected side label errors): {len(pairs)}")
P(pairs.head(15).to_string())
d1 = j[(j.part == "CMMD1") & (j._merge == "both")]
P(f"CMMD1 images in the workbook: {len(d1)} (thesis quotes 2,214 for CMMD1) | by cohort: {d1.cohort.value_counts().to_dict()}")
ag = d1.dropna(subset=["age_hdr", "age_f"])
P(f"header PatientAge vs workbook age (CMMD1 images): differ by more than 1 year in {int(((ag.age_hdr - ag.age_f).abs() > 1).sum())} of {len(ag)}")
P("images per breast by cohort, CMMD1:"); P(pd.crosstab(d1.groupby("breast").cohort.first(), d1.groupby("breast").size()).to_string())
P("view completeness of main-cohort breasts (CC+MLO = both views present):")
P(d1[d1.cohort == "main"].groupby("breast").view.agg(lambda s: "+".join(sorted(s))).value_counts().to_string())
P("main-cohort images by label and view:"); P(pd.crosstab(d1[d1.cohort == "main"].label, d1[d1.cohort == "main"].view.replace("", "MISSING")).to_string())

# ---------------------------------------------------------------- 3 known laterality errors
H("3. Breasts the workbook flags as 'Reversed left and right'")
# The workbook flags 13 breasts as reversed left/right. Shows whether images exist under those keys; the pixel-based
# orientation check (process_dataset.py) decides whether the headers are already corrected.
rv = br[br.rev_lr.notna()].breast
fl = ix[ix.breast.isin(rv)]
P("images found under these breast keys:"); P(fl[["breast", "view", "lat", "path"]].sort_values("breast").to_string() if len(fl) else "none")
P("flagged breasts with no image under that side (header may already be corrected, or the other side holds them):",
  sorted(set(rv) - set(ix.breast)))
j.drop(columns="_merge").to_csv(out / "tompei_images_index.csv", index=False)
P("\nwritten:", out / "tompei_images_index.csv", out / "tompei_dicom_report.txt", out / "tompei_header_dump.txt")
