#!/usr/bin/env python3
"""
First look at the TOMPEI-CMMD lesion annotation files (JSON).  Thesis: "TOMPEI-CMMD images and annotations".

PURPOSE
  Discovers what the JSON files contain (key paths) and measures the lesion polygons: how many per file, vertices, area and the range
  of the coordinates.  The join of the polygons to the images and to the workbook is done by build_tompei_manifest.py; this script
  only describes the files and writes the polygon table that audit_tompei_clinical.py can compare with the workbook.

INPUTS
  --json-root   folder with the annotation files (names like D1-0001_MLO_R_AnnotationFile.json: patient, view and side)
  --poly-key    key that holds the polygon vertices (default cgPoints, a list of {x, y} dictionaries)

OUTPUTS (in --out)
  tompei_report.txt      everything printed
  tompei_polygons.csv    one row per polygon: file, patient id, number of vertices, bounding box, area (pixels^2)

USAGE
  python audit_tompei.py --json-root <TOMPEI annotation dir> --out <dir>

LIMITS
  * coordinates are in the pixel grid of the DICOM images (checked in build_tompei_manifest.py); whether the contours sit on the
    visible lesions (registration) needs an overlay check, which this script does not do
  * an earlier version also tried to match the JSON files to the DICOMs and to read the clinical workbook; both are done better by
    build_tompei_manifest.py and audit_tompei_clinical.py and were removed
"""
import argparse, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--json-root", required=True)
ap.add_argument("--out", default="tompei_out")
ap.add_argument("--poly-key", default="cgPoints")
args = ap.parse_args()

out = Path(args.out); out.mkdir(exist_ok=True, parents=True)
log = open(out / "tompei_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
def H(t): P("\n" + "=" * 72 + "\n" + t + "\n" + "=" * 72)

# Run banner: command, time and library versions at the top of every report.
import platform, time
P("# command: " + " ".join(sys.argv))
P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)

PID = re.compile(r"(D[12]-\d{3,4})")          # patient id as it appears in the file names (D1 = CMMD1, D2 = CMMD2)

def polys(o, key):
    """Yield every polygon (list of {x, y} dictionaries) stored under `key`, wherever it is nested."""
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key and isinstance(v, list) and v:
                if isinstance(v[0], dict): yield v                       # one polygon
                elif isinstance(v[0], list): yield from (p for p in v if p)   # several polygons
            else: yield from polys(v, key)
    elif isinstance(o, list):
        for v in o: yield from polys(v, key)

def schema(o, pre=""):
    """Yield the key paths of a JSON object, with the value type, e.g. '[].cgPoints[].x: float'."""
    if isinstance(o, dict):
        for k, v in o.items(): yield from schema(v, f"{pre}.{k}" if pre else k)
    elif isinstance(o, list):
        yield f"{pre}[] (len>0)" if o else f"{pre}[] (empty)"
        for v in o[:1]: yield from schema(v, pre + "[]")
    else: yield f"{pre}: {type(o).__name__}"

# ---------------------------------------------------------------- 1 files and schema
H("1. JSON files and schema")
# Which keys exist and in how many files. Look here first: view, side or lesion class stored inside the JSON would show up as a key.
files = sorted(Path(args.json_root).rglob("*.json"))
if not files: sys.exit("no .json files found")
P("json files:", len(files), "| example paths:", [str(f.relative_to(args.json_root)) for f in files[:3]])
data, sc = {}, Counter()
for f in files:
    try: data[f] = json.load(open(f, encoding="utf-8"))
    except Exception as e: P("unreadable:", f, e); continue
    sc.update(set(schema(data[f])))
P("key paths (count of files containing them, first 40):")
for k, v in sc.most_common(40): P(f"  {v:5d}  {k}")

# ---------------------------------------------------------------- 2 polygons
H(f"2. Polygons ('{args.poly_key}')")
# One row per polygon. Area uses the shoelace formula. The coordinate range should fit inside the image grid (a few vertices just
# outside the border are expected from annotation overshoot).
rows = []
for f, j in data.items():
    ps = list(polys(j, args.poly_key))
    pid = (PID.search(str(f)) or [None])[0]
    for i, p in enumerate(ps):
        xy = np.array([[q["x"], q["y"]] for q in p], float)
        x, y = xy[:, 0], xy[:, 1]
        rows.append(dict(file=str(f), stem=f.stem, pid=pid, poly=i, n_pts=len(xy), xmin=x.min(), xmax=x.max(), ymin=y.min(),
                         ymax=y.max(), area=0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))))
pg = pd.DataFrame(rows)
nf = pg.file.nunique() if len(pg) else 0
P(f"files with at least one polygon: {nf} of {len(data)} | polygons: {len(pg)}")
if len(pg):
    P("polygons per file:", pg.groupby("file").size().value_counts().sort_index().to_dict())
    P("vertices per polygon:", pg.n_pts.describe().round(1).to_dict())
    P("area (px^2):", pg.area.describe().round(0).to_dict())
    P(f"coordinate range: x {pg.xmin.min():.1f} to {pg.xmax.max():.1f}, y {pg.ymin.min():.1f} to {pg.ymax.max():.1f}")
    P("polygons with fewer than 3 vertices or zero area:", int(((pg.n_pts < 3) | (pg.area == 0)).sum()))
    P("patient ids parsed from paths:", pg.pid.notna().sum(), "of", len(pg), "| unique:", pg.pid.nunique())
    pg.to_csv(out / "tompei_polygons.csv", index=False)
P("\nreport:", out / "tompei_report.txt")
