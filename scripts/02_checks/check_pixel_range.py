#!/usr/bin/env python3
"""
Pixel value range of a sample of images, and of every image whose bit depth differs from the rest.  Thesis: "Acquisition and demographic signatures".

PURPOSE
  Decides how intensities can be scaled before any image is processed: how much of the stored range the data use, how many gray levels
  they have, how much of the image is exactly zero (background), and whether images with an odd bit depth (the two 16-bit TOMPEI images
  of D1-1343) are comparable with the others once expressed as a fraction of their range.

INPUTS
  --manifest      manifest.csv (CBIS-DDSM) or tompei_manifest.csv (TOMPEI); needs a path column and, for --odd-bits, a bits column
  --dicom-root    folder the manifest paths are relative to
  --n             number of random images (default 100)
  --odd-bits      also include every image whose bits value differs from the most common one
  --query         pandas query to restrict the images, e.g. "use" for the TOMPEI main cohort
  --id-col        image id column (default: image_id if present, else img)
OUTPUTS (next to the manifest, or in --out)
  pixel_range_report.txt   everything printed
  pixel_range_stats.csv    one row per image: bits, max, percentiles, zero fraction, gray levels (absolute and relative to the range)
HOW TO READ IT
  Relative columns divide by 2^bits - 1. A 99th percentile near 0.8 or more means fixed scaling by bit depth keeps good contrast.
  Few distinct levels (a few hundred or thousand) in a 16-bit container suggest a stretched lower-bit source.
USAGE
  python check_pixel_range.py --manifest <manifest.csv> --dicom-root <dicom dir> --n 100
  python check_pixel_range.py --manifest <tompei_manifest.csv> --dicom-root <tompei dir> --n 5 --odd-bits --query "use"
"""
import argparse, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pydicom

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--dicom-root", required=True); ap.add_argument("--out", default=None)
ap.add_argument("--n", type=int, default=100); ap.add_argument("--odd-bits", action="store_true")
ap.add_argument("--query", default=None); ap.add_argument("--id-col", default=None); ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()
out = Path(args.out) if args.out else Path(args.manifest).parent; out.mkdir(exist_ok=True, parents=True)
log = open(out / "pixel_range_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
P("# command: " + " ".join(sys.argv))
P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__ + " | pydicom " + pydicom.__version__)

m = pd.read_csv(args.manifest)
if args.query: m = m.query(args.query)
idc = args.id_col or ("image_id" if "image_id" in m else "img")
sel = m.sample(min(args.n, len(m)), random_state=args.seed)
if args.odd_bits and "bits" not in m:
    P("WARNING: --odd-bits needs a 'bits' column in the manifest; skipped")
if args.odd_bits and "bits" in m:
    common = m.bits.mode().iloc[0]
    odd = m[m.bits != common]                           # images whose bit depth differs from the most common one
    P(f"most common bit depth: {common} | images with another bit depth: {len(odd)}")
    sel = pd.concat([odd, sel[~sel[idc].isin(odd[idc])]])
P(f"images read: {len(sel)}")

rows = []
for r in sel.itertuples():
    ds = pydicom.dcmread(Path(args.dicom_root) / str(r.path).replace("\\", "/")); a = ds.pixel_array
    bits = int(ds.get("BitsStored", 16)); maxv = max(2 ** bits - 1, int(a.max()))      # range of the stored values
    nz = a[a > 0]
    rows.append(dict(id=getattr(r, idc), bits=bits, dtype=str(a.dtype), max=int(a.max()), p1=float(np.percentile(a, 1)), p50_nonzero=float(np.percentile(nz, 50)) if nz.size else 0.0,
                     p99=float(np.percentile(a, 99)), p999=float(np.percentile(a, 99.9)), frac_zero=round(float((a == 0).mean()), 3),
                     distinct=int(np.count_nonzero(np.bincount(a.ravel(), minlength=maxv + 1))),
                     max_rel=a.max() / maxv, p99_rel=np.percentile(a, 99) / maxv, p999_rel=np.percentile(a, 99.9) / maxv, p50nz_rel=(np.percentile(nz, 50) / maxv if nz.size else 0.0)))
d = pd.DataFrame(rows); d.to_csv(out / "pixel_range_stats.csv", index=False)
if len(d) <= 30:
    P(d.round(3).to_string(index=False))
else:
    P("relative to the stored range (value / (2^bits - 1)):"); P(d[["max_rel", "p99_rel", "p999_rel", "p50nz_rel"]].describe().round(3).to_string())
    P("\nzero fraction and distinct gray levels:"); P(d[["frac_zero", "distinct"]].describe().round(3).to_string())
P("\nreport:", out / "pixel_range_report.txt")
