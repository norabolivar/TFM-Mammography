#!/usr/bin/env python3
"""
Patient pairs whose images match in BOTH views (repeated exams under two patient ids).  Thesis: "Duplicate and repeated-exam check".

PURPOSE
  check_duplicates.py compares single images. A same-exam duplicate matches in both views of the breast, while chance look-alikes
  (the frame layout of film images, for example) rarely do.  This script reads the descriptors saved by check_duplicates.py, keeps the
  image pairs above a low similarity, and counts for every pair of patients how many distinct views matched.

INPUTS
  --dup-dir     the --out folder of check_duplicates.py (needs hashes.csv and descriptors.npz)
  --min-cos     similarity from which an image pair is kept (default 0.5; a known re-cropped copy scored 0.62 and 0.78)
  --top         rows of the patient-pair table to print (default 20)
  --montage     N: also save side-by-side pictures of the N best image pairs (needs --manifest and --dicom-root)
  --manifest, --dicom-root, --id-col, --path-col   only for --montage

OUTPUTS (in --dup-dir)
  duplicate_pairs_report.txt   everything printed
  patient_pairs.csv            one row per patient pair: views matched, min/max similarity, images
  pair_<k>.png                 optional pictures (left image | right image) for visual confirmation

HOW TO READ IT
  views = 2 and similarity of about 0.6 or more: strong candidate, look at the pictures.  views = 1: mostly chance matches; look only at
  the highest.  Breasts with a single view cannot be confirmed this way.
USAGE
  python check_duplicate_pairs.py --dup-dir <dup folder> [--montage 6 --manifest <manifest.csv> --dicom-root <dicom dir>]
"""
import argparse, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--dup-dir", required=True); ap.add_argument("--min-cos", type=float, default=0.5); ap.add_argument("--top", type=int, default=20)
ap.add_argument("--montage", type=int, default=0); ap.add_argument("--manifest", default=None); ap.add_argument("--dicom-root", default=None)
ap.add_argument("--id-col", default="img"); ap.add_argument("--path-col", default="path")
args = ap.parse_args()
out = Path(args.dup_dir)
log = open(out / "duplicate_pairs_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
P("# command: " + " ".join(sys.argv))
P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)

# Descriptors saved by check_duplicates.py (N = 96 is the descriptor side used there).
N = 96
h = pd.read_csv(out / "hashes.csv"); D = np.load(out / "descriptors.npz")["D"].astype(np.float32)
Df = D.reshape(-1, N, N)[:, :, ::-1].reshape(len(D), -1)                       # mirrored descriptors
sim = np.maximum(D @ D.T, D @ Df.T)
pat = h.patient.to_numpy(dtype=object); view = h.view.to_numpy(dtype=object); img = h.img.to_numpy(dtype=object)
# Only pairs of DIFFERENT patients and the SAME view are comparable.
sim = np.where((pat[:, None] != pat[None, :]) & (view[:, None] == view[None, :]), sim, -1)
i, j = np.where(np.triu(sim >= args.min_cos, 1))
c = pd.DataFrame(dict(a=img[i], b=img[j], pa=pat[i], pb=pat[j], view=view[i], cos=sim[i, j]))
P(f"images {len(h)} | image pairs of different patients with the same view and cosine >= {args.min_cos}: {len(c)}")
if not len(c): P("no pairs above the threshold"); sys.exit(0)

# One row per patient pair: how many distinct views matched, and how well.
pp = (c.groupby(["pa", "pb"]).agg(views=("view", "nunique"), min_cos=("cos", "min"), max_cos=("cos", "max"),
                                  imgs=("a", lambda s: ", ".join(s))).reset_index().sort_values(["views", "max_cos"], ascending=False))
P("patient pairs by number of matched views:", pp.views.value_counts().sort_index().to_dict())
P(pp.head(args.top).to_string(index=False))
pp.to_csv(out / "patient_pairs.csv", index=False)

# ---------------------------------------------------------------- optional pictures for visual confirmation
if args.montage:
    if not (args.manifest and args.dicom_root): sys.exit("--montage needs --manifest and --dicom-root")
    import pydicom
    from PIL import Image, ImageDraw
    man = pd.read_csv(args.manifest).set_index(args.id_col)
    def small(i):
        """Subsampled 8-bit picture for display (percentile stretch)."""
        a = pydicom.dcmread(Path(args.dicom_root) / str(man.loc[i, args.path_col]).replace("\\", "/")).pixel_array
        a = a[::max(1, min(a.shape) // 400), ::max(1, min(a.shape) // 400)].astype(np.float32)
        lo, hi = np.percentile(a, [0.5, 99.5]); return np.clip((a - lo) / max(hi - lo, 1), 0, 1) * 255
    for k, r in enumerate(c.sort_values("cos", ascending=False).head(args.montage).itertuples()):
        ia, ib = Image.fromarray(small(r.a).astype(np.uint8)), Image.fromarray(small(r.b).astype(np.uint8))
        H = max(ia.height, ib.height); canvas = Image.new("L", (ia.width + ib.width + 10, H + 24), 40)
        canvas.paste(ia, (0, 24)); canvas.paste(ib, (ia.width + 10, 24))
        ImageDraw.Draw(canvas).text((4, 4), f"{r.a}  |  {r.b}  |  cosine {r.cos:.3f}", fill=255)
        canvas.save(out / f"pair_{k}.png")
    P(f"saved {min(args.montage, len(c))} pair pictures in {out}")
P("report:", out / "duplicate_pairs_report.txt")
