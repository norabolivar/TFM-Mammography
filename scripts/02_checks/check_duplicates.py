#!/usr/bin/env python3
"""
Exact, mirrored and near-duplicate images between different patients.  Thesis: "Duplicate and repeated-exam check".

PURPOSE
  Looks for the same image appearing under two patient ids (leakage between partitions, or a woman counted twice).  Works on any
  manifest that has an image path, so it is used for CBIS-DDSM and for the TOMPEI main cohort.

INPUTS
  --manifest     manifest.csv (CBIS-DDSM) or tompei_manifest.csv (TOMPEI); needs image id, patient, split, label, view and path
  --dicom-root   folder the manifest paths are relative to
  --id-col/--patient-col/--split-col/--label-col/--view-col/--path-col   column names (defaults are the CBIS-DDSM ones)
  --query        pandas query to keep rows, e.g. "use" for the TOMPEI main cohort
  --cos          near-duplicate threshold on the descriptor cosine similarity (default 0.9)
  --reuse        skip the slow pass over the images and reuse hashes.csv / descriptors.npz from --out

OUTPUTS (in --out)
  duplicates_report.txt   everything printed
  hashes.csv              md5 of every pixel array and of its mirror
  descriptors.npz         one descriptor per image (reused by check_duplicate_pairs.py)
  near_duplicates.csv     pairs of different patients above the threshold

USAGE
  CBIS-DDSM:  python check_duplicates.py --manifest <manifest.csv> --dicom-root <cbis dicom dir> --out <dir>
  TOMPEI:     python check_duplicates.py --manifest <tompei_manifest.csv> --dicom-root <tompei images dir> --out <dir> \\
                  --id-col image_id --patient-col pid --label-col label --query "use"

HOW THE THREE TESTS WORK
  exact     md5 of the pixel array; reliable, no threshold.
  mirrored  md5 of the horizontally flipped array; catches copies stored with the other laterality.
  near      a descriptor of the breast region only (crop to tissue, 96 x 96, high-pass, edges masked, unit norm); the cosine similarity is
            about 0 to 0.3 for different women and about 1 for copies.  A plain thumbnail hash does NOT work here: images that are
            more than half black background look alike because the silhouette dominates (found the hard way on TOMPEI).
LIMITS
  * a copy that was re-cropped or re-scanned scores well below 1 (a known pair scored 0.62 and 0.78); read the gap in the list of
    the 25 highest similarities rather than relying on the threshold, and look at the images of any pair that stands out
  * repeat exams of one woman whose images look different cannot be found by any image comparison
  * the first pass reads every image (about 15 to 20 minutes for CBIS-DDSM, mostly disk reading)
"""
import argparse, hashlib, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pydicom
from scipy.ndimage import uniform_filter, binary_erosion

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--dicom-root", required=True); ap.add_argument("--out", default="dup_out")
ap.add_argument("--id-col", default="img"); ap.add_argument("--patient-col", default="patient"); ap.add_argument("--split-col", default="split")
ap.add_argument("--label-col", default="mal"); ap.add_argument("--view-col", default="view"); ap.add_argument("--path-col", default="path")
ap.add_argument("--query", default=None, help="pandas query to keep rows, e.g. 'use' for the TOMPEI main cohort")
ap.add_argument("--cos", type=float, default=0.9, help="near-duplicate: cosine similarity of descriptors at or above this")
ap.add_argument("--reuse", action="store_true", help="reuse hashes.csv and descriptors.npz from --out")
args = ap.parse_args()
out = Path(args.out); out.mkdir(exist_ok=True, parents=True)

# Report file: every line printed is also written to duplicates_report.txt (the source of the numbers quoted in the thesis).
log = open(out / "duplicates_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
P("# command: " + " ".join(sys.argv))
P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__ + " | pydicom " + pydicom.__version__)

# Manifest with common column names (the dataset-specific names are mapped here).
m = pd.read_csv(args.manifest)
if args.query: m = m.query(args.query).reset_index(drop=True)
m = m.rename(columns={args.id_col: "img", args.patient_col: "patient", args.split_col: "split", args.label_col: "label",
                      args.view_col: "view", args.path_col: "path"})
N = 96     # side of the square descriptor

def descriptor(a):
    """Unit-norm descriptor of the breast region: block-mean to a coarse grid, crop to tissue, resize to N x N, remove the local mean
    (high-pass) inside the tissue interior, normalise. Insensitive to the silhouette and to differences in framing."""
    f = max(1, min(a.shape) // 192)                                         # coarse factor: short side about 192
    hh, ww = a.shape[0] // f * f, a.shape[1] // f * f
    c = a[:hh, :ww].astype(np.float32).reshape(hh // f, f, ww // f, f).mean((1, 3))
    ys, xs = np.nonzero(c > 0.1 * np.percentile(c, 99))
    if len(ys): c = c[ys.min():ys.max() + 1, xs.min():xs.max() + 1]          # crop to the tissue bounding box
    k = int(np.ceil(N / min(c.shape)))
    if k > 1: c = np.kron(c, np.ones((k, k), np.float32))                    # guard for very small crops
    ri = np.linspace(0, c.shape[0], N + 1).round().astype(int); ci = np.linspace(0, c.shape[1], N + 1).round().astype(int)
    t = np.add.reduceat(np.add.reduceat(c, ri[:-1], axis=0), ci[:-1], axis=1) / np.outer(np.diff(ri), np.diff(ci))
    tissue = t > 0.1 * np.percentile(t, 99)
    # high-pass with a normalised box filter (only tissue pixels count), so the silhouette edge does not dominate the descriptor
    blur = uniform_filter(t * tissue, 9, mode="constant") / np.maximum(uniform_filter(tissue.astype(np.float32), 9, mode="constant"), 1e-6)
    hp = (t - blur) * binary_erosion(tissue, iterations=4)                   # local structure inside the tissue only
    n = np.linalg.norm(hp)
    return (hp / n if n > 0 else hp).astype(np.float32)

# ---------------------------------------------------------------- pass over the images (slow part)
hf, tf = out / "hashes.csv", out / "descriptors.npz"
if args.reuse and hf.exists() and tf.exists():
    h = pd.read_csv(hf); D = np.load(tf)["D"].astype(np.float32)
else:
    root, rows, D = Path(args.dicom_root), [], []
    for n, r in enumerate(m.itertuples(), 1):
        a = pydicom.dcmread(root / str(r.path).replace("\\", "/")).pixel_array
        rows.append(dict(img=r.img, h=hashlib.md5(a.tobytes()).hexdigest(),
                         hflip=hashlib.md5(np.ascontiguousarray(a[:, ::-1]).tobytes()).hexdigest()))
        D.append(descriptor(a).ravel())
        if n % 500 == 0: P(f"{n}/{len(m)} images read")
    D = np.array(D)
    h = m[["img", "patient", "view", "split", "label"]].merge(pd.DataFrame(rows), on="img")
    h.to_csv(hf, index=False); np.savez_compressed(tf, D=D.astype(np.float16))

P(f"images {len(h)} | patients {h.patient.nunique()}")

# ---------------------------------------------------------------- 1 exact duplicates
# Same pixel array under different image ids. (The same mammogram listed twice in the CBIS CSVs is already one image in the manifest.)
g = h.groupby("h").img.nunique(); grp = h[h.h.isin(g[g > 1].index)]
if len(grp):
    s = grp.groupby("h").agg(n=("img", "nunique"), patients=("patient", "nunique"), splits=("split", lambda x: "+".join(sorted(set(x)))))
    n_span = int(s.splits.str.contains("+", regex=False).sum())     # groups whose images sit in more than one split
    P(f"exact duplicate groups: {len(s)} | across different patients: {int((s.patients > 1).sum())} | spanning splits: {n_span}")
    P(grp.sort_values("h")[["h", "img", "patient", "view", "split", "label"]].head(20).to_string())
else: P("exact duplicate groups: 0")

# ---------------------------------------------------------------- 2 mirrored duplicates
# The pixel array of one image equals the mirrored array of another.
mir = h.merge(h, left_on="h", right_on="hflip"); mir = mir[mir.img_x != mir.img_y]
P(f"mirrored duplicate pairs: {len(mir) // 2} | of different patients: {int((mir.patient_x != mir.patient_y).sum()) // 2}")
if len(mir): P(mir[["img_x", "img_y", "patient_x", "patient_y", "split_x", "split_y"]].head(10).to_string())

# ---------------------------------------------------------------- 3 near duplicates
# Cosine similarity of the descriptors (plain and mirrored); only pairs from different patients count.
Df = D.reshape(-1, N, N)[:, :, ::-1].reshape(len(D), -1)                      # mirrored descriptors
C, Cm = D @ D.T, D @ Df.T
sim = np.maximum(C, Cm)
pat = h.patient.to_numpy(dtype=object)                                         # plain arrays: newer pandas string columns do not broadcast
img_ids, split_ids = h.img.to_numpy(dtype=object), h.split.to_numpy(dtype=object)
cross = np.where(pat[:, None] == pat[None, :], -1.0, sim)
nn = cross.max(1)
P("nearest neighbour similarity (different patient), percentiles 50/90/99/100:", np.percentile(nn, [50, 90, 99, 100]).round(3).tolist())
top = np.sort(cross[np.triu(np.ones_like(cross, dtype=bool), 1)])[::-1][:25]
P("25 highest pair similarities:", top.round(3).tolist(), "-> look for a gap between copies (near 1) and the rest")
i, j = np.where(np.triu(cross >= args.cos, 1))
p = pd.DataFrame(dict(a=img_ids[i], b=img_ids[j], pa=pat[i], pb=pat[j], sa=split_ids[i], sb=split_ids[j],
                      cos=sim[i, j], mirrored=Cm[i, j] > C[i, j])).sort_values("cos", ascending=False)
P(f"near-duplicate pairs (cosine >= {args.cos}): {len(p)} | different patients across splits: {int((p.sa != p.sb).sum())}")
P(p.head(20).to_string()); p.to_csv(out / "near_duplicates.csv", index=False)
P("report:", out / "duplicates_report.txt")
