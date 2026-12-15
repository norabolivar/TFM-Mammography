#!/usr/bin/env python3
"""
Blinded orientation review set: images shown without any label, in random order, plus an HTML page to answer quickly.  Thesis: "Orientation".

PURPOSE
  The pixel-based chest-wall estimate (used in arm B) must be validated by eye under a protocol fixed before the review: for every image
  the reviewer says on which side of the DISPLAYED (raw, unflipped) image the chest wall lies (left, right or unclear), without seeing file
  names, labels, estimates or the CSV side.  This script draws the sample, writes the anonymised images and a key kept apart.

SAMPLE (the protocol)
  Per dataset, images are grouped by how the estimators compare with the final pixel estimate:
    all agree | final != CSV/header only | final != stage 2 only | final != CSV/header and stage 2     (+ 'known reversed' for TOMPEI: the 16
    CMMD2 images flagged in the workbook, all of them).
  Up to --n-per-type images of each disagreement type and --n-agree random images where all agree.  Images listed in --exclusions are skipped.

INPUTS
  --cbis-manifest / --tompei-manifest   final processed_manifest.csv of each dataset (either or both)
  --cbis-dicom-root / --tompei-dicom-root   the folders the manifest paths are relative to
  --exclusions   manifests/exclusions.csv (id,dataset,reason), optional
  --out          review folder (default results/03_processing/review): blind/ (images, review.html, answers_template.csv) and
                 blind_key/ (key.csv, strata.csv: DO NOT OPEN before the review is finished)
  --dry-run      only print the sample sizes
OUTPUTS
  blind/images/R0001.png ...   raw images, percentile-stretched, downsampled, no text added
  blind/review.html            open in a browser: keys L / R / U to answer, B to go back; answers are kept in the browser; the button
                               'Download answers.csv' saves them
  blind_key/key.csv, strata.csv   the key and the population size of each type (needed to weight the accuracy)
  blind_review_report.txt         the sample sizes
THEN
  python scripts/03_processing/score_blind_review.py --answers <answers.csv> --key results/03_processing/review/blind_key/key.csv --strata ...
NOTE
  Burned-in letters such as 'LCC' still show in the raw images (they name the breast side, not the chest-wall side); the reviewer judges the
  anatomy: the straight chest-wall edge, the nipple pointing away from it and, on MLO views, the pectoral muscle triangle in the upper corner.
"""
import argparse, platform, sys, time, json
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--cbis-manifest"); ap.add_argument("--cbis-dicom-root"); ap.add_argument("--tompei-manifest"); ap.add_argument("--tompei-dicom-root")
ap.add_argument("--exclusions", default=None); ap.add_argument("--out", default="results/03_processing/review")
ap.add_argument("--n-per-type", type=int, default=60); ap.add_argument("--n-agree", type=int, default=100)
ap.add_argument("--seed", type=int, default=42); ap.add_argument("--max-side", type=int, default=1000); ap.add_argument("--dry-run", action="store_true")
args = ap.parse_args()
out = Path(args.out); (out / "blind" / "images").mkdir(parents=True, exist_ok=True); (out / "blind_key").mkdir(parents=True, exist_ok=True)
log = open(out / "blind_review_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
P("# command: " + " ".join(sys.argv))
P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)
rng = np.random.RandomState(args.seed)
excl = pd.read_csv(args.exclusions) if args.exclusions and Path(args.exclusions).exists() else pd.DataFrame(columns=["id", "dataset"])

picked, strata = [], []
for ds, mf, root in (("cbis", args.cbis_manifest, args.cbis_dicom_root), ("tompei", args.tompei_manifest, args.tompei_dicom_root)):
    if not mf: continue
    d = pd.read_csv(mf); d = d[~d.id.isin(excl[excl.dataset == ds].id)].copy()
    d["csv_ok"] = d.side == d.chest_final; s2 = d.chest_stage2 == d.chest_final
    d["type"] = np.select([d.csv_ok & s2, ~d.csv_ok & s2, d.csv_ok & ~s2], ["all agree", "final != CSV/header only", "final != stage2 only"], "final != CSV/header and stage2")
    if ds == "tompei" and "known_reversed" in d: d.loc[d.known_reversed.astype(bool), "type"] = "known reversed"
    P(f"\n{ds}: {len(d)} images after exclusions | types: {d.type.value_counts().to_dict()}")
    for t, g in d.groupby("type"):
        n = len(g) if t == "known reversed" else min(len(g), args.n_agree if t == "all agree" else args.n_per_type)
        s = g.sample(n, random_state=args.seed) if n < len(g) else g
        picked.append(s.assign(dataset=ds, root=root)); strata.append(dict(dataset=ds, type=t, N_population=len(g), n_sampled=n))
st = pd.DataFrame(strata); P("\nsample sizes:"); P(st.to_string(index=False)); P(f"total images to review: {int(st.n_sampled.sum())}")
if args.dry_run or not picked: P("(dry run: nothing written)"); sys.exit(0)

allp = pd.concat(picked).sample(frac=1, random_state=args.seed).reset_index(drop=True)          # random order
allp["code"] = ["R%04d" % (i + 1) for i in range(len(allp))]
import pydicom
from PIL import Image
for r in allp.itertuples():
    a = pydicom.dcmread(Path(r.root) / str(r.path).replace("\\", "/")).pixel_array.astype(np.float32)
    f = int(np.ceil(max(a.shape) / args.max_side)); a = a[::f, ::f]
    lo, hi = np.percentile(a, [0.5, 99.5]); Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)).save(out / "blind" / "images" / (r.code + ".png"))
allp[["code", "dataset", "id", "type", "side", "chest_final", "chest_stage2", "header_chest", "split"]].to_csv(out / "blind_key" / "key.csv", index=False)
st.to_csv(out / "blind_key" / "strata.csv", index=False)
pd.DataFrame(dict(code=allp.code, answer="", notes="")).to_csv(out / "blind" / "answers_template.csv", index=False)
html = """<!doctype html><meta charset="utf-8"><title>Blind review</title>
<style>body{font-family:sans-serif;background:#111;color:#eee;text-align:center}img{max-height:84vh;max-width:96vw}button{font-size:18px;margin:5px;padding:8px 16px}</style>
<div id="info" style="margin:6px"></div><img id="im"><div>
<button onclick="ans('L')">Chest wall LEFT (L)</button><button onclick="ans('R')">Chest wall RIGHT (R)</button><button onclick="ans('U')">Unclear (U)</button>
<button onclick="go(-1)">Back (B)</button><button onclick="exportCsv()">Download answers.csv</button></div>
<script>
const codes = __CODES__; const KEY = "blind_review_" + codes.length + "_" + codes[0] + codes[codes.length - 1];
let A = {}; try { A = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {} let i = 0; while (i < codes.length && A[codes[i]]) i++; if (i >= codes.length) i = codes.length - 1;
function show() { const c = codes[i]; document.getElementById("im").src = "images/" + c + ".png";
  document.getElementById("info").textContent = c + "   " + (i + 1) + " / " + codes.length + "   answered: " + Object.keys(A).length + "   this one: " + (A[c] || "-"); }
function save() { try { localStorage.setItem(KEY, JSON.stringify(A)); } catch (e) {} }
function ans(v) { A[codes[i]] = v; save(); if (i < codes.length - 1) i++; show(); }
function go(d) { i = Math.max(0, Math.min(codes.length - 1, i + d)); show(); }
function exportCsv() { const rows = ["code,answer"].concat(codes.map(c => c + "," + (A[c] || ""))); const b = new Blob([rows.join("\\n")], {type: "text/csv"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = "answers.csv"; a.click(); }
document.addEventListener("keydown", e => { const k = e.key.toLowerCase(); if (k === "l") ans("L"); else if (k === "r") ans("R"); else if (k === "u") ans("U"); else if (k === "b" || e.key === "ArrowLeft") go(-1); else if (e.key === "ArrowRight") go(1); });
show();
</script>""".replace("__CODES__", json.dumps(list(allp.code)))
(out / "blind" / "review.html").write_text(html, encoding="utf-8")
P(f"\nwritten: {out / 'blind' / 'review.html'} ({len(allp)} images). Open it in a browser, answer, then download answers.csv.")
P(f"keep {out / 'blind_key'} closed until the review is finished.")