#!/usr/bin/env python3
"""Process CBIS-DDSM or TOMPEI-CMMD DICOMs into two PNG arms plus a record of every transform.  Thesis: "Image processing pipeline".

PURPOSE
  Turns the DICOM images listed in a frozen manifest into 8-bit PNGs for the classifier, in two versions:
    Arm A (naive, no harmonisation): flip RIGHT-side images by the CSV/header side, scale by the stored bit depth to 8 bit, resize keeping
            the aspect ratio, pad with black to the canvas.
    Arm B (harmonised): trim saturated film strips at the image border, find the breast, set everything outside it to background (markers,
            strips), crop to the breast, flip by the PIXEL-based chest-wall estimate, clip intensity at the 0.5 and 99.5 percentiles inside
            the breast, then the same resize and padding as arm A.
  In both arms the chest wall ends up on the LEFT.  The only intended difference between the arms is the harmonisation.
  There is no physical-scale step: CBIS-DDSM has no pixel spacing.

INPUTS
  --dataset      cbis | tompei (selects the manifest columns and the images to process: all of CBIS; the TOMPEI main cohort plus the 16
                 known-reversed CMMD2 images)
  --manifest     manifest.csv (cbis) or tompei_manifest.csv (tompei)
  --dicom-root   folder the manifest paths are relative to
  --out          output folder
  --limit N      TEST RUN: N random images, one worker, review pictures written.   --sample: 300 random images (+ the TOMPEI known-reversed
                 images and D1-1343).   --ids-file / --include: exact images.   No option: full run (resumes; --overwrite redoes only the selected images).
  --canvas HxW   output size (default 1152x896)       --workers N   processes (default: all cores but one; 1 for --limit)

OUTPUTS (in --out)
  arm_A/<id>.png, arm_B/<id>.png     the processed images (8-bit, single channel)
  processed_manifest.csv             manifest columns + every estimate, flag and transform parameter (png paths relative to --out)
  processed_rows.jsonl               one JSON record per image (resume file)
  run_report.txt                     everything printed (summary of each run; appended when a run is resumed)
  run_info.json                      arguments, parameters, library versions, SHA-256 of the manifest, git commit
  review/<id>.png                    raw with mask outline | arm A | arm B, with the estimates written on top (test and sample runs)
  selected_ids.txt                   the images of this run (rerun exactly with --ids-file)

USAGE
  python process_dataset.py --dataset cbis   --manifest <manifest.csv>         --dicom-root <cbis dir>   --out <dir> --limit 10
  python process_dataset.py --dataset tompei --manifest <tompei_manifest.csv>  --dicom-root <tompei dir> --out <dir> --limit 10

STATUS AND LIMITS
  * designed and tested on synthetic images; thresholds are first guesses (the CFG block): judge them on the test and sample runs
  * the breast mask is tried at three threshold levels (CFG mask_tries): a lower level is used when a mask does not touch the chest-wall edge
    or covers less than coverage_min of the tissue (typically only the dense core of a dim breast); images where no level is accepted are
    flagged (columns mask_try, mask_pct_used, weak_contact, coverage, low_coverage, bg_level)
  * markers that touch the breast are not removed (only the percentile clip limits their effect)
  * border-strip trimming only removes strips that are (almost) saturated; grey strips survive
  * padding amount is itself a residual size signature: the size-feature check has to be repeated on the processed images
Requires: numpy, pandas, pydicom, scipy, pillow.
"""
import argparse, hashlib, json, os, platform, subprocess, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import pandas as pd
import pydicom
from scipy import ndimage as ndi
try:
    from PIL import Image, ImageDraw
except ImportError:
    sys.exit("Pillow is required: pip install pillow")
RES = getattr(Image, "Resampling", Image)
# Processing parameters (first guesses; recorded in run_info.json):
#   mask_tries    : breast mask = pixels above max(floor, pct x 99.5th percentile) of the coarse image, for (pct, floor) tried in this
# order; the first mask that touches the chest-wall edge strongly enough (edge_strength) is kept, so dim, fatty breasts
# and exports with a wider dynamic range get a lower threshold. If no level reaches it, the FIRST mask is kept and flagged
#   open_iter / dilate_iter : morphological opening removes thin structures (strips, lines); dilation adds a margin before cropping
#   edge_strength : fraction of the image height the breast must touch an edge by, to trust the edge-contact orientation estimate
#   coverage_min  : share of the tissue pixels (everything above the background noise) that the mask must cover; a mask below it is
#                   partial (typically only the dense core) and the next, lower mask level is tried
#   margin        : crop margin around the breast, as a fraction of its size
#   clip          : percentiles of the breast pixels mapped to black and white in arm B
#   border_*      : film-strip trimming (saturation level, coverage of the row/column, maximum width as a fraction of the image)
CFG = dict(mask_tries=((0.08, 0.02), (0.04, 0.01), (0.02, 0.005)), coverage_min=0.6, coverage_floor=0.005, open_iter=3, dilate_iter=2, edge_strength=0.2, margin=0.02, clip=(0.5, 99.5), min_bg_px=4,
           border_level=0.999, border_cover=0.9, border_max=0.05)

_LOG = None   # report file handle, opened in main(): every P() line is also written to <out>/run_report.txt

def P(*a):
    """Print and also append to the run report that is kept with the processed images."""
    line = " ".join(str(x) for x in a); print(line, flush=True)
    if _LOG is not None: _LOG.write(line + "\n"); _LOG.flush()

def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["cbis", "tompei"])
    ap.add_argument("--manifest", required=True); ap.add_argument("--dicom-root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="test run: N random images")
    ap.add_argument("--sample", action="store_true", help="sample run: 300 random images (+ TOMPEI known-reversed and D1-1343)")
    ap.add_argument("--ids-file", default=None, help="process exactly the ids in this file (one per line)")
    ap.add_argument("--include", nargs="*", default=[], help="extra ids added to a limited run")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--canvas", default="1152x896", help="height x width")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--review", action="store_true", help="review montages (on by default for --limit and --sample)")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args()

def load_tasks(args):
    """One row per image with a common schema: id, path, patient, side (L/R), view, split, label, header_chest, known_reversed."""
    m = pd.read_csv(args.manifest)
    if args.dataset == "cbis":
        d = pd.DataFrame(dict(id=m.img, path=m.path, patient=m.patient, side=m.side.str[0], view=m.view, split=m.split, label=m.mal))
        d["bwc_only"] = m.bwc_all.astype(int) if "bwc_all" in m else 0
        d["header_chest"] = ""; d["known_reversed"] = False
    else:
        m = m[m["use"] | m.rev_lr.notna()]                      # main cohort plus the 16 known-reversed CMMD2 images
        d = pd.DataFrame(dict(id=m.image_id, path=m.path, patient=m.pid, side=m.side, view=m.view, split=m.split, label=m.label))
        d["bwc_only"] = 0
        d["header_chest"] = m.orient0.map({"A": "L", "P": "R"}).fillna("") if "orient0" in m else ""   # A: chest wall on the left
        d["known_reversed"] = m.rev_lr.notna()
    return d.reset_index(drop=True)

def select(d, args):
    rng = np.random.RandomState(args.seed)
    if args.ids_file:
        ids = set(Path(args.ids_file).read_text().split())
    elif args.limit or args.sample:
        n = 300 if args.sample else args.limit
        ids = set(d.id.iloc[rng.choice(len(d), min(n, len(d)), replace=False)])
        if args.sample and args.dataset == "tompei":
            ids |= set(d.id[d.known_reversed | (d.patient == "D1-1343")])
        ids |= set(args.include)
    else:
        return d
    return d[d.id.isin(ids)].reset_index(drop=True)

def background_level(c):
    """Background / film-fog level of the coarse image: the LOWEST of the four corner medians (corners are 5% of each side) and the
    10th percentile of the image. The lowest corner matters: the two corners on the chest-wall side are often tissue or film strips,
    so their median is not background (taking the median of all four corners gave levels of 0.1 to 0.98 in a third of the CBIS images)."""
    h, w = c.shape; ph, pw = max(3, h // 20), max(3, w // 20)
    corners = [float(np.median(x)) for x in (c[:ph, :pw], c[:ph, -pw:], c[-ph:, :pw], c[-ph:, -pw:])]
    return float(min(min(corners), np.percentile(c, 10)))

def analyse(a, maxv):
    """Coarse breast mask, chest-wall side estimates, background components. a: 2D array.
    The mask threshold is tried at decreasing levels (CFG['mask_tries']). A level is accepted when its mask (1) touches the chest-wall
    edge strongly enough (edge_strength) and (2) covers enough of the tissue (coverage_min). Dim, fatty breasts, and breasts with a very
    bright lesion or dense core, lose their dim tissue at the first level: the mask is then only the dense core, with little edge contact
    or low coverage. Coverage is measured against the pixels above the background noise (3 x the corner level, at least coverage_floor),
    so film fog does not count as tissue. If no level is accepted, the level with the best coverage among those with enough edge contact
    is kept (or the first level if none has), and the image is flagged (weak_contact, low_coverage)."""
    h, w = a.shape; f = max(1, min(h, w) // 256); hh, ww = h // f * f, w // f * f
    c = a[:hh, :ww].reshape(hh // f, f, ww // f, f).astype(np.float32).mean((1, 3)) / maxv
    p995 = float(np.percentile(c, 99.5)); bgl = background_level(c)
    tissue_px = max(1, int((c > max(CFG["coverage_floor"], 3 * bgl)).sum())); tries = []
    for k, (pct, floor) in enumerate(CFG["mask_tries"]):
        fg = c > max(floor, pct * p995)
        lab, n = ndi.label(ndi.binary_opening(fg, structure=np.ones((3, 3)), iterations=CFG["open_iter"]))
        if n == 0: continue
        mask = ndi.binary_fill_holes(lab == 1 + int(np.argmax(ndi.sum(lab > 0, lab, range(1, n + 1)))))
        left, right = int(mask[:, 0].sum()), int(mask[:, -1].sum())
        tries.append((k, fg, mask, left, right, abs(left - right) / mask.shape[0], float(mask.sum()) / tissue_px))
        if tries[-1][5] >= CFG["edge_strength"] and tries[-1][6] >= CFG["coverage_min"]: break      # strong edge contact and enough tissue
    if not tries: raise ValueError("no foreground found")
    good = [t for t in tries if t[5] >= CFG["edge_strength"] and t[6] >= CFG["coverage_min"]]
    edge_ok = [t for t in tries if t[5] >= CFG["edge_strength"]]
    k, fg, mask, left, right, strength, cover = good[0] if good else (max(edge_ok, key=lambda t: t[6]) if edge_ok else tries[0])
    lab2, n2 = ndi.label(fg); inmask = set(np.unique(lab2[mask & fg]).tolist())
    sizes = ndi.sum(fg, lab2, range(1, n2 + 1)) if n2 else []
    other = [s for i, s in enumerate(sizes, 1) if i not in inmask and s >= CFG["min_bg_px"]]
    cx = float((mask.sum(0) * np.arange(mask.shape[1])).sum() / mask.sum())
    est = dict(chest_edge="L" if left > right else "R" if right > left else "", edge_strength=round(strength, 3),
               chest_centroid="L" if cx < mask.shape[1] / 2 else "R", chest_stage2="L" if a[:, :25].std() > a[:, -25:].std() else "R")
    est["chest_final"] = est["chest_edge"] if strength >= CFG["edge_strength"] and est["chest_edge"] else est["chest_centroid"]
    feats = dict(mask_frac=round(float(mask.mean()), 4), n_bg_components=len(other), bg_area_frac=round(float(sum(other)) / fg.size, 4),
                 sat_frac=round(float((c >= 0.999).mean()), 4), p99_rel=round(float(np.percentile(c, 99)), 4),
                 mask_try=k, mask_pct_used=CFG["mask_tries"][k][0], weak_contact=bool(strength < CFG["edge_strength"]),
                 coverage=round(cover, 3), low_coverage=bool(cover < CFG["coverage_min"]), bg_level=round(bgl, 4))
    return c, mask, f, est, feats

def trim_borders(a):
    """Rows/columns at the image edge that are (almost) entirely saturated, up to 5% of each dimension: film strips. Returns top, bottom, left, right."""
    h, w = a.shape; hi = a.max()
    if hi <= 0: return 0, 0, 0, 0
    sat = a >= CFG["border_level"] * hi; rs, cs = sat.mean(1), sat.mean(0)
    def run(prof, limit):
        n = 0
        while n < limit and prof[n] >= CFG["border_cover"]: n += 1
        return n
    lh, lw = int(CFG["border_max"] * h), int(CFG["border_max"] * w)
    return run(rs, lh), run(rs[::-1], lh), run(cs, lw), run(cs[::-1], lw)

def fit_canvas(img, ch, cw):
    """Resize keeping the aspect ratio (area averaging when shrinking), pad with black, centred."""
    h, w = img.shape; s = min(ch / h, cw / w); nh, nw = max(1, round(h * s)), max(1, round(w * s))
    im = Image.fromarray(np.ascontiguousarray(img, dtype=np.float32)).resize((nw, nh), RES.BOX if s < 1 else RES.BILINEAR)
    out = np.zeros((ch, cw), np.uint8); t, l = (ch - nh) // 2, (cw - nw) // 2
    out[t:t + nh, l:l + nw] = np.clip(np.asarray(im), 0, 255).round().astype(np.uint8)
    return out, dict(scale=round(s, 4), new_h=nh, new_w=nw, pad_top=t, pad_left=l, pad_frac=round(1 - nh * nw / (ch * cw), 4))

def review_image(c, mask, imgA, imgB, lines, H=640):
    g = (np.clip(c, 0, 1) * 255).astype(np.uint8); rgb = np.stack([g, g, g], -1)
    rgb[mask & ~ndi.binary_erosion(mask, border_value=1)] = (255, 0, 0)
    panels = []
    for arr in (rgb, np.stack([imgA] * 3, -1), np.stack([imgB] * 3, -1)):
        im = Image.fromarray(arr); panels.append(im.resize((max(1, round(im.width * H / im.height)), H)))
    canvas = Image.new("RGB", (sum(p.width for p in panels), H + 70), (30, 30, 30)); x = 0
    for p in panels: canvas.paste(p, (x, 70)); x += p.width
    ImageDraw.Draw(canvas).text((6, 4), "\n".join(lines), fill=(255, 255, 0))
    return canvas

def work(task):
    r, cfg = task; t0 = time.time(); rec = dict(id=r["id"])
    try:
        ch, cw = cfg["canvas"]; out = Path(cfg["out"])
        ds = pydicom.dcmread(Path(cfg["root"]) / str(r["path"]).replace("\\", "/")); a = ds.pixel_array
        if a.ndim != 2: raise ValueError("not a 2D image: shape %s" % (a.shape,))
        photo = str(ds.get("PhotometricInterpretation", "")); bits = int(ds.get("BitsStored", 16)); maxv = 2 ** bits - 1
        if a.max() > maxv: maxv = int(a.max()); rec["maxv_from_data"] = True
        if photo == "MONOCHROME1": a = (maxv - a.astype(np.int64)).astype(a.dtype)
        # Border strips are trimmed first: the breast mask and the orientation estimate use the trimmed image, arm A uses the original.
        a0 = a; h0, w0 = a0.shape; tt, tb, tl, tr = trim_borders(a0)
        a = a0[tt:h0 - tb, tl:w0 - tr]; h, w = a.shape                       # analysis and arm B use the trimmed image, arm A the original
        rec.update(trim_top=tt, trim_bottom=tb, trim_left=tl, trim_right=tr, rows=h0, cols=w0, bits=bits, photometric=photo, max_rel=round(float(a.max()) / maxv, 4), frac_zero=round(float((a == 0).mean()), 4),
                   distinct_levels=int(np.count_nonzero(np.bincount(a.ravel(), minlength=maxv + 1))),
                   rescale_nonidentity=bool(float(ds.get("RescaleSlope", 1)) != 1 or float(ds.get("RescaleIntercept", 0)) != 0))
        c, mask, f, est, feats = analyse(a, maxv); rec.update(est); rec.update(feats)
        # A mask covering less than 5% or more than 95% of the image is flagged as suspect (it is still processed).
        if not 0.05 <= feats["mask_frac"] <= 0.95: rec["mask_suspect"] = True
        # arm A: naive. flip by the CSV side, fixed scaling by bit depth
        flip_a = r["side"] == "R"
        xa = a0.astype(np.float32) * (255.0 / maxv)
        imgA, pa = fit_canvas(xa[:, ::-1] if flip_a else xa, ch, cw)
        # arm B: harmonised
        # Arm B geometry: dilate the mask, take its bounding box plus a margin, and zero everything outside the mask (markers, strips).
        md = ndi.binary_dilation(mask, iterations=CFG["dilate_iter"])
        ys, xs = np.where(md.any(1))[0], np.where(md.any(0))[0]
        y0, y1, x0, x1 = ys[0] * f, min((ys[-1] + 1) * f, h), xs[0] * f, min((xs[-1] + 1) * f, w)
        my, mx = int(CFG["margin"] * (y1 - y0)), int(CFG["margin"] * (x1 - x0))
        y0, y1, x0, x1 = max(0, y0 - my), min(h, y1 + my), max(0, x0 - mx), min(w, x1 + mx)
        mf = np.zeros((h, w), bool); mf[:md.shape[0] * f, :md.shape[1] * f] = np.repeat(np.repeat(md, f, 0), f, 1)[:h, :w]
        mk = mf[y0:y1, x0:x1]; crop = a[y0:y1, x0:x1].astype(np.float32); vals = crop[mk][::7]
        if vals.size < 100: raise ValueError("breast mask too small")
        # Arm B intensity: percentile clip inside the breast, so the same tissue gets comparable brightness whatever the source bit depth.
        lo, hi = np.percentile(vals, CFG["clip"]); hi = hi if hi > lo else lo + 1.0
        xb = np.clip((crop - lo) / (hi - lo), 0, 1) * 255; xb[~mk] = 0
        flip_b = est["chest_final"] == "R"
        imgB, pb = fit_canvas(xb[:, ::-1] if flip_b else xb, ch, cw)
        pathA, pathB = out / "arm_A" / (r["id"] + ".png"), out / "arm_B" / (r["id"] + ".png")
        Image.fromarray(imgA).save(pathA); Image.fromarray(imgB).save(pathB)
        rec.update(flip_A=bool(flip_a), flip_B=bool(flip_b), crop_y0=y0 + tt, crop_y1=y1 + tt, crop_x0=x0 + tl, crop_x1=x1 + tl,   # crop box in ORIGINAL image coordinates
                    clip_lo=float(lo), clip_hi=float(hi),
                   **{"A_" + k: v for k, v in pa.items()}, **{"B_" + k: v for k, v in pb.items()}, png_A="arm_A/" + r["id"] + ".png", png_B="arm_B/" + r["id"] + ".png")   # relative to --out, so the folder can be moved
        if cfg["review"]:
            lines = ["%s  %s  split=%s label=%s side=%s view=%s" % (r["id"], cfg["dataset"], r["split"], r["label"], r["side"], r["view"]),
                     "chest wall: edge=%s(%.2f) centroid=%s stage2=%s csv=%s header=%s -> final=%s | flip A=%s B=%s" % (
                         est["chest_edge"], est["edge_strength"], est["chest_centroid"], est["chest_stage2"], r["side"], r["header_chest"], est["chest_final"], flip_a, flip_b),
                     "bits=%d trim t/b/l/r=%d/%d/%d/%d mask_frac=%.3f bg_components=%d sat_frac=%.3f pad A=%.2f B=%.2f" % (bits, tt, tb, tl, tr, feats["mask_frac"], feats["n_bg_components"], feats["sat_frac"], pa["pad_frac"], pb["pad_frac"])]
            review_image(c, mask, imgA, imgB, lines).save(out / "review" / (r["id"] + ".png"))
    except Exception as e:                                                   # one bad image must not stop the run
        rec["error"] = "%s: %s" % (type(e).__name__, e)
    rec["seconds"] = round(time.time() - t0, 2)
    return rec

# Summary of a run: errors, suspect masks, orientation agreement between the estimates and the CSV/header side, trimming and padding.
def summarise(df):
    ok = df[df.error.isna()] if "error" in df else df
    P("\n=== summary ===")
    P("processed ok: %d | errors: %d | mean %.1f s per image" % (len(ok), len(df) - len(ok), df.seconds.mean()))
    if "error" in df and df.error.notna().any(): P(df[df.error.notna()][["id", "error"]].head(8).to_string())
    if "mask_suspect" in ok: P("suspect masks (area outside 5-95%% of the image): %d" % int(ok.mask_suspect.fillna(False).sum()))
    P("chest-wall estimate (rows) against the CSV side assumed to match it (columns):")
    P(pd.crosstab(ok.chest_final, ok.side).to_string())
    P("agreement with the final estimate: edge %.0f%% | centroid %.0f%% | stage 2 %.0f%% | CSV side %.0f%%" % (
        100 * (ok.chest_edge == ok.chest_final).mean(), 100 * (ok.chest_centroid == ok.chest_final).mean(),
        100 * (ok.chest_stage2 == ok.chest_final).mean(), 100 * (ok.side == ok.chest_final).mean()))
    hc = ok[ok.header_chest != ""]
    if len(hc): P("TOMPEI header chest-wall side agrees with the final estimate in %.0f%% of %d images" % (100 * (hc.header_chest == hc.chest_final).mean(), len(hc)))
    P("border strips trimmed in %d images (mean %.1f px wide)" % (int(((ok.trim_left + ok.trim_right + ok.trim_top + ok.trim_bottom) > 0).sum()), (ok.trim_left + ok.trim_right).mean()))
    P("bits:", ok.bits.value_counts().to_dict(), "| images with background components:", int((ok.n_bg_components > 0).sum()),
          "| padding fraction A/B (mean): %.2f / %.2f" % (ok.A_pad_frac.mean(), ok.B_pad_frac.mean()))

def main():
    global _LOG
    args = parse_args(); ch, cw = (int(x) for x in args.canvas.lower().split("x")); out = Path(args.out)
    args.review = args.review or bool(args.limit or args.sample)
    for sub in ("arm_A", "arm_B") + (("review",) if args.review else ()): (out / sub).mkdir(parents=True, exist_ok=True)
    _LOG = open(out / "run_report.txt", "a", encoding="utf-8")          # append: a resumed run adds to the same report
    P("\n" + "#" * 72)
    P("# command: " + " ".join(sys.argv))
    P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__ + " | pydicom " + pydicom.__version__)
    d_all = load_tasks(args)                                     # every image of the dataset
    d = select(d_all, args)                                      # the images of THIS run (all of them in a full run)
    (out / "selected_ids.txt").write_text("\n".join(d.id) + "\n")
    # Resume: images with an error-free record in processed_rows.jsonl are skipped.
    # --overwrite redoes ONLY the images selected in this run: their old records are dropped, the records of every other image are kept.
    done = set()
    jl = out / "processed_rows.jsonl"
    if jl.exists() and args.overwrite:
        redo = set(d.id)
        keep = [x for x in jl.read_text().splitlines() if x.strip() and json.loads(x)["id"] not in redo]
        jl.write_text("".join(x + "\n" for x in keep))
    if jl.exists():
        done = {json.loads(x)["id"] for x in jl.read_text().splitlines() if x.strip() and "error" not in json.loads(x)}
    todo = d[~d.id.isin(done)]
    git = ""
    try: git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()
    except Exception: pass
    (out / "run_info.json").write_text(json.dumps(dict(args=vars(args), cfg=CFG, python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
        pydicom=pydicom.__version__, pillow=Image.__version__, manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(), git_commit=git), indent=2, default=str))
    P("images selected: %d | already done: %d | to process: %d | canvas %dx%d" % (len(d), len(done), len(todo), ch, cw))
    cfg = dict(canvas=(ch, cw), out=str(out), root=args.dicom_root, review=args.review, dataset=args.dataset)
    tasks = [(r, cfg) for r in todo.to_dict("records")]
    workers = args.workers or (1 if args.limit else max(1, (os.cpu_count() or 2) - 1))
    t0 = time.time()
    def consume(it, fh):
        for n, rec in enumerate(it, 1):
            fh.write(json.dumps(rec, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n"); fh.flush()
            if n % 25 == 0 or n == len(tasks): P("%d/%d done, %.0f s elapsed" % (n, len(tasks), time.time() - t0))
    with open(jl, "a", encoding="utf-8") as fh:
        if workers == 1 or not tasks:
            consume(map(work, tasks), fh)
        else:
            with Pool(workers) as pool:                                          # closed and joined even if a worker fails
                consume(pool.imap_unordered(work, tasks, chunksize=2), fh)
    rows = {}
    for x in jl.read_text().splitlines():
        if x.strip(): rec = json.loads(x); rows[rec["id"]] = rec                   # the last record of an id wins (retries)
    proc = pd.DataFrame(list(rows.values()))
    # The processed manifest always covers every image processed so far in this folder, not only the images of this run.
    final = d_all.merge(proc, on="id", how="inner"); final.to_csv(out / "processed_manifest.csv", index=False)
    P("written", out / "processed_manifest.csv")
    summarise(final)

if __name__ == "__main__":
    main()