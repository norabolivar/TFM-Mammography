#!/usr/bin/env python3
"""
Quality report of a processed manifest (output of process_dataset.py).  Thesis: "Image processing pipeline".

PURPOSE
  Answers "did the processing work?" from the processed manifest alone, without opening images: integrity, orientation (pixel-based chest-wall
  side against the CSV/header side and against the other estimators), mask quality (retries, weak contact, coverage), trimming, padding,
  acquisition features, and a list of images to look at.  Works for CBIS-DDSM and TOMPEI-CMMD (detected from the columns).

INPUTS
  --manifest   data/processed/<dataset>/processed_manifest.csv
  --previous   optional: an earlier processed manifest of the same dataset; reports which masks and orientations changed
  --out        folder for the report and the review list (default: the folder of the manifest)
  --seed       random seed for the random images of the review list (default 3)
OUTPUTS
  processed_manifest_report.txt   everything printed
  review_ids.txt                  image ids to look at (one per line, in priority order);
  review_ids_priority.txt         only the failure categories (look at these first)
  review_ids_by_reason.csv        why each image is in the list
                                  review them with:  process_dataset.py ... --out <separate folder> --ids-file review_ids_priority.txt --review

HOW TO READ IT
  * errors: the manifest has an 'error' column only if an image failed.
  * orientation: edge contact and centroid come from the same mask, so they are not independent evidence; the independent comparisons are the
    CSV/header side and the stage 2 detector.  A mismatch that appears in BOTH views of a breast (or follows the image source) is a property of
    the data, not of the estimator.
  * masks: weak_contact (edge strength below 0.2 at every mask level) and low_coverage (mask covers under 60% of the tissue) are the failures the
    retry could not fix; mask_try > 0 shows how many images needed a lower threshold.  A high malignant share among retried images means the
    processing artefact could act as a label cue.
USAGE
  python scripts/02_checks/check_processed_manifest.py --manifest data/processed/cbis/processed_manifest.csv --out results/03_processing/cbis
"""
import argparse, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--manifest", required=True); ap.add_argument("--previous", default=None); ap.add_argument("--out", default=None)
ap.add_argument("--seed", type=int, default=3)
args = ap.parse_args()
out = Path(args.out) if args.out else Path(args.manifest).parent; out.mkdir(exist_ok=True, parents=True)
log = open(out / "processed_manifest_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
def H(t): P("\n" + "=" * 72 + "\n" + t + "\n" + "=" * 72)
P("# command: " + " ".join(sys.argv))
P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)

d = pd.read_csv(args.manifest)
dataset = "tompei" if "header_chest" in d and d.header_chest.fillna("").astype(str).str.len().gt(0).any() else "cbis"
has = lambda *cols: all(c in d.columns for c in cols)
P(f"dataset detected: {dataset} | {len(d)} images | {len(d.columns)} columns")
review = {}                                     # reason -> list of ids (the images to look at)

# ---------------------------------------------------------------- 1 integrity
H("1. Integrity")
P("rows", len(d), "| unique ids", d.id.nunique(), "| 'error' column present:", "error" in d.columns, "(it only exists if an image failed)")
P("seconds per image: mean %.2f, max %.1f, total %.0f" % (d.seconds.mean(), d.seconds.max(), d.seconds.sum()))
P("split x label:"); P(pd.crosstab(d.split, d.label.fillna(-1), margins=True).to_string())
P("bits:", d.bits.value_counts().to_dict(), "| rescale slope/intercept not identity:", int(d.rescale_nonidentity.sum()), "| max value above the bit range:", int(d.get("maxv_from_data", pd.Series(False, index=d.index)).fillna(False).astype(bool).sum()))

# ---------------------------------------------------------------- 2 orientation
H("2. Orientation: chest-wall side from the pixels against the CSV/header side")
d["csv_ok"] = d.side == d.chest_final
P("pixel estimate (rows) against the CSV/header side (columns):"); P(pd.crosstab(d.chest_final, d.side).to_string())
P("CSV/header side differs from the pixel estimate: %d of %d (%.1f%%)" % ((~d.csv_ok).sum(), len(d), 100 * (~d.csv_ok).mean()))
P("estimators that differ from the final estimate: edge %d | centroid %d | stage 2 %d (%.1f%%)" % (
    (d.chest_edge != d.chest_final).sum(), (d.chest_centroid != d.chest_final).sum(), (d.chest_stage2 != d.chest_final).sum(), 100 * (d.chest_stage2 != d.chest_final).mean()))
if dataset == "tompei":
    h = d[d.header_chest.fillna("") != ""]
    P("header chest-wall side (PatientOrientation) differs from the final estimate: %d of %d" % ((h.header_chest != h.chest_final).sum(), len(h)))
    kr = d[d.known_reversed.astype(bool)]
    P("known-reversed images: %d | header agrees with the pixel estimate in %d | stage 2 agrees in %d" % (len(kr), (kr.header_chest == kr.chest_final).sum(), (kr.chest_stage2 == kr.chest_final).sum()))
    review["mismatch with the header"] = d[~d.csv_ok].id.tolist()
for k in ("view", "split", "side", "label", "bwc_only"):
    if k in d and d[k].nunique() > 1 and (~d.csv_ok).sum() > 20:          # structure of the mismatches (only worth printing when there are many)
        t = d.groupby(k).csv_ok.agg(n="size", mismatches=lambda s: int((~s).sum())); t["rate"] = (t.mismatches / t.n).round(3); P(f"\nmismatch by {k}:"); P(t.to_string())
if (~d.csv_ok).sum() > 20:
    d["breast"] = d.patient + "_" + d.side; nv = d.groupby("breast").id.transform("size"); d["n_views"] = nv
    two = d[d.n_views == 2]; per = two.groupby("breast").csv_ok.apply(lambda s: int((~s).sum()))
    P("\nbreasts with exactly two images:", len(per), "| mismatches per breast (0, 1, 2):", per.value_counts().sort_index().to_dict(), "(1 = only one of the two views disagrees)")
    P("mismatch rate by number of images of the breast:", d.groupby("n_views").csv_ok.apply(lambda s: round(float((~s).mean()), 3)).to_dict())
# The two views of one breast must have the chest wall on the same side: if the pixel estimates of CC and MLO disagree, one of them is wrong.
d["breast"] = d.patient + "_" + d.side; g2 = d.groupby("breast")
two_v = d[(g2.id.transform("size") == 2) & (g2.view.transform("nunique") == 2)]
dis = two_v.groupby("breast").chest_final.nunique(); dis = dis[dis > 1].index
P("\nbreasts with two views whose chest-wall estimates disagree (should be 0): %d of %d" % (len(dis), two_v.breast.nunique()), "|", sorted(dis)[:12])
review["views of a breast disagree"] = d[d.breast.isin(dis)].id.tolist()
d["s2_ok"] = d.chest_stage2 == d.chest_final
d["type"] = np.select([d.csv_ok & d.s2_ok, ~d.csv_ok & d.s2_ok, d.csv_ok & ~d.s2_ok], ["all agree", "final != CSV only", "final != stage2 only"], "final != CSV and stage2")
P("\ndisagreement types (the sample for the blinded review is taken from these):", d.type.value_counts().to_dict())

# ---------------------------------------------------------------- 3 masks
H("3. Mask quality")
P("mask_try (0 = first threshold level accepted):", d.mask_try.value_counts().sort_index().to_dict(), "| weak_contact:", int(d.weak_contact.sum()), "| low_coverage:", int(d.low_coverage.sum()) if "low_coverage" in d else "n/a")
P("edge_strength: min %.2f | 1%% %.2f | median %.2f | below 0.4: %d" % (d.edge_strength.min(), d.edge_strength.quantile(.01), d.edge_strength.median(), (d.edge_strength < 0.4).sum()))
d["crop_frac"] = (d.crop_y1 - d.crop_y0) * (d.crop_x1 - d.crop_x0) / (d.rows * d.cols)
P("mask_frac: median %.3f, min %.3f | crop_frac: median %.3f, min %.3f | crops at or below 20%%: %d | at or above 95%%: %d" % (
    d.mask_frac.median(), d.mask_frac.min(), d.crop_frac.median(), d.crop_frac.min(), (d.crop_frac <= 0.2).sum(), (d.crop_frac >= 0.95).sum()))
d["cov_pixels"] = d.mask_frac / (1 - d.frac_zero)         # old reference: mask area over non-zero pixels (misleading when the background is not exactly zero)
if has("coverage", "bg_level"):
    P("coverage (mask over tissue pixels): min %.2f | 1%% %.2f | 5%% %.2f | median %.2f | below 0.6: %d | below 0.7: %d" % (d.coverage.min(), d.coverage.quantile(.01), d.coverage.quantile(.05), d.coverage.median(), (d.coverage < 0.6).sum(), (d.coverage < 0.7).sum()))
    P("bg_level (should be about 0, or the film-fog level): median %.4f | 90%% %.3f | 99%% %.3f | max %.3f | at or above 0.1: %d (%.1f%%)" % (d.bg_level.median(), d.bg_level.quantile(.9), d.bg_level.quantile(.99), d.bg_level.max(), (d.bg_level >= 0.1).sum(), 100 * (d.bg_level >= 0.1).mean()))
    P("coverage above 1.5 in %.1f%% of the images (a mask cannot cover far more than the tissue pixels: values this high mean the background reference is inflated)" % (100 * (d.coverage > 1.5).mean()))
P("old reference mask_frac / (1 - frac_zero): below 0.6 in %d images, below 0.7 in %d" % ((d.cov_pixels < 0.6).sum(), (d.cov_pixels < 0.7).sum()))
r = d[d.mask_try > 0]
if len(r) and d.label.notna().any():
    P("retried images: %d | malignant share %.2f against %.2f overall | by split %s" % (len(r), r.label.mean(), d.label.mean(), r.split.value_counts().to_dict()))
sus = d[d.get("mask_suspect", pd.Series(False, index=d.index)).fillna(False).astype(bool)]
P("suspect masks (area outside 5-95% of the image):", sus.id.tolist())
review["weak contact"] = d[d.weak_contact].id.tolist(); review["suspect mask"] = sus.id.tolist()
review["100 or more background components (noisy background)"] = d[d.n_bg_components >= 100].id.tolist()
if "low_coverage" in d: review["low coverage"] = d[d.low_coverage].id.tolist()
review["retried at the lowest level"] = d[d.mask_try >= 2].id.tolist()
review["lowest edge strength"] = d.sort_values("edge_strength").id.head(6).tolist()
review["tiny crop or mask"] = d[(d.crop_frac <= 0.2) | (d.mask_frac < 0.1)].sort_values("crop_frac").id.head(10).tolist()
review["lowest coverage"] = d.sort_values("coverage" if "coverage" in d else "cov_pixels").id.head(6).tolist()
big = d[d.crop_frac >= 0.95]; review["random crop of 95% or more"] = big.sample(min(8, len(big)), random_state=args.seed).id.tolist() if len(big) else []
review["largest upscaling"] = d[d.B_scale > 1].sort_values("B_scale", ascending=False).id.head(4).tolist()

# ---------------------------------------------------------------- 4 trimming and padding
H("4. Border trimming, padding, scale")
tr = (d.trim_left + d.trim_right + d.trim_top + d.trim_bottom) > 0
P("images with a trimmed strip: %d | by side: left %d, right %d, top %d, bottom %d" % (tr.sum(), (d.trim_left > 0).sum(), (d.trim_right > 0).sum(), (d.trim_top > 0).sum(), (d.trim_bottom > 0).sum()))
w = pd.concat([d.trim_left, d.trim_right, d.trim_top, d.trim_bottom]).replace(0, np.nan).dropna()
if len(w): P("trimmed width in pixels: median %d | 90%% %d | 99%% %d | max %d" % (w.median(), w.quantile(.9), w.quantile(.99), w.max()))
P("padding fraction: arm A mean %.3f (max %.2f) | arm B mean %.3f (max %.2f) | arm B above 0.6: %d" % (d.A_pad_frac.mean(), d.A_pad_frac.max(), d.B_pad_frac.mean(), d.B_pad_frac.max(), (d.B_pad_frac > 0.6).sum()))
P("arm B scale: min %.2f, median %.2f, max %.2f | upsampled (scale above 1): %d" % (d.B_scale.min(), d.B_scale.median(), d.B_scale.max(), (d.B_scale > 1).sum()))
P("background components: median %d | 90%% %d | max %d | 20 or more: %d" % (d.n_bg_components.median(), d.n_bg_components.quantile(.9), d.n_bg_components.max(), (d.n_bg_components >= 20).sum()))

# ---------------------------------------------------------------- 5 acquisition features
H("5. Acquisition features recorded for every image (candidates for shortcuts)")
d["levels_bin"] = pd.cut(d.distinct_levels, [0, 2500, 3000, 5000, 1e9], labels=["<2500", "2500-3000", "3000-5000", ">=5000"])
agg = dict(n=("id", "size"), mismatch=("csv_ok", lambda s: round(float((~s).mean()), 3)))
if d.label.notna().any(): agg["malignant"] = ("label", "mean")
P("distinct gray levels:"); P(d.groupby("levels_bin", observed=True).agg(**agg).round(3).to_string())
P("max value below 90% of the range:", int((d.max_rel < 0.9).sum()), "| zero fraction: median %.2f (range %.2f to %.2f)" % (d.frac_zero.median(), d.frac_zero.min(), d.frac_zero.max()), "| saturated fraction above 5%:", int((d.sat_frac > 0.05).sum()))

# ---------------------------------------------------------------- 6 comparison with an earlier run
if args.previous:
    H("6. Comparison with the earlier run")
    o = pd.read_csv(args.previous); m = o.merge(d, on="id", suffixes=("_old", "_new"))
    P("images in both:", len(m), "| mask changed (mask_frac differs):", int((abs(m.mask_frac_old - m.mask_frac_new) > 1e-6).sum()), "| chest_final changed:", int((m.chest_final_old != m.chest_final_new).sum()), "| flip_B changed:", int((m.flip_B_old != m.flip_B_new).sum()))
    P("mask_try, earlier run (rows) against this run (columns):"); P(pd.crosstab(m.mask_try_old, m.mask_try_new).to_string())
    m["crop_old"] = (m.crop_y1_old - m.crop_y0_old) * (m.crop_x1_old - m.crop_x0_old) / (m.rows_old * m.cols_old)
    m["crop_new"] = (m.crop_y1_new - m.crop_y0_new) * (m.crop_x1_new - m.crop_x0_new) / (m.rows_new * m.cols_new)
    expanded = m[(m.crop_old < 0.7) & (m.crop_new >= 0.95)]
    P("images whose crop grew from under 70%% to 95%% or more of the image (a lower threshold may have bridged to a strip or the frame): %d" % len(expanded), expanded.id.tolist()[:12])
    P("images whose chest-wall estimate changed:", m[m.chest_final_old != m.chest_final_new].id.tolist()[:12])
    review["crop expanded to the whole image"] = expanded.id.tolist()
    review["mask changed since the earlier run"] = m[abs(m.mask_frac_old - m.mask_frac_new) > 1e-6].id.tolist()
    review["orientation changed since the earlier run"] = m[m.chest_final_old != m.chest_final_new].id.tolist()

# ---------------------------------------------------------------- review list
H("Images to look at")
ids = []
first = ["views of a breast disagree", "mismatch with the header", "orientation changed since the earlier run", "suspect mask", "crop expanded to the whole image",
         "weak contact", "100 or more background components (noisy background)", "low coverage", "retried at the lowest level"]
for reason, lst in sorted(review.items(), key=lambda kv: first.index(kv[0]) if kv[0] in first else len(first)):   # priority order: failures first, samples last
    new = [i for i in lst if i not in ids]; ids.extend(new); P(f"{reason}: {len(lst)} ({len(new)} new)")
(out / "review_ids.txt").write_text("\n".join(ids) + "\n")
# Which reasons put each image in the list, and the short priority list (failures first: the categories named in `first`).
why = {}
for reason, lst in review.items():
    for i in lst: why.setdefault(i, []).append(reason)
pd.DataFrame([dict(id=i, first_reason=why[i][0] if len(why[i]) == 1 else sorted(why[i], key=lambda r: first.index(r) if r in first else len(first))[0],
                   all_reasons="; ".join(why[i]), priority=any(r in first for r in why[i])) for i in ids]).to_csv(out / "review_ids_by_reason.csv", index=False)
prio = [i for i in ids if any(r in first for r in why[i])]
(out / "review_ids_priority.txt").write_text("\n".join(prio) + "\n")
P(f"{len(prio)} of them are priority images (failures first): {out / 'review_ids_priority.txt'}; the reasons are in {out / 'review_ids_by_reason.csv'}")
P(f"\n{len(ids)} images written to {out / 'review_ids.txt'}")
P("report:", out / "processed_manifest_report.txt")