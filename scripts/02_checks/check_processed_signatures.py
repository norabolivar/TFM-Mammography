#!/usr/bin/env python3
"""
Shortcut test on the PROCESSED images (arm A and arm B).  Thesis: "Shortcut and dataset-origin diagnostics" (RQ4, image part).

PURPOSE
  Two questions, answered with simple image statistics that contain no anatomy of the lesion:
  1. Label: do geometry (where the content sits, padding), intensity summaries, edge lines and the four corner patches predict benign / malignant,
     inside each dataset, and does arm B remove that signal relative to arm A?  A value near 0.5 means no signal; the reference levels are the
     size baselines of the manifests (CBIS without BWC-only about 0.55 to 0.61) and age in CMMD1 (0.68).
  2. Origin: can a classifier tell CBIS-DDSM from CMMD1 from the same statistics, in arm A and in arm B?  (RQ4 asks whether harmonisation removes the
     dataset signature; the thesis expects it does not remove it completely.)  The part on the features of a trained network comes after training.
FEATURES (36 per image; the image is a 1152 x 896 PNG)
  geometry G: share of non-zero pixels, margins of the content box on the four sides, box height and width
  intensity I: mean, SD, 5/25/50/75/95/99th percentiles and share of saturated (>= 250) pixels, over the non-zero pixels
  edges+corners E: brightness of the 3 outermost lines inside the content box on each side and its contrast with the next lines (film-edge
     lines, markers), and mean / SD / max of the four 64 x 64 corner patches of the image (background, markers, fog)
MODELS  logistic regression (standardised) and histogram gradient boosting; 5-fold CV with folds by patient on the development partition
  (train + val), AUC from the out-of-fold predictions (ranked inside each fold before pooling) with a patient-level bootstrap 95% interval; then fitted on the development partition and
  scored on the test partition (CBIS: official test; CMMD1: frozen test) with the same kind of interval.
INPUTS
  --cbis-manifest / --tompei-manifest   final processed_manifest.csv      --cbis-root / --tompei-root   data/processed/<dataset>
  --exclusions manifests/exclusions.csv     --include-bwc (secondary protocol)     --out     --workers    --n-boot    --seed
OUTPUTS (in --out)
  signature_features.csv (cached; delete it to recompute), signature_results.csv, signature_report.txt
USAGE
  python scripts/02_checks/check_processed_signatures.py --cbis-manifest results/03_processing/final/cbis/processed_manifest.csv --cbis-root data/processed/cbis --tompei-manifest results/03_processing/final/tompei/processed_manifest.csv --tompei-root data/processed/tompei --exclusions manifests/exclusions.csv --out results/02_checks/signatures
"""
import argparse, os, platform, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import tfm_eval as ev
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SETS = {"G": ["frac_nz", "m_top", "m_bottom", "m_left", "m_right", "box_h", "box_w"],
        "I": ["i_mean", "i_std", "i_p5", "i_p25", "i_p50", "i_p75", "i_p95", "i_p99", "i_sat"]}

def feats(path):
    from PIL import Image
    a = np.asarray(Image.open(path).convert("L"), dtype=np.uint8); H, W = a.shape; nz = a > 0
    rows, cols = np.where(nz.any(1))[0], np.where(nz.any(0))[0]
    if len(rows) == 0 or len(cols) == 0: return {}
    r0, r1, c0, c1 = rows[0], rows[-1], cols[0], cols[-1]
    f = dict(frac_nz=nz.mean(), m_top=r0 / H, m_bottom=(H - 1 - r1) / H, m_left=c0 / W, m_right=(W - 1 - c1) / W, box_h=(r1 - r0 + 1) / H, box_w=(c1 - c0 + 1) / W)
    v = a[nz].astype(np.float32); q = np.percentile(v, [5, 25, 50, 75, 95, 99])
    f.update(i_mean=v.mean(), i_std=v.std(), i_p5=q[0], i_p25=q[1], i_p50=q[2], i_p75=q[3], i_p95=q[4], i_p99=q[5], i_sat=(v >= 250).mean())
    box = a[r0:r1 + 1, c0:c1 + 1].astype(np.float32); k = 3
    if box.shape[0] > 6 * k and box.shape[1] > 6 * k:
        for n, e, nx in (("left", box[:, :k], box[:, k:5 * k]), ("right", box[:, -k:], box[:, -5 * k:-k]), ("top", box[:k], box[k:5 * k]), ("bottom", box[-k:], box[-5 * k:-k])):
            f["e_" + n] = e.mean(); f["ec_" + n] = e.mean() - nx.mean()
    s = min(64, H // 4, W // 4)
    for n, sl in (("tl", (slice(0, s), slice(0, s))), ("tr", (slice(0, s), slice(W - s, W))), ("bl", (slice(H - s, H), slice(0, s))), ("br", (slice(H - s, H), slice(W - s, W)))):
        pt = a[sl].astype(np.float32); f["c_%s_mean" % n], f["c_%s_std" % n], f["c_%s_max" % n] = pt.mean(), pt.std(), pt.max()
    return f

def extract(df, root, arm, workers):
    paths = [str(Path(root) / p) for p in df["png_" + arm]]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex: out = list(ex.map(feats, paths, chunksize=16))
    else: out = [feats(p) for p in paths]
    return pd.DataFrame(out, index=df.index)

def models(seed):
    return {"logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
            "boosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, random_state=seed)}

def oof(model, X, y, groups, seed, k=5):
    f = ev.fold_ids(groups, k, seed); p = np.zeros(len(y)); raw = np.zeros(len(y))
    for i in range(k):
        m = clone(model)
        m.fit(X[f != i], y[f != i]); q = m.predict_proba(X[f == i])[:, 1]; raw[f == i] = q
        p[f == i] = rankdata(q) / len(q)          # ranks inside the fold: pooling raw scores of folds trained on different class shares biases a no-signal AUC below 0.5
    return p, f, raw                                  # ranked scores (for the AUC) and raw probabilities (for any threshold)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cbis-manifest", required=True); ap.add_argument("--cbis-root", required=True); ap.add_argument("--tompei-manifest", required=True); ap.add_argument("--tompei-root", required=True)
    ap.add_argument("--exclusions", default=None); ap.add_argument("--include-bwc", action="store_true"); ap.add_argument("--out", default="results/02_checks/signatures")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1)); ap.add_argument("--n-boot", type=int, default=500); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images of each dataset (tests)")
    args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    log = open(out / "signature_report.txt", "w", encoding="utf-8")
    def P(*a):
        s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
    P("# command: " + " ".join(sys.argv)); P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)
    excl = ev.read_exclusions(args.exclusions)
    data = {}
    for ds, mf, root in (("cbis", args.cbis_manifest, args.cbis_root), ("tompei", args.tompei_manifest, args.tompei_root)):
        d = ev.load_processed(mf, ds, excl, args.include_bwc); d = d.head(args.limit) if args.limit else d; data[ds] = (d, root)
        P(f"{ds}: {len(d)} images | roles {d.role.value_counts().to_dict()} | malignant share {d.label.mean():.3f} | patients {d.patient.nunique()}")
    fcache = out / "signature_features.csv"
    if fcache.exists() and not args.limit:
        F = pd.read_csv(fcache); P("features read from", fcache)
    else:
        parts = []
        for ds, (d, root) in data.items():
            for arm in ("A", "B"):
                t0 = time.time(); X = extract(d, root, arm, args.workers); X.insert(0, "id", d.id.values); X.insert(1, "dataset", ds); X.insert(2, "arm", arm); parts.append(X)
                P(f"features {ds} arm {arm}: {len(X)} images in {time.time() - t0:.0f} s")
        F = pd.concat(parts, ignore_index=True)
        if not args.limit: F.to_csv(fcache, index=False)
    allcols = [c for c in F.columns if c not in ("id", "dataset", "arm")]
    sets = dict(SETS, E=[c for c in allcols if c.startswith(("e_", "ec_", "c_"))], ALL=allcols)
    rows = []
    P("\n" + "=" * 72 + "\n1. Label (benign / malignant) from image statistics, inside each dataset\n" + "=" * 72)
    for ds, (d, _) in data.items():
        for arm in ("A", "B"):
            fa = F[(F.dataset == ds) & (F.arm == arm)].set_index("id").reindex(d.id); dev = (d.role.isin(["train", "val"])).values; te = (d.role == "test").values
            for sn, cols in sets.items():
                X = fa[cols].fillna(0).values
                for mn, mdl in models(args.seed).items():
                    y = d.label.values; p, _, _ = oof(mdl, X[dev], y[dev], d.patient.values[dev], args.seed); cv = ev.boot_auc(y[dev], p, d.patient.values[dev], args.n_boot, args.seed)
                    fit = models(args.seed)[mn].fit(X[dev], y[dev]); pt = fit.predict_proba(X[te])[:, 1]; tt = ev.boot_auc(y[te], pt, d.patient.values[te], args.n_boot, args.seed)
                    rows.append(dict(task="label", dataset=ds, arm=arm, features=sn, model=mn, n_dev=int(dev.sum()), n_test=int(te.sum()), cv_auc=cv[0], cv_lo=cv[1], cv_hi=cv[2], test_auc=tt[0], test_lo=tt[1], test_hi=tt[2]))
    R = pd.DataFrame(rows)
    for ds in data:
        P(f"\n{ds.upper()}  (CV on the development partition, test on the held-out partition; AUC [95% patient-level bootstrap interval])")
        t = R[R.dataset == ds].copy(); t["CV"] = t.apply(lambda r: "%.3f [%.3f, %.3f]" % (r.cv_auc, r.cv_lo, r.cv_hi), axis=1); t["test"] = t.apply(lambda r: "%.3f [%.3f, %.3f]" % (r.test_auc, r.test_lo, r.test_hi), axis=1)
        P(t[["arm", "features", "model", "CV", "test"]].to_string(index=False))
    P("\n" + "=" * 72 + "\n2. Dataset of origin (CBIS-DDSM against CMMD1) from image statistics\n" + "=" * 72)
    orows = []
    for arm in ("A", "B"):
        fa = pd.concat([F[(F.dataset == ds) & (F.arm == arm)].set_index("id").reindex(data[ds][0].id).assign(patient=data[ds][0].patient.values) for ds in data])
        y = (fa.dataset == "tompei").values.astype(int)
        for sn, cols in sets.items():
            for mn, mdl in models(args.seed).items():
                p, f, raw = oof(mdl, fa[cols].fillna(0).values, y, fa.patient.values, args.seed); fold_auc = [roc_auc_score(y[f == i], p[f == i]) for i in range(5)]
                orows.append(dict(task="origin", dataset="cbis_vs_tompei", arm=arm, features=sn, model=mn, n_dev=len(y), cv_auc=roc_auc_score(y, p), balanced_accuracy=balanced_accuracy_score(y, raw >= 0.5), fold_min=min(fold_auc), fold_max=max(fold_auc)))
    O = pd.DataFrame(orows); P(O[["arm", "features", "model", "cv_auc", "balanced_accuracy", "fold_min", "fold_max"]].round(3).to_string(index=False))
    pd.concat([R, O], ignore_index=True).to_csv(out / "signature_results.csv", index=False)
    P("\nHow to read it: in 1, compare each arm B row with the arm A row of the same features; an AUC whose interval includes 0.5 carries no detectable label signal.")
    P("With few images, cross-validation on a signal-free feature set can fall below 0.5 (the class means of the training folds and of the held-out fold are anti-correlated): when CV and test disagree, read the intervals and prefer the test value.")
    P("In 2, an AUC near 1 means the dataset can be identified from simple statistics (the hypothesis expects this to remain after harmonisation).")
    P("\nreport:", out / "signature_report.txt")

if __name__ == "__main__":
    main()