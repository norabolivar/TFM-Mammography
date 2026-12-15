#!/usr/bin/env python3
"""
Dataset-of-origin probe on the features of the trained networks.  Thesis: "Shortcut and dataset-origin diagnostics" (RQ4, network part).

PURPOSE
  RQ4 asks whether harmonisation removes the dataset signature.  Section "Shortcut test on the processed images" answered it for simple image
  statistics.  Here the question is put to the networks: the 1,280 pooled features of the best model of each run are extracted for ALL images of both
  datasets (primary protocol, in the arm the model was trained on) and a linear classifier is fitted to tell CBIS-DDSM from CMMD1.  An AUC-ROC near 1
  means that the features still carry the dataset.  The same probe on the untrained ImageNet backbone (--include-imagenet) is the reference.
METHOD
  features: EfficientNet-B0 up to the global average pooling (1,280 values), input and normalisation exactly as in training, no augmentation, mixed precision on the GPU.
  probe: standardised logistic regression, 5-fold cross-validation with folds by patient; AUC-ROC is the mean over the five folds (minimum and maximum are kept in the csv),
         and the balanced accuracy is computed on the out-of-fold predictions at probability 0.5.  Features are cached per run (--features-dir): extraction needs PyTorch and a GPU, the probe does not.
INPUTS
  --runs-dir      folder(s) written by run_grid.py with model_best.pt and run_info.json (primary protocol, permuted-label controls skipped)
  --cbis-manifest / --tompei-manifest   final processed_manifest.csv      --cbis-root / --tompei-root   PNG roots (only if a cache is missing)
  --exclusions    manifests/exclusions.csv   --cache-dir   image caches (as in train.py)   --height / --width   (default 576 x 448)   --features-dir   --out
  --include-imagenet   also probe the ImageNet-pretrained backbone (needs the weights in the torch cache or internet)      --no-extract   never use PyTorch: only read cached features
OUTPUTS (in --out)
  probe_origin_report.txt, probe_origin_results.csv, and <features-dir>/<run>.npz (ids, float16 features)
USAGE (Kaggle, with GPU)
  python scripts/04_training/probe_origin.py --runs-dir /kaggle/input/<models>/runs_576 --cbis-manifest ... --cbis-root ... --tompei-manifest ... --tompei-root ... --exclusions ... --cache-dir /kaggle/working/cache --out /kaggle/working/probe --include-imagenet
USAGE (laptop, features already extracted)
  python scripts/04_training/probe_origin.py --runs-dir results/04_training/runs_576 --cbis-manifest ... --tompei-manifest ... --features-dir results/04_training/probe/features --out results/04_training/probe --no-extract
"""
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import tfm_eval as ev
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ap = argparse.ArgumentParser()
ap.add_argument("--runs-dir", nargs="+", required=True); ap.add_argument("--cbis-manifest", required=True); ap.add_argument("--tompei-manifest", required=True)
ap.add_argument("--cbis-root", default="."); ap.add_argument("--tompei-root", default="."); ap.add_argument("--exclusions", default=None); ap.add_argument("--cache-dir", default="cache")
ap.add_argument("--height", type=int, default=576); ap.add_argument("--width", type=int, default=448); ap.add_argument("--batch-size", type=int, default=64)
ap.add_argument("--features-dir", default=None); ap.add_argument("--out", default="results/04_training/probe"); ap.add_argument("--include-imagenet", action="store_true")
ap.add_argument("--no-extract", action="store_true"); ap.add_argument("--folds", type=int, default=5); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--arch", default="b0", choices=["b0", "b3"], help="EfficientNet variant of the runs (b0 gives 1,280 features, b3 gives 1,536)")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True); fdir = Path(args.features_dir) if args.features_dir else out / "features"; fdir.mkdir(parents=True, exist_ok=True)
log = open(out / "probe_origin_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n")
P("# command: " + " ".join(sys.argv)); P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)

excl = ev.read_exclusions(args.exclusions)
sets = {"cbis": ev.load_processed(args.cbis_manifest, "cbis", excl), "tompei": ev.load_processed(args.tompei_manifest, "tompei", excl)}
allimg = pd.concat([sets["cbis"][["id", "patient", "dataset"]], sets["tompei"][["id", "patient", "dataset"]]], ignore_index=True)
P(f"images: CBIS-DDSM {len(sets['cbis'])} | CMMD1 {len(sets['tompei'])} | patients {allimg.patient.nunique()}")

# ---------------------------------------------------------------- features (needs PyTorch only when a cache file is missing)
torch = None
def build(pretrained):
    import torchvision, torch.nn as nn
    name = {"b0": "EfficientNet_B0_Weights", "b3": "EfficientNet_B3_Weights"}[args.arch]
    m = getattr(torchvision.models, "efficientnet_" + args.arch)(weights=getattr(torchvision.models, name).DEFAULT if pretrained else None)
    conv = m.features[0][0]; new = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=False)
    with torch.no_grad(): new.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
    m.features[0][0] = new; m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1); return m

def extract(arm, ckpt):
    """1,280 pooled features of every image, in the order of `allimg`, for the model in `ckpt` (None = untrained ImageNet backbone)."""
    global torch
    import torch as _t; torch = _t
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = dev.type == "cuda"
    m = build(ckpt is None)
    if ckpt is not None: m.load_state_dict(torch.load(ckpt, map_location="cpu"))
    m = m.to(dev).eval(); feats = []
    for ds, mf, root in (("cbis", args.cbis_manifest, args.cbis_root), ("tompei", args.tompei_manifest, args.tompei_root)):
        idx, arr = ev.array_store(mf, ds, arm, root, args.height, args.width, args.cache_dir)
        pos = np.array([idx[i] for i in sets[ds].id])
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            for s in range(0, len(pos), args.batch_size):
                x = torch.from_numpy(np.ascontiguousarray(arr[pos[s:s + args.batch_size]])).to(dev).float().div_(255.0).unsqueeze(1)
                f = m.avgpool(m.features((x - 0.449) / 0.226)).flatten(1); feats.append(f.float().cpu().numpy())
    return np.concatenate(feats).astype(np.float16)

def features_for(name, arm, ckpt):
    f = fdir / (name + ".npz")
    if f.exists():
        z = np.load(f, allow_pickle=True)
        if list(z["ids"]) == list(allimg.id): return z["X"].astype(np.float32)
        P(f"cached features of {name} do not match the images: recomputing")
    if args.no_extract: return None
    X = extract(arm, ckpt); np.savez_compressed(f, ids=np.array(allimg.id), X=X); return X.astype(np.float32)

# ---------------------------------------------------------------- probe
def probe(X, y, groups):
    f = ev.fold_ids(groups, args.folds, args.seed); raw = np.zeros(len(y)); aucs = []
    base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.05))
    for i in range(args.folds):
        m = clone(base).fit(X[f != i], y[f != i]); raw[f == i] = m.predict_proba(X[f == i])[:, 1]; aucs.append(roc_auc_score(y[f == i], raw[f == i]))
    return float(np.mean(aucs)), float(np.min(aucs)), float(np.max(aucs)), balanced_accuracy_score(y, raw >= 0.5)

jobs = []
for rd in args.runs_dir:
    for d in sorted(Path(rd).iterdir()):
        if d.is_dir() and (d / "run_info.json").exists():
            a = json.load(open(d / "run_info.json"))["args"]
            if a["permute_labels"] or a.get("include_bwc") or a.get("height") != args.height: continue
            jobs.append((d.name, a["source_dataset"], a["arm"], a["seed"], d / "model_best.pt"))
if args.include_imagenet:
    jobs += [("imagenet_A", "imagenet", "A", 0, None), ("imagenet_B", "imagenet", "B", 0, None)]
P(f"{len(jobs)} models to probe")
y = (allimg.dataset == "tompei").values.astype(int); rows = []
for name, src, arm, seed, ckpt in jobs:
    X = features_for(name, arm, ckpt)
    if X is None: P("no cached features for", name, "(skipped)"); continue
    auc, lo, hi, bal = probe(X, y, allimg.patient.values); rows.append(dict(run=name, trained_on=src, arm=arm, seed=seed, probe_auc=auc, fold_min=lo, fold_max=hi, probe_balanced_accuracy=bal)); P("%-28s probe AUC %.4f | balanced accuracy %.3f" % (name, auc, bal))
R = pd.DataFrame(rows)
if R.empty: P("nothing probed"); sys.exit(0)
R.to_csv(out / "probe_origin_results.csv", index=False)
ms = lambda s: "%.4f +- %.4f" % (s.mean(), s.std(ddof=1)) if len(s) > 1 else "%.4f" % s.mean()
P("\n" + "=" * 78 + "\nDataset of origin from network features (AUC-ROC of the probe, mean +- SD over runs)\n" + "=" * 78)
P(R.groupby(["trained_on", "arm"]).agg(runs=("run", "size"), probe_auc=("probe_auc", ms), balanced_accuracy=("probe_balanced_accuracy", ms)).to_string())
P("\nAn AUC-ROC near 1 means the features still identify the dataset. Compare arm B with arm A, and both with the ImageNet backbone (reference).")
P("Reference from image statistics (Section on the shortcut test): arm A 1.000 and arm B 0.999 with all features, geometry alone 1.000 and 0.924.")
P("\nreport:", out / "probe_origin_report.txt")