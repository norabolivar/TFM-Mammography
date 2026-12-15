"""
Shared helpers of the thesis scripts (no PyTorch needed): selection of rows from a processed manifest, image cache, patient-level metrics.

  read_exclusions(path)                              -> {dataset: set of ids} from manifests/exclusions.csv
  load_processed(manifest, dataset, exclusions, include_bwc=False)
                                                     -> rows of one dataset with role (train/val/test/overlap), int label, patient prefixed by dataset
  array_store(manifest, dataset, arm, root, H, W, cache_dir, ids_needed=None)
                                                     -> (dict id -> row, uint8 array [N, H, W]); cached as .npy when all images are loaded
  boot_auc(y, p, groups, n, seed)                    -> AUC-ROC with a patient-level bootstrap 95% interval
  summarise(y, p, groups, thr, n_boot, seed)         -> AUC and interval, sensitivity at 90% specificity, specificity at 90% sensitivity,
                                                        Brier score, expected calibration error, accuracy / F1 / sensitivity / specificity at thr
  youden_threshold(y, p)                             -> threshold maximising sensitivity + specificity - 1
  fold_ids(groups, k, seed)                          -> fold number per row, all rows of a patient in the same fold
Conventions: label 1 = malignant; every interval resamples PATIENTS (images and the two views of a breast are correlated).
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss

ROLE = {"cbis": {"train_clean": "train", "val_clean": "val", "test_official": "test", "excluded_overlap": "overlap"},
        "tompei": {"train": "train", "val": "val", "test": "test"}}

def read_exclusions(path):
    out = {}
    if path and Path(path).exists():
        e = pd.read_csv(path)
        for ds, g in e.groupby("dataset"): out[ds] = set(g.id)
    return out

def load_processed(manifest, dataset, exclusions=None, include_bwc=False):
    d = pd.read_csv(manifest)
    d = d[~d.id.isin((exclusions or {}).get(dataset, set()))].copy()
    d["role"] = d.split.map(ROLE[dataset])
    d = d[d.role.notna() & d.label.notna()]
    if dataset == "cbis" and not include_bwc: d = d[d.bwc_only == 0]
    d["label"] = d.label.astype(int); d["dataset"] = dataset; d["patient"] = dataset + ":" + d.patient.astype(str)
    return d.reset_index(drop=True)

def array_store(manifest, dataset, arm, root, H, W, cache_dir, ids_needed=None):
    from PIL import Image
    m = pd.read_csv(manifest, usecols=["id", "png_" + arm]); col = "png_" + arm
    key = "%s_%s_%dx%d" % (dataset, arm, H, W); cache = Path(cache_dir); cache.mkdir(parents=True, exist_ok=True)
    npy, ids_f = cache / (key + ".npy"), cache / (key + ".ids.json")
    full = ids_needed is None
    if full and npy.exists() and ids_f.exists() and json.loads(ids_f.read_text()) == list(m.id):
        return {i: k for k, i in enumerate(m.id)}, np.load(npy, mmap_mode="r")
    if not full: m = m[m.id.isin(set(ids_needed))].reset_index(drop=True)
    arr = np.zeros((len(m), H, W), np.uint8)
    for k, r in enumerate(m.itertuples(index=False)):
        im = Image.open(Path(root) / getattr(r, col)).convert("L")
        if im.size != (W, H): im = im.resize((W, H), Image.BOX)          # area averaging, as in the processing step
        arr[k] = np.asarray(im)
    if full: np.save(npy, arr); ids_f.write_text(json.dumps(list(m.id)))
    return {i: k for k, i in enumerate(m.id)}, arr

def fold_ids(groups, k=5, seed=0):
    g = pd.factorize(np.asarray(groups))[0]; order = np.random.RandomState(seed).permutation(g.max() + 1)
    fold_of = np.empty(g.max() + 1, int); fold_of[order] = np.arange(len(order)) % k
    return fold_of[g]

def boot_auc(y, p, groups, n=1000, seed=0):
    y, p = np.asarray(y), np.asarray(p); g = pd.factorize(np.asarray(groups))[0]
    if len(set(y)) < 2: return float("nan"), float("nan"), float("nan")
    idx = [np.where(g == k)[0] for k in range(g.max() + 1)]; rng = np.random.RandomState(seed); vals = []
    for _ in range(n):
        ii = np.concatenate([idx[k] for k in rng.randint(0, len(idx), len(idx))])
        if len(set(y[ii])) == 2: vals.append(roc_auc_score(y[ii], p[ii]))
    lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (float("nan"), float("nan"))
    return float(roc_auc_score(y, p)), float(lo), float(hi)

def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p); return float(thr[np.argmax(tpr - fpr)])

def _sens_at_spec(y, p, spec):
    fpr, tpr, _ = roc_curve(y, p); ok = fpr <= 1 - spec; return float(tpr[ok].max()) if ok.any() else 0.0
def _spec_at_sens(y, p, sens):
    fpr, tpr, _ = roc_curve(y, p); ok = tpr >= sens; return float(1 - fpr[ok].min()) if ok.any() else 0.0

def summarise(y, p, groups, thr=None, n_boot=1000, seed=0):
    y, p = np.asarray(y).astype(int), np.asarray(p, float); auc, lo, hi = boot_auc(y, p, groups, n_boot, seed)
    thr = youden_threshold(y, p) if thr is None else thr; pred = p >= thr
    tp, tn, fp, fn = int((pred & (y == 1)).sum()), int((~pred & (y == 0)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    bins = np.minimum((p * 10).astype(int), 9); ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).sum() for b in range(10) if (bins == b).any()) / len(y)
    return dict(n=len(y), n_pos=int(y.sum()), n_patients=int(pd.Series(np.asarray(groups)).nunique()), auc=auc, auc_lo=lo, auc_hi=hi,
                sens_at_90spec=_sens_at_spec(y, p, 0.9), spec_at_90sens=_spec_at_sens(y, p, 0.9), brier=float(brier_score_loss(y, p)), ece=float(ece), threshold=float(thr),
                accuracy=(tp + tn) / len(y), f1=(2 * tp / (2 * tp + fp + fn)) if tp else 0.0, sensitivity=tp / max(tp + fn, 1), specificity=tn / max(tn + fp, 1))