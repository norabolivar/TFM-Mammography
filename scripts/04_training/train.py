#!/usr/bin/env python3
"""
Train one model on one dataset (source) and evaluate it inside the source and on the other dataset (target).  Thesis: "Training protocol".

PURPOSE
  One run = one source dataset, one arm (A naive or B harmonised), one seed.  The recipe below is IDENTICAL in every run, so that the data (dataset,
  arm) and not the training explain the differences.  Direction 1: source CBIS-DDSM, target CMMD1; direction 2: the reverse.
RECIPE (RECIPE dict in the code, copied to run_info.json)
  EfficientNet-B0 pre-trained on ImageNet (torchvision), one input channel (the stem weights are summed over RGB), one logit; AdamW, learning rate
  3e-4, weight decay 1e-4, 1 warm-up epoch then cosine decay, batch 16, up to 25 epochs, early stopping on the validation AUC-ROC (patience 5), loss
  BCE with logits with pos_weight = negatives / positives of the training set; augmentation: rotation +-5 deg, scale +-5%, translation +-4%, gamma
  0.9-1.1, no flips (arm B has a fixed orientation), applied on the GPU; model selected on the validation partition only.
DATA
  Rows come from the final processed manifests (frozen partitions): CBIS train_clean / val_clean / test_official, CMMD1 train / val / test.
  Primary protocol: CBIS without BWC-only images (--include-bwc for the secondary one).  Ids in --exclusions are dropped.  Images are loaded from the
  PNG arm folders, reduced to --height x --width by area averaging and cached as uint8 arrays (--cache-dir).
OUTPUTS (in --out)
  metrics.json (source validation, internal test, external test; with --finetune-frac also the target images not used for fine-tuning, before and after),
  predictions_<set>.csv (id, patient, label, probability), history.csv, model_best.pt, run_info.json, run_report.txt
  Metrics: AUC-ROC with a patient-level bootstrap 95% interval, sensitivity at 90% specificity, specificity at 90% sensitivity, Brier score, ECE, and
  accuracy / F1 / sensitivity / specificity at the Youden threshold of the SOURCE validation partition (also used on the target).
OPTIONS
  --grad-accum K     K micro-batches of --batch-size images per optimiser step (the recipe batch of 16 is 8 x 2 at full resolution, where 16 does not fit in memory)
  --permute-labels   control: training labels shuffled among training patients; the AUC must be about 0.5
  --finetune-frac F  light fine-tuning on a fraction F of the target patients (stratified), --finetune-epochs epochs at lr x 0.1, no model selection;
                     evaluation on the remaining target patients, with the zero-shot model on the same images
  --cache-only       only build the uint8 image caches (cache/<dataset>_<arm>_<H>x<W>.npy) of the source and the target, for the chosen arm and resolution; upload
                     these instead of the PNG folders when training on another machine (2.3 GB for both arms of both datasets at 576 x 448)
  --smoke            tiny run (48 / 24 / 24 / 32 images, --smoke-epochs epochs, default 1) to check the pipeline end to end; --dry-run: selection and image loading only, no PyTorch
  --track-energy     carbontracker log of the training epochs (carbontracker must be installed)
USAGE
  python scripts/04_training/train.py --source-dataset cbis --source-manifest results/03_processing/final/cbis/processed_manifest.csv --source-root data/processed/cbis --target-dataset tompei --target-manifest results/03_processing/final/tompei/processed_manifest.csv --target-root data/processed/tompei --arm B --seed 0 --exclusions manifests/exclusions.csv --out runs/cbis2tompei_B_s0
STATUS
  A CPU smoke run (48 training images, 1 epoch, 288 x 224) completed and its outputs were checked against the manifests.  Not yet run: the GPU path (AMP),
  several epochs with early stopping, --finetune-frac, --permute-labels in a training run, --track-energy and the full-size image cache.
"""
import argparse, json, math, platform, random, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import tfm_eval as ev
from sklearn.metrics import roc_auc_score

torch = nn = F = torchvision = None                       # imported by import_torch(), so that --dry-run needs no PyTorch

RECIPE = dict(backbone="torchvision efficientnet_b0, ImageNet weights, 1-channel stem (RGB weights summed), 1 logit", optimiser="AdamW", lr=3e-4, weight_decay=1e-4,
              warmup_epochs=1, schedule="cosine", batch_size=16, epochs=25, patience=5, finetune_lr_scale=0.1, finetune_epochs=5,
              loss="BCE with logits, pos_weight = negatives / positives of the training set",
              augmentation="rotation +-5 deg, scale +-5%, translation +-4%, gamma 0.9-1.1, no flips", input_norm="(x/255 - 0.449) / 0.226")

def import_torch():
    global torch, nn, F, torchvision
    import torch, torch.nn as nn, torch.nn.functional as F, torchvision

ARCHS = {"b0": ("efficientnet_b0", "EfficientNet_B0_Weights"), "b3": ("efficientnet_b3", "EfficientNet_B3_Weights")}   # --arch; b0 is the architecture of the main experiments

def build_model(pretrained, arch="b0"):
    builder, enum = ARCHS[arch]
    weights = getattr(torchvision.models, enum).DEFAULT if pretrained else None
    m = getattr(torchvision.models, builder)(weights=weights)
    conv = m.features[0][0]
    new = nn.Conv2d(1, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=False)
    with torch.no_grad(): new.weight.copy_(conv.weight.sum(dim=1, keepdim=True))
    m.features[0][0] = new
    m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    return m

def to_input(batch_u8, device):
    return torch.from_numpy(np.ascontiguousarray(batch_u8)).to(device).float().div_(255.0).unsqueeze(1)

def norm(x): return (x - 0.449) / 0.226

def augment(x):
    B, dev = x.shape[0], x.device
    u = lambda: torch.rand(B, device=dev) * 2 - 1
    ang, sc = u() * (5 * math.pi / 180), 1 + u() * 0.05
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    tx, ty = u() * 0.04 * 2, u() * 0.04 * 2                     # grid coordinates span [-1, 1], so 4% of the side is 0.08
    ar = x.shape[2] / x.shape[3]                                   # height / width: a rotation in normalised grid coordinates needs the aspect ratio
    theta = torch.stack([torch.stack([cos, -sin * ar, tx], 1), torch.stack([sin / ar, cos, ty], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(theta, list(x.shape), align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)
    gamma = 1 + (torch.rand(B, 1, 1, 1, device=dev) * 2 - 1) * 0.1
    return x.clamp(0, 1) ** gamma                                  # keeps 0 at 0 and 1 at 1: the black background stays black

PRED_STATS = {"fp32_batches": 0}                                   # batches of predict() repeated in float32 (written to run_info.json)

def predict(model, arr, pos, device, amp, bs):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(pos), bs):
            x = norm(to_input(arr[pos[i:i + bs]], device))
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                z = model(x).float()
            if amp and not bool(torch.isfinite(z).all()):          # float16 overflow in evaluation mode (seen with EfficientNet-B3): repeat this batch in float32
                z = model(x).float(); PRED_STATS["fp32_batches"] += 1
            out.append(torch.sigmoid(z).squeeze(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)

def fit(model, arr, pos_tr, y_tr, pos_va, y_va, device, amp, epochs, lr, pos_weight, rng, patience, select, bs, tracker=None, log=print, accum=1):
    accum = max(1, min(accum, len(pos_tr) // bs))                  # micro-batches per optimiser step (the effective batch is bs x accum)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=RECIPE["weight_decay"])
    steps = max(1, len(pos_tr) // (bs * accum)); total, warm = epochs * steps, min(steps, max(1, epochs * steps - 1))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    try: scaler = torch.amp.GradScaler("cuda", enabled=amp)
    except (TypeError, AttributeError): scaler = torch.cuda.amp.GradScaler(enabled=amp)
    pw = torch.tensor(float(pos_weight), device=device); best, best_state, wait, hist = -1.0, None, 0, []
    for ep in range(epochs):
        t0 = time.time(); model.train(); perm = rng.permutation(len(pos_tr)); tot = 0.0
        if tracker is not None: tracker.epoch_start()
        for b in range(steps):
            opt.zero_grad(set_to_none=True)
            for a in range(accum):
                k = (b * accum + a) * bs; sel = np.sort(perm[k:k + bs]); x = augment(to_input(arr[pos_tr[sel]], device)); y = torch.from_numpy(y_tr[sel].astype(np.float32)).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    logit = model(norm(x)).squeeze(1)
                loss = F.binary_cross_entropy_with_logits(logit.float(), y, pos_weight=pw)
                scaler.scale(loss / accum).backward(); tot += loss.detach().item() / accum
            scaler.step(opt); scaler.update(); sched.step()
        sec = time.time() - t0; row = dict(epoch=ep + 1, train_loss=tot / steps, seconds=sec, images_per_s=steps * bs * accum / sec, lr=opt.param_groups[0]["lr"])
        if tracker is not None: tracker.epoch_end()
        if select and pos_va is not None and len(pos_va):
            auc = roc_auc_score(y_va, predict(model, arr, pos_va, device, amp, bs)); row["val_auc"] = auc
            if auc > best: best, wait, best_state = auc, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else: wait += 1
        hist.append(row); log("epoch %2d | loss %.4f | val AUC %s | %.0f s | %.1f img/s" % (ep + 1, row["train_loss"], ("%.4f" % row["val_auc"]) if "val_auc" in row else "-", sec, row["images_per_s"]))
        if select and wait >= patience: log("early stop (patience %d)" % patience); break
    if best_state is not None: model.load_state_dict(best_state)
    return hist, best

def sub(df, n, seed):
    return pd.concat([g.sample(min(len(g), max(1, n // 2)), random_state=seed) for _, g in df.groupby("label")]) if len(df) > n else df

def permute_labels(df, seed):
    pl = df.groupby("patient").label.max(); shuf = pd.Series(np.random.RandomState(seed).permutation(pl.values), index=pl.index)
    return df.assign(label=df.patient.map(shuf).astype(int))

def pick_finetune(df, frac, seed):
    pl = df.groupby("patient").label.max(); rng = np.random.RandomState(seed); chosen = []
    for lab in (0, 1):
        ps = pl[pl == lab].index.values
        if len(ps): chosen += list(rng.choice(ps, max(1, int(round(frac * len(ps)))), replace=False))
    return set(chosen)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dataset", required=True, choices=["cbis", "tompei"]); ap.add_argument("--source-manifest", required=True); ap.add_argument("--source-root", required=True)
    ap.add_argument("--target-dataset", choices=["cbis", "tompei"]); ap.add_argument("--target-manifest"); ap.add_argument("--target-root")
    ap.add_argument("--arm", required=True, choices=["A", "B"]); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--exclusions", default=None); ap.add_argument("--include-bwc", action="store_true")
    ap.add_argument("--height", type=int, default=576); ap.add_argument("--width", type=int, default=448)
    ap.add_argument("--epochs", type=int, default=RECIPE["epochs"]); ap.add_argument("--patience", type=int, default=RECIPE["patience"]); ap.add_argument("--batch-size", type=int, default=RECIPE["batch_size"])
    ap.add_argument("--lr", type=float, default=RECIPE["lr"]); ap.add_argument("--grad-accum", type=int, default=1); ap.add_argument("--no-pretrained", action="store_true"); ap.add_argument("--arch", default="b0", choices=sorted(ARCHS), help="EfficientNet variant; b0 (default) is the network of the main experiments, b3 is the backbone check"); ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--permute-labels", action="store_true"); ap.add_argument("--finetune-frac", type=float, default=0.0); ap.add_argument("--finetune-epochs", type=int, default=RECIPE["finetune_epochs"])
    ap.add_argument("--n-boot", type=int, default=1000); ap.add_argument("--cache-dir", default="cache"); ap.add_argument("--out", required=True)
    ap.add_argument("--cache-only", action="store_true"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--smoke-epochs", type=int, default=1); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--track-energy", action="store_true")
    args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    RECIPE["backbone"] = RECIPE["backbone"].replace("efficientnet_b0", ARCHS[args.arch][0])
    logf = open(out / "run_report.txt", "w", encoding="utf-8")
    def P(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
    P("# command: " + " ".join(sys.argv)); P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)
    H, W = args.height, args.width; excl = ev.read_exclusions(args.exclusions); rng = np.random.RandomState(args.seed)
    if args.cache_only:                                  # build the image caches of the chosen arm and resolution, then stop (no PyTorch needed)
        for ds_, mf_, root_ in ((args.source_dataset, args.source_manifest, args.source_root), (args.target_dataset, args.target_manifest, args.target_root)):
            if mf_:
                t0 = time.time(); idx_, arr_ = ev.array_store(mf_, ds_, args.arm, root_, H, W, args.cache_dir); P("cache %s arm %s %dx%d: %s images, %.2f GB, %.0f s" % (ds_, args.arm, H, W, arr_.shape[0], arr_.nbytes / 1e9, time.time() - t0))
        return

    src = ev.load_processed(args.source_manifest, args.source_dataset, excl, args.include_bwc)
    tr, va, te = (src[src.role == r] for r in ("train", "val", "test"))
    ext = ev.load_processed(args.target_manifest, args.target_dataset, excl, args.include_bwc) if args.target_manifest else None
    if args.smoke or args.dry_run:
        tr, va, te = sub(tr, 48, args.seed), sub(va, 24, args.seed), sub(te, 24, args.seed); ext = sub(ext, 32, args.seed) if ext is not None else None
    if args.permute_labels: tr = permute_labels(tr, args.seed)
    for name, d in (("train", tr), ("val", va), ("internal test", te), ("external", ext)):
        if d is not None: P("%-13s %5d images | %4d patients | malignant share %.3f" % (name, len(d), d.patient.nunique(), d.label.mean()))
    pos_weight = (tr.label == 0).sum() / max((tr.label == 1).sum(), 1); P("pos_weight %.3f | arm %s | resolution %dx%d | seed %d | permuted labels: %s" % (pos_weight, args.arm, H, W, args.seed, args.permute_labels))

    limit = lambda d: list(d.id) if (args.smoke or args.dry_run) else None
    idx_s, arr_s = ev.array_store(args.source_manifest, args.source_dataset, args.arm, args.source_root, H, W, args.cache_dir, None if not (args.smoke or args.dry_run) else list(pd.concat([tr, va, te]).id))
    pos = lambda d, idx: np.array([idx[i] for i in d.id])
    p_tr, p_va, p_te = pos(tr, idx_s), pos(va, idx_s), pos(te, idx_s)
    if ext is not None:
        idx_t, arr_t = ev.array_store(args.target_manifest, args.target_dataset, args.arm, args.target_root, H, W, args.cache_dir, limit(ext)); p_ex = pos(ext, idx_t)
    P("arrays: source %s | target %s | mean grey level of the first training images %.1f" % (arr_s.shape, arr_t.shape if ext is not None else "-", float(np.asarray(arr_s[p_tr[:4]]).mean())))
    if args.dry_run: P("dry run finished: selection and image loading work; nothing trained"); return

    import_torch(); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); amp = device.type == "cuda" and not args.no_amp
    P("device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "| amp", amp, "| torch", torch.__version__, "| torchvision", torchvision.__version__)
    if device.type == "cuda": torch.backends.cudnn.benchmark = True
    model = build_model(not args.no_pretrained, args.arch).to(device); epochs = args.smoke_epochs if args.smoke else args.epochs
    tracker = None
    if args.track_energy:
        try:
            from carbontracker.tracker import CarbonTracker
            tracker = CarbonTracker(epochs=epochs, log_dir=str(out / "carbontracker"), verbose=0)
        except Exception as e: P("carbontracker not available:", e)
    t0 = time.time()
    hist, best = fit(model, arr_s, p_tr, tr.label.values, p_va, va.label.values, device, amp, epochs, args.lr, pos_weight, rng, args.patience, True, args.batch_size, tracker, P, args.grad_accum)
    try:
        if tracker is not None: tracker.stop()
    except Exception as e: P("carbontracker stop failed:", e)
    train_seconds = time.time() - t0; pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
    P("best validation AUC %.4f | training %.0f s | peak GPU memory %.2f GB" % (best, train_seconds, torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0))
    torch.save(model.state_dict(), out / "model_best.pt")

    M = {}; thr = None
    def evaluate(name, d, arr, p, thr_):
        pr = predict(model, arr, p, device, amp, args.batch_size); d.assign(prob=pr.astype(np.float64))[["id", "patient", "label", "prob"]].to_csv(out / ("predictions_%s.csv" % name), index=False)
        r = ev.summarise(d.label.values, pr, d.patient.values, thr_, args.n_boot, args.seed); M[name] = r
        P("%-26s AUC %.3f [%.3f, %.3f] | sens@90spec %.3f | spec@90sens %.3f | Brier %.3f | ECE %.3f | acc %.3f F1 %.3f (n %d, malignant %d)" % (
            name, r["auc"], r["auc_lo"], r["auc_hi"], r["sens_at_90spec"], r["spec_at_90sens"], r["brier"], r["ece"], r["accuracy"], r["f1"], r["n"], r["n_pos"])); return r
    rv = evaluate("source_val", va, arr_s, p_va, None); thr = rv["threshold"]; P("threshold (Youden, source validation): %.3f" % thr)
    evaluate("internal_test", te, arr_s, p_te, thr)
    if ext is not None:
        evaluate("external", ext, arr_t, p_ex, thr)
        if args.finetune_frac > 0:
            ft = pick_finetune(ext, args.finetune_frac, args.seed); is_ft = ext.patient.isin(ft).values; rest = ext[~is_ft]; p_rest = p_ex[~is_ft]
            P("fine-tuning on %d images of %d target patients; evaluation on the other %d images" % (is_ft.sum(), len(ft), len(rest)))
            evaluate("external_rest_zero_shot", rest, arr_t, p_rest, thr)
            ftd = ext[is_ft]; pw = (ftd.label == 0).sum() / max((ftd.label == 1).sum(), 1)
            fit(model, arr_t, p_ex[is_ft], ftd.label.values, None, None, device, amp, args.smoke_epochs if args.smoke else args.finetune_epochs, args.lr * RECIPE["finetune_lr_scale"], pw, rng, 0, False, args.batch_size, None, P, args.grad_accum)
            evaluate("external_rest_finetuned", rest, arr_t, p_rest, thr)
    json.dump(M, open(out / "metrics.json", "w"), indent=1)
    json.dump(dict(command=" ".join(sys.argv), recipe=RECIPE, args=vars(args), train_seconds=train_seconds, epochs_run=len(hist), best_val_auc=best,
                   images_per_s_mean=float(np.mean([h["images_per_s"] for h in hist])), device=str(device), torch=torch.__version__,
                   arch=args.arch, fp32_fallback_batches=PRED_STATS["fp32_batches"], peak_gpu_gb=(torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0)), open(out / "run_info.json", "w"), indent=1)
    P("written:", out)

if __name__ == "__main__":
    main()