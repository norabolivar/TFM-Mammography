#!/usr/bin/env python3
"""
Run the planned experiments with train.py, one after the other, skipping the finished ones.  Thesis: "Training and evaluation".

PURPOSE
  The experiments of the thesis are: two directions (CBIS-DDSM -> CMMD1 and CMMD1 -> CBIS-DDSM) x arms A and B x seeds 0, 1, 2 = 12 runs, each with
  light fine-tuning on 10% of the target patients (RQ3), plus one control per direction and seed with permuted training labels (arm B, no fine-tuning): 6 controls with three seeds.
  This script builds the train.py commands, runs them in a sensible order (seed by seed, so that a partial grid is already complete for the first seeds)
  and skips every run whose metrics.json exists, so it can be restarted after an interruption (Kaggle and Colab sessions end).
INPUTS
  --cbis-manifest / --tompei-manifest   final processed_manifest.csv          --exclusions manifests/exclusions.csv
  --cache-dir     folder with the image caches built with train.py --cache-only (one per dataset, arm and resolution)
  --cbis-root / --tompei-root            PNG roots, only needed if a cache is missing (default: current folder)
  --runs-dir      one subfolder per run (default runs)        --height / --width   resolution (default 576 x 448)
  --seeds 0 1 2   --arms A B   --finetune-frac 0.1   --no-controls   --extra "..."   extra arguments for every train.py call (e.g. "--track-energy")
  --only TEXT     run only the names that contain TEXT        --dry-run   print the commands        --stop-on-error
  (write the extra arguments with an equals sign, --extra=--track-energy: argparse rejects a value that starts with two dashes after a space)
OUTPUTS
  runs/<name>/ (everything train.py writes) and runs/grid_log.txt (start, end and return code of every call)
  names: cbis2tompei_B_s0, tompei2cbis_A_s2, cbis2tompei_B_permuted_s0, cbis2tompei_B_permuted_s1, ...
USAGE
  python scripts/04_training/run_grid.py --cbis-manifest results/03_processing/final/cbis/processed_manifest.csv --tompei-manifest results/03_processing/final/tompei/processed_manifest.csv --exclusions manifests/exclusions.csv --cache-dir cache --runs-dir runs
"""
import argparse, shlex, subprocess, sys, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--cbis-manifest", required=True); ap.add_argument("--tompei-manifest", required=True); ap.add_argument("--exclusions", default=None)
ap.add_argument("--cbis-root", default="."); ap.add_argument("--tompei-root", default="."); ap.add_argument("--cache-dir", default="cache"); ap.add_argument("--runs-dir", default="runs")
ap.add_argument("--height", type=int, default=576); ap.add_argument("--width", type=int, default=448)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2]); ap.add_argument("--arms", nargs="+", default=["A", "B"], choices=["A", "B"])
ap.add_argument("--finetune-frac", type=float, default=0.1); ap.add_argument("--no-controls", action="store_true"); ap.add_argument("--extra", default="")
ap.add_argument("--only", default=""); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--stop-on-error", action="store_true")
ap.add_argument("--train-script", default=str(Path(__file__).resolve().parent / "train.py")); ap.add_argument("--python", default=sys.executable)
args = ap.parse_args()

info = {"cbis": (args.cbis_manifest, args.cbis_root), "tompei": (args.tompei_manifest, args.tompei_root)}
jobs = []                                                                   # (name, [train.py arguments])
for seed in args.seeds:                                                     # seed by seed, so that a partial grid is complete for the first seeds
    for src, tgt in (("cbis", "tompei"), ("tompei", "cbis")):
        for arm in args.arms:
            jobs.append(("%s2%s_%s_s%d" % (src, tgt, arm, seed), src, tgt, arm, seed, False))
if not args.no_controls:
    for seed in args.seeds:                                                 # the spread of the controls over seeds is what is read, not one interval
        for src, tgt in (("cbis", "tompei"), ("tompei", "cbis")): jobs.append(("%s2%s_B_permuted_s%d" % (src, tgt, seed), src, tgt, "B", seed, True))

runs = Path(args.runs_dir); runs.mkdir(parents=True, exist_ok=True)
log = open(runs / "grid_log.txt", "a", encoding="utf-8")
def L(s): print(s, flush=True); log.write(s + "\n"); log.flush()
L("# grid started %s | %d jobs | resolution %dx%d | extra: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), len(jobs), args.height, args.width, args.extra or "-"))
failed = []
for name, src, tgt, arm, seed, permuted in jobs:
    if args.only and args.only not in name: continue
    out = runs / name
    if (out / "metrics.json").exists(): L("skip  %s (finished)" % name); continue
    cmd = [args.python, args.train_script, "--source-dataset", src, "--source-manifest", info[src][0], "--source-root", info[src][1],
           "--target-dataset", tgt, "--target-manifest", info[tgt][0], "--target-root", info[tgt][1], "--arm", arm, "--seed", str(seed),
           "--height", str(args.height), "--width", str(args.width), "--cache-dir", args.cache_dir, "--out", str(out)]
    if args.exclusions: cmd += ["--exclusions", args.exclusions]
    cmd += ["--permute-labels"] if permuted else (["--finetune-frac", str(args.finetune_frac)] if args.finetune_frac > 0 else [])
    cmd += shlex.split(args.extra)
    if args.dry_run: print(" ".join(shlex.quote(c) for c in cmd)); continue
    t0 = time.time(); L("start %s at %s" % (name, time.strftime("%H:%M:%S")))
    rc = subprocess.run(cmd).returncode; L("end   %s | return code %d | %.0f s" % (name, rc, time.time() - t0))
    if rc != 0:
        failed.append(name)
        if args.stop_on_error: break
L("# grid finished %s | failed: %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), ", ".join(failed) or "none"))
