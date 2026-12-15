#!/usr/bin/env python3
"""
Summarise the runs of train.py / run_grid.py.  Thesis: "Results".

PURPOSE
  Reads runs/<name>/metrics.json and run_info.json and gives, per configuration (source dataset, arm), the mean and SD over seeds of the validation,
  internal and external AUC-ROC, the drop (internal - external), sensitivity at 90% specificity, calibration, the effect of fine-tuning, and the cost;
  the paired arm B - arm A differences by seed; and the permuted-label controls.  No significance test is computed: with three seeds the SD and the
  range are reported, and the intervals of every single run (patient-level bootstrap) stay in metrics.json.
INPUTS
  --runs-dir   one or more folders written by run_grid.py; runs are grouped by protocol (primary or BWC included), resolution, source dataset and arm      --out   report folder (default: the first runs folder)
OUTPUTS (in --out)
  runs_table.csv (one row per run), summary_by_configuration.csv, paired_arm_differences.csv, summary_report.txt
READING NOTES
  drop = internal test AUC - external AUC of the same run (positive: the model transfers worse than it performs inside its dataset).
  finetune_gain = AUC after fine-tuning - AUC before it, both on the target patients NOT used for fine-tuning.
  Threshold-based target metrics (accuracy, F1 at the source threshold) are not summarised: they degenerate under dataset shift.
USAGE
  python scripts/04_training/summarise_runs.py --runs-dir runs_576 --out results/04_training/576
"""
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--runs-dir", nargs="+", required=True); ap.add_argument("--out", default=None)
args = ap.parse_args()
out = Path(args.out) if args.out else Path(args.runs_dir[0]); out.mkdir(parents=True, exist_ok=True)
log = open(out / "summary_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
P("# command: " + " ".join(sys.argv)); P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)

rows = []
for rd in args.runs_dir:
    for d in sorted(Path(rd).iterdir()):
        mj, ij = d / "metrics.json", d / "run_info.json"
        if not (d.is_dir() and mj.exists() and ij.exists()): continue
        m, info = json.load(open(mj)), json.load(open(ij)); a = info["args"]
        g = lambda k, f: m[k][f] if k in m else np.nan
        rows.append(dict(run=d.name, runs_dir=str(rd), protocol=("secondary (BWC included)" if a.get("include_bwc") else "primary"), source=a["source_dataset"], target=a.get("target_dataset"), arm=a["arm"], seed=a["seed"], permuted=bool(a["permute_labels"]),
                         res="%dx%d" % (a["height"], a["width"]), val_auc=g("source_val", "auc"), internal_auc=g("internal_test", "auc"), internal_lo=g("internal_test", "auc_lo"), internal_hi=g("internal_test", "auc_hi"),
                         external_auc=g("external", "auc"), external_lo=g("external", "auc_lo"), external_hi=g("external", "auc_hi"),
                         internal_sens90=g("internal_test", "sens_at_90spec"), external_sens90=g("external", "sens_at_90spec"), internal_ece=g("internal_test", "ece"), external_ece=g("external", "ece"),
                         rest_zero_shot_auc=g("external_rest_zero_shot", "auc"), rest_finetuned_auc=g("external_rest_finetuned", "auc"),
                         epochs_run=info["epochs_run"], train_minutes=info["train_seconds"] / 60, images_per_s=info["images_per_s_mean"], peak_gpu_gb=info["peak_gpu_gb"]))
R = pd.DataFrame(rows)
if R.empty: P("no finished runs found in", args.runs_dir); sys.exit(0)
R["drop"] = R.internal_auc - R.external_auc; R["finetune_gain"] = R.rest_finetuned_auc - R.rest_zero_shot_auc
R.to_csv(out / "runs_table.csv", index=False)
P(f"\n{len(R)} finished runs: {R.permuted.sum()} permuted-label controls, {(~R.permuted).sum()} main runs | resolutions {sorted(R.res.unique())} | protocols {sorted(R.protocol.unique())}")
ms = lambda s: "%.3f +- %.3f" % (s.mean(), s.std(ddof=1)) if s.notna().sum() > 1 else ("%.3f" % s.mean() if s.notna().any() else "-")

main = R[~R.permuted]
P("\n" + "=" * 78 + "\n1. Main runs: mean +- SD over seeds (AUC-ROC)\n" + "=" * 78)
cfg = []
for (prot, res, src, arm), g in main.groupby(["protocol", "res", "source", "arm"]):
    cfg.append(dict(protocol=prot, res=res, source=src, target=g.target.iloc[0], arm=arm, seeds=len(g), val=ms(g.val_auc), internal=ms(g.internal_auc), external=ms(g.external_auc), drop=ms(g["drop"]),
                    int_sens90=ms(g.internal_sens90), ext_sens90=ms(g.external_sens90), ext_ece=ms(g.external_ece), finetune_gain=ms(g.finetune_gain),
                    epochs=("%.1f" % g.epochs_run.mean()), minutes=("%.1f" % g.train_minutes.mean())))
C = pd.DataFrame(cfg); C.to_csv(out / "summary_by_configuration.csv", index=False); P(C.to_string(index=False))

P("\n" + "=" * 78 + "\n2. Paired differences arm B - arm A, by seed\n" + "=" * 78)
pd_rows = []
for (prot, res, src), g in main.groupby(["protocol", "res", "source"]):
    w = g.pivot_table(index="seed", columns="arm", values=["internal_auc", "external_auc", "drop", "val_auc"])
    if not {"A", "B"} <= set(g.arm): continue
    for met in ("val_auc", "internal_auc", "external_auc", "drop"):
        diff = (w[met]["B"] - w[met]["A"]).dropna()
        pd_rows.append(dict(protocol=prot, res=res, source=src, metric=met, seeds=len(diff), mean_B_minus_A=diff.mean(), sd=diff.std(ddof=1) if len(diff) > 1 else np.nan, min=diff.min(), max=diff.max(), per_seed=" ".join("%+.3f" % x for x in diff)))
D = pd.DataFrame(pd_rows)
if len(D): D.to_csv(out / "paired_arm_differences.csv", index=False); P(D.round(3).to_string(index=False)); P("(a negative difference in 'drop' means arm B loses less when changing dataset; with three seeds read the range, not a p-value)")
else: P("needs both arms for the same source")

P("\n" + "=" * 78 + "\n3. Controls with permuted training labels (AUC-ROC should scatter around 0.5)\n" + "=" * 78)
ctl = R[R.permuted]
P(ctl[["run", "val_auc", "internal_auc", "internal_lo", "internal_hi", "external_auc", "external_lo", "external_hi"]].round(3).to_string(index=False) if len(ctl) else "no control runs yet")
if len(ctl):
    P("\nmean +- SD over the control seeds:"); P(ctl.groupby("source").agg(seeds=("run", "size"), internal=("internal_auc", ms), external=("external_auc", ms)).to_string())
    P("The interval of one run covers the test sample, not the randomness of training: a network trained on shuffled labels is an arbitrary function whose AUC-ROC can sit a few points away from 0.5.")
    P("Read the control from the spread over seeds and compare it with the main runs; a mean far from 0.5 on every seed, or one close to the main runs, would point to a leak.")

P("\n" + "=" * 78 + "\n4. Cost\n" + "=" * 78)
P(R.groupby(["protocol", "res", "source"]).agg(runs=("run", "size"), minutes_per_run=("train_minutes", "mean"), images_per_s=("images_per_s", "mean"), peak_gpu_gb=("peak_gpu_gb", "max")).round(2).to_string())
P("\nfiles:", out)