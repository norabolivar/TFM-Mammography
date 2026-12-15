#!/usr/bin/env python3
"""
Paired analysis of arm B against arm A, seed ensembles and drops, from the saved predictions.  Thesis: "Results".

PURPOSE
  summarise_runs.py gives the difference between the arms by seed.  This script adds what a reader needs to judge it:
  1. the difference arm B - arm A of the AUC-ROC with a PAIRED patient-level bootstrap interval (both arms are scored on the same test images and
     the same resampled patients), per seed and averaged over seeds;
  2. the ENSEMBLE of the seeds (mean of the probabilities of the runs of one arm, image by image): AUC-ROC of each arm and their difference;
  3. the difference of the DROP between datasets, (internal - external) of arm B minus (internal - external) of arm A, with an interval
     (internal and external images are different, so they are resampled independently);
  4. with --subgroups, the paired seed-averaged difference inside each subgroup (density, lesion type, subtlety, age, finding type).
  The intervals cover the sampling of the test patients for the models that were trained; they do not cover the randomness of training, which is the
  spread over seeds that summarise_runs.py reports.  A seed-averaged difference whose interval excludes 0 is marked with *.
INPUTS
  --runs-dir     folder(s) written by run_grid.py (primary protocol; permuted-label and BWC runs are skipped)
  --out          report folder        --n-boot (default 1000)       --seed        --min-per-class (default 10, subgroups)
  --subgroups    also analyse the subgroups; needs --cbis-manifest, --cbis-abnormalities and --tompei-manifest (as in subgroup_analysis.py)
OUTPUTS (in --out)
  paired_results.csv (long table), paired_report.txt
USAGE
  python scripts/04_training/paired_analysis.py --runs-dir results/04_training/runs_576 --out results/04_training/paired --subgroups --cbis-manifest manifests/cbis/manifest.csv --cbis-abnormalities manifests/cbis/abnormalities.csv --tompei-manifest manifests/tompei/tompei_manifest.csv
"""
import argparse, json, platform, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

ap = argparse.ArgumentParser()
ap.add_argument("--runs-dir", nargs="+", required=True); ap.add_argument("--out", default="results/04_training/paired"); ap.add_argument("--n-boot", type=int, default=1000)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--min-per-class", type=int, default=10); ap.add_argument("--subgroups", action="store_true")
ap.add_argument("--cbis-manifest"); ap.add_argument("--cbis-abnormalities", default="manifests/cbis/abnormalities.csv"); ap.add_argument("--tompei-manifest")
ap.add_argument("--include-bwc-runs", action="store_true")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
log = open(out / "paired_report.txt", "w", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s); log.write(s + "\n")
P("# command: " + " ".join(sys.argv)); P("# run at " + time.strftime("%Y-%m-%d %H:%M:%S") + " | python " + platform.python_version() + " | numpy " + np.__version__ + " | pandas " + pd.__version__)

def auc(y, p):
    r = rankdata(p); n1 = int(y.sum()); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

# ---------------------------------------------------------------- read the runs
runs = {}
for rd in args.runs_dir:
    for d in sorted(Path(rd).iterdir()):
        ij = d / "run_info.json"
        if not (d.is_dir() and ij.exists() and (d / "predictions_internal_test.csv").exists() and (d / "predictions_external.csv").exists()): continue
        a = json.load(open(ij))["args"]
        if a["permute_labels"] or (a.get("include_bwc") and not args.include_bwc_runs): continue
        runs[(a["source_dataset"], a["arm"], a["seed"])] = d
P(f"{len(runs)} runs read")
VARS = None
if args.subgroups:
    from tfm_groups import group_variables
    VARS = group_variables(args.cbis_manifest, args.cbis_abnormalities, args.tompei_manifest)

rows = []
def add(source, sset, scope, n, npos, quantity, est, lo, hi): rows.append(dict(source=source, set=sset, scope=scope, n=n, n_malignant=npos, quantity=quantity, estimate=est, lo=lo, hi=hi))
def ci(x): return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))

def seed_test(d):
    """Paired differences B - A, one per seed: mean, 95% t interval and the exact two-sided sign-flip p-value (all 2^n sign patterns).
    The smallest attainable p is 2 / 2^n: 0.25 with 3 seeds, 0.031 with 6, 0.0078 with 8."""
    from itertools import product
    from scipy import stats
    d = np.asarray(d, float); n = len(d)
    if n < 2: return float(d.mean()), float("nan"), float("nan"), float("nan")
    signs = np.array(list(product([-1, 1], repeat=n))); p = float(np.mean(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12))
    half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return float(d.mean()), float(d.mean() - half), float(d.mean() + half), p

def load(source, sset, seeds):
    """images of the set and the probabilities of every (arm, seed) aligned on the same ids"""
    fname = "predictions_internal_test.csv" if sset == "internal" else "predictions_external.csv"
    ref = pd.read_csv(runs[(source, "A", seeds[0])] / fname)[["id", "patient", "label"]]; prob = {}
    for arm in ("A", "B"):
        for s in seeds:
            q = pd.read_csv(runs[(source, arm, s)] / fname).set_index("id").reindex(ref.id)
            if q.prob.isna().any(): sys.exit(f"the runs of {source} {sset} do not share the same images")
            if not (q.label.values == ref.label.values).all(): sys.exit(f"the labels of {source} {sset} differ between runs: the predictions are not of the same images")
            prob[(arm, s)] = q.prob.values
    return ref, prob

def replicates(y, groups, prob, seeds, n_boot, rng):
    """AUC-ROC replicates [n_boot, n_seeds] of each arm and of the seed ensembles, resampling patients"""
    g = pd.factorize(np.asarray(groups))[0]; idx = [np.where(g == k)[0] for k in range(g.max() + 1)]
    EA, EB = np.mean([prob[("A", s)] for s in seeds], axis=0), np.mean([prob[("B", s)] for s in seeds], axis=0)
    A, B = np.full((n_boot, len(seeds)), np.nan), np.full((n_boot, len(seeds)), np.nan); eA, eB = np.full(n_boot, np.nan), np.full(n_boot, np.nan)
    for r in range(n_boot):
        ii = np.concatenate([idx[k] for k in rng.randint(0, len(idx), len(idx))]); yy = y[ii]
        if yy.min() == yy.max(): continue
        for j, s in enumerate(seeds): A[r, j], B[r, j] = auc(yy, prob[("A", s)][ii]), auc(yy, prob[("B", s)][ii])
        eA[r], eB[r] = auc(yy, EA[ii]), auc(yy, EB[ii])
    point = dict(A=np.array([auc(y, prob[("A", s)]) for s in seeds]), B=np.array([auc(y, prob[("B", s)]) for s in seeds]), eA=auc(y, EA), eB=auc(y, EB))
    return A, B, eA, eB, point

rng = np.random.RandomState(args.seed); REP = {}
for source in sorted({k[0] for k in runs}):
    seeds = sorted({k[2] for k in runs if k[0] == source and k[1] == "A"} & {k[2] for k in runs if k[0] == source and k[1] == "B"})
    if not seeds: continue
    P("\n" + "=" * 100 + f"\nmodels trained on {source}: seeds {seeds}\n" + "=" * 100)
    for sset in ("internal", "external"):
        ref, prob = load(source, sset, seeds); y = ref.label.values.astype(int)
        A, B, eA, eB, pt = replicates(y, ref.patient.values, prob, seeds, args.n_boot, rng); REP[(source, sset)] = (A, B, eA, eB, pt)
        dsd = (B - A); mean_d = np.nanmean(dsd, axis=1)
        P(f"\n{sset} set: {len(y)} images, {int(y.sum())} malignant, {ref.patient.nunique()} patients")
        for j, s in enumerate(seeds):
            lo, hi = ci(dsd[:, j][~np.isnan(dsd[:, j])]); est = pt["B"][j] - pt["A"][j]; add(source, sset, "all", len(y), int(y.sum()), f"diff_B_minus_A_seed{s}", est, lo, hi)
            P("  seed %d: arm A %.3f | arm B %.3f | B - A %+.3f [%+.3f, %+.3f]%s" % (s, pt["A"][j], pt["B"][j], est, lo, hi, " *" if lo > 0 or hi < 0 else ""))
        est = float((pt["B"] - pt["A"]).mean()); lo, hi = ci(mean_d[~np.isnan(mean_d)]); add(source, sset, "all", len(y), int(y.sum()), "diff_B_minus_A_seed_mean", est, lo, hi)
        P("  mean over seeds of B - A: %+.3f [%+.3f, %+.3f]%s" % (est, lo, hi, " *" if lo > 0 or hi < 0 else ""))
        m_s, l_s, h_s, pexact = seed_test(pt["B"] - pt["A"]); add(source, sset, "all", len(y), int(y.sum()), "seed_test_B_minus_A", m_s, l_s, h_s)
        P("  across the %d seeds (paired): B - A %+.3f, 95%% t interval [%+.3f, %+.3f], exact sign-flip p = %.4f (smallest possible %.4f)" % (len(seeds), m_s, l_s, h_s, pexact, 2 / 2 ** len(seeds)))
        lA, hA = ci(eA[~np.isnan(eA)]); lB, hB = ci(eB[~np.isnan(eB)]); de = eB - eA; lo, hi = ci(de[~np.isnan(de)])
        add(source, sset, "all", len(y), int(y.sum()), "ensemble_A", pt["eA"], lA, hA); add(source, sset, "all", len(y), int(y.sum()), "ensemble_B", pt["eB"], lB, hB); add(source, sset, "all", len(y), int(y.sum()), "ensemble_diff_B_minus_A", pt["eB"] - pt["eA"], lo, hi)
        P("  ensemble of the %d seeds: arm A %.3f [%.3f, %.3f] | arm B %.3f [%.3f, %.3f] | B - A %+.3f [%+.3f, %+.3f]%s" % (len(seeds), pt["eA"], lA, hA, pt["eB"], lB, hB, pt["eB"] - pt["eA"], lo, hi, " *" if lo > 0 or hi < 0 else ""))
        if VARS is not None:
            ds_name = ref.patient.iloc[0].split(":")[0]; V = VARS[ds_name].reindex(ref.id).reset_index(drop=True); sub_rows = []
            for var in V.columns:
                for grp, gi in V.groupby(var).groups.items():
                    gi = np.array(sorted(gi)); yy = y[gi]; npos, nneg = int(yy.sum()), int((1 - yy).sum())
                    if min(npos, nneg) < args.min_per_class: continue
                    pg = {k: v[gi] for k, v in prob.items()}; a_, b_, _, _, p_ = replicates(yy, ref.patient.values[gi], pg, seeds, max(200, args.n_boot // 2), rng)
                    md = np.nanmean(b_ - a_, axis=1); lo, hi = ci(md[~np.isnan(md)]); est = float((p_["B"] - p_["A"]).mean()); add(source, sset, f"{var}: {grp}", len(gi), npos, "diff_B_minus_A_seed_mean", est, lo, hi)
                    sub_rows.append(dict(group=f"{var}: {grp}", images=len(gi), malignant=npos, arm_A="%.3f" % p_["A"].mean(), arm_B="%.3f" % p_["B"].mean(), B_minus_A="%+.3f [%+.3f, %+.3f]%s" % (est, lo, hi, " *" if lo > 0 or hi < 0 else "")))
            if sub_rows: P(f"\n  subgroups of the {sset} set (seed-averaged, paired; groups with fewer than {args.min_per_class} images of either class are left out):"); P(pd.DataFrame(sub_rows).to_string(index=False))

# ---------------------------------------------------------------- the drop
P("\n" + "=" * 100 + "\nDrop = internal AUC-ROC minus external AUC-ROC; arm B minus arm A (internal and external images resampled independently)\n" + "=" * 100)
for source in sorted({k[0] for k in REP}):
    if (source, "internal") not in REP or (source, "external") not in REP: continue
    Ai, Bi, eAi, eBi, pi = REP[(source, "internal")]; Ae, Be, eAe, eBe, pe = REP[(source, "external")]
    dd = (Bi - Be) - (Ai - Ae); md = np.nanmean(dd, axis=1); lo, hi = ci(md[~np.isnan(md)]); est = float(((pi["B"] - pe["B"]) - (pi["A"] - pe["A"])).mean())
    de = (eBi - eBe) - (eAi - eAe); lo2, hi2 = ci(de[~np.isnan(de)]); est2 = (pi["eB"] - pe["eB"]) - (pi["eA"] - pe["eA"])
    add(source, "drop", "all", 0, 0, "drop_diff_B_minus_A_seed_mean", est, lo, hi); add(source, "drop", "all", 0, 0, "drop_diff_B_minus_A_ensemble", est2, lo2, hi2)
    P("models trained on %s: drop of arm A %.3f, drop of arm B %.3f (seed means); B - A %+.3f [%+.3f, %+.3f]%s | ensembles: %+.3f [%+.3f, %+.3f]%s" % (
        source, (pi["A"] - pe["A"]).mean(), (pi["B"] - pe["B"]).mean(), est, lo, hi, " *" if lo > 0 or hi < 0 else "", est2, lo2, hi2, " *" if lo2 > 0 or hi2 < 0 else ""))
    dseed = (pi["B"] - pe["B"]) - (pi["A"] - pe["A"]); m_s, l_s, h_s, pexact = seed_test(dseed); add(source, "drop", "all", 0, 0, "seed_test_drop_diff_B_minus_A", m_s, l_s, h_s)
    P("   across the %d seeds (paired): drop difference B - A %+.3f, 95%% t interval [%+.3f, %+.3f], exact sign-flip p = %.4f" % (len(dseed), m_s, l_s, h_s, pexact))
pd.DataFrame(rows).to_csv(out / "paired_results.csv", index=False)
P("\n* = the interval excludes 0. The intervals cover the sampling of the test patients for the trained models, not the randomness of training (see the spread over seeds in summarise_runs.py).")
P("\nreport:", out / "paired_report.txt")