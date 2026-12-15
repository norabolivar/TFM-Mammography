#!/usr/bin/env python3
"""
Figures of the Results chapter, from the saved predictions of the runs.  Thesis: "Results".

FIGURES (PNG, 200 dpi, written to --out)
  fig_results_seeds.png   AUC-ROC of every run (internal test and external), arm A against arm B, one panel per direction; lines join the same seed
  fig_roc_ensemble.png    ROC curves of the seed ensemble (mean of the probabilities of the runs of an arm), internal and external, both directions
  fig_subgroups.png       (with --subgroup-csv) AUC-ROC by subgroup on the internal test set of each dataset (CBIS-DDSM models above, CMMD1 models below), arm A against arm B;
                          the file name can be changed with --subgroup-name (for example fig_subgroups_b3.png)
INPUTS
  --runs-dir      folder(s) written by run_grid.py (primary protocol: permuted-label and BWC runs are skipped)
  --subgroup-csv  subgroup_results.csv written by subgroup_analysis.py (optional)       --subgroup-name  file name of the subgroup figure (default fig_subgroups.png)
  --out           folder for the figures (default images)
USAGE
  python scripts/04_training/make_figures.py --runs-dir results/04_training/runs_576 --subgroup-csv results/04_training/subgroups/subgroup_results.csv --out thesis/images
NOTE  requires matplotlib.  With more seeds the same script draws every seed.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata
from sklearn.metrics import roc_curve

NAME = {"cbis": "CBIS-DDSM", "tompei": "CMMD1"}; COL = {"A": "#1f77b4", "B": "#d95f02"}

def auc(y, p):
    r = rankdata(p); n1 = int(y.sum()); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def plot_seeds(df, path):
    """df columns: source, arm, seed, internal_auc, external_auc"""
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=True)
    for ax, src in zip(axes, ("cbis", "tompei")):
        d = df[df.source == src]; tgt = "tompei" if src == "cbis" else "cbis"
        xs = {("internal", "A"): 0, ("internal", "B"): 1, ("external", "A"): 2.6, ("external", "B"): 3.6}
        for seed in sorted(d.seed.unique()):
            for sset in ("internal", "external"):
                a = d[(d.seed == seed) & (d.arm == "A")][sset + "_auc"].values; b = d[(d.seed == seed) & (d.arm == "B")][sset + "_auc"].values
                if len(a) and len(b): ax.plot([xs[(sset, "A")], xs[(sset, "B")]], [a[0], b[0]], color="0.75", lw=0.8, zorder=1)
        for (sset, arm), x in xs.items():
            v = d[d.arm == arm][sset + "_auc"].values; ax.scatter(np.full(len(v), x), v, s=22, color=COL[arm], zorder=3, edgecolor="white", linewidth=0.4)
            if len(v): ax.hlines(v.mean(), x - 0.3, x + 0.3, color="black", lw=1.6, zorder=4)
        ax.axhline(0.5, color="0.5", ls="--", lw=0.8); ax.set_xticks(list(xs.values())); ax.set_xticklabels(["A", "B", "A", "B"]); ax.set_ylim(0.4, 0.85)
        ax.set_title(f"{NAME[src]} $\\rightarrow$ {NAME[tgt]}", fontsize=10); ax.text(0.5, 0.405, "internal test", ha="center", fontsize=8); ax.text(3.1, 0.405, "external", ha="center", fontsize=8)
    axes[0].set_ylabel("AUC-ROC"); fig = axes[0].figure; fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


VARS = [("density", "Breast density"), ("lesion_type", "Lesion type"), ("subtlety", "Subtlety"), ("age_band", "Age"), ("finding_type", "Finding")]
LAB = {"1 fatty": "1, fatty", "2 scattered": "2, scattered", "3 heterogeneous": "3, heterogeneous", "4 extremely dense": "4, extremely dense",
       "calcification": "Calcification", "mass": "Mass", "1-2 subtle": "Subtle (1-2)", "3": "Intermediate (3)", "4-5 obvious": "Obvious (4-5)",
       "<40": "Below 40", "40-49": "40 to 49", ">=50": "50 and over"}
ORDER = {"<40": 0, "40-49": 1, ">=50": 2}
INK, SOFT = "#222222", "#6b6b6b"

def subgroup_rows(sg, source):
    """Mean over seeds of the AUC and of the half-width of the bootstrap interval, per variable, group and arm; groups with fewer than 10 images of either class are dropped."""
    d = sg[(sg.source == source) & (sg.set == "internal")].copy()
    d = d[(d.n_malignant >= 10) & (d.n_benign >= 10)]
    d["hw"] = (d.auc_hi - d.auc_lo) / 2
    a = d.groupby(["variable", "group", "arm"]).agg(auc=("auc", "mean"), hw=("hw", "mean"), n=("n", "first"), mal=("n_malignant", "first")).reset_index()
    rows = []
    for var, title in [("all", "")] + VARS:
        g = a[a.variable == var]
        if g.empty: continue
        names = sorted(g.group.unique(), key=lambda x: (ORDER.get(x, 0), x))
        for name in names:
            rows.append(dict(var=var, title=title, label="All images" if var == "all" else LAB.get(name, name),
                             n=int(g[g.group == name].n.iloc[0]), mal=int(g[g.group == name].mal.iloc[0]),
                             A=g[(g.group == name) & (g.arm == "A")][["auc", "hw"]].values.tolist(), B=g[(g.group == name) & (g.arm == "B")][["auc", "hw"]].values.tolist()))
    return rows

def plot_subgroups(sg, path):
    """Two panels, one per dataset (internal test set of the models trained on it); one row per subgroup, arm A and arm B with the mean half-width of the bootstrap interval of one run."""
    panels = [(src, subgroup_rows(sg, src)) for src in ("cbis", "tompei")]
    panels = [(s, r) for s, r in panels if r]
    if not panels: return False
    gap = 0.55; heights = []
    for s, r in panels:
        heights.append(sum(1 for _ in r) + gap * len({x["var"] for x in r}))
    fig, axes = plt.subplots(len(panels), 1, figsize=(6.6, 0.25 * sum(heights) + 1.5), sharex=True, gridspec_kw=dict(height_ratios=heights))
    axes = np.atleast_1d(axes)
    for ax, (src, rows) in zip(axes, panels):
        y, ys, prev = 0.0, [], None
        for r in rows:
            if prev is not None and r["var"] != prev: y += gap
            if r["title"] and r["var"] != prev: ax.text(0.02, y - 0.5, r["title"], transform=ax.get_yaxis_transform(), fontsize=7.5, fontweight="bold", color=INK, va="center", ha="left", clip_on=False)
            prev = r["var"]; ys.append(y)
            for arm, off in (("A", -0.15), ("B", 0.15)):
                if r[arm]:
                    v, hw = r[arm][0]; ax.errorbar(v, y + off, xerr=hw, fmt="o", color=COL[arm], ms=4.5, lw=0.9, capsize=1.8, capthick=0.9, markeredgecolor="white", markeredgewidth=0.5, zorder=3)
            y += 1.0
        ax.set_yticks(ys); ax.set_yticklabels([r["label"] for r in rows], fontsize=8, color=INK); ax.set_ylim(y - 0.4, -0.9 - 0.2)
        ax.axvline(0.5, color="0.55", ls="--", lw=0.8, zorder=1); ax.set_xlim(0.3, 1.0); ax.xaxis.grid(True, color="0.9", lw=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False); ax.spines["bottom"].set_color("0.7")
        ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", labelsize=8, colors=SOFT)
        ax.set_title("Models trained on %s, tested on its internal test set" % NAME[src], fontsize=9, loc="left", color=INK, pad=8)
        for yy, r in zip(ys, rows): ax.text(1.012, yy, "%d (%d)" % (r["n"], r["mal"]), transform=ax.get_yaxis_transform(), fontsize=7, color=SOFT, va="center", ha="left", clip_on=False)
        ax.text(1.012, -0.9, "images\n(malignant)", transform=ax.get_yaxis_transform(), fontsize=6.5, color=SOFT, va="bottom", ha="left", clip_on=False)
    axes[-1].set_xlabel("AUC-ROC (mean over seeds; bars: mean half-width of the 95% bootstrap interval of one run)", fontsize=8, color=INK)
    h = [plt.Line2D([], [], marker="o", ls="", color=COL[k], markeredgecolor="white", ms=5.5, label="arm " + k) for k in ("A", "B")]
    axes[0].legend(handles=h, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=False, ncol=2, bbox_transform=axes[0].transAxes, borderaxespad=0.2) if False else fig.legend(handles=h, fontsize=8, loc="lower right", ncol=2, frameon=False, bbox_to_anchor=(0.98, 0.0))
    fig.tight_layout(rect=(0, 0.03, 0.93, 1)); fig.savefig(path, dpi=200); plt.close(fig); return True

def read_runs(dirs):
    runs = []
    for rd in dirs:
        for d in sorted(Path(rd).iterdir()):
            ij = d / "run_info.json"
            if d.is_dir() and ij.exists() and (d / "predictions_internal_test.csv").exists() and (d / "predictions_external.csv").exists():
                a = json.load(open(ij))["args"]
                if a["permute_labels"] or a.get("include_bwc"): continue
                runs.append((a["source_dataset"], a["arm"], a["seed"], d))
    return runs

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs-dir", nargs="+", required=True); ap.add_argument("--subgroup-csv"); ap.add_argument("--subgroup-name", default="fig_subgroups.png"); ap.add_argument("--out", default="images")
    args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    runs = read_runs(args.runs_dir)
    if not runs: sys.exit("no runs with predictions found")
    rows, pred = [], {}
    for src, arm, seed, d in runs:
        pi, pe = pd.read_csv(d / "predictions_internal_test.csv").set_index("id"), pd.read_csv(d / "predictions_external.csv").set_index("id")
        rows.append(dict(source=src, arm=arm, seed=seed, internal_auc=auc(pi.label.values, pi.prob.values), external_auc=auc(pe.label.values, pe.prob.values))); pred[(src, arm, seed)] = (pi, pe)
    df = pd.DataFrame(rows); plot_seeds(df, out / "fig_results_seeds.png"); print("written", out / "fig_results_seeds.png")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6))
    for r_, src in enumerate(("cbis", "tompei")):
        for c_, k in enumerate((0, 1)):
            ax = axes[r_, c_]
            for arm in ("A", "B"):
                seeds = sorted(s for (a, b, s) in pred if a == src and b == arm)
                ids = pred[(src, arm, seeds[0])][k].index; y = pred[(src, arm, seeds[0])][k].label.values
                p = np.mean([pred[(src, arm, s)][k].reindex(ids).prob.values for s in seeds], axis=0); fpr, tpr, _ = roc_curve(y, p)
                ax.plot(fpr, tpr, color=COL[arm], lw=1.5, label=f"arm {arm}, AUC {auc(y, p):.3f}")
            ax.plot([0, 1], [0, 1], color="0.6", ls="--", lw=0.8); ax.set_xlabel("1 $-$ specificity", fontsize=8); ax.set_ylabel("sensitivity", fontsize=8); ax.legend(fontsize=8, loc="lower right")
            tgt = "tompei" if src == "cbis" else "cbis"; ax.set_title(f"{NAME[src]} models, " + (f"internal test ({NAME[src]})" if k == 0 else f"external ({NAME[tgt]})"), fontsize=9)
    fig.tight_layout(); fig.savefig(out / "fig_roc_ensemble.png", dpi=200); plt.close(fig); print("written", out / "fig_roc_ensemble.png")
    if args.subgroup_csv:
        if plot_subgroups(pd.read_csv(args.subgroup_csv), out / args.subgroup_name): print("written", out / args.subgroup_name)

if __name__ == "__main__":
    main()