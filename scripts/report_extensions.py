"""Tables and a figure for the three extensions (classifiers, sensitivity, few-label calibration).

python scripts/report_extensions.py [--results results] [--seeds 10] [--out figures]

Reads, for the main configuration (CC200, tangent space):
  abide_cc200_tangent_<seeds>seeds_*            logistic regression (main run)
  abide_cc200_tangent_<seeds>seeds_svm_*        linear SVM
  abide_cc200_tangent_<seeds>seeds_gb_*         gradient boosting
  abide_cc200_tangent_<seeds>seeds_ext_*        sensitivity grid and few-label calibration
Writes results/ext_classifiers.csv, ext_sensitivity.csv, ext_fewlabel.csv,
results/report_extensions.md and figures/fewlabel.png/.pdf (black and white).
"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ALPHA = 0.1
LAB = {"logreg": "Logistic regression", "svm": "Linear SVM", "gb": "Gradient boosting"}


def classifier_table(R, base):
    rows = []
    for clf, suffix in (("logreg", ""), ("svm", "_svm"), ("gb", "_gb")):
        tag = base + suffix
        f = lambda t: os.path.join(R, f"{tag}_{t}.csv")
        if not os.path.exists(f("summary")):
            if clf == "logreg" and os.path.exists(os.path.join(R, f"{base}_ext_summary.csv")):
                tag = base + "_ext"
            else:
                print("skip", clf, "(no results)")
                continue
        sm = pd.read_csv(f("summary"), index_col=0)
        diag = pd.read_csv(f("diagnostics"))
        dec = pd.read_csv(f("decomposition"))
        sh = pd.read_csv(f("shortfall_shares"))
        sp = dec[(dec.method == "split") & (dec.eta == "platt")]
        share_var = (sp.cal_term.var() + np.cov(sp.cal_term, sp.covariate_term)[0, 1]) / sp.coverage.var()
        shares = sh[sh.method == "split"].set_index("eta").cal_share
        row = dict(classifier=LAB[clf], auc=diag.auc.mean(), auc_sd=diag.groupby("seed").auc.mean().std(),
                   cal_share_platt=shares.get("platt"), cal_share_isotonic=shares.get("isotonic"),
                   cal_share_binned=shares.get("binned"), cal_share_between_site_var=share_var,
                   ess_full=diag.ess_full.mean())
        for m in ("split", "classcond", "wcp_full", "wcp_full_clip"):
            r = sm.loc[m]
            row.update({f"{m}_pooled": r.marginal, f"{m}_worst": r.worst_site,
                        f"{m}_shortfall": r.gap, f"{m}_abstain": r.abstain})
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivity_table(R, base):
    tag = base + "_ext"
    f = lambda t: os.path.join(R, f"{tag}_{t}.csv")
    if not os.path.exists(f("summary")):
        print("skip sensitivity (no _ext run)")
        return pd.DataFrame()
    sm = pd.read_csv(f("summary"), index_col=0)
    diag = pd.read_csv(f("diagnostics"))
    spec = [("wcp_full_pc10", "PCs", 10, "ess_full_pc10"), ("wcp_full_pc20", "PCs", 20, "ess_full_pc20"),
            ("wcp_full", "PCs", 50, "ess_full"), ("wcp_full_pc100", "PCs", 100, "ess_full_pc100"),
            ("wcp_full_clip5", "cap", 5, "ess_full_clip5"), ("wcp_full_clip", "cap", 10, "ess_full_clip"),
            ("wcp_full_clip20", "cap", 20, "ess_full_clip20"), ("split", "reference", 0, "n_cal")]
    rows = []
    for m, kind, val, ess_col in spec:
        if m not in sm.index:
            continue
        r = sm.loc[m]
        rows.append(dict(method=m, setting=kind, value=val, pooled=r.marginal, worst=r.worst_site,
                         worst_sd=r.worst_site_sd, shortfall=r.gap, abstain=r.abstain, empty=r["empty"],
                         ess_mean=diag[ess_col].mean(), ess_min=diag[ess_col].min()))
    return pd.DataFrame(rows)


def fewlabel_table(R, base):
    path = os.path.join(R, f"{base}_ext_fewlabel.csv")
    if not os.path.exists(path):
        print("skip few-label (no _ext_fewlabel file)")
        return pd.DataFrame()
    fl = pd.read_csv(path)
    # compare k values on the same sites: keep sites large enough for every k
    common = set.intersection(*(set(fl[fl.k == k].site) for k in fl.k.unique()))
    print(f"few-label: {len(common)} sites have enough subjects for every k: {sorted(common)}")
    fl = fl[fl.site.isin(common)]
    rows = []
    for (k, m), g in fl.groupby(["k", "method"]):
        per_draw = g.groupby(["seed", "rep"]).apply(
            lambda d: pd.Series(dict(pooled=np.average(d.coverage, weights=d.n_test),
                                     shortfall=np.mean(np.maximum(0, 1 - ALPHA - d.coverage)),
                                     abstain=np.average(d.abstain, weights=d.n_test),
                                     empty=np.average(d["empty"], weights=d.n_test))), include_groups=False)
        site = g.groupby("site")[["coverage", "coverage_ASD", "coverage_TDC"]].mean()
        rows.append(dict(k=k, method=m, sites=g.site.nunique(), pooled=per_draw.pooled.mean(),
                         worst_site=site.coverage.min(), worst_site_name=site.coverage.idxmin(),
                         sites_below_085=int((site.coverage < 0.85).sum()),
                         shortfall=per_draw.shortfall.mean(), abstain=per_draw.abstain.mean(),
                         empty=per_draw["empty"].mean(), worst_ASD=site.coverage_ASD.min(),
                         worst_TDC=site.coverage_TDC.min()))
    return pd.DataFrame(rows)


def fewlabel_figure(fl, out):
    if fl.empty:
        return
    style = {"split": ("o", "white", "--", "Split CP (no target labels)"),
             "wcp_full": ("s", "white", "--", "Weighted, full (no target labels)"),
             "site_only": ("^", "black", "-", "Site labels only"),
             "pooled": ("D", "white", "-", "Pooled with training calibration"),
             "upweighted": ("v", "#7F7F7F", "-", "Pooled, site labels upweighted")}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.3))
    for m, (mk, fc, ls, lab) in style.items():
        d = fl[fl.method == m].sort_values("k")
        if d.empty:
            continue
        for ax, col in zip(axes, ("worst_site", "abstain")):
            ax.plot(d.k, d[col], ls=ls, color="black", marker=mk, mfc=fc, mec="black", ms=7, lw=1, label=lab)
    axes[0].axhline(1 - ALPHA, color="black", lw=0.8, ls=":")
    axes[0].set_ylabel("Worst-site coverage")
    axes[1].set_ylabel("Abstention rate (both labels)")
    for ax, t in zip(axes, ("A", "B")):
        ax.set_xlabel("Labelled subjects per target site (k)")
        ax.set_xticks(sorted(fl.k.unique()))
        ax.text(-0.14, 1.02, t, transform=ax.transAxes, fontsize=12, fontweight="bold")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fewlabel.{ext}"), dpi=400)
    plt.close(fig)
    print("wrote fewlabel figure")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out", default="figures")
    ap.add_argument("--atlas", default="cc200", help="cc200, cc400 or sim (smoke test)")
    args = ap.parse_args()
    base = f"abide_{args.atlas}_tangent_{args.seeds}seeds"
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)

    clf, sens, few = classifier_table(args.results, base), sensitivity_table(args.results, base), \
        fewlabel_table(args.results, base)
    lines = []
    for name, df in (("classifiers", clf), ("sensitivity", sens), ("fewlabel", few)):
        if df.empty:
            continue
        df.to_csv(os.path.join(args.results, f"ext_{name}.csv"), index=False)
        lines += [f"## {name}", "", df.round(3).to_string(index=False), ""]
    fewlabel_figure(few, args.out)
    text = "\n".join(lines)
    open(os.path.join(args.results, "report_extensions.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
