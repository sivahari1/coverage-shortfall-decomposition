"""Black-and-white result figures from results/ (PNG at 400 dpi and vector PDF, written to figures/).

python scripts/make_figures.py [--results results] [--seeds 10]

site_decomposition    per-site covariate and calibration terms, split CP, 95% CIs (main run)
ess_vs_worst_site     effective sample size against worst-site coverage, edges vs tangent space
eta_robustness        calibration share of the shortfall under three calibration estimators

The main run is abide_cc200_tangent_<seeds>seeds. Panels whose input files are
missing are skipped with a message.
"""
import argparse
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ALPHA = 0.1
LAB = {"split": "Split CP", "wcp_full": "Weighted, full", "wcp_full_clip": "Weighted, full, clipped",
       "wcp_score": "Weighted on logit", "wcp_tangent": "Weighted on logit + 2 PCs"}
ESS = {"split": "n_cal", "wcp_full": "ess_full", "wcp_full_clip": "ess_full_clip",
       "wcp_score": "ess_score", "wcp_tangent": "ess_tangent"}
# Black and white only: methods differ by marker shape, feature types by open/filled markers.
MARK = {"split": "h", "wcp_full": "s", "wcp_full_clip": "D", "wcp_score": "^", "wcp_tangent": "v"}
plt.rcParams.update({"hatch.linewidth": 0.8, "axes.edgecolor": "black", "text.color": "black",
                     "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black"})


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=400)
    plt.close(fig)
    print("wrote", name)


def site_decomposition(R, out, tag):
    path = os.path.join(R, f"{tag}_site_ci.csv")
    if not os.path.exists(path):
        return print("skip site_decomposition: missing", path)
    ci = pd.read_csv(path)
    c = ci[(ci.method == "split") & (ci.eta == "platt")].sort_values("coverage")
    x = np.arange(len(c))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    eb = dict(ecolor="black", elinewidth=0.9, capsize=2)
    ax.bar(x - 0.2, c.covariate_term, 0.4, facecolor="white", edgecolor="black", hatch="////", lw=0.8,
           yerr=[c.covariate_term - c.covt_lo, c.covt_hi - c.covariate_term], error_kw=eb,
           label="Covariate term (weighting can fix)")
    ax.bar(x + 0.2, c.cal_term, 0.4, facecolor="#8C8C8C", edgecolor="black", lw=0.8,
           yerr=[c.cal_term - c.cal_lo, c.cal_hi - c.cal_term], error_kw=eb,
           label="Calibration term (weighting cannot fix)")
    ax.plot(x, c.coverage - (1 - ALPHA), "ko", ms=4.5, label="Coverage minus target")
    ax.axhline(0, color="black", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xticks(x, c.site, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("Contribution to coverage")
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    save(fig, out, "site_decomposition")


def ess_vs_worst_site(R, out, seeds):
    tags = [(f"abide_cc200_edges_{seeds}seeds", "open", "Fisher-z edges"),
            (f"abide_cc200_tangent_{seeds}seeds", "filled", "Tangent space")]
    if not all(os.path.exists(os.path.join(R, f"{t}_summary.csv")) for t, _, _ in tags):
        return print("skip ess_vs_worst_site: needs both CC200 edge and tangent runs")
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    pts = {}
    for tag, mk, _ in tags:
        d = pd.read_csv(os.path.join(R, f"{tag}_diagnostics.csv"))
        sm = pd.read_csv(os.path.join(R, f"{tag}_summary.csv"), index_col=0)
        for m in LAB:
            xv, yv = d[ESS[m]].mean(), sm.loc[m, "worst_site"]
            ax.errorbar(xv, yv, yerr=sm.loc[m, "worst_site_sd"], fmt=MARK[m], color="black",
                        mfc="black" if mk == "filled" else "white", mew=1.3, ms=7, capsize=2, lw=0.9)
            pts[(tag, m)] = (xv, yv)
    (x0, y0), (x1, y1) = pts[(tags[0][0], "wcp_full")], pts[(tags[1][0], "wcp_full")]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.1, ls="--"))
    ax.text(x0 * 1.12, y0 - 0.02, "Full weighting, edges", fontsize=8.5, va="top")
    ax.text(x1, y1 + 0.075, "Full weighting,\ntangent space", fontsize=8.5, ha="center", va="bottom")
    ax.axhline(1 - ALPHA, color="black", lw=0.8, ls=":")
    ax.text(x0, 1 - ALPHA + 0.008, "target", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Effective calibration sample size (log scale)")
    ax.set_ylabel("Worst-site coverage (mean ± sd over seeds)")
    h = [Line2D([], [], marker="o", ls="", mfc="white", mec="k", mew=1.3, label="Open: Fisher-z edges"),
         Line2D([], [], marker="o", ls="", color="k", label="Filled: tangent space")]
    h += [Line2D([], [], marker=MARK[m], ls="", mfc="white", mec="k", mew=1.3, label=LAB[m]) for m in LAB]
    ax.legend(handles=h, fontsize=8.5, loc="lower right", frameon=False, ncol=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, out, "ess_vs_worst_site")


def eta_robustness(R, out, seeds):
    cfg = [(f"abide_cc200_tangent_{seeds}seeds", "CC200, tangent"),
           (f"abide_cc200_edges_{seeds}seeds", "CC200, edges"),
           (f"abide_cc400_tangent_{seeds}seeds", "CC400, tangent")]
    cfg = [(t, lab) for t, lab in cfg if os.path.exists(os.path.join(R, f"{t}_shortfall_shares.csv"))]
    if not cfg:
        return print("skip eta_robustness: no shortfall_shares files")
    est = [("platt", "Platt", ("white", "")), ("isotonic", "Isotonic", ("#BDBDBD", "///")),
           ("binned", "Binned", ("#595959", ""))]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    w, x = 0.25, np.arange(len(cfg))
    for k, (e, lab, c) in enumerate(est):
        vals = [pd.read_csv(os.path.join(R, f"{t}_shortfall_shares.csv"))
                .query("method == 'split' and eta == @e").cal_share.item() for t, _ in cfg]
        ax.bar(x + (k - 1) * w, vals, w * 0.92, facecolor=c[0], hatch=c[1], edgecolor="black", lw=0.8, label=lab)
        for xi, v in zip(x + (k - 1) * w, vals):
            ax.text(xi, v + 0.02, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.axhline(1.0, color="black", lw=0.8, ls="--")
    ax.axhline(0.5, color="black", lw=0.8, ls=":")
    ax.set_xlim(-0.5, len(cfg) - 0.5 + 0.55)
    ax.text(len(cfg) - 0.45, 1.01, "whole\nshortfall", fontsize=8, va="bottom")
    ax.text(len(cfg) - 0.45, 0.51, "majority", fontsize=8, va="bottom")
    ax.set_xticks(x, [lab for _, lab in cfg])
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("Calibration share of shortfall\n(split CP, sites below target)")
    ax.legend(title="η$_P$ estimator", frameon=False, fontsize=9, title_fontsize=9,
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    save(fig, out, "eta_robustness")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    site_decomposition(args.results, args.out, f"abide_cc200_tangent_{args.seeds}seeds")
    ess_vs_worst_site(args.results, args.out, args.seeds)
    eta_robustness(args.results, args.out, args.seeds)


if __name__ == "__main__":
    main()
