"""Plain-text report of every run found in results/.

python scripts/make_report.py [--results results]

Writes results/report.md: summary per method (mean and sd over seeds) and the
calibration share of the shortfall under each calibration estimator.
"""
import argparse
import glob
import os

import pandas as pd

LABELS = {"split": "Split CP", "classcond": "Class-conditional", "wcp_full": "Weighted, full",
          "wcp_full_clip": "Weighted, full, clipped", "wcp_score": "Weighted on logit",
          "wcp_tangent": "Weighted on logit + 2 PCs"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    lines = []
    for path in sorted(glob.glob(os.path.join(args.results, "*_summary.csv"))):
        tag = os.path.basename(path).replace("_summary.csv", "")
        sm = pd.read_csv(path, index_col=0)
        dec = pd.read_csv(os.path.join(args.results, f"{tag}_decomposition.csv"))
        sh = pd.read_csv(os.path.join(args.results, f"{tag}_shortfall_shares.csv"))
        diag = pd.read_csv(os.path.join(args.results, f"{tag}_diagnostics.csv"))
        ess = {"split": diag.n_cal.mean(), "wcp_full": diag.ess_full.mean(),
               "wcp_full_clip": diag.ess_full_clip.mean(), "wcp_score": diag.ess_score.mean(),
               "wcp_tangent": diag.ess_tangent.mean()}
        lines += [f"## {tag}", "", f"Max identity error: {dec.identity_err.abs().max():.1e}", "",
                  "| Method | Pooled coverage | Worst site | Worst site-class | Mean shortfall | Abstention | ESS |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for m in sm.index:
            r = sm.loc[m]
            e = f"{ess[m]:.0f}" if m in ess else "n/a"
            lines.append(f"| {LABELS.get(m, m)} | {r.marginal:.3f} ± {r.marginal_sd:.3f} | "
                         f"{r.worst_site:.3f} ± {r.worst_site_sd:.3f} | "
                         f"{r.worst_site_class:.3f} ± {r.worst_site_class_sd:.3f} | "
                         f"{r.gap:.3f} ± {r.gap_sd:.3f} | {r.abstain:.3f} | {e} |")
        lines += ["", "Calibration share of the split-CP shortfall:", ""]
        for _, r in sh[sh.method == "split"].iterrows():
            lines.append(f"- {r.eta}: {r.cal_share:.2f} of {r.shortfall:.3f} over {r.n_sites_below} sites "
                         f"(r coverage vs calibration term = {r.r_cov_cal:.2f})")
        lines.append("")

    out = os.path.join(args.results, "report.md")
    open(out, "w").write("\n".join(lines))
    print("\n".join(lines))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
