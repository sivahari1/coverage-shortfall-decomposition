"""Simulation: three site-shift regimes with known ground truth.

python scripts/run_simulation.py --seeds 5

Regimes: concept and scanner shift together; scanner shift only; strong scanner shift only.
Writes results/sim_regimes.csv (one row per method and regime).
"""
import argparse
import os

import numpy as np
import pandas as pd

from csd import decompose, run_loso, simulate_sites, summarize

REGIMES = [("concept+scanner", dict(concept_shift=0.6, scanner_shift=1.0)),
           ("scanner only", dict(concept_shift=0.0, scanner_shift=1.0)),
           ("strong scanner only", dict(concept_shift=0.0, scanner_shift=2.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    rows = []
    for name, kw in REGIMES:
        corr, y, site, _ = simulate_sites(seed=1, **kw)
        subj, diag = run_loso(corr, y, site, seeds=range(args.seeds), verbose=False)
        sm, dec = summarize(subj), decompose(subj)
        terms = dec.groupby("method")[["covariate_term", "cal_term"]].mean()
        t = sm[["marginal", "worst_site", "gap", "abstain"]].join(terms)
        t["ess"] = pd.Series({"split": diag.n_cal.mean(), "classcond": np.nan,
                              "wcp_full": diag.ess_full.mean(), "wcp_full_clip": diag.ess_full_clip.mean(),
                              "wcp_score": diag.ess_score.mean(), "wcp_tangent": diag.ess_tangent.mean()})
        t.insert(0, "regime", name)
        rows.append(t.reset_index())
        print(f"{name}: AUC {diag.auc.mean():.2f}, max identity error {dec.identity_err.abs().max():.1e}")
        print(t.round(3).to_string(), "\n")

    os.makedirs(args.out, exist_ok=True)
    pd.concat(rows).to_csv(os.path.join(args.out, "sim_regimes.csv"), index=False)


if __name__ == "__main__":
    main()
