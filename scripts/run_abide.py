"""Leave-one-site-out benchmark on ABIDE I, with Coverage Shortfall Decomposition.

Examples
--------
python scripts/run_abide.py --seeds 10 --features tangent --atlas cc200
python scripts/run_abide.py --seeds 10 --features edges   --atlas cc200
python scripts/run_abide.py --seeds 10 --features tangent --atlas cc400
python scripts/run_abide.py --seeds 2  --features tangent --atlas sim    # quick check, no download

Writes seven CSV files per run to --out (default: results/), named
abide_<atlas>_<features>_<seeds>seeds_<table>.csv.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd

from csd import (ETA_NAMES, class_coverage, decompose, load_abide, run_loso, shortfall_shares,
                 simulate_sites, site_ci, summarize)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10, help="number of random seeds (default 10)")
    ap.add_argument("--features", choices=["tangent", "edges"], default="tangent")
    ap.add_argument("--atlas", choices=["cc200", "cc400", "sim"], default="cc200",
                    help="ABIDE parcellation, or 'sim' for simulated data")
    ap.add_argument("--alpha", type=float, default=0.1, help="miscoverage level (default 0.1)")
    ap.add_argument("--data-dir", default="./abide", help="where nilearn stores ABIDE")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    if args.atlas == "sim":
        corr, y, site, _ = simulate_sites(seed=1, scanner_shift=2.5, concept_shift=0.0)
        site = np.array([f"S{s:02d}" for s in site])
    else:
        corr, y, site, _ = load_abide(args.atlas, data_dir=args.data_dir)

    t0 = time.time()
    subj, diag = run_loso(corr, y, site, seeds=range(args.seeds), alpha=args.alpha, feat=args.features)
    print(f"done in {(time.time() - t0) / 60:.1f} min")

    os.makedirs(args.out, exist_ok=True)
    tag = f"abide_{args.atlas}_{args.features}_{args.seeds}seeds"
    out = lambda name: os.path.join(args.out, f"{tag}_{name}.csv")

    dec = pd.concat([decompose(subj, alpha=args.alpha, est=e) for e in ETA_NAMES], ignore_index=True)
    cis = pd.concat([site_ci(subj, m, e, alpha=args.alpha).assign(method=m, eta=e)
                     for m in ["split", "wcp_full", "wcp_score"] for e in ETA_NAMES], ignore_index=True)
    sm = summarize(subj, alpha=args.alpha)
    sh = shortfall_shares(dec, alpha=args.alpha)

    subj.to_csv(out("subjects"), index=False)
    diag.to_csv(out("diagnostics"), index=False)
    sm.to_csv(out("summary"))
    dec.to_csv(out("decomposition"), index=False)
    sh.to_csv(out("shortfall_shares"), index=False)
    cis.to_csv(out("site_ci"), index=False)
    class_coverage(subj).to_csv(out("class_coverage"), index=False)

    pd.set_option("display.width", 250)
    print("\nSUMMARY (mean over seeds; *_sd columns in the CSV)")
    print(sm[["marginal", "worst_site", "worst_site_class", "gap", "abstain", "empty"]].round(3))
    print("\nEffective calibration sample size (mean over seeds and sites)")
    print(diag[["n_cal", "ess_full", "ess_full_clip", "ess_score", "ess_tangent", "auc"]].mean().round(2))
    print("\nShortfall shares by calibration estimator (sites below target)")
    print(sh.round(3).to_string(index=False))
    print("\nmax identity error:", dec.identity_err.abs().max())


if __name__ == "__main__":
    main()
