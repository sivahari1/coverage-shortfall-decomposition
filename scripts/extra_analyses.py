"""Follow-up analyses computed from existing run outputs (no refitting).

python scripts/extra_analyses.py [--results results] [--seeds 10] [--draws 2000]

1. Pilot size: how many labelled subjects a new site needs before CSD names the
   dominant term correctly. The covariate term needs no target labels (it uses the
   training-site calibration function on unlabelled scores), so only the calibration
   term is estimated from a random pilot of k labelled subjects.
2. Cross-site evidence: random-effects meta-analysis (DerSimonian-Laird) of the
   per-site terms, heterogeneity (Cochran's Q, I^2), a sign test over sites below
   target, and the share of between-site variance in coverage due to each term.
3. Diagnosis-specific coverage: pooled ASD and control coverage under split and
   class-conditional CP, and site-level class coverage, to separate the built-in
   class gap of split CP from the part caused by site shift.

Writes results/extra_pilot.csv, results/extra_meta.csv, results/extra_class.csv.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

ALPHA = 0.1
SUFFIX = {"platt": "", "isotonic": "_isotonic", "binned": "_binned"}


def subject_table(subj, method, est):
    """Per-subject values averaged over seeds (one row per subject)."""
    sfx = SUFFIX[est]
    d = subj[subj.method == method]
    return d.groupby(["site", "subject"]).agg(y=("y", "first"), covered=("covered", "mean"),
                                               cov_P=("cov_P" + sfx, "mean"),
                                               cal=("cal_term" + sfx, "mean")).reset_index()


def pilot_analysis(subj, ks, draws, rng, method="split", est="platt"):
    t = subject_table(subj, method, est)
    rows = []
    for site, g in t.groupby("site"):
        n = len(g)
        cov_term = g.cov_P.mean() - (1 - ALPHA)          # label-free: uses all subjects
        cal_true = g.cal.mean()
        coverage = g.covered.mean()
        below = coverage < 1 - ALPHA
        dom_true = "calibration" if cal_true < cov_term else "covariate"
        cal_vals = g.cal.to_numpy()
        for k in ks:
            if k > n:
                continue
            idx = np.array([rng.choice(n, k, replace=False) for _ in range(draws)])
            cal_k = cal_vals[idx].mean(1)
            dom_k = np.where(cal_k < cov_term, "calibration", "covariate")
            rows.append(dict(site=site, n=n, k=k, below_target=below, dominant=dom_true,
                             agree=(dom_k == dom_true).mean(),
                             mae_cal=np.abs(cal_k - cal_true).mean(),
                             flag_below=((cov_term + cal_k) < 0).mean()))
    return pd.DataFrame(rows)


def dersimonian_laird(est, se):
    w = 1 / se ** 2
    mu_f = np.sum(w * est) / np.sum(w)
    q = np.sum(w * (est - mu_f) ** 2)
    dfree = len(est) - 1
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - dfree) / c)
    wr = 1 / (se ** 2 + tau2)
    mu = np.sum(wr * est) / np.sum(wr)
    se_mu = np.sqrt(1 / np.sum(wr))
    return dict(pooled=mu, lo=mu - 1.96 * se_mu, hi=mu + 1.96 * se_mu,
                p=2 * stats.norm.sf(abs(mu / se_mu)), Q=q, p_het=stats.chi2.sf(q, dfree),
                I2=max(0.0, (q - dfree) / q) if q > 0 else 0.0, tau=np.sqrt(tau2))


def meta_analysis(ci, dec, tag):
    rows = []
    for est in ("platt", "isotonic", "binned"):
        c = ci[(ci.method == "split") & (ci.eta == est)]
        d = dec[(dec.method == "split") & (dec.eta == est)].set_index("site")
        var_cov = d.coverage.var()
        for term, lo, hi in (("cal_term", "cal_lo", "cal_hi"), ("covariate_term", "covt_lo", "covt_hi")):
            se = (c[hi] - c[lo]).to_numpy() / (2 * 1.96)
            r = dersimonian_laird(c[term].to_numpy(), np.maximum(se, 1e-6))
            below = d[d.coverage < 1 - ALPHA]
            neg = int((below[term] < 0).sum())
            r.update(config=tag, eta=est, term=term, n_sites=len(c),
                     share_between_site_var=(d[term].var() + np.cov(d.cal_term, d.covariate_term)[0, 1]) / var_cov,
                     sites_below=len(below), negative_below=neg,
                     sign_p=stats.binomtest(neg, len(below), 0.5, alternative="greater").pvalue if len(below) else np.nan)
            rows.append(r)
    return pd.DataFrame(rows)


def class_analysis(subj, tag):
    rows = []
    for m in ("split", "classcond", "wcp_full"):
        d = subj[subj.method == m]
        pooled = d.groupby("y").covered.mean()
        site_cls = d.groupby(["site", "y"]).covered.mean().unstack()
        rows.append(dict(config=tag, method=m, pooled_ASD=pooled.get(1), pooled_TDC=pooled.get(0),
                         site_mean_ASD=site_cls[1].mean(), site_mean_TDC=site_cls[0].mean(),
                         sites_ASD_below_080=int((site_cls[1] < 0.8).sum()),
                         sites_TDC_below_080=int((site_cls[0] < 0.8).sum()),
                         worst_ASD=site_cls[1].min(), worst_ASD_site=site_cls[1].idxmin(),
                         worst_TDC=site_cls[0].min(), worst_TDC_site=site_cls[0].idxmin()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--k", type=int, nargs="+", default=[5, 10, 15, 20])
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 250)

    pilots, metas, classes = [], [], []
    for atlas, feat in (("cc200", "tangent"), ("cc200", "edges"), ("cc400", "tangent")):
        tag = f"abide_{atlas}_{feat}_{args.seeds}seeds"
        f = lambda name: os.path.join(args.results, f"{tag}_{name}.csv")
        if not os.path.exists(f("subjects")):
            print("skip", tag)
            continue
        subj = pd.read_csv(f("subjects"))
        p = pilot_analysis(subj, args.k, args.draws, rng).assign(config=f"{atlas}, {feat}")
        pilots.append(p)
        metas.append(meta_analysis(pd.read_csv(f("site_ci")), pd.read_csv(f("decomposition")), f"{atlas}, {feat}"))
        classes.append(class_analysis(subj, f"{atlas}, {feat}"))

    pilot = pd.concat(pilots, ignore_index=True)
    meta = pd.concat(metas, ignore_index=True)
    cls = pd.concat(classes, ignore_index=True)
    pilot.to_csv(os.path.join(args.results, "extra_pilot.csv"), index=False)
    meta.to_csv(os.path.join(args.results, "extra_meta.csv"), index=False)
    cls.to_csv(os.path.join(args.results, "extra_class.csv"), index=False)

    print("\n1. PILOT SIZE (sites below target; mean over sites)")
    b = pilot[pilot.below_target]
    print(b.groupby(["config", "k"]).agg(sites=("site", "nunique"), agree=("agree", "mean"),
                                         min_agree=("agree", "min"), mae_cal=("mae_cal", "mean")).round(3))
    print("\n   all sites: probability of flagging a below-target site correctly")
    pilot["flag_ok"] = np.where(pilot.below_target, pilot.flag_below, 1 - pilot.flag_below)
    print(pilot.groupby(["config", "k"]).flag_ok.mean().round(3).unstack())
    print("\n2. CROSS-SITE EVIDENCE (split CP)")
    print(meta[["config", "eta", "term", "pooled", "lo", "hi", "p", "I2", "p_het", "share_between_site_var",
                "sites_below", "negative_below", "sign_p"]].round(4).to_string(index=False))
    print("\n3. COVERAGE BY DIAGNOSIS")
    print(cls.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
