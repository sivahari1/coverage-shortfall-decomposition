"""Leave-one-site-out (LOSO) evaluation of six conformal methods, with Coverage Shortfall Decomposition.

Methods (keys used in all output files):
  split         split conformal prediction, LAC score
  classcond     class-conditional (Mondrian by label) split conformal
  wcp_full      weighted CP, density ratio from a domain classifier on 50 principal components
  wcp_full_clip as wcp_full, weights capped at 10x the mean calibration weight
  wcp_score     weighted CP, density ratio estimated on the classifier logit only
  wcp_tangent   weighted CP, density ratio estimated on (logit, PC1, PC2)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

from .core import (TangentSpace, calibration_discrepancy, domain_ratio, ess,
                   fisher_edges, fit_classifier, lac_scores, prediction_sets,
                   weighted_thresholds)

METHODS = ["split", "classcond", "wcp_full", "wcp_full_clip", "wcp_score", "wcp_tangent"]


def _features(kind, corr_tr, corr_other):
    if kind == "edges":
        return fisher_edges(corr_tr), [fisher_edges(c) for c in corr_other]
    ts = TangentSpace().fit(corr_tr)
    return ts.transform(corr_tr), [ts.transform(c) for c in corr_other]


def run_fold(corr, y, site, target, alpha=0.1, seed=0, feat="tangent", cal_frac=0.4):
    """One LOSO fold. Returns per-subject rows for the target site."""
    rng = np.random.RandomState(seed)
    src = np.where(site != target)[0]
    tgt = np.where(site == target)[0]
    strat = np.char.add(site[src].astype(str), y[src].astype(str))
    tr, cal = train_test_split(src, test_size=cal_frac, random_state=rng, stratify=strat)

    X_tr, (X_cal, X_tg) = _features(feat, corr[tr], [corr[cal], corr[tgt]])
    scaler, clf, C = fit_classifier(X_tr, y[tr], site[tr], seed=seed)
    f = lambda X: clf.decision_function(scaler.transform(X))
    z_tr, z_cal, z_tg = f(X_tr), f(X_cal), f(X_tg)
    sig = lambda z: 1 / (1 + np.exp(-z))
    p_cal, p_tg = sig(z_cal), sig(z_tg)
    s_cal = lac_scores(p_cal, y[cal])

    sets, info = {}, {"C": C}
    m = len(tgt)
    ones = np.ones(m)
    # split CP
    q = weighted_thresholds(s_cal, np.ones(len(cal)), ones, alpha)
    sets["split"] = prediction_sets(p_tg, q)
    # class-conditional: per candidate label, quantile over calibration points of that label
    inc = np.zeros((m, 2), bool)
    for c in (0, 1):
        sc = s_cal[y[cal] == c]
        qc = weighted_thresholds(sc, np.ones(len(sc)), ones, alpha)
        score_c = p_tg if c == 0 else 1 - p_tg
        inc[:, c] = score_c <= qc
    sets["classcond"] = inc

    # full-connectome weights: PCA-50 fit on training fold only
    pca = PCA(n_components=min(50, len(tr) - 1), random_state=seed).fit(scaler.transform(X_tr))
    P_tr, P_cal, P_tg = (pca.transform(scaler.transform(X)) for X in (X_tr, X_cal, X_tg))
    w_all, _ = domain_ratio(P_tr, P_tg, np.vstack([P_cal, P_tg]), C=1.0)
    w_cal, w_tg = w_all[: len(cal)], w_all[len(cal):]
    sets["wcp_full"] = prediction_sets(p_tg, weighted_thresholds(s_cal, w_cal, w_tg, alpha))
    cap = 10 * w_cal.mean()
    sets["wcp_full_clip"] = prediction_sets(
        p_tg, weighted_thresholds(s_cal, np.minimum(w_cal, cap), np.minimum(w_tg, cap), alpha))
    info["ess_full"] = ess(w_cal)
    info["ess_full_clip"] = ess(np.minimum(w_cal, cap))

    # score sketch: Z = logit (fixed before calibration; learned on training fold)
    zz = lambda z: z[:, None]
    w_all, _ = domain_ratio(zz(z_tr), zz(z_tg), zz(np.r_[z_cal, z_tg]), poly=1)
    w_cal_s, w_tg_s = w_all[: len(cal)], w_all[len(cal):]
    sets["wcp_score"] = prediction_sets(p_tg, weighted_thresholds(s_cal, w_cal_s, w_tg_s, alpha))
    info["ess_score"] = ess(w_cal_s)

    # tangent sketch: Z = (logit, PC1, PC2)
    T = lambda z, P: np.c_[z, P[:, :2]]
    w_all, _ = domain_ratio(T(z_tr, P_tr), T(z_tg, P_tg), np.vstack([T(z_cal, P_cal), T(z_tg, P_tg)]), poly=1)
    w_cal_t, w_tg_t = w_all[: len(cal)], w_all[len(cal):]
    sets["wcp_tangent"] = prediction_sets(p_tg, weighted_thresholds(s_cal, w_cal_t, w_tg_t, alpha))
    info["ess_tangent"] = ess(w_cal_t)
    info["n_cal"] = len(cal)

    info["dcal"] = calibration_discrepancy(z_cal, y[cal], z_tg, y[tgt])
    # eta_P(z) = P_source(Y=1 | Z=z), fit on calibration logits only, three ways.
    # The identity is exact for any eta_P; comparing estimators checks that the
    # covariate/calibration split is not an artefact of one choice.
    etas = eta_estimators(z_cal, y[cal], z_tg)
    yt = y[tgt]
    info["auc"] = _auc(yt, z_tg)

    rows = []
    for meth, S in sets.items():
        covered = S[np.arange(m), yt]
        size = S.sum(1)
        b = S[:, 1].astype(int) - S[:, 0].astype(int)          # +1 only ASD, -1 only TDC
        rec = {"site": target, "seed": seed, "method": meth, "subject": tgt,
               "y": yt, "covered": covered, "size": size}
        for name, eta in etas.items():
            sfx = "" if name == "platt" else "_" + name
            rec["cov_P" + sfx] = eta * S[:, 1] + (1 - eta) * S[:, 0]
            rec["cal_term" + sfx] = (yt - eta) * b
        rows.append(pd.DataFrame(rec))
    df = pd.concat(rows, ignore_index=True)
    return df, {"site": target, "seed": seed, **info}


ETA_NAMES = ("platt", "isotonic", "binned")


def eta_estimators(z_cal, y_cal, z_eval, n_bins=10):
    """Three estimates of eta_P(z) from source calibration data."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression as _LR
    out = {"platt": _LR(C=1e4).fit(z_cal[:, None], y_cal).predict_proba(z_eval[:, None])[:, 1]}
    out["isotonic"] = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(
        z_cal, y_cal).predict(z_eval)
    edges = np.quantile(z_cal, np.linspace(0, 1, n_bins + 1))[1:-1]
    bc, be = np.digitize(z_cal, edges), np.digitize(z_eval, edges)
    rate = np.array([(y_cal[bc == k].sum() + 1) / ((bc == k).sum() + 2) for k in range(n_bins)])
    out["binned"] = rate[be]
    return out


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def run_loso(corr, y, site, seeds=range(5), alpha=0.1, feat="tangent", verbose=True):
    subj, diag = [], []
    sites = np.unique(site)
    for seed in seeds:
        for t in sites:
            d, info = run_fold(corr, y, site, t, alpha=alpha, seed=seed, feat=feat)
            subj.append(d)
            diag.append(info)
            if verbose:
                print(f"seed {seed} site {t}: n={len(d)//len(METHODS)} "
                      f"ESS full={info['ess_full']:.1f} score={info['ess_score']:.1f} "
                      f"/ n_cal={info['n_cal']}", flush=True)
    return pd.concat(subj, ignore_index=True), pd.DataFrame(diag)


def summarize(subj, alpha=0.1):
    """Headline table: marginal / worst-site / worst site-class coverage, gap, abstention."""
    out = []
    target = 1 - alpha
    for meth, g in subj.groupby("method", sort=False):
        per_seed = []
        for seed, gs in g.groupby("seed"):
            site_cov = gs.groupby("site")["covered"].mean()
            sc_cov = gs.groupby(["site", "y"])["covered"].mean()
            per_seed.append(dict(
                marginal=gs["covered"].mean(),
                worst_site=site_cov.min(),
                worst_site_class=sc_cov.min(),
                gap=np.mean(np.maximum(0, target - site_cov)),
                abstain=(gs["size"] == 2).mean(),
                empty=(gs["size"] == 0).mean(),
            ))
        ps = pd.DataFrame(per_seed)
        row = {"method": meth}
        for c in ps.columns:
            row[c] = ps[c].mean()
            row[c + "_sd"] = ps[c].std(ddof=1) if len(ps) > 1 else 0.0
        out.append(row)
    return pd.DataFrame(out).set_index("method").loc[[m for m in METHODS if m in set(subj.method)]]


def decompose(subj, alpha=0.1, est="platt"):
    """Exact per-site identity: coverage = mean(cov_P) + mean(cal_term).

    mean(cov_P) - (1-alpha) is the part a correct covariate-shift weight can fix;
    mean(cal_term) = E_Q[(Y - eta_P(Z)) b(Z)] is the calibration term no
    label-free weighting on Z can change (it lives on singleton sets only).
    """
    sfx = "" if est == "platt" else "_" + est
    g = subj.groupby(["method", "site"])
    out = g.agg(n=("y", "size"), coverage=("covered", "mean"),
                cov_P=("cov_P" + sfx, "mean"), cal_term=("cal_term" + sfx, "mean"),
                abstain=("size", lambda s: (s == 2).mean())).reset_index()
    out["covariate_term"] = out["cov_P"] - (1 - alpha)
    out["identity_err"] = out["coverage"] - out["cov_P"] - out["cal_term"]
    out["eta"] = est
    return out


def shortfall_shares(dec, alpha=0.1):
    """Over sites below target: share of total shortfall from each term."""
    rows = []
    for (meth, est), g in dec.groupby(["method", "eta"]):
        b = g[g.coverage < 1 - alpha]
        tot = ((1 - alpha) - b.coverage).sum()
        rows.append(dict(method=meth, eta=est, n_sites_below=len(b), shortfall=tot,
                         cal_share=(-b.cal_term).sum() / tot if tot > 0 else np.nan,
                         cov_share=(-b.covariate_term).sum() / tot if tot > 0 else np.nan,
                         r_cov_cal=np.corrcoef(g.coverage, g.cal_term)[0, 1],
                         r_cov_covariate=np.corrcoef(g.coverage, g.covariate_term)[0, 1]))
    return pd.DataFrame(rows)


def site_ci(subj, method="split", est="platt", alpha=0.1, B=2000, seed=0):
    """Per-site 95% cluster-bootstrap CIs (resampling subjects, all seeds kept together)."""
    sfx = "" if est == "platt" else "_" + est
    rng = np.random.default_rng(seed)
    d = subj[subj.method == method]
    rows = []
    for site, g in d.groupby("site"):
        per = g.groupby("subject").agg(cov=("covered", "mean"), covP=("cov_P" + sfx, "mean"),
                                       cal=("cal_term" + sfx, "mean"))
        A = per.to_numpy()
        idx = rng.integers(0, len(A), (B, len(A)))
        boot = A[idx].mean(1)                                  # (B, 3)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        est_ = A.mean(0)
        rows.append(dict(site=site, n_subjects=len(A), coverage=est_[0], cov_lo=lo[0], cov_hi=hi[0],
                         covariate_term=est_[1] - (1 - alpha), covt_lo=lo[1] - (1 - alpha),
                         covt_hi=hi[1] - (1 - alpha), cal_term=est_[2], cal_lo=lo[2], cal_hi=hi[2]))
    return pd.DataFrame(rows)


def class_coverage(subj):
    """Coverage per method, site and diagnosis (0 = control, 1 = ASD), averaged over seeds."""
    return subj.groupby(["method", "site", "y"]).covered.mean().unstack("y").rename(
        columns={0: "cov_TDC", 1: "cov_ASD"}).reset_index()
