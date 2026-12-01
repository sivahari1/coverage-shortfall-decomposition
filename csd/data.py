"""Data: simulated multi-site connectomes, and real ABIDE I (PCP) via nilearn."""
from __future__ import annotations

import numpy as np


def simulate_sites(n_sites=12, R=30, T_range=(120, 240), seed=0,
                   concept_shift=0.6, scanner_shift=1.0, class_effect=0.12):
    """Multi-site resting-state correlation matrices with three kinds of site effect.

    Each subject's time series is x_t = A_i f_t + noise, with 4 latent networks.
      * class effect: ASD (y=1) weakens network 1 by a site-specific gain g_s
        (concept shift: P(Y | X) differs by site when concept_shift > 0)
      * scanner effect: a site-specific spatial component u_s added to every subject
        (covariate shift that does not change P(Y | X))
      * demographics: site-specific age mean modulating network 2, and site
        prevalence between 0.35 and 0.65 (label shift)
    Returns corr (n, R, R), y (n,), site (n,), age (n,)
    """
    rng = np.random.default_rng(seed)
    A0 = rng.normal(size=(R, 4)) * (rng.random((R, 4)) < 0.35)
    A0[:, 0] += (np.arange(R) < R // 3) * 1.2          # network 1: first third of ROIs
    sizes = rng.integers(25, 130, n_sites)
    corr, ys, sites, ages = [], [], [], []
    for s in range(n_sites):
        gain = 1 + concept_shift * rng.uniform(-1, 1)
        u = rng.normal(size=R) * scanner_shift * rng.uniform(0.3, 1.0)
        noise = rng.uniform(0.6, 1.4)
        prev = rng.uniform(0.35, 0.65)
        age_mu = rng.uniform(9, 25)
        T = rng.integers(*T_range)
        for _ in range(sizes[s]):
            y = int(rng.random() < prev)
            age = age_mu + rng.normal(0, 3)
            A = A0 + 0.25 * rng.normal(size=A0.shape)
            A[:, 0] *= 1 - class_effect * y * gain
            A[:, 1] *= 0.6 + 0.02 * age
            f = rng.normal(size=(T, 4))
            x = f @ A.T + np.outer(rng.normal(size=T), u) + noise * rng.normal(size=(T, R))
            corr.append(np.corrcoef(x, rowvar=False))
            ys.append(y), sites.append(s), ages.append(age)
    return np.array(corr), np.array(ys), np.array(sites), np.array(ages)


def load_abide(atlas="cc200", data_dir="./abide", min_per_class=10, verbose=True):
    """ABIDE I PCP (C-PAC, filt_noglobal, atlas cc200 or cc400) -> correlation matrices.

    Requires internet (run in Colab/Kaggle). Excludes subjects failing any rater
    QC, constant ROI time series, and sites with < min_per_class per diagnosis.
    """
    import pandas as pd
    from nilearn.connectome import ConnectivityMeasure
    from nilearn.datasets import fetch_abide_pcp

    ds = fetch_abide_pcp(data_dir=data_dir, pipeline="cpac", band_pass_filtering=True,
                         global_signal_regression=False, derivatives=[f"rois_{atlas}"],
                         quality_checked=True, verbose=0)
    pheno = pd.DataFrame(ds.phenotypic)
    ts = ds[f"rois_{atlas}"]
    keep = [i for i, t in enumerate(ts) if np.all(np.asarray(t).std(0) > 0)]
    ts = [np.asarray(ts[i]) for i in keep]
    pheno = pheno.iloc[keep].reset_index(drop=True)
    y = (pheno["DX_GROUP"].astype(int) == 1).astype(int).values   # 1 = ASD
    site = pheno["SITE_ID"].astype(str).values
    ok = np.ones(len(y), bool)
    for s in np.unique(site):
        m = site == s
        if min(y[m].sum(), (1 - y[m]).sum()) < min_per_class:
            ok &= ~m
    cm = ConnectivityMeasure(kind="correlation")    # Ledoit-Wolf shrinkage by default
    corr = cm.fit_transform([t for t, k in zip(ts, ok) if k])   # subject-wise, no leakage
    if verbose:
        print(f"ABIDE {atlas}: {ok.sum()} subjects, {len(np.unique(site[ok]))} sites")
    return corr, y[ok], site[ok], pheno.loc[ok, "AGE_AT_SCAN"].values


load_abide_cc200 = load_abide   # backward-compatible name
