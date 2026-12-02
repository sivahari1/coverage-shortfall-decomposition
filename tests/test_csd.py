"""Tests: the decomposition identity, conformal validity and weighted thresholds."""
import numpy as np
import pytest

from csd import ETA_NAMES, decompose, ess, run_fold, simulate_sites, weighted_thresholds
from csd.core import TangentSpace


@pytest.fixture(scope="module")
def small_run():
    corr, y, site, _ = simulate_sites(n_sites=5, R=15, seed=3)
    rows = [run_fold(corr, y, site, t, seed=0)[0] for t in np.unique(site)]
    import pandas as pd
    return pd.concat(rows, ignore_index=True)


def test_identity_is_exact_for_every_estimator(small_run):
    """Proposition 1: coverage = covariate part + calibration term, exactly."""
    for est in ETA_NAMES:
        dec = decompose(small_run, est=est)
        assert dec.identity_err.abs().max() < 1e-12


def test_shares_add_to_one(small_run):
    from csd import shortfall_shares
    sh = shortfall_shares(decompose(small_run)).dropna()
    assert np.allclose(sh.cal_share + sh.cov_share, 1.0)


def test_unweighted_threshold_is_standard_split_quantile():
    rng = np.random.default_rng(0)
    s = rng.random(99)
    q = weighted_thresholds(s, np.ones(99), np.ones(1), alpha=0.1)[0]
    k = int(np.ceil(0.9 * 100))             # ceil((n + 1)(1 - alpha)) = 90th smallest
    assert q == np.sort(s)[k - 1]


def test_threshold_is_infinite_when_test_weight_dominates():
    s = np.linspace(0, 1, 10)
    q = weighted_thresholds(s, np.ones(10), np.array([1e6]), alpha=0.1)[0]
    assert np.isinf(q)


def test_split_cp_covers_under_exchangeability():
    """No site shift: split-CP marginal coverage should be close to 1 - alpha."""
    rng = np.random.default_rng(1)
    cov = []
    for _ in range(300):
        s_cal, s_test = rng.random(200), rng.random(50)
        q = weighted_thresholds(s_cal, np.ones(200), np.ones(50), alpha=0.1)
        cov.append((s_test <= q).mean())
    assert abs(np.mean(cov) - 0.9) < 0.01


def test_ess_bounds():
    assert ess(np.ones(50)) == pytest.approx(50)
    assert ess(np.r_[1.0, np.zeros(49)]) == pytest.approx(1)


def test_tangent_reference_maps_to_zero():
    """The tangent vector of the reference matrix itself is (close to) zero."""
    corr, *_ = simulate_sites(n_sites=2, R=10, seed=0)
    ts = TangentSpace().fit(corr)
    ref = ts.isqrt_
    ref_mat = np.linalg.inv(ref @ ref)
    ref_corr = (ref_mat - 1e-3 * np.eye(10)) / (1 - 1e-3)
    assert np.abs(ts.transform(ref_corr[None])).max() < 1e-8


def test_extensions_run_and_keep_main_methods():
    """Classifier choice, sensitivity variants and few-label calibration all run,
    and the main six methods are unchanged by the extra options."""
    from csd.loso import FEWLABEL_METHODS, METHODS, run_fold
    corr, y, site, _ = simulate_sites(n_sites=4, R=10, seed=2)
    base, _ = run_fold(corr, y, site, 1, seed=0)
    ext, info = run_fold(corr, y, site, 1, seed=0, extra_pcs=(10,), extra_clips=(5,), fewlabel_ks=(10,))
    assert {"wcp_full_pc10", "wcp_full_clip5"} <= set(ext.method)
    main = ext[ext.method.isin(METHODS)].reset_index(drop=True)
    assert main.equals(base)
    fl = info["fewlabel"]
    assert set(fl.method) == set(FEWLABEL_METHODS)
    assert fl.coverage.between(0, 1).all()
    for clf in ("svm", "gb"):
        d, _ = run_fold(corr, y, site, 1, seed=0, classifier=clf)
        assert set(d.method) == set(METHODS)
