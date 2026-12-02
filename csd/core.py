"""Core routines for Coverage Shortfall Decomposition (CSD).

Connectivity features (Fisher-z edges, affine-invariant tangent space), the LAC
conformal score, weighted conformal thresholds (Tibshirani et al., 2019),
density-ratio weights from a domain classifier, the Kish effective sample size,
and the L2 logistic-regression classifier.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

# ---------------------------------------------------------------- features

def upper(mats: np.ndarray, k: int = 1) -> np.ndarray:
    iu = np.triu_indices(mats.shape[1], k=k)
    return mats[:, iu[0], iu[1]]


def fisher_edges(corr: np.ndarray) -> np.ndarray:
    """Fisher-z upper-triangle edges of correlation matrices (n, R, R)."""
    return np.arctanh(np.clip(upper(corr), -1 + 1e-7, 1 - 1e-7))


def _sym_fn(mats, fn):
    w, v = np.linalg.eigh(mats)
    return (v * fn(w)[..., None, :]) @ np.swapaxes(v, -1, -2)


class TangentSpace:
    """Log-Euclidean reference + affine-invariant tangent projection.

    The reference is fit on training-fold matrices only (no leakage from
    calibration or target sites). Off-diagonal entries are scaled by sqrt(2)
    so the Euclidean norm of the vector equals the Frobenius norm of the
    tangent matrix.
    """

    def __init__(self, shrink: float = 1e-3):
        self.shrink = shrink

    def _reg(self, c):
        r = c.shape[1]
        return (1 - self.shrink) * c + self.shrink * np.eye(r)[None]

    def fit(self, corr):
        c = self._reg(corr)
        ref = _sym_fn(_sym_fn(c, np.log).mean(0)[None], np.exp)[0]
        self.isqrt_ = _sym_fn(ref[None], lambda w: 1 / np.sqrt(w))[0]
        return self

    def transform(self, corr):
        c = self._reg(corr)
        t = _sym_fn(self.isqrt_[None] @ c @ self.isqrt_[None], np.log)
        r = t.shape[1]
        coef = np.sqrt(2) * np.ones((r, r)) - (np.sqrt(2) - 1) * np.eye(r)
        return upper(t * coef[None], k=0)


# ---------------------------------------------------------------- conformal

def lac_scores(p1: np.ndarray, y: np.ndarray) -> np.ndarray:
    """LAC nonconformity 1 - p_hat(y) for binary labels."""
    return np.where(y == 1, 1 - p1, p1)


def weighted_thresholds(cal_s, cal_w, test_w, alpha):
    """Per-test-point weighted (1-alpha) quantile with a point mass at +inf.

    Implements Tibshirani et al. (2019): q(x) = Quantile_{1-a}(
    sum_i p_i(x) delta_{s_i} + p_{n+1}(x) delta_{+inf}).
    Returns +inf where the finite mass cannot reach 1-alpha.
    """
    order = np.argsort(cal_s)
    s, w = cal_s[order], cal_w[order]
    cum = np.cumsum(w)
    total = cum[-1] + test_w                       # (m,)
    need = (1 - alpha) * total                      # mass needed
    idx = np.searchsorted(cum, need, side="left")   # first k with cum_k >= need
    q = np.full(test_w.shape, np.inf)
    ok = idx < len(s)
    q[ok] = s[idx[ok]]
    return q


def prediction_sets(p1, q):
    """Binary sets as boolean (m, 2): column y included iff score <= q."""
    inc0 = p1 <= q          # score for y=0 is p1
    inc1 = (1 - p1) <= q
    return np.stack([inc0, inc1], 1)


def ess(w):
    w = np.asarray(w, float)
    return w.sum() ** 2 / np.square(w).sum()


# ---------------------------------------------------------------- weights

def domain_ratio(z_src_fit, z_tgt, z_eval, poly=1, C=1.0):
    """Estimate w(z) = dQ/dP via a probabilistic domain classifier.

    Trained on source points (not the calibration set) vs unlabelled target.
    w = (n_s / n_t) * P(target|z) / P(source|z).
    """
    X = np.vstack([z_src_fit, z_tgt])
    d = np.r_[np.zeros(len(z_src_fit)), np.ones(len(z_tgt))]
    steps = [StandardScaler()]
    if poly > 1:
        steps = [StandardScaler(), PolynomialFeatures(poly, include_bias=False), StandardScaler()]
    clf = make_pipeline(*steps, LogisticRegression(C=C, max_iter=5000,
                                                   class_weight="balanced"))
    clf.fit(X, d)
    p = np.clip(clf.predict_proba(z_eval)[:, 1], 1e-6, 1 - 1e-6)
    # class_weight=balanced removes the prior, so the odds are the density ratio
    return p / (1 - p), clf


# ---------------------------------------------------------------- model

def fit_classifier(X, y, groups, Cs=(1e-3, 1e-2, 1e-1, 1.0), seed=0):
    """L2 logistic regression; C chosen by inner stratified CV on train fold."""
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    best, best_ll = Cs[0], -np.inf
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    for C in Cs:
        ll = 0.0
        for tr, va in skf.split(Xs, y):
            m = LogisticRegression(C=C, max_iter=3000).fit(Xs[tr], y[tr])
            p = np.clip(m.predict_proba(Xs[va])[:, 1], 1e-6, 1 - 1e-6)
            ll += np.sum(y[va] * np.log(p) + (1 - y[va]) * np.log(1 - p))
        if ll > best_ll:
            best, best_ll = C, ll
    model = LogisticRegression(C=best, max_iter=5000).fit(Xs, y)
    return scaler, model, best


CLASSIFIERS = ("logreg", "svm", "gb")


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_scorer(kind, X, y, groups, seed=0):
    """Fit a classifier on training data and return (scaler, score_fn, tuning_info).

    score_fn(X) returns the logit Z used by every conformal method.
      logreg : L2 logistic regression, C by inner CV (the paper's main classifier)
      svm    : linear SVM, probabilities by sigmoid calibration (3-fold), C by inner CV
      gb     : histogram gradient boosting on 100 principal components of the features
    The scaler is fitted on the training data in every case and is reused for the
    principal components of the full-connectome weights.
    """
    if kind == "logreg":
        scaler, model, C = fit_classifier(X, y, groups, seed=seed)
        return scaler, (lambda Xn: model.decision_function(scaler.transform(Xn))), C
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    if kind == "svm":
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.svm import LinearSVC
        make = lambda C: CalibratedClassifierCV(LinearSVC(C=C, max_iter=20000), method="sigmoid", cv=3)
        Cs = (1e-4, 1e-3, 1e-2, 1e-1)
        best, best_ll = Cs[0], -np.inf
        skf = StratifiedKFold(3, shuffle=True, random_state=seed)
        for C in Cs:
            ll = 0.0
            for tr, va in skf.split(Xs, y):
                pr = np.clip(make(C).fit(Xs[tr], y[tr]).predict_proba(Xs[va])[:, 1], 1e-6, 1 - 1e-6)
                ll += np.sum(y[va] * np.log(pr) + (1 - y[va]) * np.log(1 - pr))
            if ll > best_ll:
                best, best_ll = C, ll
        model = make(best).fit(Xs, y)
        return scaler, (lambda Xn: _logit(model.predict_proba(scaler.transform(Xn))[:, 1])), best
    if kind == "gb":
        from sklearn.decomposition import PCA
        from sklearn.ensemble import HistGradientBoostingClassifier
        pca = PCA(n_components=min(100, len(y) - 1, Xs.shape[1]), random_state=seed).fit(Xs)
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                               l2_regularization=1.0, early_stopping=False,
                                               random_state=seed).fit(pca.transform(Xs), y)
        score = lambda Xn: _logit(model.predict_proba(pca.transform(scaler.transform(Xn)))[:, 1])
        return scaler, score, np.nan
    raise ValueError(f"unknown classifier {kind!r}; choose from {CLASSIFIERS}")


# ---------------------------------------------------------------- diagnostics

def calibration_discrepancy(z_src, y_src, z_tgt, y_tgt, n_bins=5):
    """Plug-in estimate of D_cal = E_{Q_Z} |eta_P(Z) - eta_Q(Z)|.

    Bins are target-quantile bins of the logit. Uses target labels, so it is
    an evaluation-only diagnostic (never used to build prediction sets).
    Biased upward for small target sites (each bin estimate is noisy).
    """
    edges = np.quantile(z_tgt, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    bs, bt = np.digitize(z_src, edges[1:-1]), np.digitize(z_tgt, edges[1:-1])
    d = 0.0
    for b in range(n_bins):
        mt, ms = bt == b, bs == b
        if mt.sum() == 0 or ms.sum() == 0:
            continue
        d += mt.mean() * abs(y_src[ms].mean() - y_tgt[mt].mean())
    return d
