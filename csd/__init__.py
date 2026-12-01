"""Coverage Shortfall Decomposition (CSD) for conformal prediction under site shift."""
from .core import (TangentSpace, domain_ratio, ess, fisher_edges, fit_classifier,
                   lac_scores, prediction_sets, weighted_thresholds)
from .data import load_abide, simulate_sites
from .loso import (ETA_NAMES, METHODS, class_coverage, decompose, eta_estimators, run_fold,
                   run_loso, shortfall_shares, site_ci, summarize)

__version__ = "1.1.0"
__all__ = ["TangentSpace", "domain_ratio", "ess", "fisher_edges", "fit_classifier", "lac_scores",
           "prediction_sets", "weighted_thresholds", "load_abide", "simulate_sites", "ETA_NAMES",
           "METHODS", "class_coverage", "decompose", "eta_estimators", "run_fold", "run_loso",
           "shortfall_shares", "site_ci", "summarize"]
