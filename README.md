# Coverage Shortfall Decomposition (CSD)

Conformal prediction promises that a prediction set contains the true label with probability at least 1 − α. In multi-site data, that promise can hold on average and still fail at individual sites. **CSD tells you, for each site, how much of the coverage loss a reweighting method could repair and how much needs labelled data from that site.**

This repository contains the full code for the CSD diagnostic and for a leave-one-site-out benchmark of six conformal methods on autism classification from resting-state fMRI (ABIDE I).

## What CSD computes

For a binary classifier with the LAC conformal score, and any conformal thresholds (split, weighted or otherwise), each held-out site's empirical coverage splits exactly into two parts:

```
coverage = (1 − α) + covariate term + calibration term
```

* **Covariate term:** the coverage change explained by where the site's subjects fall in score space. A correct density-ratio weight can repair it.
* **Calibration term:** the change caused by a site-specific offset in how scores map to diagnoses. It is non-zero only for single-label predictions, and no weight built from unlabelled features, nor any monotone recalibration of the score, can remove it.

The split is an algebraic identity, so it holds to machine precision. CSD reports it with subject-level cluster-bootstrap 95% intervals and under three estimators of the training-site calibration function (Platt, isotonic, binned).

## Install

```bash
git clone https://github.com/sivahari1/coverage-shortfall-decomposition.git
cd coverage-shortfall-decomposition
pip install -e ".[test]"
pytest -q            # 7 tests, about 2 seconds
```

Python 3.9 or later. Dependencies: NumPy, SciPy, scikit-learn, pandas, matplotlib, nilearn.

## Quick start (no download, about 1 minute)

```bash
python scripts/run_abide.py --seeds 2 --features tangent --atlas sim
```

This runs the whole pipeline on simulated multi-site data and should end with `max identity error` near 1e-16.

## Reproduce the ABIDE I benchmark

The ABIDE I data (Preprocessed Connectomes Project, C-PAC pipeline, band-pass filtered, no global signal regression) are downloaded automatically by nilearn on first use, a few hundred MB per atlas. Internet access is required, so Google Colab is the easiest option: open `notebooks/csd_abide_colab.ipynb` and run all cells.

On your own machine:

```bash
python scripts/run_abide.py --seeds 10 --features tangent --atlas cc200   # main result
python scripts/run_abide.py --seeds 10 --features edges   --atlas cc200   # feature comparison
python scripts/run_abide.py --seeds 10 --features tangent --atlas cc400   # second atlas
python scripts/run_simulation.py --seeds 5                                # three shift regimes
python scripts/make_report.py                                             # results/report.md
python scripts/make_figures.py --seeds 10                                 # figures/*.png, *.pdf
python scripts/extra_analyses.py --seeds 10                               # pilot size, cross-site tests, class coverage
```

Each ABIDE run takes about 1 to 2 hours on a standard Colab CPU for CC200, and longer for CC400.

### Extensions

Three follow-up analyses on the main configuration. In Colab, open `notebooks/csd_extensions_colab.ipynb` and run all cells. On your own machine:

```bash
python scripts/run_abide.py --seeds 10 --atlas cc200 --sensitivity --fewlabel   # PCs/caps grid, few-label calibration
python scripts/run_abide.py --seeds 10 --atlas cc200 --classifier svm           # linear SVM
python scripts/run_abide.py --seeds 10 --atlas cc200 --classifier gb            # gradient boosting
python scripts/report_extensions.py --seeds 10                                  # results/ext_*.csv, figures/fewlabel.*
```

| Option | What it adds |
| --- | --- |
| `--classifier svm` | Linear SVM with sigmoid-calibrated probabilities (3-fold), C chosen by inner cross-validated log-likelihood |
| `--classifier gb` | Histogram gradient boosting on 100 principal components of the training-fold features |
| `--sensitivity` | Methods `wcp_full_pc10`, `wcp_full_pc20`, `wcp_full_pc100` (number of components in the domain classifier) and `wcp_full_clip5`, `wcp_full_clip20` (weight cap) |
| `--fewlabel` | For k = 10, 20, 30 labelled target subjects (5 random draws per site and seed), coverage on the rest of the site for: split and `wcp_full` (no target labels), `site_only` (calibration on the k subjects), `pooled` (training-site calibration plus the k subjects) and `upweighted` (as pooled, with the k subjects carrying the same total weight as the training-site calibration set). Written to `<tag>_fewlabel.csv` |

Runs with these options get a suffix (`_svm`, `_gb`, `_ext`) so they never overwrite the main results. With the defaults, the main six methods give exactly the same output as version 1.1.0.

### Outputs

Each run writes seven CSV files to `results/`, named `abide_<atlas>_<features>_<seeds>seeds_<table>.csv`:

| Table | Contents |
| --- | --- |
| `subjects` | One row per held-out subject, seed and method: label, covered, set size, CSD terms under each estimator |
| `diagnostics` | Per site and seed: classifier AUC, effective sample size of each weighting, calibration set size |
| `summary` | Per method: pooled, worst-site and worst site-class coverage, mean shortfall, abstention and empty-set rates (mean and sd over seeds) |
| `decomposition` | Per method, site and estimator: coverage, covariate term, calibration term, identity check |
| `shortfall_shares` | Share of the total shortfall from each term, over sites below target |
| `site_ci` | Per-site 95% cluster-bootstrap intervals for coverage and both terms |
| `class_coverage` | Coverage per method, site and diagnosis |

## Methods compared

| Key | Method |
| --- | --- |
| `split` | Split conformal prediction |
| `classcond` | Class-conditional (Mondrian by label) conformal prediction |
| `wcp_full` | Weighted conformal prediction, density ratio from a domain classifier on 50 principal components |
| `wcp_full_clip` | As `wcp_full`, weights capped at 10 times the mean calibration weight |
| `wcp_score` | Weighted conformal prediction, density ratio estimated on the classifier logit |
| `wcp_tangent` | Weighted conformal prediction, density ratio estimated on the logit and two principal components |

All features, the tangent-space reference, scaling, principal components, classifier and domain classifiers are fitted on training sites only, in every fold.

## Using CSD on your own data

`csd.run_loso` takes correlation matrices of shape `(n, R, R)`, binary labels and site labels:

```python
from csd import run_loso, decompose, site_ci

subj, diag = run_loso(corr, y, site, seeds=range(10), feat="tangent")
dec = decompose(subj, est="platt")          # per method and site: covariate and calibration terms
ci = site_ci(subj, method="split")          # bootstrap intervals
```

For other data types, compute the per-subject quantities in `csd/loso.py::run_fold` from your own classifier probabilities and prediction sets. The decomposition only needs the sets, the labels and an estimate of the training-site calibration function.

## Repository layout

```
csd/
  core.py      features, LAC score, weighted thresholds, density ratios, classifiers
  loso.py      leave-one-site-out loop, CSD, estimators, bootstrap intervals, summaries
  data.py      ABIDE I loader (nilearn) and multi-site simulator
scripts/       command-line entry points (run, simulate, report, figures, follow-up analyses)
notebooks/     Colab notebooks for the full benchmark and the extensions
tests/         identity, validity and threshold tests
```

## Data

ABIDE I data are provided by the ABIDE consortium and the Preprocessed Connectomes Project. They are not redistributed here. Use them under the ABIDE data usage terms and cite the consortium when you publish.

## Citation

If you use this code, please cite it using `CITATION.cff`.

## License

MIT. See `LICENSE`.
