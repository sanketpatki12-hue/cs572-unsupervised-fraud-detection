# Beyond Accuracy: Unsupervised Fraud Detection

**CS 572 Unsupervised Machine Learning · Northern Arizona University · Fall 2026**
**Team (Group 7):** Sanket Patki · Dhanush Chowdari
**Project page:** https://sanketpatki12-hue.github.io/cs572-unsupervised-fraud-detection/

Fraud investigators can review only a small fraction of transactions. We ask: **which unsupervised
anomaly detector puts the most fraud at the top of the review queue?** Six detectors are fitted on
features only (labels are never used for training) and evaluated on how much fraud they surface in
the top 0.1%, 0.5% and 1% of alerts.

## Key results (10 stratified 70/30 splits, ULB data)

| Detector | PR-AUC | Recall @0.5% | Recall @1% | ROC-AUC | Fit+score (s) |
|---|---|---|---|---|---|
| K-Means | 0.131 ± 0.059 | 33.7% ± 15.2 | 57.6% ± 8.5 | 0.953 | 1.0 |
| PCA recon. | 0.157 ± 0.101 | 38.0% ± 18.7 | 53.5% ± 18.3 | 0.937 | 0.1 |
| Isolation Forest | 0.157 ± 0.033 | 42.9% ± 5.7 | 58.6% ± 6.5 | 0.950 | 1.2 |
| LOF | 0.192 ± 0.085 | 58.1% ± 16.3 | 71.1% ± 14.6 | 0.946 | 5.6 |
| HBOS | 0.208 ± 0.030 | 52.4% ± 4.8 | 65.4% ± 3.7 | 0.953 | 0.6 |
| ECOD | 0.229 ± 0.027 | 54.8% ± 2.4 | 67.3% ± 3.5 | 0.950 | 5.3 |
| Ensemble (IF+ECOD+HBOS) | 0.201 ± 0.029 | 50.7% ± 4.0 | 65.2% ± 3.6 | 0.953 | – |

* **ECOD** has the highest and most stable PR-AUC: **+46%** over the best basic baseline (PCA recon.).
* ROC-AUC barely separates the detectors (0.937–0.953); PR-AUC and top-K recall do.
* LOF has the highest mean recall at the larger budgets but the largest spread, and it drops to near-random under a day-1 → day-2 split.
* On the second dataset the ranking flips: K-Means and LOF lead, and compromised-terminal fraud is invisible to all six detectors.
* Sensitivity: ECOD has no hyperparameters and is unaffected by scaling. HBOS (10 bins: 0.291) and
  Isolation Forest (max_samples=4096: 0.285) can beat it when tuned, but picking those
  settings requires labels. Dropping the 1,081 duplicate rows lowers every score (ECOD 0.180).
* Error analysis: 49 of 148 test frauds are missed by IF, ECOD and HBOS; they sit much closer to normal transactions.

### Extra experiments (beyond the proposal)

Day-1 → day-2 split on the ULB data (absolute `Time` column dropped; 95% bootstrap CI), and a second public dataset (ULB Fraud Detection
Handbook simulation, train July → test August 2018, label-free features only):

| Detector | Day 2 PR-AUC [95% CI] | Day 2 recall @0.5% | Dataset 2 PR-AUC | Dataset 2 recall @1% |
|---|---|---|---|---|
| K-Means | 0.060 [0.050, 0.076] | 15.2% | 0.160 | 20.8% |
| PCA recon. | 0.034 [0.027, 0.047] | 15.6% | 0.034 | 10.0% |
| Isolation Forest | 0.098 [0.076, 0.132] | 28.9% | 0.064 | 13.7% |
| LOF | 0.018 [0.015, 0.022] | 0.5% | 0.155 | 22.3% |
| HBOS | 0.149 [0.120, 0.193] | 51.2% | 0.026 | 7.4% |
| ECOD | 0.158 [0.126, 0.209] | 49.3% | 0.055 | 12.4% |
| Ensemble (IF+ECOD+HBOS) | 0.132 [0.105, 0.176] | 41.7% | 0.054 | 12.4% |

Recall in the top 1% by simulated fraud scenario (dataset 2):

| Detector | S1: amount > 220 | S2: compromised terminal | S3: compromised customer |
|---|---|---|---|
| K-Means | 63.9% | 0.9% | 53.6% |
| PCA recon. | 1.8% | 1.2% | 30.1% |
| Isolation Forest | 24.3% | 0.8% | 38.6% |
| LOF | 36.1% | 0.8% | 64.2% |
| HBOS | 16.6% | 1.1% | 18.7% |
| ECOD | 20.7% | 0.8% | 35.1% |
| Ensemble (IF+ECOD+HBOS) | 27.8% | 1.0% | 32.9% |

## Data

| Dataset | Source | Size |
|---|---|---|
| ULB credit-card fraud (Sept 2013, European cardholders) | Public GitHub mirror: `https://raw.githubusercontent.com/jbrownlee/Datasets/master/creditcard.csv.zip` (original: Kaggle `mlg-ulb/creditcardfraud`) | 284,807 rows, 492 fraud (0.173%) |
| ULB Fraud Detection Handbook simulated transactions | `https://github.com/Fraud-Detection-Handbook/simulated-data-transformed` (one pickle per day) | Jul + Aug 2018: 593,487 rows |

Both are downloaded automatically on first run and cached in `data/` (not committed). The ULB mirror has no
header row; the loader names the columns and asserts 284,807 rows and 492 fraud cases. For dataset 2 the
`TERMINAL_ID_RISK_*` columns are excluded because they are computed from fraud labels.

## Methods

| Detector | Family | Anomaly score |
|---|---|---|
| K-Means (k=8) | Basic baseline: clustering | Distance to the nearest centroid |
| PCA reconstruction (10 components) | Basic baseline: projection | Squared reconstruction error |
| Isolation Forest (200 trees) | Isolation | Negative mean path length |
| ECOD | Distribution tails | Empirical-CDF tail probability, summed over features |
| HBOS (20 bins) | Histogram density | Sum of negative log bin densities |
| LOF (k=35, novelty mode, 20k-row fit sample) | Local density | Local outlier factor |
| Ensemble | Rank average | Mean normalised rank of IF, ECOD, HBOS |

Protocol: drop `Class` → stratified 70/30 split (seeds 0–9) → `StandardScaler` fit on train only → fit
each detector on features → score the test set → only then use labels for PR-AUC, ROC-AUC and precision /
recall at K = 0.1%, 0.5%, 1% of the test set.

## Project page

The site lives in `docs/`. On GitHub: **Settings → Pages → Build and deployment → Deploy from a branch → `main` / `/docs`**.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt
python scripts/02_repeated_splits.py         # main result, ~20 min on 2 CPU cores (LOF dominates)
python scripts/01_data_after_preprocessing.py
python scripts/03_sensitivity.py             # ~12 min
python scripts/04_temporal_split.py          # extra: day 1 -> day 2
python scripts/05_error_analysis.py
python scripts/06_second_dataset.py          # extra: downloads ~110 MB on first run
python scripts/08_stability_figure.py
python scripts/07_collect_results.py         # -> results/summary.json
python scripts/09_build_docs.py              # -> README.md, docs/index.html
```

Tested with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, scikit-learn 1.9, pyod 3.6, matplotlib 3.11.

## Repository layout

```
src/fraudbench.py        data loaders, 6 detectors, ensemble, top-K metrics, bootstrap CIs
src/plotstyle.py         figure style
scripts/01–09            one script per experiment / figure / doc build
results/                 CSV outputs, logs and summary.json
figures/                 PNG figures used in the slides and project page
docs/                    GitHub Pages project site
```

## Limitations

* The ULB features V1–V28 are anonymised PCA components, so results are hard to interpret in business terms.
* Only 148 fraud cases per test split; we therefore report mean ± std over 10 splits.
* LOF is fitted on a 20,000-row random sample for tractability.
* Dataset 2 is simulated; its fraud scenarios are designed, not observed.
* LOF drops to near-random on the day-2 test set (also with other subsamples and k=20); the cause is still under investigation.
* On dataset 2 the ranking flips (K-Means and LOF lead), so the ULB ranking should not be read as universal.

## References

1. Dal Pozzolo et al. *Calibrating Probability with Undersampling for Unbalanced Classification*, IEEE CIDM 2015 (ULB dataset).
2. Liu, Ting & Zhou. *Isolation Forest*, IEEE ICDM 2008.
3. Li et al. *ECOD: Unsupervised Outlier Detection Using Empirical Cumulative Distribution Functions*, IEEE TKDE 2023.
4. Goldstein & Dengel. *Histogram-based Outlier Score (HBOS)*, KI-2012 Poster & Demo Track.
5. Breunig et al. *LOF: Identifying Density-Based Local Outliers*, ACM SIGMOD 2000.
6. Le Borgne et al. *Reproducible Machine Learning for Credit Card Fraud Detection: Practical Handbook*, ULB 2022.
7. Zhao, Nasrullah & Li. *PyOD: A Python Toolbox for Scalable Outlier Detection*, JMLR 2019.
