# Beyond Accuracy: Unsupervised Fraud Detection

Fraud teams can only review a small share of transactions. This project compares six unsupervised
anomaly detectors on one practical question: **which one puts the most fraud at the top of the review
queue?** No detector ever sees a fraud label during training.

**Authors:** Sanket Patki · Dhanush Chowdari  
**Project page (results and figures):** https://sanketpatki12-hue.github.io/cs572-unsupervised-fraud-detection/  
**Paper:** [`paper/Beyond_Accuracy_Paper.pdf`](paper/Beyond_Accuracy_Paper.pdf)

## Highlights

* **ECOD finds the most fraud per alert** on real card data: PR-AUC 0.229, **+46%** over the best simple baseline, and the most stable across 10 random splits.
* **Accuracy and ROC-AUC hide the differences.** All six detectors score 0.94–0.95 ROC-AUC, while the share of fraud they surface varies widely.
* **There is no universal winner.** On a second, simulated dataset, K-Means and LOF lead instead, and fraud from compromised payment terminals is invisible to every detector.

## Results

| Detector | PR-AUC (mean ± std, 10 splits) | Fraud caught in top 1% of alerts | Next-day test PR-AUC | Second dataset PR-AUC |
|---|---|---|---|---|
| ECOD | 0.229 ± 0.027 | 67% | 0.158 | 0.055 |
| HBOS | 0.208 ± 0.030 | 65% | 0.149 | 0.026 |
| LOF | 0.192 ± 0.085 | 71% | 0.018 | 0.155 |
| Isolation Forest | 0.157 ± 0.033 | 59% | 0.098 | 0.064 |
| PCA recon. | 0.157 ± 0.101 | 54% | 0.034 | 0.034 |
| K-Means | 0.131 ± 0.059 | 58% | 0.060 | 0.160 |

PR-AUC rewards putting fraud at the top of the list; a random ranking scores 0.002. "Next-day test":
train on day 1, test on day 2. Full tables, sensitivity checks and error analysis are on the [project page](https://sanketpatki12-hue.github.io/cs572-unsupervised-fraud-detection/).

## Data

* **Credit-card fraud (ULB):** 284,807 real European card transactions, 492 fraud (0.17%).
  Source: `https://raw.githubusercontent.com/jbrownlee/Datasets/master/creditcard.csv.zip` (public mirror of Kaggle `mlg-ulb/creditcardfraud`).
* **Fraud Detection Handbook (ULB):** simulated transactions with labelled fraud scenarios, July–August 2018.
  Source: `https://github.com/Fraud-Detection-Handbook/simulated-data-transformed` (one file per day).

Both download automatically on first run and are cached in `data/` (not stored in the repository).

## Run it

One-time setup with conda (works on Intel and Apple-silicon Macs, Linux and Windows). Either `conda env create -f environment.yml`, or:

```bash
conda create -n fraud -c conda-forge python=3.11 numpy pandas scipy scikit-learn matplotlib numba -y
conda activate fraud
pip install pyod
```

Then run the main comparison (about 10–20 minutes; the data downloads on first run):

```bash
python scripts/02_repeated_splits.py
```

Each script in `scripts/` reproduces one result or figure; `src/fraudbench.py` holds the data loaders,
the six detectors and the evaluation code.

## Limitations

* The real dataset's features are anonymised, so results are hard to explain in business terms.
* Only 148 fraud cases per test split, so results are averaged over 10 splits.
* The second dataset is simulated.

Developed at Northern Arizona University, Fall 2026. Built with scikit-learn and PyOD.
