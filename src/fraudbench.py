"""
fraudbench: shared code for "Beyond Accuracy: Unsupervised Fraud Detection"
CS 572 Unsupervised Machine Learning, Northern Arizona University, Fall 2026
Sanket Patki & Dhanush Chowdari

Every detector is fit on features only. Labels are used only after scoring,
to evaluate how well each anomaly ranking surfaces fraud under a review budget.
"""
from __future__ import annotations

import io
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"

# Review budgets: an investigator can only inspect the top 0.1%, 0.5% or 1% of alerts.
BUDGETS = (0.001, 0.005, 0.01)

# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
ULB_URL = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/creditcard.csv.zip"
ULB_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]

SIM_URL = ("https://raw.githubusercontent.com/Fraud-Detection-Handbook/"
           "simulated-data-transformed/main/data/{day}.pkl")
# Label-free features only. TERMINAL_ID_RISK_* columns are built from fraud labels,
# so they are excluded to keep the detectors truly unsupervised.
SIM_FEATURES = [
    "TX_AMOUNT", "TX_DURING_WEEKEND", "TX_DURING_NIGHT",
    "CUSTOMER_ID_NB_TX_1DAY_WINDOW", "CUSTOMER_ID_AVG_AMOUNT_1DAY_WINDOW",
    "CUSTOMER_ID_NB_TX_7DAY_WINDOW", "CUSTOMER_ID_AVG_AMOUNT_7DAY_WINDOW",
    "CUSTOMER_ID_NB_TX_30DAY_WINDOW", "CUSTOMER_ID_AVG_AMOUNT_30DAY_WINDOW",
    "TERMINAL_ID_NB_TX_1DAY_WINDOW", "TERMINAL_ID_NB_TX_7DAY_WINDOW",
    "TERMINAL_ID_NB_TX_30DAY_WINDOW",
]


def load_ulb(cache: Path = DATA_DIR / "creditcard.csv") -> pd.DataFrame:
    """ULB / MLG credit-card fraud data (284,807 rows, 492 fraud) from a public GitHub mirror.
    The mirror has no header row and its zip also holds a __MACOSX folder."""
    if cache.exists():
        df = pd.read_csv(cache, header=None, names=ULB_COLS)
    else:
        raw = urllib.request.urlopen(ULB_URL).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            df = pd.read_csv(z.open("creditcard.csv"), header=None, names=ULB_COLS)
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(cache, header=False, index=False)
    df["Class"] = df["Class"].astype(int)
    assert df.shape == (284_807, 31) and int(df["Class"].sum()) == 492, "unexpected ULB data"
    return df


def load_sim(start: str, end: str, cache_dir: Path = DATA_DIR / "sim") -> pd.DataFrame:
    """Simulated transactions from the ULB Fraud Detection Handbook (Le Borgne et al.),
    one public pickle per day on GitHub."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for day in pd.date_range(start, end).strftime("%Y-%m-%d"):
        f = cache_dir / f"{day}.pkl"
        if not f.exists():
            f.write_bytes(urllib.request.urlopen(SIM_URL.format(day=day)).read())
        frames.append(pd.read_pickle(f))
    return pd.concat(frames, ignore_index=True)


def make_scaler(kind: str):
    return {"standard": StandardScaler(), "robust": RobustScaler(), "none": None}[kind]


def scale(Xtr, Xte, kind: str = "standard"):
    """Fit the scaler on training features only, then apply it to both sets."""
    sc = make_scaler(kind)
    if sc is None:
        return np.asarray(Xtr, float), np.asarray(Xte, float)
    sc.fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


# --------------------------------------------------------------------------
# Detectors: each returns anomaly scores for the test set (higher = more suspicious)
# --------------------------------------------------------------------------
def score_iforest(Xtr, Xte, seed=42, n_estimators=200, max_samples="auto"):
    m = IsolationForest(n_estimators=n_estimators, max_samples=max_samples,
                        random_state=seed, n_jobs=-1).fit(Xtr)
    return -m.score_samples(Xte)


def score_ecod(Xtr, Xte, seed=42):
    from pyod.models.ecod import ECOD
    return ECOD().fit(Xtr).decision_function(Xte)


def score_hbos(Xtr, Xte, seed=42, n_bins=20):
    from pyod.models.hbos import HBOS
    return HBOS(n_bins=n_bins).fit(Xtr).decision_function(Xte)


def score_lof(Xtr, Xte, seed=42, n_neighbors=35, max_train=20_000):
    """LOF in novelty mode. Fit on a random subsample of training rows (no labels) to keep
    the neighbour search tractable on 2 CPU cores."""
    rng = np.random.default_rng(seed)
    if len(Xtr) > max_train:
        Xtr = Xtr[rng.choice(len(Xtr), max_train, replace=False)]
    m = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True, n_jobs=-1).fit(Xtr)
    return -m.score_samples(Xte)


def score_kmeans(Xtr, Xte, seed=42, n_clusters=8):
    """Basic clustering baseline: distance from each point to its nearest K-Means centroid."""
    from sklearn.cluster import KMeans
    m = KMeans(n_clusters=n_clusters, n_init=3, random_state=seed).fit(Xtr)
    return m.transform(Xte).min(axis=1)


def score_pca(Xtr, Xte, seed=42, n_components=10):
    """Basic projection baseline: squared reconstruction error after projecting onto the
    top principal components learned from the training data."""
    from sklearn.decomposition import PCA
    m = PCA(n_components=n_components, random_state=seed).fit(Xtr)
    recon = m.inverse_transform(m.transform(Xte))
    return ((Xte - recon) ** 2).sum(axis=1)


# Basic baselines first, then the proposal's core methods, then the LOF stretch goal.
DETECTORS = {
    "K-Means": score_kmeans,
    "PCA recon.": score_pca,
    "Isolation Forest": score_iforest,
    "ECOD": score_ecod,
    "HBOS": score_hbos,
    "LOF": score_lof,
}
BASIC = ["K-Means", "PCA recon."]
CORE = ["Isolation Forest", "ECOD", "HBOS"]


def rank_ensemble(score_list):
    """Average of normalised ranks: puts detectors with different score scales on equal footing."""
    return np.mean([rankdata(s) / len(s) for s in score_list], axis=0)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def topk_metrics(y, s, budgets=BUDGETS) -> dict:
    """PR-AUC, ROC-AUC and precision / recall in the top-K alerts for each review budget."""
    y = np.asarray(y)
    order = np.argsort(-s, kind="stable")          # most suspicious first
    out = {"AP": average_precision_score(y, s), "ROC_AUC": roc_auc_score(y, s)}
    n_pos = y.sum()
    for b in budgets:
        k = max(1, int(round(b * len(y))))
        hits = int(y[order[:k]].sum())
        tag = f"{b * 100:g}%"
        out[f"K@{tag}"] = k
        out[f"hits@{tag}"] = hits
        out[f"P@{tag}"] = hits / k
        out[f"R@{tag}"] = hits / n_pos
    return out


def timed(fn, *args, **kw):
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    return out, time.perf_counter() - t0


def bootstrap_ci(y, s, metric, n_boot=500, seed=0, alpha=0.05):
    """Percentile bootstrap confidence interval for a ranking metric on a fixed test set."""
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        vals.append(metric(y[idx], s[idx]))
    return float(np.percentile(vals, 100 * alpha / 2)), float(np.percentile(vals, 100 * (1 - alpha / 2)))


def recall_at(budget):
    def f(y, s):
        k = max(1, int(round(budget * len(y))))
        return y[np.argsort(-s, kind="stable")[:k]].sum() / y.sum()
    return f
