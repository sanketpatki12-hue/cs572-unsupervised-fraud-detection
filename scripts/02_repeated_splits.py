"""Main experiment: 10 repeated stratified 70/30 splits on the ULB data.
Fits IF, ECOD, HBOS, LOF (features only) plus a rank-average ensemble of IF+ECOD+HBOS,
then reports mean +/- std of PR-AUC and precision/recall at the top 0.1%, 0.5%, 1%.
Output: results/repeated_splits_raw.csv, results/repeated_splits_summary.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import fraudbench as fb

SEEDS = range(10)
df = fb.load_ulb()
X, y = df.drop(columns="Class"), df["Class"].values
rows = []
for seed in SEEDS:
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    Xtr_s, Xte_s = fb.scale(Xtr, Xte, "standard")
    scores = {}
    for name, fn in fb.DETECTORS.items():
        s, secs = fb.timed(fn, Xtr_s, Xte_s, seed=seed)
        scores[name] = s
        rows.append({"seed": seed, "model": name, "seconds": secs, **fb.topk_metrics(yte, s)})
    ens = fb.rank_ensemble([scores["Isolation Forest"], scores["ECOD"], scores["HBOS"]])
    rows.append({"seed": seed, "model": "Ensemble (IF+ECOD+HBOS)", "seconds": np.nan,
                 **fb.topk_metrics(yte, ens)})
    print(f"seed {seed} done: " + ", ".join(
        f"{r['model']} AP={r['AP']:.3f}" for r in rows if r["seed"] == seed), flush=True)

raw = pd.DataFrame(rows)
fb.RESULTS_DIR.mkdir(exist_ok=True)
raw.to_csv(fb.RESULTS_DIR / "repeated_splits_raw.csv", index=False)
metrics = ["AP", "ROC_AUC", "P@0.1%", "R@0.1%", "P@0.5%", "R@0.5%", "P@1%", "R@1%", "seconds"]
summary = raw.groupby("model", sort=False)[metrics].agg(["mean", "std"])
summary.columns = [f"{m}_{a}" for m, a in summary.columns]
summary.to_csv(fb.RESULTS_DIR / "repeated_splits_summary.csv")
pd.set_option("display.width", 250)
print(summary.round(4).T)
