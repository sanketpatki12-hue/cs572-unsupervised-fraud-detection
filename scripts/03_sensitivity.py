"""Robustness / sensitivity checks (proposal item): change one setting at a time from the
default protocol and re-run IF, ECOD, HBOS over 5 seeds.
Output: results/sensitivity.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from sklearn.model_selection import train_test_split

import fraudbench as fb

SEEDS = range(5)
base = fb.load_ulb()

# (setting group, variant label, dataframe transform, scaler, per-model kwargs)
VARIANTS = [
    ("Default", "standard scaling, all 30 features", None, "standard", {}),
    ("Scaling", "robust scaling", None, "robust", {}),
    ("Scaling", "no scaling", None, "none", {}),
    ("Features", "drop Time", lambda d: d.drop(columns="Time"), "standard", {}),
    ("Data", "drop 1,081 duplicate rows", lambda d: d.drop_duplicates(), "standard", {}),
    ("IF trees", "n_estimators=100", None, "standard", {"Isolation Forest": {"n_estimators": 100}}),
    ("IF trees", "n_estimators=500", None, "standard", {"Isolation Forest": {"n_estimators": 500}}),
    ("IF subsample", "max_samples=4096", None, "standard", {"Isolation Forest": {"max_samples": 4096}}),
    ("HBOS bins", "n_bins=10", None, "standard", {"HBOS": {"n_bins": 10}}),
    ("HBOS bins", "n_bins=50", None, "standard", {"HBOS": {"n_bins": 50}}),
]
MODELS = ["Isolation Forest", "ECOD", "HBOS"]

rows = []
for group, label, tf, scaler, kw in VARIANTS:
    df = tf(base) if tf else base
    X, y = df.drop(columns="Class"), df["Class"].values
    for seed in SEEDS:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
        Xtr_s, Xte_s = fb.scale(Xtr, Xte, scaler)
        for m in MODELS:
            if group not in ("Default", "Scaling", "Features", "Data") and m not in kw:
                continue  # model-specific knob: only re-run the model it affects
            s = fb.DETECTORS[m](Xtr_s, Xte_s, seed=seed, **kw.get(m, {}))
            r = fb.topk_metrics(yte, s)
            rows.append({"group": group, "variant": label, "model": m, "seed": seed,
                         "AP": r["AP"], "R@0.5%": r["R@0.5%"], "R@1%": r["R@1%"]})
    print("done:", label, flush=True)

raw = pd.DataFrame(rows)
out = raw.groupby(["group", "variant", "model"], sort=False)[["AP", "R@0.5%", "R@1%"]].agg(["mean", "std"])
out.columns = [f"{a}_{b}" for a, b in out.columns]
out.to_csv(fb.RESULTS_DIR / "sensitivity.csv")
pd.set_option("display.width", 250)
print(out.round(3))
