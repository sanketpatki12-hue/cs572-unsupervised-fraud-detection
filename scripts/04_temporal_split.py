"""EXTRA (beyond proposal): deployment-style temporal split on the ULB data.
Train on day 1 (Time < 24 h), test on day 2: the model only ever sees the past.
Time is dropped from the inputs: it is an absolute timestamp, so every day-2 value would lie
outside the training range and distort distance-based detectors.
Reports metrics with 95% bootstrap confidence intervals.
Output: results/temporal_split.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from sklearn.metrics import average_precision_score

import fraudbench as fb

df = fb.load_ulb()
day1 = df["Time"] < 86_400
tr, te = df[day1], df[~day1]
Xtr, Xte = tr.drop(columns=["Class", "Time"]), te.drop(columns=["Class", "Time"])
yte = te["Class"].values
Xtr_s, Xte_s = fb.scale(Xtr, Xte, "standard")
print(f"train day 1: {len(tr):,} rows ({int(tr.Class.sum())} fraud) | "
      f"test day 2: {len(te):,} rows ({int(yte.sum())} fraud)")

scores = {m: fn(Xtr_s, Xte_s, seed=42) for m, fn in fb.DETECTORS.items()}
scores["Ensemble (IF+ECOD+HBOS)"] = fb.rank_ensemble(
    [scores["Isolation Forest"], scores["ECOD"], scores["HBOS"]])

rows = []
for m, s in scores.items():
    r = fb.topk_metrics(yte, s)
    lo, hi = fb.bootstrap_ci(yte, s, average_precision_score)
    rlo, rhi = fb.bootstrap_ci(yte, s, fb.recall_at(0.005))
    rows.append({"model": m, **r, "AP_ci_low": lo, "AP_ci_high": hi,
                 "R@0.5%_ci_low": rlo, "R@0.5%_ci_high": rhi})
    print(f"{m:26s} AP={r['AP']:.3f} [{lo:.3f}, {hi:.3f}]  R@0.5%={r['R@0.5%']:.3f} [{rlo:.3f}, {rhi:.3f}]",
          flush=True)
res = pd.DataFrame(rows)
res["train_rows"], res["train_fraud"] = len(tr), int(tr.Class.sum())
res["test_rows"], res["test_fraud"] = len(te), int(yte.sum())
res.to_csv(fb.RESULTS_DIR / "temporal_split.csv", index=False)
