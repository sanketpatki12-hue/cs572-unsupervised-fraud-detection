"""EXTRA (beyond proposal): does the method ranking generalise to a second public dataset?
Simulated card transactions from the ULB Fraud Detection Handbook (Le Borgne et al.).
Temporal protocol: train on July 2018, test on 1-31 August 2018. Label-free features only.
Also breaks recall down by the simulator's three fraud scenarios.
Output: results/second_dataset.csv, results/second_dataset_scenarios.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

import fraudbench as fb

tr = fb.load_sim("2018-07-01", "2018-07-31")
te = fb.load_sim("2018-08-01", "2018-08-31")
ytr, yte = tr["TX_FRAUD"].values, te["TX_FRAUD"].values
Xtr_s, Xte_s = fb.scale(tr[fb.SIM_FEATURES], te[fb.SIM_FEATURES], "standard")
print(f"train Jul: {len(tr):,} rows ({ytr.sum()} fraud, {ytr.mean():.2%}) | "
      f"test Aug: {len(te):,} rows ({yte.sum()} fraud, {yte.mean():.2%})")

scores = {m: fn(Xtr_s, Xte_s, seed=42) for m, fn in fb.DETECTORS.items()}
scores["Ensemble (IF+ECOD+HBOS)"] = fb.rank_ensemble(
    [scores["Isolation Forest"], scores["ECOD"], scores["HBOS"]])

rows, scen = [], []
scen_names = {1: "S1: amount > 220", 2: "S2: compromised terminal", 3: "S3: compromised customer"}
for m, s in scores.items():
    r = fb.topk_metrics(yte, s)
    rows.append({"model": m, **r})
    k = int(round(0.01 * len(yte)))
    top = np.zeros(len(yte), bool); top[np.argsort(-s, kind="stable")[:k]] = True
    for sid, nm in scen_names.items():
        mask = te["TX_FRAUD_SCENARIO"].values == sid
        scen.append({"model": m, "scenario": nm, "frauds": int(mask.sum()),
                     "recall_top1pct": float(top[mask].mean())})
    print(f"{m:26s} AP={r['AP']:.3f} ROC={r['ROC_AUC']:.3f} R@1%={r['R@1%']:.3f}", flush=True)

res = pd.DataFrame(rows)
res["train_rows"], res["train_fraud"] = len(tr), int(ytr.sum())
res["test_rows"], res["test_fraud"] = len(te), int(yte.sum())
res.to_csv(fb.RESULTS_DIR / "second_dataset.csv", index=False)
sc = pd.DataFrame(scen)
sc.to_csv(fb.RESULTS_DIR / "second_dataset_scenarios.csv", index=False)
print(sc.pivot(index="model", columns="scenario", values="recall_top1pct").round(3))
