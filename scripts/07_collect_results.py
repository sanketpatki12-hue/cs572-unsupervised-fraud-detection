"""Collect every number the slides and the project page need into results/summary.json,
so nothing is copied by hand."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pandas as pd

import fraudbench as fb

R = fb.RESULTS_DIR
out = {}
s = pd.read_csv(R / "repeated_splits_summary.csv", index_col=0)
out["repeated"] = s.reset_index().rename(columns={"index": "model"}).to_dict(orient="records")
raw = pd.read_csv(R / "repeated_splits_raw.csv")
out["repeated_n_seeds"] = int(raw["seed"].nunique())
out["raw_ap"] = raw.groupby("model")["AP"].apply(list).to_dict()
# how often each model ranks 1st by PR-AUC across seeds
wins = raw[raw.model != "Ensemble (IF+ECOD+HBOS)"].loc[
    lambda d: d.groupby("seed")["AP"].transform("max") == d["AP"]]["model"].value_counts()
out["ap_wins"] = wins.to_dict()
out["audit"] = pd.read_csv(R / "data_audit.csv", index_col=0)["value"].to_dict()
out["error"] = pd.read_csv(R / "error_analysis.csv", index_col=0)["value"].to_dict()
out["overlap"] = pd.read_csv(R / "alert_overlap.csv").to_dict(orient="records")
for name in ["temporal_split", "second_dataset", "second_dataset_scenarios"]:
    f = R / f"{name}.csv"
    if f.exists():
        out[name] = pd.read_csv(f).to_dict(orient="records")
f = R / "sensitivity.csv"
if f.exists():
    out["sensitivity"] = pd.read_csv(f).to_dict(orient="records")
import math
def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, float) and math.isnan(o):
        return None
    return o
out = clean(json.loads(json.dumps(out, default=float)))
(R / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))
print(json.dumps(out, indent=1, default=float)[:6000])
