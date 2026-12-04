"""Error analysis on the seed-42 split: which frauds does each detector catch in its top-1%
alert queue, how much do the queues overlap, and what do missed frauds look like?
Output: results/error_analysis.csv, results/alert_overlap.csv, figures/caught_vs_missed.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

import fraudbench as fb
import plotstyle as ps

ps.apply()
df = fb.load_ulb()
X, y = df.drop(columns="Class"), df["Class"].values
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
Xtr_s, Xte_s = fb.scale(Xtr, Xte, "standard")
models = ["Isolation Forest", "ECOD", "HBOS"]
scores = {m: fb.DETECTORS[m](Xtr_s, Xte_s, seed=42) for m in models}
k = int(round(0.01 * len(yte)))
alerts = {m: set(np.argsort(-s, kind="stable")[:k]) for m, s in scores.items()}
fraud_idx = set(np.where(yte == 1)[0])
caught = {m: alerts[m] & fraud_idx for m in models}

# overlap of the alert queues (Jaccard) and of the frauds they catch
ov = []
for i, a in enumerate(models):
    for b in models[i + 1:]:
        ov.append({"pair": f"{a} vs {b}",
                   "alert_jaccard": len(alerts[a] & alerts[b]) / len(alerts[a] | alerts[b]),
                   "shared_frauds": len(caught[a] & caught[b])})
pd.DataFrame(ov).to_csv(fb.RESULTS_DIR / "alert_overlap.csv", index=False)

any_c = set.union(*caught.values())
all_c = set.intersection(*caught.values())
summary = {"test_frauds": len(fraud_idx), "k_top1pct": k,
           **{f"caught_{m}": len(caught[m]) for m in models},
           "caught_by_all_three": len(all_c), "caught_by_any": len(any_c),
           "missed_by_all_three": len(fraud_idx - any_c)}

# how far from 'typical' is each transaction? (L2 norm of standardized features)
norm = np.linalg.norm(Xte_s, axis=1)
fi = np.array(sorted(fraud_idx))
missed = np.array(sorted(fraud_idx - any_c))
hit = np.array(sorted(any_c))
summary.update({
    "median_norm_legit": float(np.median(norm[yte == 0])),
    "median_norm_fraud_caught": float(np.median(norm[hit])),
    "median_norm_fraud_missed": float(np.median(norm[missed])),
    "median_amount_fraud_caught": float(np.median(Xte.iloc[hit]["Amount"])),
    "median_amount_fraud_missed": float(np.median(Xte.iloc[missed]["Amount"])),
})
pd.Series(summary).to_csv(fb.RESULTS_DIR / "error_analysis.csv", header=["value"])
print(pd.Series(summary).round(3))
print(pd.DataFrame(ov).round(3))

# ---- figure: how far from 'typical' is each test transaction? (norm of standardized features)
fig, ax = plt.subplots(figsize=(8.6, 5.0))
bins = np.logspace(np.log10(max(norm.min(), 0.5)), np.log10(norm.max()), 45)
ax.hist(norm[yte == 0], bins=bins, density=True, color=ps.DIM, alpha=0.8, label="Legitimate")
ax.hist(norm[hit], bins=bins, density=True, color=ps.TEAL, alpha=0.75,
        label=f"Fraud caught in a top-1% queue ({len(hit)})")
ax.hist(norm[missed], bins=bins, density=True, color=ps.PINK, alpha=0.75,
        label=f"Fraud missed by IF, ECOD and HBOS ({len(missed)})")
for v, c in [(np.median(norm[yte == 0]), ps.MUTED), (np.median(norm[hit]), ps.TEAL), (np.median(norm[missed]), ps.PINK)]:
    ax.axvline(v, color=c, lw=2, ls="--")
ax.set_xscale("log")
ax.set_xlabel("distance from the centre of the data (L2 norm of z-scores, log scale)")
ax.set_ylabel("density")
ax.set_title("Missed frauds look much closer to normal")
ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DCE3EE", framealpha=1)
fig.tight_layout()
fig.savefig(fb.FIG_DIR / "caught_vs_missed.png")
