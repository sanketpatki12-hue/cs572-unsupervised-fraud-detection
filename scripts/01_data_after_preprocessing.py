"""Data audit + 'data after preprocessing' figures for the ULB dataset.
Output: results/data_audit.csv, figures/data_after_preprocessing.png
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
tr = pd.DataFrame(Xtr_s, columns=X.columns)

audit = {
    "rows": len(df), "columns": df.shape[1], "fraud": int(y.sum()), "fraud_rate": y.mean(),
    "missing_values": int(df.isna().sum().sum()), "duplicate_rows": int(df.duplicated().sum()),
    "duplicate_fraud_rows": int(df[df.duplicated()]["Class"].sum()),
    "hours_covered": df["Time"].max() / 3600,
    "train_rows": len(ytr), "train_fraud": int(ytr.sum()),
    "test_rows": len(yte), "test_fraud": int(yte.sum()),
    "train_feature_mean_after_scaling": float(tr.values.mean()),
    "train_feature_std_after_scaling": float(tr.values.std()),
    "amount_median": df["Amount"].median(), "amount_max": df["Amount"].max(),
    "fraud_amount_median": df.loc[df.Class == 1, "Amount"].median(),
}
pd.Series(audit).to_csv(fb.RESULTS_DIR / "data_audit.csv", header=["value"])
print(pd.Series(audit))

# ---- figure: 3 panels (amount, hour of day, most separating standardized features)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
legit, fraud = df[df.Class == 0], df[df.Class == 1]

bins = np.linspace(0, np.log1p(df.Amount.max()), 50)
ax[0].hist(np.log1p(legit.Amount), bins=bins, density=True, color=ps.BLUE, alpha=0.75, label="Legitimate")
ax[0].hist(np.log1p(fraud.Amount), bins=bins, density=True, color=ps.PINK, alpha=0.75, label="Fraud")
ax[0].set_title(r"Amount: fraud median \$9 vs \$22")
ax[0].set_xlabel("log(1 + amount)"); ax[0].set_ylabel("density"); ax[0].legend()

hb = np.arange(25)
ax[1].hist((legit.Time / 3600) % 24, bins=hb, density=True, color=ps.BLUE, alpha=0.75, label="Legitimate")
ax[1].hist((fraud.Time / 3600) % 24, bins=hb, density=True, color=ps.PINK, alpha=0.75, label="Fraud")
ax[1].set_title("Hour of day: fraud peaks at night")
ax[1].set_xlabel("hour (from Time)"); ax[1].legend()

trc = tr.copy(); trc["Class"] = ytr
sep = (trc.groupby("Class").mean().diff().iloc[-1].drop(["Time", "Amount"]).abs()
       .sort_values(ascending=False))
top = sep.index[:3].tolist()
pos = np.arange(len(top))
data_l = [trc.loc[trc.Class == 0, f] for f in top]
data_f = [trc.loc[trc.Class == 1, f] for f in top]
b1 = ax[2].boxplot(data_l, positions=pos - 0.18, widths=0.3, patch_artist=True, showfliers=False)
b2 = ax[2].boxplot(data_f, positions=pos + 0.18, widths=0.3, patch_artist=True, showfliers=False)
for b, c in [(b1, ps.BLUE), (b2, ps.PINK)]:
    for p in b["boxes"]:
        p.set_facecolor(c); p.set_alpha(0.8); p.set_edgecolor(c)
    for k in ("whiskers", "caps", "medians"):
        for l in b[k]:
            l.set_color(ps.TEXT if k == "medians" else c)
ax[2].set_xticks(pos); ax[2].set_xticklabels(top)
ax[2].set_title("Top separating features (z)")
ax[2].set_ylabel("z-score (train statistics)")
lo = min(min(w.get_ydata().min() for w in b2["whiskers"]), -12)
hi = max(w.get_ydata().max() for w in b2["whiskers"])
ax[2].set_ylim(lo - 6, hi + 2)
ax[2].legend([b1["boxes"][0], b2["boxes"][0]], ["Legitimate", "Fraud"], loc="lower center", ncol=2)
fig.tight_layout()
fig.savefig(fb.FIG_DIR / "data_after_preprocessing.png")
print("top separating features:", sep.head(5).round(3).to_dict())
