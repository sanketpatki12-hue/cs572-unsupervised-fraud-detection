"""Figure: PR-AUC of every detector on each of the 10 splits (dots) with the mean (bar).
Shows which detectors are reliable and which swing from split to split.
Output: figures/per_split_pr_auc.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import fraudbench as fb
import plotstyle as ps

ps.apply()
raw = pd.read_csv(fb.RESULTS_DIR / "repeated_splits_raw.csv")
order = ["K-Means", "PCA recon.", "Isolation Forest", "LOF", "HBOS", "ECOD"]
fig, ax = plt.subplots(figsize=(8.6, 5.0))
rng = np.random.default_rng(0)
for i, m in enumerate(order):
    v = raw.loc[raw.model == m, "AP"].values
    c = ps.MODEL_COLORS[m]
    ax.hlines(v.mean(), i - 0.32, i + 0.32, color=c, lw=4, zorder=3)
    ax.vlines(i, v.min(), v.max(), color=c, lw=1.5, alpha=0.6, zorder=2)
    ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=46, color=c, edgecolor="white", lw=0.8, zorder=4)
    ax.text(i, v.max() + 0.012, f"σ={v.std(ddof=1):.3f}", ha="center", fontsize=11, color=ps.MUTED)
ax.axvspan(-0.5, 1.5, color="#F3F6FA", zorder=0)
ax.text(0.5, 0.345, "basic baselines", ha="center", fontsize=12, color=ps.MUTED, style="italic")
ax.text(3.5, 0.345, "outlier detectors", ha="center", fontsize=12, color=ps.MUTED, style="italic")
ax.set_xticks(range(len(order)))
ax.set_xticklabels([o.replace("Isolation Forest", "Isol. Forest") for o in order])
ax.set_ylim(0, 0.37); ax.set_xlim(-0.5, len(order) - 0.5)
ax.set_ylabel("PR-AUC on each test split")
ax.set_title("PR-AUC across 10 splits (dots) and mean (bar)")
fig.tight_layout()
fig.savefig(fb.FIG_DIR / "per_split_pr_auc.png")
print("saved")
