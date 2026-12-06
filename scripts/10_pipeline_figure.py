"""Figure: plain-language overview of the evaluation pipeline (used in the paper).
Output: figures/pipeline.png
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

import fraudbench as fb
import plotstyle as ps

ps.apply()
plt.rcParams["font.family"] = "Liberation Sans"
steps = [
    ("1. Data", "fraud labels\nremoved", ps.BLUE),
    ("2. Learn", "6 detectors\nlearn normal", ps.BLUE),
    ("3. Score", "score each\ntransaction", ps.TEAL),
    ("4. Rank", "sort by\nsuspicion", ps.TEAL),
    ("5. Review", "check the\ntop 0.1\u20131%", ps.AMBER),
    ("6. Evaluate", "count fraud\ncaught", ps.PINK),
]
W = 7.0
fig, ax = plt.subplots(figsize=(W, 1.05))
ax.set_xlim(0, W); ax.set_ylim(0, 1.05); ax.axis("off")
gap = 0.16
w = (W - 0.04 - 5 * gap) / 6
h, y = 0.95, 0.05
for i, (head, body, c) in enumerate(steps):
    x = 0.02 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.07",
                                fc="#F7F9FC", ec=c, lw=1.4))
    ax.text(x + w / 2, y + h - 0.22, head, ha="center", va="center", fontsize=9, fontweight="bold", color=c)
    ax.text(x + w / 2, y + 0.33, body, ha="center", va="center", fontsize=7.5, color=ps.TEXT, linespacing=1.25)
    if i < len(steps) - 1:
        ax.add_patch(FancyArrowPatch((x + w + 0.015, y + h / 2), (x + w + gap - 0.015, y + h / 2),
                                     arrowstyle="-|>", mutation_scale=9, color=ps.MUTED, lw=1.2))
fig.savefig(fb.FIG_DIR / "pipeline.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
print("saved")
