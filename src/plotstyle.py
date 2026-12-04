"""Light plot style matching the final presentation deck."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "#FFFFFF"
TEXT = "#15223B"
MUTED = "#4A5872"
GRID = "#E3E8F0"
TEAL, BLUE, AMBER, PINK, PURPLE = "#0F9D8A", "#2F6FDB", "#D98E04", "#D6456A", "#7B5CD6"
SLATE, SIENNA, DIM = "#6B7A90", "#A0522D", "#B8C2D1"
MODEL_COLORS = {"K-Means": SLATE, "PCA recon.": SIENNA, "Isolation Forest": BLUE,
                "ECOD": TEAL, "HBOS": AMBER, "LOF": PURPLE, "Ensemble (IF+ECOD+HBOS)": PINK}


def apply():
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "axes.edgecolor": "#C9D2DF", "axes.labelcolor": MUTED, "axes.titlecolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": TEXT,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 15,
        "axes.titleweight": "bold", "axes.labelsize": 13, "legend.frameon": False,
        "legend.fontsize": 12, "figure.dpi": 100, "savefig.dpi": 200,
    })
