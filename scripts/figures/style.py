"""One look for every figure of the paper.  A method has the same colour everywhere."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
COLOR = {"raw": "#257de0", "balanced": "#f47230", "full": "#00b894"}          # validated all-pairs; at most three per plot
NAME = {"raw": "Raw ranking (PSS-style)", "balanced": "Balanced ranking (ours)", "full": "All 28 directions"}
MARK = {"raw": "o", "balanced": "s", "full": "D"}                            # identity does not rest on colour alone
CHANNEL = {"gripper": "#6a4ce2", "arm": "#008a17"}                            # action channels, never methods
COLUMN, PAGE = 3.25, 6.75                                                    # ICML column and page width in inches

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 7, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5,
    "xtick.major.size": 2, "ytick.major.size": 2, "lines.linewidth": 1.5, "lines.markersize": 4.5, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
