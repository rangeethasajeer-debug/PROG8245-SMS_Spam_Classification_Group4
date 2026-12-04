"""One look for every chart in the project, so the slides read as one deck.

Owner: Member A. Everyone uses these colours and ``savefig()``.
"""
import matplotlib.pyplot as plt
import seaborn as sns

from src import config

HAM_COLOR = "#257de0"           # blue
SPAM_COLOR = "#f47230"          # orange (colour-blind-safe pair with the blue)
NEUTRAL_COLOR = "#9c9c9c"
PALETTE = {"ham": HAM_COLOR, "spam": SPAM_COLOR}
CM_CMAP = "Blues"               # colormap for confusion matrices and heatmaps


def apply_style() -> None:
    """Set the seaborn theme and matplotlib defaults. Call once at the top of the notebook."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "savefig.bbox": "tight", "savefig.dpi": 150})


def savefig(name: str | None, fig=None) -> None:
    """Save the current (or given) figure as outputs/figures/<name>.png. Does nothing if name is None."""
    if not name:
        return
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    (fig or plt).savefig(config.FIGURES_DIR / f"{name}.png")
