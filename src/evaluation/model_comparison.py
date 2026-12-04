"""Final comparison of the three pipelines.

Owner: Member D  ·  Plan: Member D steps 6 and 7
"""
import pandas as pd

from src import config


# Plots: use savefig(save_as) from src.plot_style so figures land in outputs/figures/.


class ModelComparison:
    """Collects metrics rows from ModelEvaluator.evaluate() and compares models."""

    def __init__(self):
        self.rows: list[dict] = []
        self.confusion_matrices: dict = {}

    def add(self, metrics_row: dict, cm=None, features: str = "", algorithm: str = "") -> None:
        """Register one model's results."""
        # TODO (Member D)
        raise NotImplementedError

    def table(self) -> pd.DataFrame:
        """Model, Features, Algorithm, Accuracy, Precision, Recall, F1, Training time."""
        # TODO (Member D)
        raise NotImplementedError

    def plot_confusion_matrices(self, evaluator, save_as: str | None = None):
        """All three confusion matrices side by side (plt.subplots(1, 3))."""
        # TODO (Member D): call evaluator.plot_cm(cm, title, ax=axes[i])
        raise NotImplementedError

    def save(self, path=config.RESULTS_DIR / "metrics_comparison.csv") -> None:
        # TODO (Member D)
        raise NotImplementedError
