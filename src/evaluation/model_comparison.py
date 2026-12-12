"""Final comparison of the three pipelines.

Owner: Member D  ·  Plan: Member D steps 6 and 7
Inputs: the metrics rows from ModelEvaluator.evaluate() and the confusion matrices
from ModelEvaluator.confusion_matrix(), one per model.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.plot_style import savefig

COLUMNS = ["Model", "Features", "Algorithm", "Accuracy", "Precision", "Recall", "F1", "Training time (s)"]
METRICS = ["Accuracy", "Precision", "Recall", "F1"]


class ModelComparison:
    """Collects metrics rows from ModelEvaluator.evaluate() and compares models."""

    def __init__(self):
        self.rows: list[dict] = []
        self.confusion_matrices: dict = {}

    def add(self, metrics_row: dict, cm=None, features: str = "", algorithm: str = "") -> None:
        """Register one model's results.

        Adding a model with the same name again replaces it, so re-running a notebook
        cell does not duplicate rows.
        """
        name = metrics_row["Model"]
        row = {**metrics_row, "Features": features, "Algorithm": algorithm}
        self.rows = [r for r in self.rows if r["Model"] != name] + [row]
        if cm is not None:
            self.confusion_matrices[name] = np.asarray(cm)

    def table(self) -> pd.DataFrame:
        """Model, Features, Algorithm, Accuracy, Precision, Recall, F1, Training time (s)."""
        if not self.rows:
            raise ValueError("ModelComparison: add() at least one model first")
        return pd.DataFrame(self.rows).reindex(columns=COLUMNS)

    def best(self, metric: str = "F1") -> str:
        """Name of the model with the highest value of ``metric``."""
        t = self.table()
        return t.loc[t[metric].idxmax(), "Model"]

    def plot_confusion_matrices(self, evaluator, save_as: str | None = None):
        """All confusion matrices side by side (plt.subplots(1, 3) for the three models)."""
        if not self.confusion_matrices:
            raise ValueError("ModelComparison: no confusion matrices added")
        n = len(self.confusion_matrices)
        fig, axes = plt.subplots(1, n, figsize=(4.5 * n, 4.2))
        axes = np.atleast_1d(axes)
        for ax, (name, cm) in zip(axes, self.confusion_matrices.items()):
            evaluator.plot_cm(cm, name, ax=ax)
        fig.suptitle("Confusion matrices on the same 500 test messages", fontweight="bold", y=1.02)
        plt.tight_layout()
        savefig(save_as, fig)
        return fig

    def plot_metrics(self, save_as: str | None = None):
        """Grouped bars of accuracy and spam precision / recall / F1 for every model."""
        t = self.table().set_index("Model")[METRICS]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        t.T.plot.bar(ax=ax, rot=0, width=0.8, color=plt.cm.Blues(np.linspace(0.4, 0.9, len(t))))
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
        ax.set(title="Accuracy and spam-class precision, recall, F1", ylabel="score",
               ylim=(max(0.0, t.values.min() - 0.1), 1.03))
        ax.legend(title=None, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(t), frameon=False)
        savefig(save_as, fig)
        return fig

    def save(self, path=config.RESULTS_DIR / "metrics_comparison.csv") -> Path:
        """Write the comparison table to CSV and return the path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.table().to_csv(path, index=False)
        return path
