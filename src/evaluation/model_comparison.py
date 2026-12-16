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
        """Every metric in the comparison table, in two panels.

        Left: grouped bars of accuracy and spam precision / recall / F1 (the y-axis is
        zoomed in, and the panel says so). Right: training time per model on a log
        scale, because the models differ by orders of magnitude.
        """
        t = self.table().set_index("Model")
        scores = t[METRICS]
        colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(t)))
        fig, (ax, ax_time) = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [2.3, 1]})

        scores.T.plot.bar(ax=ax, rot=0, width=0.8, color=colors)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
        y_min = max(0.0, scores.values.min() - 0.1)
        ax.set(title="Accuracy and spam-class precision, recall, F1", ylabel="score", ylim=(y_min, 1.03))
        ax.text(0.0, -0.13, f"Note: the y-axis starts at {y_min:.2f}, not 0, to make the differences visible.",
                transform=ax.transAxes, fontsize=8, style="italic")
        ax.legend(title=None, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=len(t), frameon=False)

        times = t["Training time (s)"].astype(float)
        bars = ax_time.barh(range(len(t)), times.values, color=colors)
        ax_time.set_yticks(range(len(t)), t.index)
        ax_time.invert_yaxis()
        ax_time.set_xscale("log")
        ax_time.bar_label(bars, labels=[f"{v * 1000:,.1f} ms" if v < 1 else f"{v:.2f} s" for v in times],
                          fontsize=8, padding=3)
        ax_time.set_xlim(times.min() / 3, times.max() * 8)
        ax_time.set(title="Training time (log scale)", xlabel="seconds (reduction + classifier fit)")
        plt.tight_layout()
        savefig(save_as, fig)
        return fig

    def save(self, path=config.RESULTS_DIR / "metrics_comparison.csv") -> Path:
        """Write the comparison table to CSV and return the path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.table().to_csv(path, index=False)
        return path
