"""Shared evaluation helpers: every model is scored and plotted the same way.

Owner: Member B  ·  Plan: Member B steps 1, 3 to 6
Hands off: evaluate() and plot_cm(), used by Members C and D.
Inputs: data = ArtifactStore().load()  ->  data.X_train, data.y_test, data.test_df (for misclassified texts).
"""
from src import config
from src.plot_style import CM_CMAP, savefig


class ModelEvaluator:
    """Computes metrics and draws consistent confusion-matrix heatmaps."""

    def __init__(self, class_names=config.CLASS_NAMES):
        self.class_names = class_names

    def evaluate(self, y_true, y_pred, name: str, training_time: float | None = None) -> dict:
        """Return one metrics row: Model, Accuracy, Precision, Recall, F1, training time."""
        # TODO (Member B)
        raise NotImplementedError

    def confusion_matrix(self, y_true, y_pred):
        # TODO (Member B): sklearn.metrics.confusion_matrix
        raise NotImplementedError

    def plot_cm(self, cm, title: str, ax=None, save_as: str | None = None):
        """Seaborn heatmap (cmap=CM_CMAP), counts in cells, axes 'True Label' / 'Predicted Label'.

        Accepts ``ax`` so Member D can draw all three on one plt.subplots(1, 3) figure.
        """
        # TODO (Member B)
        raise NotImplementedError

    def report(self, y_true, y_pred) -> str:
        """sklearn classification_report as text."""
        # TODO (Member B)
        raise NotImplementedError

    def cm_breakdown(self, cm) -> dict:
        """TP, TN, FP, FN counts from a 2x2 confusion matrix."""
        # TODO (Member B)
        raise NotImplementedError

    def misclassified(self, texts, y_true, y_pred, n: int = 5):
        """Return up to ``n`` misclassified messages for discussion."""
        # TODO (Member B)
        raise NotImplementedError
