"""Shared evaluation helpers: every model is scored and plotted the same way.

Owner: Member B  ·  Plan: Member B steps 1, 3 to 6
Hands off: evaluate() and plot_cm(), used by Members C and D.
Inputs: data = ArtifactStore().load()  ->  data.X_train, data.y_test, data.test_df (for misclassified texts).

Metrics row keys returned by evaluate() (Member D's table reads these):
    Model, Accuracy, Precision, Recall, F1, Training time (s)
Precision, Recall and F1 are for the spam class (label 1), not averaged over classes.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn import metrics

from src import config
from src.plot_style import CM_CMAP, savefig

LABELS = [0, 1]   # ham, spam: fixed order so every confusion matrix is 2x2 with the same layout
POSITIVE = config.LABEL_MAP["spam"]


class ModelEvaluator:
    """Computes metrics and draws consistent confusion-matrix heatmaps."""

    def __init__(self, class_names=config.CLASS_NAMES):
        self.class_names = class_names

    def evaluate(self, y_true, y_pred, name: str, training_time: float | None = None) -> dict:
        """Return one metrics row: Model, Accuracy, Precision, Recall, F1, Training time (s).

        ``zero_division=0`` keeps a model that never predicts spam from raising warnings.
        """
        kw = dict(pos_label=POSITIVE, zero_division=0)
        return {
            "Model": name,
            "Accuracy": metrics.accuracy_score(y_true, y_pred),
            "Precision": metrics.precision_score(y_true, y_pred, **kw),
            "Recall": metrics.recall_score(y_true, y_pred, **kw),
            "F1": metrics.f1_score(y_true, y_pred, **kw),
            "Training time (s)": training_time,
        }

    def confusion_matrix(self, y_true, y_pred) -> np.ndarray:
        """2x2 matrix, rows = true label, columns = predicted: [[TN, FP], [FN, TP]]."""
        return metrics.confusion_matrix(y_true, y_pred, labels=LABELS)

    def plot_cm(self, cm, title: str, ax=None, save_as: str | None = None):
        """Seaborn heatmap (cmap=CM_CMAP), counts in cells, axes 'True Label' / 'Predicted Label'.

        Accepts ``ax`` so Member D can draw all three on one plt.subplots(1, 3) figure.
        Returns the axes.
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(4.5, 4))
        else:
            fig = ax.figure
        sns.heatmap(cm, annot=True, fmt="d", cmap=CM_CMAP, cbar=False, square=True,
                    linewidths=1, linecolor="white", annot_kws={"size": 14},
                    xticklabels=self.class_names, yticklabels=self.class_names, ax=ax)
        ax.set(xlabel="Predicted Label", ylabel="True Label", title=title)
        ax.tick_params(axis="y", rotation=0)
        ax.grid(False)                               # apply_style() turns the grid on; not wanted here
        savefig(save_as, fig)
        return ax

    def report(self, y_true, y_pred) -> str:
        """sklearn classification_report as text."""
        return metrics.classification_report(y_true, y_pred, labels=LABELS, target_names=self.class_names,
                                             digits=3, zero_division=0)

    def cm_breakdown(self, cm) -> dict:
        """TP, TN, FP, FN counts from a 2x2 confusion matrix."""
        tn, fp, fn, tp = np.asarray(cm).ravel()
        return {"TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)}

    def misclassified(self, texts, y_true, y_pred, n: int = 5) -> pd.DataFrame:
        """Return up to ``n`` misclassified messages for discussion.

        Columns: text, true, predicted, error ("FN (spam missed)" / "FP (ham flagged)").
        """
        texts, y_true, y_pred = np.asarray(texts), np.asarray(y_true), np.asarray(y_pred)
        wrong = y_true != y_pred
        out = pd.DataFrame({
            "text": texts[wrong],
            "true": [self.class_names[i] for i in y_true[wrong]],
            "predicted": [self.class_names[i] for i in y_pred[wrong]],
        })
        out["error"] = np.where(y_true[wrong] == POSITIVE, "FN (spam missed)", "FP (ham flagged)")
        return out.head(n).reset_index(drop=True)
