"""Unit tests for ModelComparison.  Owner: Member D"""
import matplotlib
matplotlib.use("Agg")                     # draw without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from src.evaluation import ModelComparison, ModelEvaluator

Y_TRUE = np.array([0, 0, 0, 0, 1, 1, 1])
PREDS = {"A": np.array([0, 0, 0, 0, 1, 1, 1]),     # perfect
         "B": np.array([0, 0, 0, 1, 1, 0, 0]),     # TN=3 FP=1 FN=2 TP=1
         "C": np.array([0, 0, 0, 0, 1, 1, 0])}     # one spam missed


@pytest.fixture
def comparison():
    ev, comp = ModelEvaluator(), ModelComparison()
    for i, (name, pred) in enumerate(PREDS.items()):
        comp.add(ev.evaluate(Y_TRUE, pred, name, training_time=0.1 * (i + 1)),
                 cm=ev.confusion_matrix(Y_TRUE, pred), features=f"feat {name}", algorithm=f"algo {name}")
    return comp


def test_table_columns_and_order(comparison):
    t = comparison.table()
    assert list(t.columns) == ["Model", "Features", "Algorithm", "Accuracy", "Precision",
                               "Recall", "F1", "Training time (s)"]
    assert list(t["Model"]) == ["A", "B", "C"]
    assert t.loc[1, "Features"] == "feat B" and t.loc[1, "Algorithm"] == "algo B"
    assert t.loc[1, "Recall"] == pytest.approx(1 / 3)


def test_adding_same_model_replaces_row(comparison):
    ev = ModelEvaluator()
    comparison.add(ev.evaluate(Y_TRUE, PREDS["A"], "B"), cm=ev.confusion_matrix(Y_TRUE, PREDS["A"]))
    t = comparison.table()
    assert len(t) == 3 and len(comparison.confusion_matrices) == 3
    assert t.set_index("Model").loc["B", "Accuracy"] == 1.0


def test_best_model(comparison):
    assert comparison.best("F1") == "A"


def test_empty_table_raises():
    with pytest.raises(ValueError):
        ModelComparison().table()


def test_plot_confusion_matrices_one_panel_per_model(comparison):
    fig = comparison.plot_confusion_matrices(ModelEvaluator())
    assert len(fig.axes) == 3
    assert [ax.get_title() for ax in fig.axes] == ["A", "B", "C"]
    plt.close(fig)


def test_plot_metrics(comparison):
    fig = comparison.plot_metrics()
    assert len(fig.axes[0].containers) == 3                 # one bar group per model
    plt.close(fig)


def test_save_round_trips(comparison, tmp_path):
    path = comparison.save(tmp_path / "sub" / "metrics.csv")
    loaded = pd.read_csv(path)
    pd.testing.assert_frame_equal(loaded, comparison.table(), check_dtype=False)
