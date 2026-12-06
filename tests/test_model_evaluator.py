"""Unit tests for ModelEvaluator, BaseClassifier and NaiveBayesClassifier.  Owner: Member B"""
import matplotlib
matplotlib.use("Agg")                     # draw without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.evaluation import ModelEvaluator
from src.models import NaiveBayesClassifier

# Deliberately lopsided so swapping FP/FN or TP/TN fails: TN=3, FP=1, FN=2, TP=1
Y_TRUE = np.array([0, 0, 0, 0, 1, 1, 1])
Y_PRED = np.array([0, 0, 0, 1, 1, 0, 0])


def test_confusion_matrix_layout():
    assert ModelEvaluator().confusion_matrix(Y_TRUE, Y_PRED).tolist() == [[3, 1], [2, 1]]


def test_cm_breakdown():
    ev = ModelEvaluator()
    assert ev.cm_breakdown(ev.confusion_matrix(Y_TRUE, Y_PRED)) == {"TP": 1, "TN": 3, "FP": 1, "FN": 2}


def test_evaluate_scores_spam_class():
    row = ModelEvaluator().evaluate(Y_TRUE, Y_PRED, "toy", training_time=0.5)
    assert list(row) == ["Model", "Accuracy", "Precision", "Recall", "F1", "Training time (s)"]
    assert row["Model"] == "toy" and row["Training time (s)"] == 0.5
    assert row["Accuracy"] == pytest.approx(4 / 7)
    assert row["Precision"] == pytest.approx(1 / 2)   # TP / (TP + FP)
    assert row["Recall"] == pytest.approx(1 / 3)      # TP / (TP + FN)
    assert row["F1"] == pytest.approx(2 / 5)          # 2PR / (P + R)


def test_all_ham_predictions_still_give_2x2_and_no_crash():
    ev = ModelEvaluator()
    y_pred = np.zeros_like(Y_TRUE)
    assert ev.confusion_matrix(Y_TRUE, y_pred).shape == (2, 2)
    assert ev.evaluate(Y_TRUE, y_pred, "all ham")["Precision"] == 0


def test_report_names_both_classes():
    text = ModelEvaluator().report(Y_TRUE, Y_PRED)
    assert "ham" in text and "spam" in text


def test_misclassified_returns_only_wrong_rows():
    texts = list("abcdefg")
    out = ModelEvaluator().misclassified(texts, Y_TRUE, Y_PRED)
    assert list(out["text"]) == ["d", "f", "g"]
    assert list(out["error"]) == ["FP (ham flagged)", "FN (spam missed)", "FN (spam missed)"]


def test_misclassified_respects_n():
    assert len(ModelEvaluator().misclassified(list("abcdefg"), Y_TRUE, Y_PRED, n=2)) == 2


def test_plot_cm_draws_on_given_axes():
    fig, ax = plt.subplots()
    ev = ModelEvaluator()
    returned = ev.plot_cm(ev.confusion_matrix(Y_TRUE, Y_PRED), "toy", ax=ax)
    assert returned is ax
    assert ax.get_xlabel() == "Predicted Label" and ax.get_ylabel() == "True Label"
    assert ax.get_title() == "toy"
    plt.close(fig)


def test_naive_bayes_fit_predict_and_timing():
    X = np.array([[3, 0], [2, 0], [0, 3], [0, 2]])     # word 1 = ham-ish, word 2 = spam-ish
    y = np.array([0, 0, 1, 1])
    clf = NaiveBayesClassifier().fit(X, y)
    assert list(clf.predict(X)) == [0, 0, 1, 1]
    assert clf.training_time_ is not None and clf.training_time_ >= 0


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        NaiveBayesClassifier().predict(np.array([[1, 0]]))
