"""Unit tests for LogisticRegressionClassifier.  Owner: Member C"""
import numpy as np
import pytest

from src import config
from src.models import LogisticRegressionClassifier

X = np.array([[0.0, 1.0], [0.1, 0.9], [0.2, 0.8], [0.9, 0.1], [1.0, 0.0]])
y = np.array([0, 0, 0, 1, 1])


def test_fit_predict_and_timing():
    clf = LogisticRegressionClassifier("test").fit(X, y)
    assert set(clf.predict(X)) <= {0, 1}
    assert clf.training_time_ > 0
    assert clf.model.max_iter == config.LOGREG_MAX_ITER


def test_class_weight_defaults_to_none_and_can_be_set():
    assert LogisticRegressionClassifier("a").build_model().class_weight is None
    assert LogisticRegressionClassifier("b", class_weight="balanced").build_model().class_weight == "balanced"


def test_predict_before_fit_raises():
    with pytest.raises(RuntimeError):
        LogisticRegressionClassifier("test").predict(X)
