"""Logistic Regression used on both the SVD and the PCA features.

Owner: Member C (written for SVD)  ·  Reused by Member D for PCA
Plan: Member C step 6, Member D step 5
"""
from sklearn.linear_model import LogisticRegression

from src import config
from .base_classifier import BaseClassifier


class LogisticRegressionClassifier(BaseClassifier):
    """Logistic Regression on dense, reduced features.

    ``class_weight=None`` is the setting used in the main comparison;
    ``"balanced"`` gives the rarer spam class more weight during training.
    """

    def __init__(self, name: str, max_iter: int = config.LOGREG_MAX_ITER,
                 random_state: int = config.RANDOM_STATE,
                 class_weight: str | dict | None = None):
        super().__init__(name)           # "SVD + Logistic Regression" / "PCA + Logistic Regression"
        self.max_iter = max_iter
        self.random_state = random_state
        self.class_weight = class_weight

    def build_model(self):
        return LogisticRegression(max_iter=self.max_iter, random_state=self.random_state,
                                  class_weight=self.class_weight)
