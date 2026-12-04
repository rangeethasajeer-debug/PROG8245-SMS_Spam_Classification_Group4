"""Logistic Regression used on both the SVD and the PCA features.

Owner: Member C (written for SVD)  ·  Reused by Member D for PCA
Plan: Member C step 6, Member D step 5
"""
from src import config
from .base_classifier import BaseClassifier


class LogisticRegressionClassifier(BaseClassifier):

    def __init__(self, name: str, max_iter: int = config.LOGREG_MAX_ITER,
                 random_state: int = config.RANDOM_STATE):
        super().__init__(name)           # "SVD + Logistic Regression" / "PCA + Logistic Regression"
        self.max_iter = max_iter
        self.random_state = random_state

    def build_model(self):
        # TODO (Member C): return LogisticRegression(max_iter=..., random_state=...)
        raise NotImplementedError
