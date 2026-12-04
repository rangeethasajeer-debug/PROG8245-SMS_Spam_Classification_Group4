"""Multinomial Naive Bayes baseline on TF-IDF features.

Owner: Member B  ·  Plan: Member B step 2
"""
from .base_classifier import BaseClassifier


class NaiveBayesClassifier(BaseClassifier):

    def __init__(self, name: str = "TF-IDF + Naive Bayes", alpha: float = 1.0):
        super().__init__(name)
        self.alpha = alpha

    def build_model(self):
        # TODO (Member B): return MultinomialNB(alpha=self.alpha)
        raise NotImplementedError
