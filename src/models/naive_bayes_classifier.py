"""Multinomial Naive Bayes baseline on TF-IDF features.

Owner: Member B  ·  Plan: Member B step 2
"""
from sklearn.naive_bayes import MultinomialNB

from .base_classifier import BaseClassifier


class NaiveBayesClassifier(BaseClassifier):
    """MultinomialNB works on non-negative term weights, so it takes the TF-IDF matrix directly.

    ``alpha`` is Laplace smoothing: a word never seen in one class during training
    gets a small probability instead of zero, so it cannot veto the whole message.
    """

    def __init__(self, name: str = "TF-IDF + Naive Bayes", alpha: float = 1.0):
        super().__init__(name)
        self.alpha = alpha

    def build_model(self):
        return MultinomialNB(alpha=self.alpha)
