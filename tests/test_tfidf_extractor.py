"""Unit tests for TfidfFeatureExtractor.  Owner: Member A"""
import numpy as np

from src.features import TfidfFeatureExtractor

TRAIN = ["free prize call now", "free entry call phonetoken", "ok see you at home",
         "ok going home now", "claim free prize now", "see you soon ok"]
Y = np.array([1, 1, 0, 0, 1, 0])


def test_fit_on_train_only_and_shapes():
    ex = TfidfFeatureExtractor()
    X_train = ex.fit_transform(TRAIN)
    X_test = ex.transform(["brand new words only"])
    assert X_train.shape[1] == X_test.shape[1] == len(ex.feature_names)
    assert X_test.nnz == 0                        # unseen words are ignored, vocabulary is not refit


def test_rows_are_l2_normalised():
    X = TfidfFeatureExtractor().fit_transform(TRAIN)
    norms = np.sqrt(np.asarray(X.multiply(X).sum(axis=1)).ravel())
    assert np.allclose(norms[norms > 0], 1.0)


def test_term_stats_points_free_to_spam():
    ex = TfidfFeatureExtractor()
    X = ex.fit_transform(TRAIN)
    stats = ex.term_stats(X, Y)
    assert stats.loc["free", "spam_minus_ham"] > 0
    assert stats.loc["ok", "spam_minus_ham"] < 0
    assert 0 <= ex.sparsity(X) < 1
