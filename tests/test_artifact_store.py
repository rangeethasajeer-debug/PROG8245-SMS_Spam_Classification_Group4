"""Unit tests for ArtifactStore.  Owner: Member A"""
import numpy as np
import pandas as pd
import pytest

from src.data_processing import ArtifactStore
from src.features import TfidfFeatureExtractor


def test_save_load_round_trip(tmp_path):
    df = pd.DataFrame({"text": ["Free prize", "ok home", "free call", "see you"],
                       "clean_text": ["free prize", "ok home", "free call", "see you"],
                       "label": ["spam", "ham", "spam", "ham"]})
    ex = TfidfFeatureExtractor(min_df=1)
    X_tr = ex.fit_transform(df.clean_text[:3]); X_te = ex.transform(df.clean_text[3:])
    y_tr, y_te = np.array([1, 0, 1]), np.array([0])
    store = ArtifactStore(tmp_path)
    store.save(X_tr, X_te, y_tr, y_te, ex.vectorizer, df, np.array([0, 1, 2]), np.array([3]), {"k": 1})
    data = store.load()
    assert (data.X_train != X_tr).nnz == 0 and np.array_equal(data.y_test, y_te)
    assert list(data.test_df["y"]) == [0] and data.metadata == {"k": 1}


def test_load_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ArtifactStore(tmp_path).load()
