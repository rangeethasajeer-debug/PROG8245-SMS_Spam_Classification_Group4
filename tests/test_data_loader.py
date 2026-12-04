"""Unit tests for DataLoader.  Owner: Member A"""
import pandas as pd

from src import config
from src.data_processing import DataLoader


def _toy(n_ham=60, n_spam=20):
    return pd.DataFrame({"label": ["ham"] * n_ham + ["spam"] * n_spam,
                         "text": [f"ham message {i}" for i in range(n_ham)] + [f"spam offer {i}" for i in range(n_spam)]})


def test_remove_duplicates_strips_and_counts():
    df = pd.concat([_toy(), pd.DataFrame({"label": ["spam"], "text": ["  spam offer 0 "]})], ignore_index=True)
    loader = DataLoader()
    out = loader.remove_duplicates(df)
    assert len(out) == 80 and loader.dedup_stats["n_duplicates"] == 1


def test_sample_and_split_are_stratified_and_reproducible():
    loader = DataLoader(sample_size=40)
    s1, s2 = loader.stratified_sample(_toy()), loader.stratified_sample(_toy())
    assert s1.equals(s2) and s1["y"].sum() == 10
    s1[config.CLEAN_TEXT_COL] = s1["text"]
    X_tr, X_te, y_tr, y_te, i_tr, i_te = loader.split(s1)
    assert len(y_te) == 10 and y_te.sum() in (2, 3)
