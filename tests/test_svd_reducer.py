"""Unit tests for SVDReducer.  Owner: Member C"""
import numpy as np
import pytest
import scipy.sparse as sp

from src.features import SVDReducer


@pytest.fixture
def X():
    return sp.random(40, 12, density=0.4, format="csr", random_state=0)


def test_output_shapes_and_fit_time(X):
    svd = SVDReducer(n_components=4)
    assert svd.fit_transform(X[:30]).shape == (30, 4)
    assert svd.transform(X[30:]).shape == (10, 4)
    assert svd.fit_time_ > 0


def test_transform_does_not_refit(X):
    svd = SVDReducer(n_components=4)
    svd.fit_transform(X[:30])
    components = svd.svd.components_.copy()
    svd.transform(X[30:])
    assert np.array_equal(svd.svd.components_, components)


def test_cumulative_variance_is_non_decreasing_and_at_most_one(X):
    svd = SVDReducer(n_components=6)
    svd.fit_transform(X)
    cumulative = svd.cumulative_variance
    assert len(cumulative) == 6
    assert np.all(np.diff(cumulative) >= 0)
    assert cumulative[-1] <= 1 + 1e-9


def test_same_seed_gives_same_result(X):
    first = SVDReducer(n_components=4).fit_transform(X)
    second = SVDReducer(n_components=4).fit_transform(X)
    assert np.allclose(first, second)


def test_top_terms_table_is_ranked_by_absolute_weight(X):
    svd = SVDReducer(n_components=4)
    svd.fit_transform(X)
    names = [f"term{i}" for i in range(X.shape[1])]
    table = svd.top_terms_per_component(names, n_components=2, n_terms=5)
    assert table.shape == (5, 4)
    assert np.all(np.diff(table["weight 1"].abs()) <= 0)


def test_use_before_fit_raises(X):
    with pytest.raises(RuntimeError):
        SVDReducer().transform(X)
