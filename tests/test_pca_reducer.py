"""Unit tests for PCAReducer.  Owner: Member D"""
import matplotlib
matplotlib.use("Agg")                     # draw without opening windows
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.sparse as sp

from src.features import PCAReducer


@pytest.fixture
def X():
    return sp.random(40, 12, density=0.4, format="csr", random_state=0)


def test_output_shapes_and_fit_time(X):
    pca = PCAReducer(n_components=4)
    assert pca.fit_transform(X[:30]).shape == (30, 4)
    assert pca.transform(X[30:]).shape == (10, 4)
    assert pca.fit_time_ > 0


def test_accepts_dense_input(X):
    assert PCAReducer(n_components=3).fit_transform(X.toarray()).shape == (40, 3)


def test_scaler_is_fitted_on_train_only(X):
    pca = PCAReducer(n_components=4)
    pca.fit_transform(X[:30])
    assert np.allclose(pca.scaler.mean_, X[:30].toarray().mean(axis=0))
    mean, components = pca.scaler.mean_.copy(), pca.pca.components_.copy()
    pca.transform(X[30:])                                   # must not refit anything
    assert np.array_equal(pca.scaler.mean_, mean)
    assert np.array_equal(pca.pca.components_, components)


def test_training_scores_are_centred(X):
    Z = PCAReducer(n_components=4).fit_transform(X)
    assert np.allclose(Z.mean(axis=0), 0, atol=1e-10)


def test_cumulative_variance_is_non_decreasing_and_at_most_one(X):
    pca = PCAReducer(n_components=6)
    pca.fit_transform(X)
    cumulative = pca.cumulative_variance
    assert len(cumulative) == 6
    assert np.all(np.diff(cumulative) >= 0)
    assert cumulative[-1] <= 1 + 1e-9


def test_all_components_explain_all_variance(X):
    pca = PCAReducer(n_components=12)                       # as many components as features
    pca.fit_transform(X)
    assert pca.cumulative_variance[-1] == pytest.approx(1.0)


def test_same_seed_gives_same_result(X):
    assert np.allclose(PCAReducer(n_components=4).fit_transform(X),
                       PCAReducer(n_components=4).fit_transform(X))


def test_standardizing_makes_sparse_matrix_dense(X):
    pca = PCAReducer(n_components=4)
    pca.fit_transform(X)
    report = pca.density_report(X)
    assert report["nonzero_before"] == pytest.approx(0.4)
    assert report["nonzero_after"] > 0.95                   # centring turns the zeros into -mean/std


def test_top_terms_table_is_ranked_by_absolute_weight(X):
    pca = PCAReducer(n_components=4)
    pca.fit_transform(X)
    table = pca.top_terms_per_component([f"term{i}" for i in range(12)], n_components=2, n_terms=5)
    assert table.shape == (5, 4)
    assert np.all(np.diff(table["weight 1"].abs()) <= 0)


def test_plot_variance_vs_svd_draws_two_curves(X):
    pca = PCAReducer(n_components=4)
    pca.fit_transform(X)
    fig = pca.plot_variance_vs_svd(np.cumsum([0.3, 0.2, 0.1, 0.05]))
    assert len(fig.axes[0].get_lines()) == 2
    plt.close(fig)


def test_use_before_fit_raises(X):
    with pytest.raises(RuntimeError):
        PCAReducer().transform(X)
    with pytest.raises(RuntimeError):
        PCAReducer().cumulative_variance


def test_term_scaling_table(X):
    pca = PCAReducer(n_components=4)
    pca.fit_transform(X)
    names = [f"term{i}" for i in range(12)]
    table = pca.term_scaling_table(X, names, ["term0", "term5"])
    assert list(table.index) == ["term0", "term5"]
    assert table.loc["term0", "messages using it"] == X[:, 0].nnz
    assert (table["value if absent"] < 0).all()             # zeros become negative after centring


def test_component_concentration_detects_single_message_component():
    Z = np.zeros((50, 2))
    Z[:, 0] = np.random.default_rng(0).normal(size=50)       # spread over many messages
    Z[3, 1] = 10                                             # one message only
    share = PCAReducer.component_concentration(Z, n_components=2, top_docs=1)
    assert share["component 2"] == pytest.approx(1 - 1 / 50, abs=1e-9)  # centred: one big value
    assert share["component 1"] < 0.3


def test_top_messages_picks_the_extreme_message():
    Z = np.zeros((6, 1))
    Z[4, 0] = 5.0
    out = PCAReducer.top_messages(Z, list("abcdef"), [0, 0, 0, 0, 1, 0], n_components=1, n_messages=2)
    assert out.loc[(1, 1), "text"] == "e" and out.loc[(1, 1), "label"] == "spam"
    assert len(out) == 2
