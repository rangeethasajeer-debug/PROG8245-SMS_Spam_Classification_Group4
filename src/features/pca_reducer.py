"""Standardize + PCA on the dense TF-IDF matrix.

Owner: Member D  ·  Plan: Member D steps 1 to 3
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src import config
from src.plot_style import HAM_COLOR, SPAM_COLOR, savefig


def _to_dense(X) -> np.ndarray:
    """PCA and StandardScaler(with_mean=True) need a dense array."""
    return X.toarray() if sp.issparse(X) else np.asarray(X)


class PCAReducer:
    """Densifies, standardizes (fit on train only) and applies PCA.

    ``fit_time_`` holds the seconds spent in ``fit_transform`` (densify + scaler + PCA),
    so the cost of the reduction can be added to the classifier's training time,
    the same way ``SVDReducer.fit_time_`` is for the SVD pipeline.
    """

    def __init__(self, n_components: int = config.N_COMPONENTS,
                 random_state: int = config.RANDOM_STATE):
        self.n_components = n_components
        self.random_state = random_state
        self.scaler: StandardScaler | None = None
        self.pca: PCA | None = None
        self.fit_time_: float | None = None

    # ------------------------------------------------------------ fit / transform
    def fit_transform(self, X_train) -> np.ndarray:
        """X_train.toarray() -> scaler.fit_transform -> pca.fit_transform."""
        self.scaler = StandardScaler()            # centre each term to mean 0, scale to std 1
        self.pca = PCA(n_components=self.n_components, random_state=self.random_state)
        start = time.perf_counter()
        X_scaled = self.scaler.fit_transform(_to_dense(X_train))
        X_reduced = self.pca.fit_transform(X_scaled)
        self.fit_time_ = time.perf_counter() - start
        return X_reduced

    def transform(self, X) -> np.ndarray:
        """Scale with the TRAINING mean/std, then project onto the training components."""
        self._check_fitted()
        return self.pca.transform(self.scaler.transform(_to_dense(X)))

    def _check_fitted(self) -> None:
        if self.pca is None or self.scaler is None:
            raise RuntimeError("PCAReducer: call fit_transform() first")

    # ------------------------------------------------------------ explained variance
    @property
    def cumulative_variance(self) -> np.ndarray:
        """Cumulative explained variance ratio of the standardized training matrix."""
        self._check_fitted()
        return np.cumsum(self.pca.explained_variance_ratio_)

    def plot_variance_vs_svd(self, svd_cumulative_variance, save_as: str | None = None):
        """PCA and SVD cumulative variance curves on one chart."""
        curves = {"TruncatedSVD (raw TF-IDF)": (np.asarray(svd_cumulative_variance) * 100, HAM_COLOR),
                  "PCA (standardized TF-IDF)": (self.cumulative_variance * 100, SPAM_COLOR)}
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ends = [v[-1] for v, _ in curves.values()]
        up = ends[0] >= ends[1]                     # put the higher curve's label above the lower one's
        for (label, (values, color)), dy in zip(curves.items(), [7 if up else -7, -7 if up else 7]):
            x = np.arange(1, len(values) + 1)
            ax.plot(x, values, color=color, lw=2, label=label)
            ax.scatter([x[-1]], [values[-1]], color=color, zorder=3)
            ax.annotate(f"{values[-1]:.1f}%", (x[-1], values[-1]), xytext=(8, dy),
                        textcoords="offset points", ha="left", va="center", color=color,
                        fontweight="bold")
        n = len(self.cumulative_variance)
        ax.set(title="Cumulative explained variance: PCA vs SVD", xlabel="number of components",
               ylabel="% of variance", ylim=(0, max(ends) * 1.15), xlim=(0, n * 1.12))
        ax.legend(loc="upper left")
        savefig(save_as, fig)
        return fig

    # ------------------------------------------------------------ interpretation
    def top_terms_per_component(self, feature_names, n_components: int = 3,
                                n_terms: int = 10) -> pd.DataFrame:
        """Highest-loading terms for the first few PCA components (same layout as SVDReducer's)."""
        self._check_fitted()
        feature_names = np.asarray(feature_names)
        columns = {}
        for i, weights in enumerate(self.pca.components_[:n_components], start=1):
            top = np.argsort(-np.abs(weights))[:n_terms]
            columns[f"component {i}"] = feature_names[top]
            columns[f"weight {i}"] = weights[top].round(3)
        return pd.DataFrame(columns, index=pd.RangeIndex(1, n_terms + 1, name="rank"))

    def density_report(self, X_train) -> dict:
        """How standardizing changes the matrix: share of non-zero entries and memory, before and after.

        Uses the fitted scaler, so call after ``fit_transform``.
        """
        self._check_fitted()
        X_scaled = self.scaler.transform(_to_dense(X_train))
        n_cells = X_scaled.size
        nnz_before = X_train.nnz if sp.issparse(X_train) else int(np.count_nonzero(X_train))
        sparse_mb = ((X_train.data.nbytes + X_train.indices.nbytes + X_train.indptr.nbytes) / 1e6
                     if sp.issparse(X_train) else np.asarray(X_train).nbytes / 1e6)
        return {
            "nonzero_before": nnz_before / n_cells,
            "nonzero_after": np.count_nonzero(X_scaled) / n_cells,
            "sparse_mb": sparse_mb,
            "dense_mb": X_scaled.nbytes / 1e6,
            "max_abs_value": float(np.abs(X_scaled).max()),
        }

    def term_scaling_table(self, X_train, feature_names, terms) -> pd.DataFrame:
        """For a few terms: how many training messages use them, and what standardizing does.

        "value if absent" is what every zero becomes; "typical value if present" is the
        median standardized value over the messages that do use the term.
        """
        self._check_fitted()
        index = {t: i for i, t in enumerate(np.asarray(feature_names))}
        X = sp.csc_matrix(X_train)
        rows = []
        for term in terms:
            j = index[term]
            present = X[:, j].data
            mean, std = self.scaler.mean_[j], self.scaler.scale_[j]
            rows.append({"term": term, "messages using it": len(present),
                         "value if absent": (0 - mean) / std,
                         "typical value if present": (np.median(present) - mean) / std})
        return pd.DataFrame(rows).set_index("term")

    @staticmethod
    def component_concentration(X_reduced, n_components: int = 5, top_docs: int = 5) -> pd.Series:
        """Share of each component's variance that comes from its ``top_docs`` most extreme messages.

        Close to 1 means the component describes a handful of messages, not a theme
        shared across the corpus. Works for any reduced matrix (SVD or PCA scores).
        """
        X = np.asarray(X_reduced)[:, :n_components]
        sq = (X - X.mean(axis=0)) ** 2
        top = np.sort(sq, axis=0)[::-1][:top_docs].sum(axis=0)
        return pd.Series(top / sq.sum(axis=0), index=[f"component {i}" for i in range(1, X.shape[1] + 1)])

    @staticmethod
    def top_messages(X_reduced, texts, labels, n_components: int = 3, n_messages: int = 3) -> pd.DataFrame:
        """The training messages that sit furthest out on each of the first few components."""
        X = np.asarray(X_reduced)[:, :n_components]
        texts, labels = np.asarray(texts), np.asarray(labels)
        rows = []
        for c in range(X.shape[1]):
            for rank, i in enumerate(np.argsort(-np.abs(X[:, c] - X[:, c].mean()))[:n_messages], start=1):
                rows.append({"component": c + 1, "rank": rank, "label": config.CLASS_NAMES[labels[i]],
                             "text": texts[i]})
        return pd.DataFrame(rows).set_index(["component", "rank"])
