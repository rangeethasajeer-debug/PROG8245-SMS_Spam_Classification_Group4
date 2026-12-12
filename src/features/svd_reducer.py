"""Truncated SVD (Latent Semantic Analysis) on the sparse TF-IDF matrix.

Owner: Member C  ·  Plan: Member C steps 1 to 4
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

from src import config
from src.plot_style import HAM_COLOR, NEUTRAL_COLOR, PALETTE, savefig


class SVDReducer:
    """Reduces TF-IDF features to ``n_components`` latent concepts.

    The input stays sparse: TruncatedSVD does not centre the matrix.
    ``fit_time_`` holds the seconds spent in ``fit_transform``, so the cost of the
    reduction can be added to the classifier's training time.
    """

    def __init__(self, n_components: int = config.N_COMPONENTS,
                 random_state: int = config.RANDOM_STATE):
        self.n_components = n_components
        self.random_state = random_state
        self.svd: TruncatedSVD | None = None
        self.fit_time_: float | None = None

    # ------------------------------------------------------------ fit / transform
    def fit_transform(self, X_train) -> np.ndarray:
        """Fit on the training matrix only and return reduced features."""
        self.svd = TruncatedSVD(n_components=self.n_components, random_state=self.random_state)
        start = time.perf_counter()
        X_reduced = self.svd.fit_transform(X_train)
        self.fit_time_ = time.perf_counter() - start
        return X_reduced

    def transform(self, X) -> np.ndarray:
        """Project ``X`` onto the components learned from the training set."""
        return self._fitted().transform(X)

    def _fitted(self) -> TruncatedSVD:
        if self.svd is None:
            raise RuntimeError("SVDReducer: call fit_transform() first")
        return self.svd

    # ------------------------------------------------------------ explained variance
    @property
    def cumulative_variance(self) -> np.ndarray:
        """Cumulative explained variance ratio (handed to Member D for the overlay chart)."""
        return np.cumsum(self._fitted().explained_variance_ratio_)

    def plot_explained_variance(self, save_as: str | None = None):
        """Individual and cumulative explained variance."""
        individual = self._fitted().explained_variance_ratio_ * 100
        cumulative = self.cumulative_variance * 100
        x = np.arange(1, len(individual) + 1)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].bar(x, individual, color=NEUTRAL_COLOR, width=0.8)
        axes[0].set(title="Variance explained by each component", xlabel="component",
                    ylabel="% of variance")
        axes[1].plot(x, cumulative, color=HAM_COLOR, lw=2)
        axes[1].scatter([x[-1]], [cumulative[-1]], color=HAM_COLOR, zorder=3)
        axes[1].annotate(f"{cumulative[-1]:.1f}% with {x[-1]} components", (x[-1], cumulative[-1]),
                         xytext=(-8, 6), textcoords="offset points", ha="right", va="bottom")
        axes[1].set(title="Cumulative explained variance", xlabel="number of components",
                    ylabel="% of variance", ylim=(0, cumulative[-1] * 1.15))
        plt.tight_layout()
        savefig(save_as, fig)
        return fig

    # ------------------------------------------------------------ latent topics
    def top_terms_per_component(self, feature_names, n_components: int = 3,
                                n_terms: int = 10) -> pd.DataFrame:
        """Highest-loading terms for the first few components (latent topics).

        Terms are ranked by absolute weight and keep their sign: opposite signs inside
        one component mean the two groups of words pull in opposite directions.
        """
        components = self._fitted().components_[:n_components]
        feature_names = np.asarray(feature_names)
        columns = {}
        for i, weights in enumerate(components, start=1):
            top = np.argsort(-np.abs(weights))[:n_terms]
            columns[f"component {i}"] = feature_names[top]
            columns[f"weight {i}"] = weights[top].round(3)
        return pd.DataFrame(columns, index=pd.RangeIndex(1, len(top) + 1, name="rank"))

    def plot_2d(self, X_reduced, y, save_as: str | None = None):
        """Scatter of the first two components coloured by class."""
        y = np.asarray(y)
        fig, ax = plt.subplots(figsize=(7.5, 5))
        for label, name in enumerate(config.CLASS_NAMES):
            points = X_reduced[y == label]
            ax.scatter(points[:, 0], points[:, 1], s=14, alpha=0.6, color=PALETTE[name], label=name,
                       edgecolors="none")
        ax.set(title="Training messages on the first two SVD components",
               xlabel="component 1", ylabel="component 2")
        ax.legend(title="class")
        savefig(save_as, fig)
        return fig
