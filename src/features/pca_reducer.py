"""Standardize + PCA on the dense TF-IDF matrix.

Owner: Member D  ·  Plan: Member D steps 1 to 3
"""
from src import config


class PCAReducer:
    """Densifies, standardizes (fit on train only) and applies PCA."""

    def __init__(self, n_components: int = config.N_COMPONENTS,
                 random_state: int = config.RANDOM_STATE):
        self.n_components = n_components
        self.random_state = random_state
        self.scaler = None  # TODO (Member D): StandardScaler()
        self.pca = None     # TODO (Member D): PCA(...)

    def fit_transform(self, X_train):
        """X_train.toarray() -> scaler.fit_transform -> pca.fit_transform."""
        # TODO (Member D)
        raise NotImplementedError

    def transform(self, X):
        # TODO (Member D)
        raise NotImplementedError

    @property
    def cumulative_variance(self):
        # TODO (Member D)
        raise NotImplementedError

    def plot_variance_vs_svd(self, svd_cumulative_variance, save_as: str | None = None):
        """PCA and SVD cumulative variance curves on one chart."""
        # TODO (Member D)
        raise NotImplementedError
