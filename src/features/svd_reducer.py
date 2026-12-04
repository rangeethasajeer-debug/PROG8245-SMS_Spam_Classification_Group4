"""Truncated SVD (Latent Semantic Analysis) on the sparse TF-IDF matrix.

Owner: Member C  ·  Plan: Member C steps 1 to 4
"""
from src import config


class SVDReducer:
    """Reduces TF-IDF features to ``n_components`` latent concepts."""

    def __init__(self, n_components: int = config.N_COMPONENTS,
                 random_state: int = config.RANDOM_STATE):
        self.n_components = n_components
        self.random_state = random_state
        self.svd = None  # TODO (Member C): TruncatedSVD(...)

    def fit_transform(self, X_train):
        """Fit on the training matrix only and return reduced features."""
        # TODO (Member C)
        raise NotImplementedError

    def transform(self, X):
        # TODO (Member C)
        raise NotImplementedError

    @property
    def cumulative_variance(self):
        """Cumulative explained variance ratio (handed to Member D for the overlay chart)."""
        # TODO (Member C)
        raise NotImplementedError

    def plot_explained_variance(self, save_as: str | None = None):
        """Individual and cumulative explained variance."""
        # TODO (Member C)
        raise NotImplementedError

    def top_terms_per_component(self, feature_names, n_components: int = 3, n_terms: int = 10):
        """Highest-loading terms for the first few components (latent topics)."""
        # TODO (Member C)
        raise NotImplementedError

    def plot_2d(self, X_reduced, y, save_as: str | None = None):
        """Optional: scatter of the first two components coloured by class."""
        # TODO (Member C)
        raise NotImplementedError
