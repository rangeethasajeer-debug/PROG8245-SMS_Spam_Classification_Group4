"""Abstract base class every model inherits from.

Gives all three pipelines the same fit / predict interface and records
training time for the final comparison table.

Owner: Member B (agree the interface with C and D before they start).
"""
from abc import ABC, abstractmethod


class BaseClassifier(ABC):
    """Common interface: fit(), predict(), training_time_."""

    def __init__(self, name: str):
        self.name = name                 # e.g. "TF-IDF + Naive Bayes"
        self.model = None
        self.training_time_: float | None = None

    @abstractmethod
    def build_model(self):
        """Return an unfitted sklearn estimator."""

    def fit(self, X_train, y_train):
        """Fit the model and store the elapsed time in ``training_time_``."""
        # TODO (Member B): build the model, time model.fit with time.perf_counter()
        raise NotImplementedError

    def predict(self, X):
        # TODO (Member B)
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
