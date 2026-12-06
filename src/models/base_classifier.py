"""Abstract base class every model inherits from.

Gives all three pipelines the same fit / predict interface and records
training time for the final comparison table.

Owner: Member B (agree the interface with C and D before they start).
"""
import time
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
        """Fit the model and store the elapsed time in ``training_time_`` (seconds). Returns self."""
        self.model = self.build_model()              # fresh, unfitted estimator on every fit
        start = time.perf_counter()
        self.model.fit(X_train, y_train)             # time only the training, nothing else
        self.training_time_ = time.perf_counter() - start
        return self

    def predict(self, X):
        """Predict labels (0 = ham, 1 = spam) for X."""
        if self.model is None:
            raise RuntimeError(f"{self.name}: call fit() before predict()")
        return self.model.predict(X)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"
