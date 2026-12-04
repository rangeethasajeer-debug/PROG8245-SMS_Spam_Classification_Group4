"""Saves and reloads the Part 1 handoff, so every model uses identical inputs.

Members B, C and D call ``ArtifactStore().load()`` instead of re-splitting the data
or refitting the vectorizer.

Owner: Member A  ·  Notebook: Part 1, section 10
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp

from src import config


@dataclass
class HandoffData:
    """Everything Part 1 hands to the modelling steps."""
    X_train: sp.csr_matrix
    X_test: sp.csr_matrix
    y_train: np.ndarray
    y_test: np.ndarray
    vectorizer: object
    train_df: pd.DataFrame          # text, clean_text, label, y for each row, in matrix order
    test_df: pd.DataFrame
    metadata: dict = field(default_factory=dict)

    @property
    def feature_names(self) -> np.ndarray:
        return self.vectorizer.get_feature_names_out()


class ArtifactStore:
    """Reads and writes the handoff files in ``outputs/artifacts/``."""

    FILES = {"X_train": "X_train_tfidf.npz", "X_test": "X_test_tfidf.npz",
             "y_train": "y_train.npy", "y_test": "y_test.npy",
             "vectorizer": "tfidf_vectorizer.joblib", "train_df": "train.csv",
             "test_df": "test.csv", "metadata": "metadata.json"}

    def __init__(self, directory: Path = config.ARTIFACTS_DIR):
        self.directory = Path(directory)

    def _path(self, key: str) -> Path:
        return self.directory / self.FILES[key]

    def save(self, X_train, X_test, y_train, y_test, vectorizer, df: pd.DataFrame,
             idx_train, idx_test, metadata: dict) -> pd.DataFrame:
        """Write every handoff file and return a table of file sizes.

        ``df`` is the sampled DataFrame; ``idx_train``/``idx_test`` are its row labels in matrix order.
        """
        self.directory.mkdir(parents=True, exist_ok=True)
        sp.save_npz(self._path("X_train"), X_train.tocsr())
        sp.save_npz(self._path("X_test"), X_test.tocsr())
        np.save(self._path("y_train"), y_train)
        np.save(self._path("y_test"), y_test)
        joblib.dump(vectorizer, self._path("vectorizer"))
        for key, idx, y in [("train_df", idx_train, y_train), ("test_df", idx_test, y_test)]:
            out = df.loc[idx, [config.TEXT_COL, config.CLEAN_TEXT_COL, config.LABEL_COL]].copy()
            out[config.TARGET_COL] = y
            out.to_csv(self._path(key), index_label="sample_id")
        self._path("metadata").write_text(json.dumps(metadata, indent=2))
        return self.file_sizes()

    def file_sizes(self) -> pd.DataFrame:
        files = sorted(p for p in self.directory.iterdir() if p.name in self.FILES.values())
        return pd.DataFrame({"file": [p.name for p in files],
                             "size_kb": [round(p.stat().st_size / 1024, 1) for p in files]})

    def load(self) -> HandoffData:
        """Reload the handoff. Raises FileNotFoundError if Part 1 has not been run yet."""
        missing = [n for n in self.FILES.values() if not (self.directory / n).exists()]
        if missing:
            raise FileNotFoundError(f"Missing artifacts in {self.directory}: {missing}. Run Part 1 first.")
        return HandoffData(
            X_train=sp.load_npz(self._path("X_train")),
            X_test=sp.load_npz(self._path("X_test")),
            y_train=np.load(self._path("y_train")),
            y_test=np.load(self._path("y_test")),
            vectorizer=joblib.load(self._path("vectorizer")),
            train_df=pd.read_csv(self._path("train_df")),
            test_df=pd.read_csv(self._path("test_df")),
            metadata=json.loads(self._path("metadata").read_text()),
        )
