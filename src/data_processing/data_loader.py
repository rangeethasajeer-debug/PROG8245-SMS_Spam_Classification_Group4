"""Loads the SMS Spam Collection, removes duplicates, samples and splits it.

Owner: Member A  ·  Plan: Member A steps 1 and 4  ·  Notebook: Part 1, sections 2, 3 and 6
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config


class DataLoader:
    """Reads the raw data into a DataFrame with ``label`` and ``text`` columns.

    ``load()`` tries, in order: the local UCI file, a local Kaggle copy, the UCI
    zip download, then a GitHub mirror, and caches a download to ``raw_path``.
    """

    def __init__(self, raw_path: Path = config.RAW_DATA_PATH,
                 kaggle_path: Path = config.KAGGLE_DATA_PATH,
                 sample_size: int = config.SAMPLE_SIZE,
                 test_size: float = config.TEST_SIZE,
                 random_state: int = config.RANDOM_STATE):
        self.raw_path = Path(raw_path)
        self.kaggle_path = Path(kaggle_path)
        self.sample_size = sample_size
        self.test_size = test_size
        self.random_state = random_state
        self.source_used: str | None = None
        self.dedup_stats: dict = {}

    # ------------------------------------------------------------ loading
    @staticmethod
    def _parse_uci(text: str) -> pd.DataFrame:
        rows = [line.split("\t", 1) for line in text.splitlines() if "\t" in line]
        return pd.DataFrame(rows, columns=[config.LABEL_COL, config.TEXT_COL])

    @staticmethod
    def _display_path(path: Path) -> str:
        try:
            return path.relative_to(config.PROJECT_ROOT).as_posix()
        except ValueError:
            return str(path)

    def load(self) -> pd.DataFrame:
        """Return the full raw dataset (5,574 messages) and record where it came from."""
        if self.raw_path.exists():
            self.source_used = f"local file {self._display_path(self.raw_path)}"
            return self._parse_uci(self.raw_path.read_text(encoding="utf-8"))
        if self.kaggle_path.exists():
            df = pd.read_csv(self.kaggle_path, encoding="latin-1")[["v1", "v2"]]
            self.source_used = f"local Kaggle file {self._display_path(self.kaggle_path)}"
            return df.rename(columns={"v1": config.LABEL_COL, "v2": config.TEXT_COL})
        try:
            with urllib.request.urlopen(config.UCI_ZIP_URL, timeout=20) as r:
                with zipfile.ZipFile(io.BytesIO(r.read())) as z:
                    text = z.read("SMSSpamCollection").decode("utf-8")
            self.source_used = "UCI repository download"
        except Exception as e:
            print(f"UCI download failed ({type(e).__name__}); trying the GitHub mirror...")
            with urllib.request.urlopen(config.MIRROR_URL, timeout=20) as r:
                text = r.read().decode("utf-8")
            self.source_used = "GitHub mirror of the UCI file"
        self.raw_path.parent.mkdir(parents=True, exist_ok=True)
        self.raw_path.write_text(text, encoding="utf-8")       # cache it for next time
        return self._parse_uci(text)

    # ------------------------------------------------------------ cleaning and sampling
    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Strip whitespace and keep the first copy of each exact duplicate text.

        Statistics are stored in ``dedup_stats``.
        """
        df = df.copy()
        df[config.TEXT_COL] = df[config.TEXT_COL].str.strip()
        dupes = df.duplicated(subset=config.TEXT_COL)
        self.dedup_stats = {
            "n_before": len(df),
            "n_duplicates": int(dupes.sum()),
            "duplicate_rate": float(dupes.mean()),
            "duplicates_by_label": df[dupes][config.LABEL_COL].value_counts().to_dict(),
            "n_after": int((~dupes).sum()),
        }
        return df[~dupes].reset_index(drop=True)

    def stratified_sample(self, df: pd.DataFrame) -> pd.DataFrame:
        """Stratified sample of ``sample_size`` rows, plus a numeric ``y`` column (spam = 1)."""
        sample, _ = train_test_split(df, train_size=self.sample_size, stratify=df[config.LABEL_COL],
                                     random_state=self.random_state)
        sample = sample.reset_index(drop=True)
        sample[config.TARGET_COL] = (sample[config.LABEL_COL] == "spam").astype(int)
        return sample

    # ------------------------------------------------------------ splitting
    def split(self, df: pd.DataFrame, text_col: str = config.CLEAN_TEXT_COL):
        """75/25 stratified split.

        Returns X_train_text, X_test_text, y_train, y_test, idx_train, idx_test, where the idx
        arrays are row labels of ``df`` (to look up the original message later).
        """
        return train_test_split(df[text_col], df[config.TARGET_COL].values, df.index.values,
                                test_size=self.test_size, stratify=df[config.TARGET_COL],
                                random_state=self.random_state)
