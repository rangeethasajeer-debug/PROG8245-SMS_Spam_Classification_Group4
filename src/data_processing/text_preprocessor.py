"""Spam-aware text cleaning: placeholder tokens for URLs, money, phone numbers and numbers.

Stopwords are NOT removed here; ``TfidfFeatureExtractor`` removes them, so the
cleaned text stays readable. No stemming / lemmatizing (SMS slang handles badly).

Owner: Member A  ·  Plan: Member A step 3  ·  Notebook: Part 1, section 5
"""
import html
import re
from typing import Iterable

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src import config


def get_stop_words() -> list[str]:
    """scikit-learn's English list minus config.KEEP_WORDS, plus config.EXTRA_STOP_WORDS."""
    return sorted((ENGLISH_STOP_WORDS - config.KEEP_WORDS) | config.EXTRA_STOP_WORDS)


class TextPreprocessor:
    """Cleans raw SMS text into a normalized string ready for TF-IDF."""

    URL_RE = re.compile(r"(https?://\S+|www\.\S+|\S+\.(?:com|co\.uk|net|org)\S*)", re.I)
    MONEY_RE = re.compile(r"([£$€]\s?\d+(?:[.,]\d+)?|\d+(?:\.\d+)?\s?p\b|\d+\s?pence)", re.I)
    PHONE_RE = re.compile(r"\b\d{5,}\b")
    NUM_RE = re.compile(r"\b\d+\b")
    PLACEHOLDER_TOKENS = ["urltoken", "moneytoken", "phonetoken", "numtoken"]

    def clean(self, text: str) -> str:
        """Clean one message. Order matters: URLs and money before plain numbers."""
        t = html.unescape(text).lower()
        t = self.URL_RE.sub(" urltoken ", t)
        t = self.MONEY_RE.sub(" moneytoken ", t)
        t = self.PHONE_RE.sub(" phonetoken ", t)
        t = self.NUM_RE.sub(" numtoken ", t)
        t = re.sub(r"[^a-z\s]", " ", t)          # drop punctuation and leftover symbols
        return re.sub(r"\s+", " ", t).strip()

    def transform(self, texts: Iterable[str]) -> pd.Series:
        """Clean every message; keeps the index if ``texts`` is a Series."""
        texts = texts if isinstance(texts, pd.Series) else pd.Series(list(texts))
        return texts.apply(self.clean)

    def token_usage(self, df: pd.DataFrame) -> pd.DataFrame:
        """% of messages in each class that contain each placeholder token (rows = tokens)."""
        clean = df[config.CLEAN_TEXT_COL]
        return pd.DataFrame({
            tok: clean.groupby(df[config.LABEL_COL]).apply(lambda s: s.str.contains(tok).mean() * 100)
            for tok in self.PLACEHOLDER_TOKENS
        }).T.round(1)
