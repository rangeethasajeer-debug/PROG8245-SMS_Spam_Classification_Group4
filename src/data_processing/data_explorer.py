"""Exploratory data analysis: class balance, message length, spam signals, frequent words.

Owner: Member A  ·  Plan: Member A step 2  ·  Notebook: Part 1, sections 4 and 6
"""
import html
import re
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src import config
from src.plot_style import HAM_COLOR, PALETTE, SPAM_COLOR, savefig
from .text_preprocessor import get_stop_words


class DataExplorer:
    """EDA for a DataFrame with ``text`` and ``label`` columns."""

    SIGNAL_LABELS = {"has_url": "Contains a URL", "has_money": "Mentions money / rates",
                     "has_phone": "Contains a 5+ digit number"}

    def __init__(self, df: pd.DataFrame, text_col: str = config.TEXT_COL,
                 label_col: str = config.LABEL_COL):
        self.df = df
        self.text_col = text_col
        self.label_col = label_col
        self.stop_words = set(get_stop_words())

    # ------------------------------------------------------------ class balance
    def class_counts(self) -> pd.Series:
        return self.df[self.label_col].value_counts().reindex(config.CLASS_NAMES)

    def majority_baseline(self) -> float:
        """Accuracy of a model that always predicts the majority class (ham)."""
        counts = self.class_counts()
        return counts.max() / len(self.df)

    def plot_class_balance(self, save_as: str | None = None):
        counts = self.class_counts()
        fig, ax = plt.subplots(figsize=(6, 3.6))
        bars = ax.bar(counts.index, counts.values, color=[PALETTE[c] for c in counts.index], width=0.55)
        for b, v in zip(bars, counts.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 20, f"{v:,}\n({v / len(self.df):.1%})",
                    ha="center", va="bottom")
        ax.set_ylim(0, counts.max() * 1.25)
        ax.set_title(f"Class balance in the {len(self.df):,}-message sample")
        ax.set_ylabel("Number of messages"); ax.set_xlabel("")
        savefig(save_as)
        return fig

    # ------------------------------------------------------------ length and signals
    def add_text_stats(self) -> pd.DataFrame:
        """Add n_chars, n_words, n_digits, n_upper, has_url, has_money, has_phone columns."""
        text = self.df[self.text_col]
        self.df["n_chars"] = text.str.len()
        self.df["n_words"] = text.str.split().str.len()
        self.df["n_digits"] = text.str.count(r"\d")
        self.df["n_upper"] = text.str.count(r"[A-Z]")
        self.df["has_url"] = text.str.contains(r"https?://|www\.|\.com\b", case=False, regex=True)
        self.df["has_money"] = text.str.contains(r"[£$€]|\bp(?:/|\s?per\s?)(?:min|msg|wk)", case=False, regex=True)
        self.df["has_phone"] = text.str.contains(r"\b\d{5,}\b", regex=True)
        return self.df

    def length_summary(self) -> pd.DataFrame:
        """Mean and median of the length statistics per class (call add_text_stats first)."""
        cols = ["n_chars", "n_words", "n_digits", "n_upper"]
        return self.df.groupby(self.label_col)[cols].agg(["mean", "median"]).round(1)

    def plot_length_distributions(self, save_as: str | None = None):
        df, lab_col = self.df, self.label_col
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for ax, col, title, bins in [(axes[0], "n_chars", "Characters per message", np.arange(0, 401, 10)),
                                     (axes[1], "n_words", "Words per message", np.arange(0, 81, 2))]:
            for lab in config.CLASS_NAMES:
                sns.histplot(df.loc[df[lab_col] == lab, col], ax=ax, color=PALETTE[lab], label=lab,
                             stat="density", bins=bins, alpha=0.55, edgecolor="white", linewidth=0.5)
                ax.axvline(df.loc[df[lab_col] == lab, col].median(), color=PALETTE[lab], ls="--", lw=2)
            ax.set_title(title); ax.set_xlabel(title.split(" per")[0].lower()); ax.legend(title="class")
        axes[0].set_xlim(0, 400); axes[1].set_xlim(0, 80)
        fig.suptitle("Spam messages are longer and more uniform in length (dashed line = median)", y=1.03)
        savefig(save_as)
        return fig

    def signal_rates(self) -> pd.DataFrame:
        """% of each class containing a URL, money terms or a long number."""
        signals = (self.df.groupby(self.label_col)[list(self.SIGNAL_LABELS)].mean() * 100).T
        signals.index = list(self.SIGNAL_LABELS.values())
        return signals

    def plot_spam_signals(self, save_as: str | None = None):
        ax = self.signal_rates().plot.barh(color=[HAM_COLOR, SPAM_COLOR], figsize=(8, 3.4), width=0.7)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.0f%%", padding=3)
        ax.set_xlabel("% of messages in class"); ax.set_xlim(0, 100)
        ax.set_title("Numbers, money and links are strong spam signals")
        ax.legend(title="class", loc="lower right")
        savefig(save_as)
        return ax.figure

    # ------------------------------------------------------------ frequent words
    def top_words(self, texts, n: int = 15) -> list[tuple[str, int]]:
        """Most frequent words (raw counts) after removing the project stopwords."""
        tokens = re.findall(r"[a-z]+(?:'[a-z]+)?", html.unescape(" ".join(texts)).lower())
        return Counter(t for t in tokens
                       if len(t) > 1 and "'" not in t and t not in self.stop_words).most_common(n)

    def plot_top_words(self, n: int = 15, save_as: str | None = None):
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax, lab in zip(axes, config.CLASS_NAMES):
            words, freqs = zip(*self.top_words(self.df.loc[self.df[self.label_col] == lab, self.text_col], n))
            ax.barh(words[::-1], freqs[::-1], color=PALETTE[lab])
            ax.set_title(f"Top {n} words in {lab.upper()}"); ax.set_xlabel("count")
        fig.suptitle("Ham is conversational; spam is a sales pitch", y=1.02)
        plt.tight_layout()
        savefig(save_as)
        return fig

    # ------------------------------------------------------------ train/test split
    @staticmethod
    def split_table(y_train, y_test) -> pd.DataFrame:
        """Messages, ham, spam, spam rate and share for train, test and total."""
        y_all = np.concatenate([y_train, y_test])
        n = len(y_all)
        table = pd.DataFrame({
            "set": ["train", "test", "total"],
            "messages": [len(y_train), len(y_test), n],
            "ham": [(y_train == 0).sum(), (y_test == 0).sum(), (y_all == 0).sum()],
            "spam": [(y_train == 1).sum(), (y_test == 1).sum(), (y_all == 1).sum()],
        })
        table["spam rate"] = (table["spam"] / table["messages"]).map("{:.2%}".format)
        table["share"] = (table["messages"] / n).map("{:.0%}".format)
        return table

    @staticmethod
    def plot_split(y_train, y_test, save_as: str | None = None):
        fig, ax = plt.subplots(figsize=(7, 2.6))
        left = np.zeros(2)
        for cls, col in [(0, HAM_COLOR), (1, SPAM_COLOR)]:
            vals = np.array([(y_train == cls).sum(), (y_test == cls).sum()])
            ax.barh(["train (75%)", "test (25%)"], vals, left=left, color=col, label=config.CLASS_NAMES[cls],
                    edgecolor="white", linewidth=2)
            for i, v in enumerate(vals):
                ax.text(left[i] + v / 2, i, f"{v:,}", ha="center", va="center", color="white", fontweight="bold")
            left += vals
        ax.invert_yaxis(); ax.set_xlabel("messages"); ax.legend(loc="lower right")
        ax.set_title("Stratified split keeps the same spam rate in both sets")
        savefig(save_as)
        return fig
