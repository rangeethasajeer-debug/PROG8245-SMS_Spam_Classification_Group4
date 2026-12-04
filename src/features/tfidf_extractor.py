"""TF-IDF feature extraction, plus the analysis and plots of the TF-IDF matrix.

Owner: Member A  ·  Plan: Member A steps 5 to 7  ·  Notebook: Part 1, sections 8 and 9
Hands off: X_train_tfidf, X_test_tfidf and the fitted vectorizer (via ArtifactStore).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.data_processing.text_preprocessor import get_stop_words
from src.plot_style import CM_CMAP, HAM_COLOR, NEUTRAL_COLOR, SPAM_COLOR, savefig


class TfidfFeatureExtractor:
    """Wraps sklearn's TfidfVectorizer. Fit on the training text only, then transform the test text."""

    def __init__(self, **overrides):
        self.params = {**config.TFIDF_PARAMS, "stop_words": get_stop_words(), **overrides}
        self.vectorizer = TfidfVectorizer(**self.params)
        self.term_stats_: pd.DataFrame | None = None

    # ------------------------------------------------------------ fit / transform
    def fit_transform(self, train_texts) -> sp.csr_matrix:
        """Learn vocabulary + IDF from the TRAINING text and return the sparse train matrix."""
        return self.vectorizer.fit_transform(train_texts)

    def transform(self, texts) -> sp.csr_matrix:
        """Re-use the fitted vocabulary and IDF on new text (the test set): no leakage."""
        return self.vectorizer.transform(texts)

    @property
    def feature_names(self) -> np.ndarray:
        return self.vectorizer.get_feature_names_out()

    @property
    def idf(self) -> pd.Series:
        """IDF per term, sorted ascending (most common first)."""
        return pd.Series(self.vectorizer.idf_, index=self.feature_names).sort_values()

    def vocabulary_breakdown(self) -> dict:
        names = self.feature_names
        n_bi = sum(" " in f for f in names)
        return {"total": len(names), "unigrams": len(names) - n_bi, "bigrams": n_bi}

    # ------------------------------------------------------------ vocabulary size
    def vocabulary_comparison(self, train_texts) -> pd.DataFrame:
        """Vocabulary size under alternative settings, to justify min_df and max_features."""
        variants = [
            ("All uni+bigrams (min_df=1)", {"max_features": None, "min_df": 1}),
            ("Uni+bigrams, min_df=2", {"max_features": None}),
            ("Unigrams only, min_df=2", {"max_features": None, "ngram_range": (1, 1)}),
        ]
        sizes = [len(TfidfVectorizer(**{**self.params, **o}).fit(train_texts).vocabulary_) for _, o in variants]
        final = f"Final: min_df={self.params['min_df']}, max_features={self.params['max_features']}"
        return pd.DataFrame({"setting": [v[0] for v in variants] + [final],
                             "vocabulary size": sizes + [len(self.feature_names)]})

    @staticmethod
    def plot_vocab_coverage(vocab_table: pd.DataFrame, save_as: str | None = None):
        fig, ax = plt.subplots(figsize=(9, 3.6))
        ax.axvspan(500, 5000, color=HAM_COLOR, alpha=0.08, label="brief's 500-5,000 range")
        colors = [NEUTRAL_COLOR] * (len(vocab_table) - 1) + [HAM_COLOR]
        ax.barh(vocab_table["setting"][::-1], vocab_table["vocabulary size"][::-1], color=colors[::-1])
        for i, v in enumerate(vocab_table["vocabulary size"][::-1]):
            ax.text(v + 150, i, f"{v:,}", va="center")
        ax.set_xlabel("number of features"); ax.legend(loc="lower right")
        ax.set_title("min_df=2 cuts ~13k mostly one-off terms down to a compact vocabulary")
        ax.grid(axis="y", visible=False); ax.set_xlim(0, vocab_table["vocabulary size"].max() * 1.12)
        savefig(save_as)
        return fig

    # ------------------------------------------------------------ one document / IDF
    def document_terms(self, X, i: int) -> pd.DataFrame:
        """Non-zero terms of row ``i`` and their weights, highest first."""
        row = X[i]
        return (pd.DataFrame({"term": self.feature_names[row.indices], "tf-idf": row.data.round(3)})
                .sort_values("tf-idf", ascending=False).reset_index(drop=True))

    def plot_idf(self, n: int = 12, save_as: str | None = None):
        idf_s = self.idf
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.3, 1, 1]})
        axes[0].hist(self.vectorizer.idf_, bins=40, color=HAM_COLOR, edgecolor="white")
        axes[0].set_title("Distribution of IDF values"); axes[0].set_xlabel("IDF"); axes[0].set_ylabel("number of terms")
        low, high = idf_s.head(n), idf_s.tail(n)
        axes[1].barh(low.index[::-1], low.values[::-1], color=NEUTRAL_COLOR)
        axes[1].set_title("Lowest IDF (most common)"); axes[1].set_xlabel("IDF")
        axes[2].barh(high.index[::-1], high.values[::-1], color=HAM_COLOR)
        axes[2].set_title(f"Highest IDF (rarest, min_df={self.params['min_df']})"); axes[2].set_xlabel("IDF")
        plt.tight_layout()
        savefig(save_as)
        return fig

    # ------------------------------------------------------------ sparsity
    @staticmethod
    def sparsity(X) -> float:
        """Fraction of entries that are zero."""
        return 1 - X.nnz / (X.shape[0] * X.shape[1])

    def sparsity_report(self, X_train, X_test, y_train) -> dict:
        nnz = np.diff(X_train.indptr)
        return {
            "train_sparsity": self.sparsity(X_train),
            "test_sparsity": self.sparsity(X_test),
            "nnz_mean": nnz.mean(), "nnz_median": np.median(nnz), "nnz_max": nnz.max(),
            "sparse_mb": (X_train.data.nbytes + X_train.indices.nbytes + X_train.indptr.nbytes) / 1e6,
            "dense_mb": X_train.shape[0] * X_train.shape[1] * 8 / 1e6,
            "empty_train_rows": int((nnz == 0).sum()),
            "empty_test_rows": int((np.diff(X_test.indptr) == 0).sum()),
            "nnz_by_class": pd.Series(nnz).groupby(y_train).mean()
                              .rename(dict(enumerate(config.CLASS_NAMES))).round(1).to_dict(),
        }

    def plot_sparsity_pattern(self, X, y, save_as: str | None = None):
        """plt.spy of the whole matrix: ham rows first, terms sorted by frequency."""
        row_order = np.argsort(y, kind="stable")
        col_order = np.argsort(-np.asarray((X > 0).sum(axis=0)).ravel())
        X_sorted = X[row_order][:, col_order]
        n_ham = (y == 0).sum()
        fig, ax = plt.subplots(figsize=(11, 6))
        ax.spy(X_sorted, markersize=0.6, color="#191919", aspect="auto")
        ax.axhline(n_ham, color=SPAM_COLOR, lw=2)
        ax.grid(False)
        for ypos, txt, col in [(n_ham / 2, "ham", HAM_COLOR), (n_ham + (len(y) - n_ham) / 2, "spam", SPAM_COLOR)]:
            ax.text(X_sorted.shape[1] * 0.98, ypos, txt, ha="right", va="center", color=col, fontsize=13,
                    fontweight="bold", bbox=dict(facecolor="white", edgecolor=col, boxstyle="round,pad=0.3"))
        ax.tick_params(top=False, labeltop=False, bottom=True, labelbottom=True)
        ax.set_xlabel("terms (most frequent → least frequent)"); ax.set_ylabel("training messages")
        ax.set_title(f"TF-IDF matrix: {X.shape[0]:,} × {X.shape[1]:,}, {self.sparsity(X):.1%} zeros")
        ax.xaxis.set_label_position("bottom")
        savefig(save_as)
        return fig

    # ------------------------------------------------------------ terms per class
    def term_stats(self, X, y) -> pd.DataFrame:
        """Mean TF-IDF per class for every term, and spam_minus_ham. Cached in ``term_stats_``."""
        mean_ham = np.asarray(X[y == 0].mean(axis=0)).ravel()
        mean_spam = np.asarray(X[y == 1].mean(axis=0)).ravel()
        stats = pd.DataFrame({"mean_tfidf_ham": mean_ham, "mean_tfidf_spam": mean_spam}, index=self.feature_names)
        stats["spam_minus_ham"] = stats.mean_tfidf_spam - stats.mean_tfidf_ham
        self.term_stats_ = stats
        return stats

    def _stats(self) -> pd.DataFrame:
        if self.term_stats_ is None:
            raise RuntimeError("Call term_stats(X_train, y_train) first.")
        return self.term_stats_

    def top_terms_per_class(self, n: int = 20) -> dict[str, pd.Series]:
        stats = self._stats()
        return {lab: stats[f"mean_tfidf_{lab}"].nlargest(n) for lab in config.CLASS_NAMES}

    def plot_top_terms_per_class(self, n: int = 20, save_as: str | None = None):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
        for ax, (lab, top), col in zip(axes, self.top_terms_per_class(n).items(), [HAM_COLOR, SPAM_COLOR]):
            top = top[::-1]
            ax.barh(top.index, top.values, color=col)
            ax.set_title(f"Highest mean TF-IDF in {lab.upper()} (train)"); ax.set_xlabel("mean TF-IDF weight")
        plt.tight_layout()
        savefig(save_as)
        return fig

    def discriminative_terms(self, n: int = 12) -> pd.Series:
        """``n`` terms pointing most to ham and ``n`` most to spam, sorted by spam_minus_ham."""
        diff = self._stats().spam_minus_ham
        return pd.concat([diff.nsmallest(n), diff.nlargest(n)[::-1]]).sort_values()

    def plot_discriminative_terms(self, n: int = 12, save_as: str | None = None):
        disc = self.discriminative_terms(n)
        fig, ax = plt.subplots(figsize=(8, 7))
        ax.barh(disc.index, disc.values, color=[SPAM_COLOR if v > 0 else HAM_COLOR for v in disc.values])
        ax.axvline(0, color="#333", lw=1)
        ax.set_xlabel("mean TF-IDF in spam  −  mean TF-IDF in ham")
        ax.set_title("Most discriminative terms\n(orange = points to spam, blue = points to ham)")
        savefig(save_as)
        return fig

    def plot_heatmap(self, X, y, rng: np.random.Generator, n_docs: int = 15, n_terms: int = 15,
                     save_as: str | None = None):
        """Heatmap of ``n_docs`` random ham + spam messages × the most discriminative terms."""
        sample_ham = rng.choice(np.where(y == 0)[0], n_docs, replace=False)
        sample_spam = rng.choice(np.where(y == 1)[0], n_docs, replace=False)
        rows = np.concatenate([sample_ham, sample_spam])
        diff = self._stats().spam_minus_ham
        terms = pd.concat([diff.nsmallest(n_terms), diff.nlargest(n_terms)]).index
        cols = [self.vectorizer.vocabulary_[t] for t in terms]
        heat = pd.DataFrame(X[rows][:, cols].toarray(), columns=terms,
                            index=[f"ham #{r}" for r in sample_ham] + [f"spam #{r}" for r in sample_spam])
        fig, ax = plt.subplots(figsize=(14, 9))
        sns.heatmap(heat, cmap=CM_CMAP, cbar_kws={"label": "TF-IDF weight"}, ax=ax, linewidths=0.3, linecolor="#eeeeee")
        ax.axhline(n_docs, color=SPAM_COLOR, lw=3); ax.axvline(n_terms, color=SPAM_COLOR, lw=3)
        ax.set_xlabel("← terms pointing to ham          |          terms pointing to spam →")
        ax.set_ylabel(f"{n_docs} ham messages (top), {n_docs} spam messages (bottom)")
        ax.set_title("TF-IDF matrix structure: spam rows light up the spam vocabulary")
        plt.xticks(rotation=60, ha="right")
        savefig(save_as)
        return fig
