# PROG8245 – SMS Spam Classification

Text classification of 2,000 SMS messages (spam vs ham, SMS Spam Collection from UCI) comparing three pipelines on the same TF-IDF features:

1. TF-IDF → Multinomial Naive Bayes (baseline)
2. TF-IDF → TruncatedSVD (LSA, 100 components) → Logistic Regression
3. TF-IDF → StandardScaler → PCA (100 components) → Logistic Regression

## Group members
- Rangeetha 9081357
- Nnamdi 9085175
- Carlos 9118309
- Davisen 8899632

## Project structure

```
PROG8245-SMS_Spam_Classification/
├── data/
│   └── raw/SMSSpamCollection     original UCI file (never edited)
├── documentation/
│   ├── Project_Plan.docx         team plan with file ownership
│   └── presentation/             slide deck
├── outputs/
│   ├── artifacts/                Part 1 handoff: TF-IDF matrices, labels, vectorizer, train/test CSVs
│   ├── figures/                  PNGs saved by the notebook (used in slides)
│   └── results/                  metrics_comparison.csv (Part 5)
├── src/
│   ├── config.py                 shared settings: paths, seed, split, stopwords, TF-IDF, n_components
│   ├── plot_style.py             project colours, apply_style(), savefig()
│   ├── data_processing/
│   │   ├── data_loader.py        DataLoader          (Member A, done)
│   │   ├── data_explorer.py      DataExplorer        (Member A, done)
│   │   ├── text_preprocessor.py  TextPreprocessor    (Member A, done)
│   │   └── artifact_store.py     ArtifactStore       (Member A, done)
│   ├── features/
│   │   ├── tfidf_extractor.py    TfidfFeatureExtractor (Member A, done)
│   │   ├── svd_reducer.py        SVDReducer            (Member C, done)
│   │   └── pca_reducer.py        PCAReducer            (Member D, done)
│   ├── models/
│   │   ├── base_classifier.py    BaseClassifier (abstract)     (Member B, done)
│   │   ├── naive_bayes_classifier.py          NaiveBayesClassifier         (Member B, done)
│   │   └── logistic_regression_classifier.py  LogisticRegressionClassifier (Member C, reused by D, done)
│   └── evaluation/
│       ├── model_evaluator.py    ModelEvaluator: evaluate(), plot_cm()     (Member B, done)
│       └── model_comparison.py   ModelComparison: final table + 1x3 figure (Member D, done)
├── tests/                        pytest unit tests, one file per class
├── SMS-Spam Classification.ipynb the shared notebook: imports from src/, holds markdown and plots
├── requirements.txt              pinned packages (exported from uv.lock)
├── pyproject.toml / uv.lock      the same dependencies for uv users
└── .gitignore
```

## Setup

Requires **Python 3.14** (the pinned package versions need it).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest
```

With uv instead: `uv sync`, then `uv run pytest`.

Then open the notebook and use **Kernel → Restart & Run All**. It runs top to bottom in under a minute and rewrites everything in `outputs/`. The metrics are identical on every run; training times vary by machine.

Open `SMS-Spam Classification.ipynb` from the project root. If `data/raw/SMSSpamCollection` is missing, `DataLoader` downloads it.

## Using the classes in the notebook

```python
%load_ext autoreload
%autoreload 2

from src import config
from src.plot_style import apply_style, savefig, HAM_COLOR, SPAM_COLOR, CM_CMAP
from src.data_processing import ArtifactStore
from src.features import SVDReducer, PCAReducer
from src.models import NaiveBayesClassifier, LogisticRegressionClassifier
from src.evaluation import ModelEvaluator, ModelComparison

data = ArtifactStore().load()    # data.X_train, data.X_test, data.y_train, data.y_test, data.feature_names, data.test_df ...
```

`autoreload` picks up edits to `src/` without restarting the kernel.

## Team conventions

- Logic lives in `src/` classes; the notebook only calls them and holds markdown, plots and discussion.
- Every shared value comes from `src/config.py`. Do not hard-code `random_state`, `test_size` or `n_components`.
- Models load Part 1's output with `ArtifactStore().load()`; never re-split the data or refit the vectorizer.
- Fit transformers (SVD, scaler, PCA) on the training set only.
- Plot methods take `save_as="nn_name"` and save through `plot_style.savefig()` to `outputs/figures/`.
- One branch per member (`feature/member-b-naive-bayes`, …); only edit the files you own, open a pull request to `main`.
- Run `pytest` before pushing.
