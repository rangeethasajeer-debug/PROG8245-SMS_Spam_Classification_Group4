"""Shared project settings.

Every class and the notebook import values from here, so all three pipelines
use identical settings and the comparison stays fair. Change a value here,
never inline in the notebook.

Owner: Member A (changes agreed by the team).
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "SMSSpamCollection"      # UCI file: label<TAB>text
KAGGLE_DATA_PATH = DATA_DIR / "raw" / "spam.csv"            # optional Kaggle copy (v1, v2, Latin-1)
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"                       # PNGs for the slides
ARTIFACTS_DIR = OUTPUTS_DIR / "artifacts"                   # Part 1 handoff: TF-IDF matrices, labels, vectorizer
RESULTS_DIR = OUTPUTS_DIR / "results"                       # metrics tables

# ---------------------------------------------------------------- dataset
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
MIRROR_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
SAMPLE_SIZE = 2000              # brief: "~2,000 documents"
TEXT_COL = "text"
CLEAN_TEXT_COL = "clean_text"
LABEL_COL = "label"             # "ham" / "spam"
TARGET_COL = "y"                # 0 = ham, 1 = spam (positive class)
CLASS_NAMES = ["ham", "spam"]   # index = numeric label
LABEL_MAP = {"ham": 0, "spam": 1}

# ---------------------------------------------------------------- split
TEST_SIZE = 0.25                # 75 % train / 25 % test
RANDOM_STATE = 42               # every random step uses this

# ---------------------------------------------------------------- text cleaning / stopwords
# scikit-learn's English stopword list MINUS strong SMS-spam cues, PLUS contraction fragments.
KEEP_WORDS = {"call", "now", "please", "get", "find"}
EXTRA_STOP_WORDS = {"ll", "ve", "re"}

# ---------------------------------------------------------------- TF-IDF
# stop_words is added by TfidfFeatureExtractor (built from the two sets above).
TFIDF_PARAMS = {
    "max_features": 3000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.95,
    "sublinear_tf": True,
    "norm": "l2",
    "token_pattern": r"(?u)\b[a-z][a-z]+\b",
}

# ---------------------------------------------------------------- reduction
N_COMPONENTS = 100              # same for SVD and PCA

# ---------------------------------------------------------------- models
LOGREG_MAX_ITER = 1000
