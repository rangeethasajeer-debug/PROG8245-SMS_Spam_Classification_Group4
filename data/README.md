# data/

| Folder | Contents |
|---|---|
| `raw/SMSSpamCollection` | The original UCI SMS Spam Collection (5,574 messages, tab-separated `label<TAB>text`). Never edit it by hand. `DataLoader.load()` downloads it here if it is missing. |
| `raw/spam.csv` | Optional: the Kaggle copy (`v1`, `v2`, Latin-1), used only if the UCI file is missing. |

The cleaned, sampled and split data is not stored here. Part 1 of the notebook saves it to `outputs/artifacts/` (see `ArtifactStore`).
