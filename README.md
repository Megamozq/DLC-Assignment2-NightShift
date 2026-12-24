# DLC Assignment 2: Operation Night Shift
Team: Nurali Yersakanov, Malika Zhazybekova

Two detectors: a character-level CNN for phishing URLs and a GRU for HDFS block log sequences.

## Python and installation
Run with Python 3.13 (the version used to produce the results), CPU only.

    python -m venv .venv
    .venv\Scripts\activate          # Windows   (Linux/macOS: source .venv/bin/activate)
    pip install -r requirements.txt

## Datasets (not included in the ZIP)
| File | Put it in |
|---|---|
| UCI "PhiUSIIL Phishing URL" zip (or the extracted CSV) https://archive.ics.uci.edu/dataset/967 | `datasets/urls/` |
| `HDFS_v1.zip` (leave zipped) https://zenodo.org/records/8196385 | `datasets/hdfs/` |

## Run order (each notebook from inside `notebooks/`)
1. `01_urls_baseline.ipynb`: statistics, domain split, TF-IDF baseline
2. `02_char_cnn.ipynb`: trains the CNN, sets thresholds, single test evaluation
3. `03_redteam.ipynb`: writes and scores `redteam_urls.csv`
4. `04_hdfs_rnn.ipynb`: count baseline, GRU training, order test, examples
5. `05_handover.ipynb`: predict.py demo and forecast

Training happens inside notebooks 02 and 04; checkpoints and thresholds are saved in `models/`. Seed 42 is used everywhere.

## predict.py
    python predict.py redteam_urls.csv -o scored.csv
    python predict.py blocks.csv -o blocks_scored.csv
    python predict.py blocks.csv --model baseline

Input: a CSV with a column `url`, or a column `events` such as `E5 E22 E11 E9`.
Output: all input columns plus `score` (0 to 1, higher is more suspicious) and `alert` (1 if score >= the validation threshold in `models/thresholds.json`). Scores are not calibrated probabilities.

URLs are handled as text only. Do not open any URL from the data or the red-team list.
Load model files only from a source you trust (joblib files can execute code).
