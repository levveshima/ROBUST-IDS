# DLC Assignment 2: Operation Night Shift

Two detectors: a character-level CNN for phishing URLs and an LSTM for anomalous HDFS blocks.
Labels everywhere: 1 = phishing / anomaly, 0 = legitimate / normal. Seed: 42.

## Setup

Python 3.13 on Linux, CPU only, was used (3.12 or newer should work). Parts 1 and 2 took about 7 minutes each on 2 CPU cores.
On other hardware the last digits of the results can differ slightly.

    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Datasets (not included)

Put these four files into a folder `data/` next to the notebooks:

| File | Source |
|---|---|
| PhiUSIIL_Phishing_URL_Dataset.csv | https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset |
| Event_traces.csv | HDFS_v1.zip, folder `preprocessed`, https://zenodo.org/records/8196385 |
| anomaly_label.csv | same archive |
| HDFS.log_templates.csv | same archive |

## Run order

1. `part1_phishing.ipynb` writes `models/*url*`, `redteam_urls.csv` and `outputs/part1_*`
2. `part2_logs.ipynb` writes `models/*logs*` and `outputs/part2_*`
3. `part3_handover.ipynb` runs `predict.py` and builds the forecast tables (it also reads the PhiUSIIL file)

## Prediction tool

    python predict.py input.csv output.csv

`input.csv` needs a column `url` or a column `events` (for example `E5 E22 E5 E11 E9`).
The output has the same rows plus `score` (0 to 1) and `alert` (0 or 1).

## Manifests

`outputs/part1_split_manifest.csv.gz` (row number in the CSV, split) and
`outputs/part2_split_manifest.csv.gz` (BlockId, split) list the exact splits.

`outputs/dataset_sha256.txt` has the checksums of the four dataset files.

URLs are treated as strings only. Do not open any URL from the data or from `redteam_urls.csv`.
