# DLC Assignment 1: Leakage-Free Intrusion Detection (CIC-IDS2017)

## Data
Download `MachineLearningCSV.zip` and `MachineLearningCSV.md5` from the official CIC-IDS2017 page,
check with `md5sum -c MachineLearningCSV.md5`, and unzip into `data/` (8 CSV files). Data is not committed.

## Setup (Python 3.12)
    python -m venv .venv
    source .venv/bin/activate      # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Run
    jupyter notebook notebooks/A1.ipynb     # Restart & Run All

Run order: audit, cleaning and splits, baselines, MLP, evaluation, leakage experiment.
Quick debug run: set `CIC_SAMPLE=0.05` before starting Jupyter (do not report these numbers).

## Seeds
Split, sampling and scikit-learn: 42. MLP: 0, 1, 2.

## Hardware and run time
TODO: CPU, RAM, OS, total run time.

## Outputs
`report/figures/`, `report/tables/`, `splits/manifest.csv.gz`

## AI disclosure
Claude (Anthropic) generated the initial notebook code and README. TODO: what the team verified and changed.
