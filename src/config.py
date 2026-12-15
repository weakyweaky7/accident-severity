"""Shared settings for all notebooks (paths, seed, split years, sample sizes)."""
from pathlib import Path

# Project folders (this file lives in <project>/src/)
PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_CSV = PROJECT_DIR / "data" / "raw" / "US_Accidents_March23.csv"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
FIGURES_DIR = PROJECT_DIR / "figures"
REPORTS_DIR = PROJECT_DIR / "reports"

# Reproducibility and resource limits (MacBook Air M2, 8 GB RAM)
RANDOM_STATE = 42
N_JOBS = 4          # never use -1 on this machine
CHUNK_SIZE = 250_000

# Chronological split (the same for every module)
TRAIN_YEARS = [2016, 2017, 2018, 2019, 2020]
VAL_YEARS = [2021]
TEST_YEARS = [2022, 2023]

# Sample sizes drawn inside each period (stratified by year and Severity)
SAMPLE_SIZES = {"train": 200_000, "val": 60_000, "test": 120_000}
EDA_SAMPLE_SIZE = 150_000

# "High severity" = strong impact on traffic (classes 3 and 4)
HIGH_SEVERITY = [3, 4]


def year_to_period(year):
    """Map a calendar year to train / val / test."""
    if year in TRAIN_YEARS:
        return "train"
    if year in VAL_YEARS:
        return "val"
    if year in TEST_YEARS:
        return "test"
    return "other"

AUTHOR = "Danial Ruspekov"
DATASET_URL = "https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents"
