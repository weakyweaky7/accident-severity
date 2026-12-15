"""Prepare small data files for the Streamlit app (run once after the notebooks).

Creates in app/data/:
- dispatch_test.csv : test accidents 2022-2023 with the model ranking score and a few columns to show
- hotspots_ca.csv   : DBSCAN hotspots in California (training years) with their risk in train and test

Run from the project folder:  .venv/bin/python app/prepare_app_data.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.neighbors import BallTree

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_DIR))
from src.config import PROCESSED_DIR, RANDOM_STATE
from src.features import prepare_splits

OUT = PROJECT_DIR / "app" / "data"
OUT.mkdir(parents=True, exist_ok=True)

train, val, test = prepare_splits()

# 1. dispatch board data -------------------------------------------------------------
scores = pd.read_csv(PROCESSED_DIR / "test_ranking_scores.csv")
assert (scores["ID"].values == test["ID"].values).all()
cols = ["ID", "Start_Time", "State", "City", "Street", "street_type", "weather_group", "Weather_Condition",
        "Visibility(mi)", "Temperature(F)", "Sunrise_Sunset", "Traffic_Signal", "Junction", "Crossing",
        "Start_Lat", "Start_Lng", "Severity", "high_severity"]
board = test[cols].copy()
board["score"] = scores["score"].values.round(4)
board["date"] = board["Start_Time"].dt.date
board.to_csv(OUT / "dispatch_test.csv", index=False)
print("dispatch_test.csv:", board.shape)

# 2. DBSCAN hotspots (same settings as notebook 06) -----------------------------------
state_rows = train[train["State"] == "CA"]
sample = state_rows.sample(min(20_000, len(state_rows)), random_state=RANDOM_STATE).reset_index(drop=True)
coords = np.radians(sample[["Start_Lat", "Start_Lng"]].values)
db = DBSCAN(eps=2 / 6371, min_samples=40, metric="haversine", algorithm="ball_tree").fit(coords)
sample["hotspot"] = db.labels_
hot = sample[sample["hotspot"] >= 0].groupby("hotspot").agg(
    accidents_train=("Severity", "size"), lat=("Start_Lat", "mean"), lng=("Start_Lng", "mean"),
    city=("City", lambda s: s.value_counts().index[0]), high_share_train=("high_severity", "mean"))
hot["risk_ratio_train"] = hot["high_share_train"] / sample["high_severity"].mean()

core = db.core_sample_indices_
tree = BallTree(coords[core], metric="haversine")
test_ca = test[test["State"] == "CA"].copy()
dist, nearest = tree.query(np.radians(test_ca[["Start_Lat", "Start_Lng"]].values), k=1)
test_ca["hotspot"] = np.where(dist[:, 0] <= 2 / 6371, db.labels_[core][nearest[:, 0]], -1)
t = test_ca[test_ca["hotspot"] >= 0].groupby("hotspot")["high_severity"].agg(["size", "mean"])
hot["accidents_test"] = t["size"]
hot["risk_ratio_test"] = t["mean"] / test_ca["high_severity"].mean()
hot.reset_index().to_csv(OUT / "hotspots_ca.csv", index=False)
print("hotspots_ca.csv:", hot.shape)
