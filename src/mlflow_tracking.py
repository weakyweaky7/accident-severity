"""Log the project results to MLflow (local tracking, no model is retrained here).

Every notebook saved its results in reports/*.csv, figures/*.png and models/*.joblib.
This script turns them into MLflow experiments and runs, so all models can be compared in the MLflow UI.

Run from the project folder:
    .venv/bin/python src/mlflow_tracking.py
    .venv/bin/mlflow ui --backend-store-uri ./mlruns --port 5000     # then open http://localhost:5000
"""
import re
import shutil
import sys
from pathlib import Path

import joblib
import mlflow
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_DIR))
from src.config import FIGURES_DIR, REPORTS_DIR, PROJECT_DIR as P, RANDOM_STATE, SAMPLE_SIZES

TRACKING_DIR = PROJECT_DIR / "mlruns"
SPLIT_TAG = "train 2016-2020 / validation 2021 / test 2022-2023"


def read(name, **kw):
    return pd.read_csv(REPORTS_DIR / name, **kw)


def clean(name):
    """MLflow metric names may not contain '@' or '%'."""
    return re.sub(r"[^0-9a-zA-Z_\-. /]", "_", name.replace("@", "_at_").replace("%", "pct"))


def model_params(name):
    """Read the model family and the tuned hyperparameter from names like 'KNN (k=31)'."""
    family = name.split(" (")[0]
    params = {"model_family": family}
    match = re.search(r"\((\w+)=([\w.]+)\)", name)
    if match:
        params[match.group(1)] = match.group(2)
    if "SMOTE" in name:
        params["imbalance"] = "SMOTE"
    elif family != "Majority baseline":
        params["imbalance"] = "class_weight=balanced"
    return params


# start from a clean local store, so running the script twice does not create duplicates
if TRACKING_DIR.exists():
    shutil.rmtree(TRACKING_DIR)
mlflow.set_tracking_uri(TRACKING_DIR.as_uri())
common_tags = {"project": "Accident Severity Intelligence", "split": SPLIT_TAG, "seed": str(RANDOM_STATE)}

# 1. Classification -------------------------------------------------------------------------
mlflow.set_experiment("01_classification")
val = read("model_comparison_validation_full.csv", index_col="model")
test = read("model_comparison_test_full.csv", index_col="model")
over = read("overfitting_check.csv", index_col="model")
rankers = read("prioritization_all_rankers_test.csv", index_col="ranker")
lgbm_params = joblib.load(P / "models" / "lgbm_params.joblib")
for name in val.index:
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({**common_tags, "notebook": "03_classification"})
        params = model_params(name)
        params["train_rows"] = int(val.loc[name, "train_rows"])
        if name.startswith("LightGBM"):
            params.update({k: v for k, v in lgbm_params.items() if k not in ["verbose", "n_jobs"]})
        mlflow.log_params(params)
        for metric in ["accuracy", "macro_f1", "macro_precision", "macro_recall", "pr_auc_class3", "pr_auc_class4",
                       "pr_auc_high_3_4", "roc_auc_ovr_macro"]:
            mlflow.log_metric(f"val_{metric}", float(val.loc[name, metric]))
            mlflow.log_metric(f"test_{metric}", float(test.loc[name, metric]))
        mlflow.log_metric("train_macro_f1", float(over.loc[name, "macro_f1_train"]))
        mlflow.log_metric("train_pr_auc_high", float(over.loc[name, "pr_auc_high_train"]))
        mlflow.log_metric("overfit_gap_macro_f1", float(over.loc[name, "macro_f1_gap"]))
        mlflow.log_metric("fit_seconds", float(val.loc[name, "fit_seconds"]))
        if name in rankers.index:
            for k in ["5", "10", "20"]:
                mlflow.log_metric(f"test_recall_at_top_{k}pct", float(rankers.loc[name, f"recall@{k}%"]))
                mlflow.log_metric(f"test_lift_at_top_{k}pct", float(rankers.loc[name, f"lift@{k}%"]))
        if name.startswith("LightGBM (leaves"):
            mlflow.log_artifact(str(FIGURES_DIR / "15_confusion_matrix_best.png"))
            mlflow.log_artifact(str(P / "models" / "lgbm_multiclass_pipeline.joblib"), artifact_path="model")
print("classification runs:", len(val))

# 2. Prioritization -------------------------------------------------------------------------
mlflow.set_experiment("02_prioritization")
for name in rankers.index:
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({**common_tags, "notebook": "04_prioritization", "score": "P(Severity 3) + P(Severity 4)"})
        mlflow.log_param("ranker", name)
        for col in rankers.columns:
            mlflow.log_metric(clean(f"test_{col}"), float(rankers.loc[name, col]))
with mlflow.start_run(run_name="main prioritization table"):
    mlflow.set_tags({**common_tags, "notebook": "04_prioritization"})
    main = read("prioritization_main_table.csv")
    for _, row in main.iterrows():
        prefix = "val" if row["period"].startswith("validation") else "test"
        k = int(round(row["top_k"] * 100))
        for col in ["recall_at_k", "precision_at_k", "lift", "empty_dispatch_share"]:
            mlflow.log_metric(f"{prefix}_{col}_top{k}", float(row[col]))
    for f in ["16_gains_and_lift.png", "17_capture_vs_random.png"]:
        mlflow.log_artifact(str(FIGURES_DIR / f))
    mlflow.log_artifact(str(REPORTS_DIR / "prioritization_main_table.csv"))

# 3. Cost-sensitive threshold ----------------------------------------------------------------
mlflow.set_experiment("03_cost_threshold")
for _, row in read("cost_sensitivity.csv").iterrows():
    with mlflow.start_run(run_name=f"cost ratio {row['cost_miss : cost_false']}"):
        mlflow.set_tags({**common_tags, "notebook": "04_prioritization"})
        mlflow.log_param("cost_miss_to_false_dispatch", row["cost_miss : cost_false"])
        for col in ["threshold (from val)", "break_even_precision", "val_dispatch_share", "test_dispatch_share",
                    "test_recall_high", "test_precision_high", "test_cost_model", "test_cost_nobody", "test_cost_everybody"]:
            mlflow.log_metric(clean(col).replace(" ", "_"), float(row[col]))

# 4. Ablation and hypothesis H2 --------------------------------------------------------------
mlflow.set_experiment("04_ablation_and_H2")
for file, kind in [("ablation_study.csv", "ablation"), ("h2_infrastructure_test.csv", "H2 infrastructure")]:
    table = read(file, index_col=0)
    for name in table.index:
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({**common_tags, "notebook": "08_experiments", "experiment_type": kind})
            mlflow.log_param("feature_set", name)
            for col in table.columns:
                mlflow.log_metric(clean(col), float(table.loc[name, col]))

# 5. Time series -----------------------------------------------------------------------------
mlflow.set_experiment("05_time_series")
ts = read("time_series_results.csv")
for model, group in ts.groupby("model"):
    with mlflow.start_run(run_name=model):
        mlflow.set_tags({**common_tags, "notebook": "05_time_series", "target": "daily accidents (full file)"})
        mlflow.log_param("model", model)
        for _, row in group.iterrows():
            prefix = "val" if row["period"].startswith("validation") else "test"
            for col in ["MAE", "RMSE", "MAPE_%"]:
                mlflow.log_metric(clean(f"{prefix}_{col}"), float(row[col]))
        if model.startswith("LightGBM"):
            mlflow.log_artifact(str(FIGURES_DIR / "22_forecasts_test.png"))

# 6. Leakage checks and text models -----------------------------------------------------------
mlflow.set_experiment("06_leakage_and_text")
leak = read("leakage_check_validation.csv", index_col="feature_set")
for name in leak.index:
    with mlflow.start_run(run_name=f"LightGBM {name}"):
        mlflow.set_tags({**common_tags, "notebook": "02_preprocessing_features", "check": "leakage"})
        mlflow.log_param("feature_set", name)
        for col in leak.columns:
            mlflow.log_metric(f"val_{col}", float(leak.loc[name, col]))
for _, row in read("random_vs_chronological_split.csv").iterrows():
    with mlflow.start_run(run_name=f"split: {row['split'][:40]}"):
        mlflow.set_tags({**common_tags, "notebook": "02_preprocessing_features", "check": "random vs chronological"})
        mlflow.log_param("split", row["split"])
        mlflow.log_metrics({"macro_f1": float(row["macro_f1"]), "pr_auc_high_3_4": float(row["pr_auc_high_3_4"])})
text3 = read("text_three_models.csv")
for model, group in text3.groupby("model"):
    with mlflow.start_run(run_name=f"text: {model}"):
        mlflow.set_tags({**common_tags, "notebook": "07_nlp_text_leakage", "input": "TF-IDF of Description"})
        mlflow.log_param("model", model)
        for _, row in group.iterrows():
            prefix = "val" if row["period"].startswith("validation") else "test"
            for col in ["accuracy", "macro_f1", "pr_auc_high_3_4", "recall@10%"]:
                mlflow.log_metric(clean(f"{prefix}_{col}"), float(row[col]))

# 7. Notebook runs (pipeline log) ------------------------------------------------------------
mlflow.set_experiment("00_pipeline_runs")
log_file = P / "logs" / "run_notebooks.log"
text = log_file.read_text()
final = text.split("===== FINAL FULL RUN")[-1]
with mlflow.start_run(run_name="final full run 00-08"):
    mlflow.set_tags({**common_tags, "runner": "src/run_notebooks.py"})
    mlflow.log_params({f"sample_{k}": v for k, v in SAMPLE_SIZES.items()})
    for nb, minutes in re.findall(r"FINISHED (\S+) in ([\d.]+) min", final):
        mlflow.log_metric(f"minutes_{nb}", float(minutes))
    mlflow.log_artifact(str(log_file))
print("Done. Start the UI with:  .venv/bin/mlflow ui --backend-store-uri ./mlruns --port 5000")
