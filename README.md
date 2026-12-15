# Accident Severity Intelligence

**Which road accidents should a response team go to first?**

An emergency service can't go to every accident, so it has to pick. This project ranks accidents
by how badly they will affect traffic, using only what is known at the moment the accident is reported.
With capacity for 10% of accidents, the model catches **2.6 times more** high-impact accidents than
picking at random.

![Share of high-severity accidents caught vs. capacity](figures/16_gains_and_lift.png)

Dataset: **US Accidents (2016–2023), Kaggle** — https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents

---

## 1. Business question

An emergency response service cannot go to every accident. If it can handle only **10% of accidents**,
can a model rank accidents (using only information known when the accident is reported) so that the
selected 10% contains clearly more **high-severity** accidents than a random 10%?

> **Important:** `Severity` (1–4) measures the **impact of the accident on traffic** (length of the
> delay / congestion). It does **not** measure injuries. "High severity" = classes **3 and 4**.

Classification, clustering, time series and text analysis all support this one question.

## 2. Data

- Source: *US Accidents (2016–2023)*, Kaggle (Sobhan Moosavi): https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
  (download `US_Accidents_March23.csv` and put it into `data/raw/`).
- Real size checked in notebook 00: **7,728,394 rows, 46 columns**, from **2016-01-14 to 2023-03-31**
  (2023 contains only January–March).
- The raw CSV is **never modified**. All derived files are written to `data/processed/`.

Because the laptop has 8 GB of RAM, the full file is only read **in chunks**. Models use samples drawn
**inside each time period** (stratified by year and Severity):

| Sample | Rows | Period |
|---|---|---|
| Train | 199,995 | 2016–2020 |
| Validation | 59,999 | 2021 |
| Test | 120,000 | 2022 – March 2023 |
| EDA | 150,000 | all years (random) |

Slow models use smaller stratified subsamples of the training period (KNN 20k, RBF SVM 10k, Linear SVM 60k).
The time series module uses daily counts aggregated from the **full** file.

## 3. Project structure

```
accident-severity/
├── data/
│   ├── raw/US_Accidents_March23.csv      # original data (read-only)
│   └── processed/                        # samples, daily counts, predictions
├── notebooks/
│   ├── 00_data_preparation.ipynb         # full-file chunked scan, date range, samples, daily counts
│   ├── 01_eda.ipynb                      # Part 1: EDA + statistical tests
│   ├── 02_preprocessing_features.ipynb   # Part 2: preprocessing, features, selection, PCA, leakage checks
│   ├── 03_classification.ipynb           # Part 3: 8 models + baseline, imbalance, tuning
│   ├── 04_prioritization.ipynb           # Part 4: top-K capture, lift, cost-sensitive threshold (MAIN)
│   ├── 05_time_series.ipynb              # Part 5 / Module A: daily forecasts
│   ├── 06_clustering.ipynb               # Part 6 / Module B: hotspots
│   ├── 07_nlp_text_leakage.ipynb         # Part 7 / Module C: Description, TF-IDF, leakage
│   └── 08_experiments.ipynb              # Part 8: ablation, bootstrap, stability, errors, importance, H1-H4
├── src/
│   ├── config.py                         # paths, seed, split years, sample sizes
│   ├── features.py                       # feature engineering + ColumnTransformer
│   └── evaluation.py                     # classification and prioritization metrics
├── models/                               # saved pipelines (joblib)
├── figures/                              # all plots used in the report
├── reports/                              # result tables (CSV)
└── requirements.txt
```

## 4. How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install libomp          # macOS only, needed by LightGBM
```

Put `US_Accidents_March23.csv` into `data/raw/`, then run the notebooks **in this order**
(each notebook uses files created by the previous ones):

| Order | Notebook | Approx. time on M2 / 8 GB |
|---|---|---|
| 1 | `00_data_preparation.ipynb` | ~2 min (two chunked passes over 2.8 GB) |
| 2 | `01_eda.ipynb` | < 1 min |
| 3 | `02_preprocessing_features.ipynb` | ~4 min |
| 4 | `03_classification.ipynb` | the longest (RBF SVM and Random Forest) |
| 5 | `04_prioritization.ipynb` | ~2 min |
| 6 | `05_time_series.ipynb` | < 1 min |
| 7 | `06_clustering.ipynb` | ~2 min |
| 8 | `07_nlp_text_leakage.ipynb` | ~2 min |
| 9 | `08_experiments.ipynb` | ~10 min |

Run all notebooks from the command line (one after another, with a progress log):

```bash
.venv/bin/python src/run_notebooks.py          # all notebooks 00-08 in the correct order
tail -f logs/run_notebooks.log                 # (in a second terminal) watch the progress
```

Reproducibility: fixed seed `RANDOM_STATE = 42`, one shared preprocessing pipeline
(`src/features.py`), thread count limited to 4 (`N_JOBS = 4`).

## 4b. Web app (Streamlit) and experiment tracking (MLflow)

Install the two extra tools once (they are not needed for the notebooks):

```bash
.venv/bin/pip install streamlit mlflow
```

**Dispatch dashboard** (needs the notebooks to be run first):

```bash
.venv/bin/python app/prepare_app_data.py      # once: small data files for the app
.venv/bin/streamlit run app/app.py            # then open http://localhost:8501 ; stop with Ctrl+C
```

**MLflow** (logs all saved results as runs, nothing is retrained):

```bash
.venv/bin/python src/mlflow_tracking.py
.venv/bin/mlflow ui --backend-store-uri ./mlruns --port 5000   # open http://localhost:5000 ; stop with Ctrl+C
```

**Data license.** The US Accidents dataset is published on Kaggle under CC BY-NC-SA 4.0 (Moosavi et al.).
This repository does not contain the raw file; it only keeps small derived tables that the web app needs
(for example `app/data/dispatch_test.csv`). Please cite the dataset authors when you reuse it.

## 5. Methodology in short

- **Chronological split** everywhere: train 2016–2020, validation 2021 (tuning), test 2022–2023 (used once).
- **Leakage protection:** `End_Time`/duration, `End_Lat`/`End_Lng`, `Distance(mi)` and `Description` are
  post-event information; `Source` is a data-collection artifact. They are excluded from the main model and
  tested only in separate leakage experiments.
- **Preprocessing:** median imputation with missing flags, One-Hot with rare categories grouped,
  StandardScaler, target encoding of `State` with internal cross-fitting, log transforms — all inside one
  `ColumnTransformer` fitted on train only.
- **Imbalance:** `class_weight="balanced"` vs SMOTE (SMOTE only inside the training pipeline).

## 6. Main results

All numbers come from the executed notebooks (tables in `reports/*.csv`).

**Main business result (notebook 04, test period 2022 – March 2023):**

| Capacity | High-severity accidents caught (recall) | Random choice | Lift | Empty dispatches |
|---|---|---|---|---|
| top 5% | 13.7% | 5% | 2.74 | 82.5% |
| **top 10%** | **25.8%** (95% CI 24.9–26.7%) | 10% | **2.58** | 83.6% |
| top 20% | 44.6% | 20% | 2.23 | 85.8% |

With capacity for 10% of accidents, the LightGBM ranking finds 1,949 of 7,568 high-severity accidents
(random choice: about 757).

Most dispatches (about 84%) still go to low-impact accidents. That is expected: only about 6% of accidents
in the test period are high-severity, so the goal is a better ranking, not a perfect classifier.

**Classification (notebook 03):** LightGBM is the best of nine models (macro F1 0.330 on 2021 and 0.274 on
2022–2023; PR-AUC for classes 3–4 0.136 at a base rate of 0.064). SMOTE does not beat class weights.
All models are weaker on the test period because the class mix changes strongly over time.

**Leakage (notebooks 02, 07):** adding `Source` raises validation PR-AUC from 0.257 to 0.417; text
(`Description`) raises recall at top 10% from 14.5% to 69.7%. A random split gives macro F1 0.427
instead of the honest 0.252.

**Modules:** time series — LightGBM with lags MAPE 15.7% vs 25.0% for the seasonal naive forecast;
clustering — K-Means silhouette 0.333, local DBSCAN hotspots are stable over time (Spearman 0.78);
text — three TF-IDF models catch 54–70% in the top 10% (leakage).

**Hypotheses (notebook 08):** H1 partly (weak, unstable night effect; visibility not significant),
H2 partly (small gain, significant only in the full model), H3 yes, H4 no (recall at 10% −10.9%, macro F1 −16.8% from 2021 to 2022–23).

## 7. Limitations

- The Severity mix changes strongly over time (high severity: 29% → 11% → 6%) together with the data
  sources, so the four-class model loses quality on the test period.
- Geographic coverage is uneven (some states are covered much more densely).
- Weather fields were often missing before 2019.
- Results describe **associations**, not causes.
