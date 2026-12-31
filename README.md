# 🏎️ Formula 1 Race Prediction Engine

A machine learning-based Formula 1 race prediction system built using Python, Scikit-learn and CatBoost. The project analyses historical Formula 1 data to model driver and constructor performance, predict race finishing positions, and generate circuit-specific driver win-likelihood rankings.

The project emphasises chronological validation, leakage-aware feature engineering, reproducibility and realistic pre-race predictions.

## 📌 Project Overview

The objectives of this project are to:

- Analyse historical Formula 1 race performances.
- Engineer driver, constructor and circuit-specific features.
- Prevent temporal and same-race data leakage.
- Benchmark multiple machine learning algorithms.
- Evaluate models using chronological, race-grouped cross-validation.
- Generate circuit-specific driver win-likelihood rankings.
- Visualise model performance and prediction results.

## 📊 Dataset Overview

The project uses historical Formula 1 data from 1950 to 2024.

| Metric | Value |
|---|---:|
| Historical seasons | 75 |
| Unique races | 1,125 |
| Original dataset records | 26,759 |
| Constructor-race records | 13,028 |
| Driver-race records | 26,668 |
| Master feature dataset columns | 31 |
| Training-period records | 25,840 |
| Test-period records | 919 |
| Training-period races | 1,079 |
| Test-period races | 46 |

The original race-entry dataset is preserved while separate race-level aggregations are used to construct historical performance features.

## ⚙️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and feature engineering |
| NumPy | Numerical computations |
| Scikit-learn | Preprocessing pipelines, model training and validation |
| CatBoost | Regression and winner classification |
| XGBoost | Gradient boosting regression |
| LightGBM | Gradient boosting regression |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Joblib | Model serialisation |

## 🧠 Machine Learning Architecture

```mermaid
flowchart TD
    A[Historical Formula 1 Data] --> B[Master Dataset Construction]
    B --> C[Chronological Race Ordering]
    C --> D[Driver-Level Aggregation]
    C --> E[Constructor-Level Aggregation]
    D --> F[Historical Feature Engineering]
    E --> F
    F --> G[Temporal Leakage Audit]
    G --> H[Chronological Train-Test Split]
    H --> I[Race-Grouped Cross-Validation]
    I --> J[Model Benchmarking]
    J --> K[Model Selection and Optimisation]
    K --> L[Prediction Engine]
```

The architecture represents the intended end-to-end workflow. Feature engineering and its temporal audit are complete; cross-validation model training and prediction-pipeline synchronisation are subsequent development stages.

## 1. Historical Dataset Construction

Multiple historical Formula 1 datasets are merged into a master dataset containing:

- Driver information
- Constructor information
- Circuit characteristics
- Race results
- Starting grid positions
- Qualifying positions
- Finishing positions
- Race completion and DNF indicators

Records are ordered chronologically using season, race round and race ID rather than relying solely on database identifiers.

## 2. Feature Engineering

Historical features are designed to capture performance trends using information available from previous races.

### Driver Features

- Weighted recent finishing-position form
- Recent three-race performance
- Recent ten-race performance
- Performance momentum
- Circuit-specific historical performance
- Track-type-specific historical performance
- Historical DNF rate
- Recent qualifying performance

### Constructor Features

- Weighted recent constructor form
- Recent three-race performance
- Recent ten-race performance
- Constructor momentum
- Circuit-specific constructor performance
- Track-type-specific constructor performance

### Additional Features

- Driver and constructor identifiers
- Circuit identifiers
- Season information
- Starting grid position
- Relative grid position
- Historical teammate comparison

Actual grid-based features are retained in the dataset for future post-qualifying models but are planned to be excluded from the primary pre-qualifying model.

### Recency-Weighted Performance

Historical performance is weighted toward more recent race results.

| Historical race | Weight |
|---|---:|
| Oldest | 10% |
| Second oldest | 10% |
| Middle | 15% |
| Second most recent | 25% |
| Most recent | 40% |

Weights are renormalised when fewer than five historical races are available.

## 3. Data Leakage Prevention

Preventing data leakage is a central focus of this project.

### Chronological Feature Generation

Historical performance calculations use shifted rolling and expanding windows to exclude current-race results.

### Race-Level Constructor Aggregation

Constructors can have multiple entries within a single race. Calculating rolling features directly from individual entries can introduce same-race leakage.

Constructor performance is therefore aggregated into one record per constructor per race before historical features are calculated.

### Race-Level Driver Aggregation

Some historical races contain multiple entries for the same driver.

Driver performance is consolidated into one record per driver per race before rolling historical features are generated.

The resulting features are merged back into the original dataset using validated many-to-one joins.

### Historical Fallback Values

Missing historical performance features are filled using expanding averages calculated exclusively from previous races.

Dataset-wide averages are avoided because they can introduce information from future seasons.

A fixed initial fallback is used when no historical information exists.

### Teammate Performance

Teammate comparisons are calculated after historical fallback values have been applied, ensuring consistency across experienced drivers and drivers with limited historical records.

## 4. Automated Temporal Leakage Audit

An automated audit verifies that historical features are independent of later seasons.

Two feature datasets are generated independently:

| Dataset | Historical period | Records |
|---|---|---:|
| Complete dataset | 1950–2024 | 26,759 |
| Audit dataset | 1950–2022 | 25,840 |

The overlapping historical records are compared using `pandas.testing.assert_frame_equal()`.

### Audit Results

| Validation check | Result |
|---|---|
| Duplicate constructor-race aggregation keys | 0 |
| Duplicate driver-race aggregation keys | 0 |
| Constructor feature consistency | 6/6 passed |
| Driver feature consistency | 8/8 passed |
| Missing engineered model features | 0 |
| Missing teammate performance values | 0 |
| Temporal invariance test | Passed |

```text
Full dataset subset: (25840, 31)
Audit dataset: (25840, 31)

Running temporal leakage test...

Temporal Leakage Test Passed
All historical records and features match.
Rows verified: 25840
Columns verified: 31
```

The audit confirms that including the 2023 and 2024 seasons does not alter features generated for the 1950–2022 period.

This provides evidence of temporal feature consistency, although it does not independently guarantee the absence of every possible form of leakage.

## 5. Model Validation Strategy

The updated validation framework separates historical training and evaluation periods chronologically.

| Dataset | Period | Records |
|---|---|---:|
| Training and cross-validation | 1950–2022 | 25,840 |
| Reserved evaluation period | 2023–2024 | 919 |

### Race-Grouped Walk-Forward Cross-Validation

Five expanding-window cross-validation folds have been implemented using `TimeSeriesSplit`.

Unlike random cross-validation:

- Training races precede validation races.
- All entries belonging to the same race remain within the same fold.
- Training windows expand progressively.
- Preprocessing pipelines are intended to be fitted independently within each fold.
- The 2023–2024 evaluation period is excluded from new cross-validation model selection.

The split implementation is complete. Training and benchmarking models across these folds is currently pending.

### Prediction Windows

Two prediction configurations are considered:

| Configuration | Description | Status |
|---|---|---|
| Pre-qualifying | Uses historical information without actual starting grid positions | Primary model under development |
| Post-qualifying | Incorporates confirmed starting grid positions | Planned |

The primary configuration is intended to eliminate the mismatch between actual historical grid positions used during training and estimated grid positions used during future predictions.

## 6. Model Benchmarking

The regression benchmark compares machine learning algorithms for predicting race finishing positions.

Models included in the benchmark framework:

- CatBoost
- LightGBM
- XGBoost
- Random Forest
- Extra Trees
- Gradient Boosting
- AdaBoost
- Decision Tree
- Ridge Regression
- Linear Regression
- Lasso
- ElasticNet

### Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean cross-validation MAE
- Standard deviation of cross-validation MAE
- Performance against historical baseline predictions
- Reserved-period evaluation performance

Model preprocessing has been refactored using Scikit-learn pipelines and column transformers.

Updated benchmark results will be published after retraining and evaluation using the corrected feature dataset.

## 7. Winner Prediction Model

The existing prediction engine uses a separate CatBoost classification model to estimate whether a driver wins a race.

The binary target is defined as:

- `1` – Race winner
- `0` – All other finishing positions

Classification evaluation metrics include:

- ROC-AUC
- Log Loss
- Brier Score

The existing classifier and prediction scripts are awaiting retraining and synchronisation with the corrected feature engineering framework.

## 🏁 Generating Race Predictions

The existing prediction pipeline allows users to select a circuit using its circuit ID.

The prediction workflow:

1. Loads the driver and constructor lineup.
2. Constructs historical performance features.
3. Loads the trained CatBoost classifier.
4. Estimates driver win-likelihood scores.
5. Ranks drivers by their model scores.
6. Exports a prediction leaderboard.
7. Generates a visual ranking graph.

Scores are normalised across the selected driver lineup to sum to 100%.

**Important:** Normalised model scores are relative ranking scores, not calibrated real-world probabilities or betting odds.

The existing prediction outputs should be considered experimental until the model has been retrained using the updated methodology.

## 📂 Project Structure

```text
F1_Prediction/
│
├── Data/
│   ├── drivers.csv
│   ├── drivers_2026.csv
│   ├── constructors.csv
│   ├── circuits.csv
│   ├── races.csv
│   ├── results.csv
│   ├── qualifying.csv
│   ├── status.csv
│   ├── master_dataset.csv
│   └── master_dataset_features.csv
│
├── Models/
│   ├── best_model.pkl
│   ├── feature_columns.pkl
│   ├── model_name.txt
│   ├── win_probability_model.cbm
│   └── win_model_features.pkl
│
├── graphs/
│   ├── model_comparison.png
│   ├── feature_importance.png
│   ├── actual_vs_predicted.png
│   ├── driver_predictions.png
│   └── 2026_win_ranking_*.png
│
├── src/
│   ├── training_dataset.py
│   ├── feature_engineering.py
│   ├── audit_feature_leakage.py
│   ├── model_benchmark.py
│   ├── train_model.py
│   ├── train_win_model.py
│   ├── predict_2026.py
│   ├── prediction_dataset.py
│   ├── code.py
│   └── run_pipeline.py
│
└── README.md
```

## 🚀 Installation and Setup

### Prerequisites

- Python 3.10 or newer
- Git
- Visual Studio Code or another Python IDE

### 1. Clone the repository

```bash
git clone https://github.com/MaxWizard16/F1_Prediction.git
cd F1_Prediction
```

### 2. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn catboost joblib lightgbm xgboost
```

### 3. Construct the historical dataset

```bash
python src/training_dataset.py
```

### 4. Generate historical features

```bash
python src/feature_engineering.py
```

### 5. Run the temporal leakage audit

Generate the independent historical audit dataset:

```bash
python src/feature_engineering.py --audit-cutoff-year 2022
```

Run the automated comparison:

```bash
python src/audit_feature_leakage.py
```

The generated audit CSV is a reproducible intermediate file and does not need to be committed to version control.

### 6. Run the model benchmark

```bash
python src/model_benchmark.py
```

Chronological fold construction is currently implemented. Full model training across the folds is under development.

### 7. Run the existing prediction pipeline

The legacy end-to-end pipeline is available through:

```bash
python src/run_pipeline.py
```

This pipeline requires further updates to ensure that the trained models and inference feature definitions match the corrected feature engineering methodology.

## 📈 Generated Outputs

| Output | Description |
|---|---|
| `master_dataset_features.csv` | Historical engineered feature dataset |
| `master_dataset_features_audit_2022.csv` | Reproducible temporal audit dataset |
| `model_comparison.png` | Regression model performance comparison |
| `feature_importance.png` | Model feature importance |
| `actual_vs_predicted.png` | Actual versus predicted finishing positions |
| `prediction_distribution.png` | Distribution of prediction errors |
| `2026_win_ranking_*.png` | Circuit-specific prediction visualisation |
| `2026_predictions_*.csv` | Driver prediction leaderboard |

Existing model performance visualisations were generated before the latest feature engineering corrections and will be regenerated following model retraining.

## 🛠️ Development Status

### Completed

- [x] Historical dataset construction
- [x] Driver and constructor feature engineering
- [x] Chronological race ordering
- [x] Scikit-learn preprocessing pipelines
- [x] Race-grouped chronological cross-validation splits
- [x] Driver-level and constructor-level leakage corrections
- [x] Recency-weighting correction
- [x] Historical fallback calculations
- [x] Teammate feature consistency
- [x] Automated temporal leakage audit

### In Progress and Planned

- [ ] Train regression models across five chronological folds
- [ ] Introduce baseline performance comparisons
- [ ] Compare model accuracy and validation stability
- [ ] Perform hyperparameter optimisation
- [ ] Evaluate models on the reserved 2023–2024 period
- [ ] Retrain and improve the winner classification model
- [ ] Synchronise training and inference feature definitions
- [ ] Regenerate prediction outputs and visualisations

## ⚠️ Limitations

- Historical data currently ends in 2024.
- Actual 2025 and 2026 race results are not incorporated.
- Historical qualifying data has incomplete coverage.
- Formula 1 regulations, car performance and competitive conditions vary substantially between eras.
- Historical multi-entry driver records require simplified aggregation assumptions.
- DNF indicators are derived from historical result statuses.
- Weather, tyre strategy, race incidents and detailed telemetry are not yet incorporated.
- Previous model development used the 2023–2024 evaluation period; future unseen seasons would provide a stronger independent evaluation.
- Normalised win-likelihood scores are not calibrated probabilities.
- Existing trained models require retraining following the latest feature corrections.

## 🔮 Future Development

- Updated historical race data
- Pre-qualifying and post-qualifying prediction models
- Probability calibration
- Race-level ranking metrics
- Weather and track-condition features
- Tyre degradation and pit-stop strategy integration
- Motorsport telemetry analysis
- Automated data ingestion
- Interactive prediction dashboard

## 📚 Dataset

Historical Formula 1 data:

[Formula 1 World Championship (1950–2024) — Kaggle](https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2024)

Dataset by Rohan Rao.

## 👨‍💻 Author

**Tanish Bansal**

B.E. Robotics and Artificial Intelligence  
Thapar Institute of Engineering and Technology

[GitHub — MaxWizard16](https://github.com/MaxWizard16)

---

*An ongoing motorsport machine learning project focused on historical race analysis, leakage-aware feature engineering, rigorous model validation and Formula 1 race outcome prediction.*