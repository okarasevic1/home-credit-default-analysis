# Home Credit Default Risk Prediction

### Overview & Goal

Predicting loan default from Kaggle's multi-table Home Credit dataset (millions of rows across
relational tables), with a custom data pipeline built on **DuckDB + Parquet** and a
**logistic regression written from scratch** as a baseline.

**Goal**: Identify high-risk applicants in a heavily imbalanced dataset (~8% positive default rate) while benchmarking gradient-boosted trees against a custom first-principles baseline.

**Tech Stack**: Python, DuckDB, SQL, Parquet, LightGBM, XGBoost, NumPy, Pandas.

**Result: 0.75–0.80 ROC AUC on test**, up from 0.50 in my first attempt.

## Project Plan & Architecture

1. Data Investigation: Analyzed multiple relational tables covering current and previous loan applications, payment histories, time-relative balances, and external bureau records. Identified severe class imbalance (~8% target = 1) as the primary modeling constraint.

2. Data Pipeline: Converted raw CSV files into Parquet format and ingested them into DuckDB to create a fast, local analytical environment.

3. Feature Engineering: Built aggregations, ratios, and historical behavior features directly in SQL. Chose SQL and DuckDB over Pandas for faster execution on large multi-table joins and cleaner aggregation syntax.

4. Model Selection & Training:

    - LightGBM & XGBoost: Selected gradient-boosted decision trees because they excel on tabular data, handle missing values and non-linear interactions natively, and require less rigid preprocessing than neural networks.

    - Custom Baseline (From Scratch): Implemented Logistic Regression with Gradient Descent alongside custom preprocessing classes in Python and NumPy to validate data transformations and benchmark tree performance.

5. Model Tuning: Adjusted class weights, learning rates, and tree depth parameters to handle the 8% target imbalance and maximize ROC-AUC.
![Pipeline overview](src/fig/sheme.png)

### Custom components
- **`Data Loader`** — loads raw/cache Parquet, handles schema and typing.
- **`Data Splitter`** — reproducible train/test splitting, no leakage between splits.
- **`Data Pipeline`** — preprocessing + DuckDB feature engineering, versioned and re-runnable.
- **`LogisticRegression`** — gradient descent implemented from scratch (NumPy), used as baseline.
- **Artifacts** — tuned hyperparameters and the trained model are persisted, so inference and re-evaluation don't require retraining.

## Challenges & Solutions

The first version scored **ROC AUC ≈ 0.50** — a coin flip. I had inspected the tables,
hand-picked the columns that "looked meaningful" and cut the rest, encoding my own assumptions
into the data and deleting the signal the model needed. I rebuilt the pipeline around one rule:
**minimize developer bias** — keep all features, treat missing values as information instead of
dropping rows, push deeper aggregations over payment history and previous applications into SQL,
and let the model rank importance. Two more issues surfaced along the way: **leakage in my custom
preprocessing**, which I traced and fixed (~0.15 AUC of correction), and **pandas bottlenecks** on
multi-table joins over millions of rows, solved by Parquet caching plus DuckDB SQL transformations.
Final test ROC AUC: **0.75–0.80**. The from-scratch logistic regression stays as a sanity check,
not a benchmark — `.dropna()` left only ~40k rows, so its 0.60 describes a different, smaller problem.

## Result and Images
![Feature importance](src/fig/feature_importance.png)

| Version | Model | Test ROC AUC | What happened |
|---|---|---|---|
| v1 | Tree ensemble | **~0.50** | I hand-picked "important" features and dropped the rest. I dropped the signal. The model was guessing. |
| Baseline | Logistic Regression (from scratch) | ~0.60 | Needed complete cases: `.dropna()` left only ~40k rows. Score isn't comparable — different, much smaller and biased sample. |
| v2 | Tree ensemble + model-driven selection | **0.75–0.80** | Rebuilt `DataPipeline`: keep all features, handle missing values properly, let the model rank them. |

![ROC AUC comparison: LGBM](src/homecreditdefaults/eval/figs/roc_curve_LightGBM.png)
![ROC AUC comparison: XGB](src/homecreditdefaults/eval/figs/roc_curve_XGBoost.png)

---
*Data: [Home Credit Default Risk, Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk).*
