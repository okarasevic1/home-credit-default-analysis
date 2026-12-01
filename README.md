# Home Credit Default Risk Prediction

### Overview & Goal

A credit risk classification pipeline built to predict loan default probability using the multi-table Home Credit dataset.

**Goal**: Identify high-risk applicants in a heavily imbalanced dataset (~8% positive default rate) while benchmarking gradient-boosted trees against a custom first-principles baseline.

**Tech Stack**: Python, DuckDB, SQL, Parquet, LightGBM, XGBoost, NumPy.

## Project Plan & Architecture

1. Data Investigation: Analyzed multiple relational tables covering current and previous loan applications, payment histories, time-relative balances, and external bureau records. Identified severe class imbalance (~8% target = 1) as the primary modeling constraint.

2. Data Pipeline: Converted raw CSV files into Parquet format and ingested them into DuckDB to create a fast, local analytical environment.

3. Feature Engineering: Built aggregations, ratios, and historical behavior features directly in SQL. Chose SQL and DuckDB over Pandas for faster execution on large multi-table joins and cleaner aggregation syntax.

4. Model Selection & Training:

    - LightGBM & XGBoost: Selected gradient-boosted decision trees because they excel on tabular data, handle missing values and non-linear interactions natively, and require less rigid preprocessing than neural networks.

    - Custom Baseline (From Scratch): Implemented Logistic Regression with Gradient Descent alongside custom preprocessing classes in Python and NumPy to validate data transformations and benchmark tree performance.

5. Model Tuning: Adjusted class weights, learning rates, and tree depth parameters to handle the 8% target imbalance and maximize ROC-AUC.

## Challenges & Solutions

**Challenge 1**: Initial Baseline Failure (~0.50 ROC-AUC)

Impact: Early models performed no better than random guessing due to weak feature signal and severe class imbalance.

Solution: Rebuilt the SQL feature engineering pipeline to extract deeper domain signals across historical payments and previous applications, raising validation performance to ~0.71 ROC-AUC.

**Challenge 2**: Data Leakage in Custom Preprocessing

Impact: Leakage of data during Custom Preprocessing of data has skewed the result of the models training.

Solution: Debbuged code with custom implementation of solutions and the model performance was improved by a ~0.15 of ROC AUC score.

**Challenge 3**: Memory & Speed Bottlenecks in Pandas

Impact: Multi-table joins and aggregations across large relational tables were slow and memory-heavy in Pandas.

Solution: Migrated storage to Parquet and moved feature transformations into DuckDB SQL, cutting processing time significantly.

## Result and Images
