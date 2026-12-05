# Credit Card Fraud Detection (Python + SQL)

An end-to-end machine learning project that detects fraudulent credit card transactions on a highly imbalanced dataset. It compares Logistic Regression, Random Forest and XGBoost, tunes the decision threshold using business costs, and includes a Streamlit demo app.

## Dataset

[Kaggle: Credit Card Fraud Detection (ULB)](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

- 284,807 transactions made by European cardholders over two days in September 2013
- 492 frauds (0.17%), so the classes are extremely imbalanced
- Features `V1`–`V28` are PCA-anonymized, plus `Time`, `Amount` and the label `Class`

The dataset is not included in this repository because of its size. Download `creditcard.csv` from Kaggle and place it in `data/`.

## Approach

1. **SQL layer:** the CSV is loaded into SQLite (`sql/schema.sql`). Exploratory queries in `sql/analysis.sql` cover class balance, fraud rate by hour of day and fraud rate by amount bucket. Training data is read back through SQL.
2. **Feature engineering:** `Amount` is log-transformed (`Amount_log`) and an `Hour` feature is derived from `Time`.
3. **Splitting:** stratified train / validation / test split (64% / 16% / 20%). The test set is used only for the final evaluation.
4. **Handling imbalance:** class weights (`class_weight="balanced"` / `"balanced_subsample"`) and `scale_pos_weight` for XGBoost.
5. **Model selection:** the best model is chosen by validation PR-AUC, because accuracy is misleading when 99.83% of transactions are legitimate.
6. **Threshold tuning:** the decision threshold is chosen to minimize `missed_fraud × 100 + false_alarm × 5` on the validation set. These costs are assumptions and can be changed with `--fn-cost` and `--fp-cost`.

## Results

Test set: 56,962 transactions, of which 98 are fraud.

### Model comparison (threshold = 0.5)

| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Logistic Regression | 0.703 | 0.972 | 0.057 | 0.898 | 0.107 |
| Random Forest | 0.861 | 0.967 | 0.950 | 0.776 | 0.854 |
| **XGBoost** | **0.874** | **0.985** | 0.891 | 0.837 | 0.863 |

### Cost-tuned threshold

| Model | Threshold | Frauds caught | Frauds missed | False alarms | Precision | Recall |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.991 | 83 | 15 | 78 | 0.516 | 0.847 |
| Random Forest | 0.035 | 88 | 10 | 100 | 0.468 | 0.898 |
| **XGBoost** | 0.0187 | 87 | 11 | 89 | 0.494 | 0.888 |

**Best model: XGBoost** (highest PR-AUC and ROC-AUC on the test set).

Tuning the threshold trades precision for recall. Lowering it catches more fraud (recall rises from 0.84 to 0.89) at the cost of more false alarms. The right setting depends on the real cost of a missed fraud versus a declined legitimate transaction.

`V14`, `V10` and `V4` are the most influential features. Because the features are PCA-anonymized, they cannot be interpreted in business terms.

## Demo app

A Streamlit app lets you upload transactions in the same format as `creditcard.csv`, adjust the decision threshold, view the highest-risk transactions and download the scored file.

<!-- Add a screenshot: ![App screenshot](reports/app_screenshot.png) -->

## Project structure

```
fraud-detection/
├── app.py                      # Streamlit demo
├── train.py                    # SQL load, training, evaluation, threshold tuning
├── requirements.txt
├── sql/
│   ├── schema.sql              # table definition
│   └── analysis.sql            # EDA and data-loading queries
├── src/
│   ├── db.py                   # SQLite helpers
│   ├── features.py             # feature engineering
│   └── make_sample_data.py     # synthetic data for pipeline testing only
└── reports/
    ├── pr_curves.png           # precision-recall curves (test set)
    ├── feature_importance.png  # top features of the best model
    ├── results.json            # all test-set metrics
    └── eda_*.csv               # SQL analysis outputs
```

## How to run

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download creditcard.csv from Kaggle into data/

# 4. Train and evaluate
python train.py --csv data/creditcard.csv

# 5. Launch the demo app
streamlit run app.py
```

Optional: `python train.py --csv data/creditcard.csv --fn-cost 100 --fp-cost 5` to change the cost assumptions.

## Limitations

- The test set contains only 98 frauds, so small differences between models (for example Random Forest vs XGBoost after cost tuning) are within noise.
- The threshold is tuned on a validation set with few frauds, so very low thresholds such as 0.0187 may not be stable.
- The 100:5 cost ratio is an assumption, not real bank data.
- Features are anonymized, so the model's decisions cannot be explained in business terms.
- The data is from 2013 and only covers two days, so real-world performance would differ.
- The demo app should be tested with held-out data. Uploading rows the model was trained on gives overly optimistic scores.

## Possible improvements

- Compare SMOTE and undersampling against class weights
- Add SHAP explanations
- Tune hyperparameters with Optuna
- Use a time-based train/test split
- Add rolling per-card features with SQL window functions

## Tech stack

Python, SQL (SQLite), pandas, scikit-learn, XGBoost, matplotlib, Streamlit
