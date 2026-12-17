# Sleigh Payment Heist
Cost-based credit card fraud detection. HackNorth: Polar Edition, problem 1.2.

## Problem
492 of 284,807 transactions are fraud (0.172%), so accuracy is misleading.
We choose alerts by money lost: a missed fraud costs its amount, a false alarm
costs a review fee (our assumption: EUR 5).

## Approach
- Split by time: 60% train, 20% validation, 20% test
- Baseline: logistic regression with class weights
- Model: XGBoost with class weighting
- Thresholds and calibration are set on validation data only
- Compare a fixed cost-based threshold with a per-transaction rule
  (alert when expected loss exceeds expected review cost)

## Results (later test period)
75 frauds in the test period.

| Setup | PR-AUC | Recall | Alerts | Cost (EUR) |
|---|---|---|---|---|
| No detector | - | 0% | 0 | 7,729 |
| Logistic regression, threshold 0.5 | 0.747 | 89% | 1,588 | 9,946 |
| Logistic regression, cost threshold | 0.747 | 69% | 64 | 3,066 |
| Logistic regression, per-transaction rule | 0.747 | 65% | 78 | 2,553 |
| **XGBoost, cost threshold (chosen)** | **0.793** | **75%** | **63** | **2,713** |
| XGBoost, per-transaction rule | 0.793 | 64% | 106 | 2,936 |

The chosen setup was selected on validation data. On test it cuts
losses by 65% against no detector. Logistic regression with the per-transaction
rule was slightly cheaper on test, but we do not select on test results.
The demo app uses the chosen cost threshold.

![Precision-recall curve](pr_curve.png)

## Grinch test
We shrink fraud amounts and copy typical values into important features,
keeping the same threshold.

![Grinch test](grinch.png)

| Important features copied | 0 | 1 | 3 or more |
|---|---|---|---|
| Recall | 75% | 23% | 0% |

Shrinking amounts barely changed recall. Copying typical values into the three
most important features hid every fraud. This is a strong attack that assumes
the fraudster can control these features.

## Demo
10 test transactions (a chosen mix of 5 fraud and 5 normal) with SHAP
explanations, and a review queue of the top 50 alerts per day.

## Run
1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into this folder.
2. `pip install -r requirements.txt`
3. `python train.py creditcard.csv`
4. `streamlit run app.py`

## Limitations
- V1-V28 are anonymised, so explanations cannot say what a feature means.
- The data covers only two days.
- The review fee is assumed.

## Data
ULB / Worldline Credit Card Fraud Detection, DbCL v1.0.
