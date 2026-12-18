# Sleigh Payment Heist
Cost-based credit card fraud detection. HackNorth: Polar Edition, problem 1.2.

## Problem
492 of 284,807 transactions are fraud (492 / 284,807 = 0.1727%; the dataset page quotes 0.172%),
so accuracy is misleading. All results below are measured on the **test period only**:
56,962 transactions containing 75 of the 492 frauds. Do not read 56,962 as the dataset size.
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

On test, the chosen setup cuts losses by 65% against no detector. Logistic regression
with the per-transaction rule was slightly cheaper on test, but we do not select on test results.

### How the model and threshold were actually selected
- **Model choice is manual.** `train.py` fits and reports both models, but the line that picks the
  final model (`best = fitted["XGBoost weighted"]`) is hard-coded, not computed from validation scores.
  XGBoost has the higher PR-AUC (test 0.793 vs 0.747; validation 0.783 for XGBoost),
  and we did not select on test cost. A cleaner version would select programmatically on validation cost.
- **Threshold is computed on validation only.** `train.py` scores the validation period, tries a grid of thresholds
  (the top 10% of validation scores, 2,000 quantile steps) and keeps the one with the lowest validation cost.
  Saved threshold: **0.7137** (raw model score), validation cost EUR 4,490 against EUR 12,231 with no detector.
  Test data is never used to choose it.
- **Limits of that choice.** Validation has only 57 frauds, so the minimum is noisy. Cost is nearly flat
  (within 2% of the minimum) for thresholds from about 0.24 to 0.79, and on a 0.01 grid thresholds 0.74 to 0.79 are
  EUR 5 cheaper on validation (one fewer false alarm). We keep 0.7137 because changing it would mean changing the reported results.
- Other known limits: the review fee (EUR 5) is an assumption; `sort_values("Time")` is not a stable sort, so rows with
  identical `Time` may be ordered differently on another machine (costs were unaffected in our checks).

### Capped and uncapped results are different numbers
| | Frauds caught | Share of 75 | Money lost (EUR) | Alerts reviewed |
|---|---|---|---|---|
| Uncapped: every alert is reviewed | 56 of 75 | 75% | 2,713 | 63 |
| Capped: top 50 alerts per day reviewed | 48 of 75 | 64% | 2,690 | 50 |

A fraud team can only review so many alerts a day, so the review queue holds 50 alerts per day ranked by
fraud chance x amount. All 63 test alerts fall on one day, so the cap applies once and 13 alerts are not reviewed
(8 frauds worth about EUR 2 in total, and 5 genuine payments). Capped cost counts unreviewed alerts as unreviewed:
a missed fraud costs its amount and no review fee is paid. Uncapped is what the model flags; capped is what a
50-a-day team would actually see. They answer different questions and should not be compared as one metric.

### Uncertainty (bootstrap)
Re-drawing the 56,962 test payments with replacement 2,000 times (seed 0) at the same threshold gives 95% ranges of
**recall 65% to 85%**, **money lost EUR 564 to EUR 5,612** and **money saved 36% to 90%**.
These show how much the result depends on which 75 frauds fell in the test period. They are uncertainty estimates,
not guaranteed future performance, and say nothing about new fraud patterns or other banks.
Reproducibility: these figures come from the audit run. Re-running `evidence.py` gives 64% to 84% recall,
EUR 562 to EUR 5,796 and 35% to 90% saved (see `evidence.json`), so the exact end points depend on resampling details.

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

## Website (what is deployed)
`site/index.html` is a single static page deployed on Vercel (auto-deploys from `main`; `vercel.json` serves the `site` folder,
no build step). Architecture:
- **Scoring runs in the browser.** The trained XGBoost trees and calibration are exported into the page as JavaScript, along with
  TreeSHAP explanations. No Python server runs in production. The browser scores matched Python to within about 1e-6 when checked.
- **Supabase** provides sign-in, the `profiles`, `cases` and `alerts` tables, and row level security (`schema.sql`).
  New accounts get the role "Fraud analyst"; all signed-in users can read and write cases.
- Pages: Dashboard, Check payment, Alerts (capped queue), Investigate, Reports (cost against threshold, precision-recall
  point, uncertainty), Users. A rupee/euro switch converts for display only (98.39 per euro, an undated rate; the data is in euros).
- The page embeds a snapshot of the model. Retraining (`train.py`) does not update the site automatically.
- `app.py` is an older Streamlit demo (not deployed) with the Live check, Review list and Grinch test.
- `evidence.py` re-computes the dataset counts, cost curves, precision-recall point, capped queue and bootstrap from
  `model.joblib`, `test.csv` and `creditcard.csv` without retraining, and writes `evidence.json` (used by the Reports page).

## Demo
10 test transactions (a chosen mix of 5 fraud and 5 normal) with SHAP
explanations, and a review queue of the top 50 alerts per day.

## Run
1. Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) into this folder.
2. `pip install -r requirements.txt`
3. `python train.py creditcard.csv`
4. `python -m streamlit run app.py` (older demo), or open `site/index.html` through a static server for the website
5. Optional: `python evidence.py . creditcard.csv` to regenerate `evidence.json`

## Next steps
- Choose the model in code from validation cost, not by hand.
- Repeat the evaluation on several rolling time splits to reduce noise (only 75 test frauds).
- Train against disguised frauds and add signals that are hard to fake (device, location, history), because the Grinch test shows recall falls to 23% when one key clue is faked.
- The Reports page has a review-fee slider (EUR 1 to 50) that recomputes the validation cost curve for other fees. The saved threshold stays at the EUR 5 choice.

## Limitations
- V1-V28 are anonymised, so explanations cannot say what a feature means.
- The data covers only two days, from one set of European card transactions in 2013.
- Only 492 frauds in total (57 in validation, 75 in test), so every number is noisy (see the bootstrap ranges).
- Test results come from one fixed split, not repeated or rolling evaluation.
- The review fee is assumed.

## Data
ULB / Worldline Credit Card Fraud Detection, DbCL v1.0.
