# Sleigh Payment Heist
1. Download `creditcard.csv` (Kaggle mlg-ulb/creditcardfraud, or Zenodo) into this folder.
2. `pip install -r requirements.txt`
3. `python train.py creditcard.csv`  (writes cost_table.csv, pr_curve.png, grinch.csv/png, model.joblib, demo10.csv, test.csv)
4. `streamlit run app.py`

Notes: 60/20/20 split by time; thresholds and calibration use validation only.
Review fee of EUR 5 is our assumption. demo10.csv is a hand-picked 5 fraud + 5 normal mix.
