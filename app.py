"""Live scoring demo. Run: streamlit run app.py"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

b = joblib.load("model.joblib")
m, cal, feats = b["model"], b["cal"], b["feats"]
st.title("Sleigh Payment Heist: fraud scorer")
fee = st.slider("Review fee per alert (EUR)", 1.0, 50.0, float(b["fee"]), 1.0)


def score(path):
    d = pd.read_csv(path)
    d["LogAmount"] = np.log1p(d["Amount"])
    p = np.clip(m.predict_proba(d[feats])[:, 1], 1e-7, 1 - 1e-7)
    d["fraud_probability"] = cal.predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]
    d["expected_loss"] = d.fraud_probability * d.Amount
    d["ALERT"] = d.expected_loss > (1 - d.fraud_probability) * fee
    return d


COLS = ["Amount", "fraud_probability", "expected_loss", "ALERT", "Class"]
demo_tab, queue_tab = st.tabs(["10 test transactions", "Review queue"])

with demo_tab:
    d = score("demo10.csv")
    st.dataframe(d[COLS])
    i = st.selectbox("Explain transaction (row)", d.index)
    c = m.get_booster().predict(xgb.DMatrix(d.loc[[i], feats]), pred_contribs=True)[0][:-1]
    st.caption("SHAP contributions (positive pushes toward fraud)")
    st.bar_chart(pd.Series(c, feats).sort_values(key=abs, ascending=False).head(8))

with queue_tab:
    t = score("test.csv")
    t["day"] = (t.Time // 86400).astype(int) + 1
    q = (t[t.ALERT].sort_values("expected_loss", ascending=False)
         .groupby("day").head(50))
    a, b_, c_ = st.columns(3)
    a.metric("Alerts in queue", len(q))
    b_.metric("Frauds in queue", f"{int(q.Class.sum())} of {int(t.Class.sum())}")
    missed = t.Amount[(t.Class == 1) & ~t.index.isin(q.index)].sum()
    c_.metric("Total cost (EUR)", f"{missed + fee * (q.Class == 0).sum():,.0f}")
    st.dataframe(q[["day"] + COLS])
