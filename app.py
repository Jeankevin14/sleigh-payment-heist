"""Live demo. Run: python -m streamlit run app.py"""
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="Sleigh Payment Heist", page_icon="🛷", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


b = load_model()
m, cal, feats, thr, fee = b["model"], b["cal"], b["feats"], b["thr"], b["fee"]


def score_rows(d):
    d = d.copy()
    d["LogAmount"] = np.log1p(d["Amount"])
    raw = m.predict_proba(d[feats])[:, 1]
    p = np.clip(raw, 1e-7, 1 - 1e-7)
    d["chance"] = cal.predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]
    d["alert"] = raw >= thr
    d["at_risk"] = d.chance * d.Amount
    return d


@st.cache_data
def score(path):
    return score_rows(pd.read_csv(path))


def table(d):
    return pd.DataFrame({
        "Payment": [f"#{i + 1}" for i in range(len(d))],
        "Amount": d.Amount.map("€{:,.2f}".format).values,
        "Fraud chance": d.chance.map("{:.1%}".format).values,
        "Our decision": np.where(d.alert, "🚨 Check it", "✅ Let it through"),
        "What really happened": np.where(d.Class == 1, "Fraud", "Honest"),
    })


test = score("test.csv")
fraud = test.Class == 1
without = test.Amount[fraud].sum()
with_us = test.Amount[fraud & ~test.alert].sum() + fee * (test.alert & ~fraud).sum()

st.title("🛷 Sleigh Payment Heist")
st.write("We find stolen card payments hidden among honest ones, "
         "and choose what to check based on **money lost**.")

a, c, d_ = st.columns(3)
a.metric("Money lost with no detector", f"€{without:,.0f}")
c.metric("Money lost with our detector", f"€{with_us:,.0f}")
d_.metric("Money saved", f"{1 - with_us / without:.0%}")
st.caption(f"Later test period: {len(test):,} payments, {int(fraud.sum())} frauds. "
           f"A missed fraud costs its amount. A false alarm costs €{fee:.0f} (our assumption).")

one, queue, grinch, proof = st.tabs(
    ["1. Live check", "2. Review list", "3. Can a thief hide?", "4. Proof"])

with one:
    raw_demo = pd.read_csv("demo10.csv")
    st.session_state.setdefault("n", 0)
    left, right = st.columns(2)
    if left.button("▶ Score next payment", type="primary",
                   disabled=st.session_state.n >= len(raw_demo)):
        st.session_state.n += 1
        st.rerun()
    if right.button("Start again"):
        st.session_state.n = 0
        st.rerun()

n = st.session_state.n
with one:
    st.progress(n / len(raw_demo), text=f"{n} of {len(raw_demo)} payments scored")
if n:
  with one:
    demo = score_rows(raw_demo.iloc[:n])
    i = n - 1
    r = demo.iloc[i]
    truth = "fraud" if r.Class == 1 else "honest"
    text = (f"Payment #{n}: €{r.Amount:,.2f}, fraud chance {r.chance:.1%}. "
            f"It was really **{truth}**.")
    if r.alert:
        st.error(f"🚨 **Check this payment.** {text}")
    else:
        st.success(f"✅ **Let it through.** {text}")
    st.dataframe(table(demo), hide_index=True)
    contrib = m.get_booster().predict(
        xgb.DMatrix(demo[feats].iloc[[i]]), pred_contribs=True)[0][:-1]
    s = pd.Series(contrib, feats).rename({"LogAmount": "Amount"})
    s = s[s.abs().sort_values(ascending=False).index[:6]]
    st.subheader("Why this score?")
    st.write("The six biggest clues. Names like V14 are hidden bank signals, "
             "kept secret to protect customers.")
    st.dataframe(pd.DataFrame({
        "Clue": s.index,
        "Effect": np.where(s > 0, "🔺 Looks more like fraud", "🔻 Looks more honest"),
        "Strength": s.abs().values,
    }), hide_index=True, column_config={
        "Strength": st.column_config.ProgressColumn(
            min_value=0, max_value=float(s.abs().max()), format="%.1f")})

with queue:
    st.write("A team can only check so many. These are the alerts with the "
             "**most money at risk**, up to 50 a day.")
    q = (test[test.alert].assign(day=test.Time // 86400)
         .sort_values("at_risk", ascending=False).groupby("day").head(50))
    x, y = st.columns(2)
    x.metric("Payments to check", len(q))
    y.metric("Real frauds among them", int(q.Class.sum()))
    st.dataframe(table(q), hide_index=True)

with grinch:
    st.write("We disguised real frauds by replacing their most important clues "
             "with normal values. How many do we still catch?")
    g = pd.read_csv("grinch.csv")
    g = g[g.amount_scale == 1.0]
    for col, (_, row) in zip(st.columns(len(g)), g.iterrows()):
        col.metric(f"Clues faked: {int(row.features_copied)}", f"{row.recall:.0%}")
    st.warning("Our weak spot: a thief who can fake a few key clues gets through.")

with proof:
    st.subheader("Precision and recall")
    st.write("**Recall** is the share of frauds we catch. **Precision** is the "
             "share of our alerts that are real. Higher and further right is better.")
    st.image("pr_curve.png", width=700)
    st.subheader("Cost table")
    t = pd.read_csv("cost_table.csv")
    st.dataframe(pd.DataFrame({
        "Method": t.setup,
        "Money lost": t.cost_EUR.map("€{:,.0f}".format),
        "Frauds caught": t.recall.map("{:.0%}".format),
        "Alerts": t.alerts,
    }), hide_index=True)
    st.caption("Our choice: XGBoost with the best cost threshold, "
               "selected on validation data, not on these test results.")
