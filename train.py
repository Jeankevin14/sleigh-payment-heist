"""Sleigh Payment Heist: train, pick threshold by cost, stress test.
Run: python train.py creditcard.csv
"""
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

FEE = 5.0  # assumed review cost per false alarm (EUR). State this to judges.
V = [f"V{i}" for i in range(1, 29)]
FEATS = V + ["LogAmount"]


def prep(d):
    d = d.copy()
    d["LogAmount"] = np.log1p(d["Amount"])
    return d


def cost(y, amt, flag):
    missed = amt[(y == 1) & ~flag].sum()
    false_alarms = ((y == 0) & flag).sum()
    return missed + FEE * false_alarms


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


df = prep(pd.read_csv(sys.argv[1]).sort_values("Time").reset_index(drop=True))
n = len(df)
# Split by time: 60% train, 20% validation (tuning), 20% test (report only)
train, val, test = df[:int(.6 * n)], df[int(.6 * n):int(.8 * n)], df[int(.8 * n):]
print("frauds train/val/test:", train.Class.sum(), val.Class.sum(), test.Class.sum())

models = {
    "LogReg (baseline)": make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
    "XGBoost weighted": XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, scale_pos_weight=10, eval_metric="aucpr",
        random_state=42),
}

y_val, a_val = val.Class.values, val.Amount.values
y, amt = test.Class.values, test.Amount.values
rows = [["No detector", None, None, cost(y, amt, np.zeros(len(y), bool)), 0, 0]]
fitted = {}
plt.figure(figsize=(7, 5))


def add(name, ap, rule, flag):
    tp = (flag & (y == 1)).sum()
    rows.append([f"{name} | {rule}", ap, tp / max(y.sum(), 1),
                 cost(y, amt, flag), int(flag.sum()), tp / max(flag.sum(), 1)])


for name, m in models.items():
    m.fit(train[FEATS], train.Class)
    pv = m.predict_proba(val[FEATS])[:, 1]
    pt = m.predict_proba(test[FEATS])[:, 1]
    # threshold chosen on validation only
    grid = np.unique(np.quantile(pv, np.linspace(0.9, 1, 2000)))
    thr = min(grid, key=lambda t: cost(y_val, a_val, pv >= t))
    # calibrate, then alert when expected loss beats expected review cost
    cal = LogisticRegression(C=1e6).fit(logit(pv), y_val)
    ct = cal.predict_proba(logit(pt))[:, 1]

    ap = average_precision_score(y, pt)
    add(name, ap, "threshold 0.5", pt >= 0.5)
    add(name, ap, "best cost threshold", pt >= thr)
    add(name, ap, "per-transaction cost rule", ct * amt > (1 - ct) * FEE)
    fitted[name] = {"model": m, "cal": cal, "thr": float(thr)}
    pr, rc, _ = precision_recall_curve(y, pt)
    plt.plot(rc, pr, label=f"{name} (PR-AUC {ap:.3f})")

plt.xlabel("Recall"); plt.ylabel("Precision"); plt.legend()
plt.title("Precision-recall on later test period")
plt.savefig("pr_curve.png", dpi=150); plt.close()

table = pd.DataFrame(rows, columns=["setup", "PR_AUC", "recall", "cost_EUR",
                                    "alerts", "precision"])
table.to_csv("cost_table.csv", index=False)
print(table.round(3).to_string(index=False))

# Grinch test: disguise test frauds, measure recall at the SAME threshold
best = fitted["XGBoost weighted"]
m, thr = best["model"], best["thr"]
top = [f for f in pd.Series(m.feature_importances_, FEATS)
       .sort_values(ascending=False).index if f != "LogAmount"]
typical = train[train.Class == 0][FEATS].median()
fraud = test[test.Class == 1]


def recall(d):
    return float((m.predict_proba(d[FEATS])[:, 1] >= thr).mean())


grinch = []
for scale in [1.0, 0.5, 0.1]:
    for k in [0, 1, 3, 5, 10]:
        d = fraud.copy()
        d["Amount"] *= scale
        d = prep(d)
        for f in top[:k]:
            d[f] = typical[f]
        grinch.append([scale, k, recall(d)])
g = pd.DataFrame(grinch, columns=["amount_scale", "features_copied", "recall"])
g.to_csv("grinch.csv", index=False)
g.pivot(index="features_copied", columns="amount_scale", values="recall") \
    .plot(marker="o", figsize=(7, 5))
plt.ylabel("Recall"); plt.title("Grinch test: recall as fraud looks more normal")
plt.savefig("grinch.png", dpi=150); plt.close()
print(g.to_string(index=False))

# 10 demo transactions (hand-picked mix of 5 fraud + 5 normal from test)
pd.concat([fraud.sample(min(5, len(fraud)), random_state=1),
           test[test.Class == 0].sample(5, random_state=1)]) \
    .sample(frac=1, random_state=2).to_csv("demo10.csv", index=False)
joblib.dump({**best, "fee": FEE, "feats": FEATS}, "model.joblib")
test.to_csv("test.csv", index=False)
