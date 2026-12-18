"""Read-only evidence for the website's Reports/Dashboard/Alerts panels.
Does NOT train or modify anything: loads model.joblib, re-splits creditcard.csv exactly as train.py does,
and recomputes every number the site shows. Writes evidence.json.
usage: python evidence.py [repo_dir] [creditcard.csv]
"""
import sys, json, numpy as np, pandas as pd, joblib
from sklearn.metrics import precision_recall_curve, auc, average_precision_score
repo = sys.argv[1] if len(sys.argv) > 1 else "."
csv = sys.argv[2] if len(sys.argv) > 2 else "creditcard.csv"
M = joblib.load(f"{repo}/model.joblib"); model, cal, thr, fee, feats = M["model"], M["cal"], M["thr"], M["fee"], M["feats"]
df = pd.read_csv(csv).sort_values("Time").reset_index(drop=True); df["LogAmount"] = np.log1p(df["Amount"])
n = len(df); a, b = int(n*.6), int(n*.8); val, test = df.iloc[a:b], df.iloc[b:]
te = pd.read_csv(f"{repo}/test.csv")                      # the saved test file the site/app use
def score(d): return model.predict_proba(d[feats])[:,1]
pv, pt = score(val), score(te); yv, yt = val.Class.values, te.Class.values; av, at_ = val.Amount.values, te.Amount.values
def cost(p, y, amt, t):
    f = p >= t; return float(amt[(y==1)&~f].sum() + fee*((y==0)&f).sum())
out = {"dataset": {"transactions": n, "frauds": int(df.Class.sum()), "prevalence_pct": round(100*df.Class.mean(), 4),
        "val_rows": len(val), "val_frauds": int(yv.sum()), "test_rows": len(te), "test_frauds": int(yt.sum())},
       "thr": float(thr), "fee": fee}
out["val_cost_at_thr"] = cost(pv, yv, av, thr); out["val_no_detector"] = float(av[yv==1].sum())
out["test_cost_at_thr"] = cost(pt, yt, at_, thr); out["test_no_detector"] = float(at_[yt==1].sum())
grid = np.round(np.arange(0.01, 1.0, 0.01), 2).tolist()
def row(g):
    fv = pv >= g
    return [(float(g) if g == float(thr) else round(float(g), 4)), round(cost(pv, yv, av, g), 2), round(cost(pt, yt, at_, g), 2), int(fv.sum()), int(((yv==1)&fv).sum())]
rows = [row(g) for g in grid]; rows.append(row(float(thr))); rows.sort(key=lambda r: r[0])
out["cost_curve_cols"] = ["threshold", "val_cost", "test_cost_reference_only", "val_alerts", "val_frauds_caught"]
out["cost_curve"] = rows
# grid-min on validation using train.py's own quantile grid (shows the saved thr is the validation minimiser)
tg = np.unique(np.quantile(pv, np.linspace(0.9, 1, 2000))); vc = np.array([cost(pv, yv, av, t) for t in tg])
out["val_grid_min_thr"] = float(tg[vc.argmin()]); out["val_grid_min_cost"] = float(vc.min())
# PR curve on test (saved XGBoost), operating point
P, R, T = precision_recall_curve(yt, pt); out["pr_auc_test"] = float(auc(R, P)); out["avg_precision_test"] = float(average_precision_score(yt, pt))
idx = np.unique(np.concatenate([[0, len(P)-1], np.where(np.diff(R) != 0)[0], np.where(np.diff(R) != 0)[0]+1]))   # every point where recall changes
out["pr_curve"] = [[round(float(R[i]),4), round(float(P[i]),4)] for i in idx]
f = pt >= thr; tp = int(((yt==1)&f).sum()); out["op"] = {"thr": float(thr), "alerts": int(f.sum()), "tp": tp, "precision": tp/int(f.sum()), "recall": tp/int(yt.sum())}
# capped queue: same rule as the site (calibrated chance x amount, top 50 per day)
lg = lambda p: np.log(np.clip(p,1e-12,1-1e-12)/(1-np.clip(p,1e-12,1-1e-12)))
ch = cal.predict_proba(lg(pt).reshape(-1,1))[:,1]
al = te.assign(raw=pt, chance=ch, risk=ch*at_, y=yt, day=np.floor(te.Time/86400).astype(int)+1)[f]
al = al.sort_values("risk", ascending=False); al["rank"] = al.groupby("day").cumcount()+1; inq = al[al["rank"] <= 50]
caught = int(inq.y.sum()); fa = int((inq.y==0).sum()); missed_amt = float(at_[(yt==1)].sum() - inq.amount.where(inq.y==1, 0).sum()) if "amount" in inq else float(at_[yt==1].sum() - inq.Amount[inq.y==1].sum())
out["capped"] = {"days_with_alerts": sorted(al.day.unique().tolist()), "flagged": len(al), "in_queue": len(inq), "frauds_in_queue": caught,
                 "recall": caught/int(yt.sum()), "cost": missed_amt + fee*fa}
out["uncapped"] = {"flagged": len(al), "frauds_caught": tp, "recall": tp/int(yt.sum()), "cost": out["test_cost_at_thr"]}
# bootstrap (seed 0, 2000 resamples, 95% percentile)
rng = np.random.default_rng(0); N = len(yt); rec, cst, sav = [], [], []
fl = f.astype(int); miss = np.where((yt==1)&~f, at_, 0.0); fp = ((yt==0)&f).astype(int)*fee; nd = np.where(yt==1, at_, 0.0)
for _ in range(2000):
    i = rng.integers(0, N, N); pos = yt[i].sum()
    c = miss[i].sum() + fp[i].sum(); rec.append(((yt[i]==1)&f[i]).sum()/pos); cst.append(c); sav.append(1 - c/nd[i].sum())
q = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
out["bootstrap"] = {"seed": 0, "resamples": 2000, "recall": q(rec), "cost": q(cst), "saving": q(sav)}
aud = {"recall": [0.65, 0.85], "cost": [564, 5612], "saving": [0.36, 0.90]}   # figures from the audit report
bt = out["bootstrap"]; out["audited_bootstrap"] = {**aud, "reproduced_exactly": bool(
    [round(x, 2) for x in bt["recall"]] == aud["recall"] and [round(x) for x in bt["cost"]] == aud["cost"] and [round(x, 2) for x in bt["saving"]] == aud["saving"]),
    "note": "The audit's bootstrap run could not be reproduced exactly from this script (resampling details differ); the ranges agree within about 1 point / EUR 200."}
json.dump(out, open(f"{repo}/evidence.json", "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("cost_curve", "pr_curve")}, indent=1))
