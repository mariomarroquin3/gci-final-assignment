"""Do the data-handling fixes from data_quality.py change model quality? 5-fold CV, same folds for every variant.
Entrada: data/processed/model_matrix.parquet, merged_raw.parquet
Salida: outputs/metrics/handling_cv.csv (per fold) + handling_cv_summary.csv

XGBoost   current matrix  vs  + data-quality flags and invalid values fixed
LogReg    current matrix  vs  + flags, invalid values fixed, signed log transform and p1/p99 winsorizing
          (fitted inside each training fold, so the validation fold never informs the clipping limits)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from common import MET, SEED, XGB_PARAMS, load_model_matrix, load_raw

X0, y = load_model_matrix()
if "zero_usage_paid" in X0.columns:
    raise SystemExit("model_matrix already contains the DQ fixes: this comparison needs the pre-fix matrix "
                     "(see EXPERIMENTS.md #13 for the recorded result)")
raw = load_raw()
assert (raw.index == X0.index).all()


def quality_flags(raw):
    f = pd.DataFrame(index=raw.index)
    f["usage_missing"] = raw["rev_Mean"].isna().astype(int)
    f["change_missing"] = (raw["change_mou"].isna() & raw["rev_Mean"].notna()).astype(int)
    f["price_missing"] = raw["hnd_price"].isna().astype(int)
    f["demo_block_missing"] = raw["truck"].isna().astype(int)
    f["zero_usage_paid"] = ((raw["mou_Mean"] == 0) & (raw["rev_Mean"] > 0)).astype(int)
    f["low_usage"] = (raw["mou_Mean"] < 10).astype(int)
    return f


X1 = X0.copy()
for c in ["eqpdays", "rev_Mean", "totmrc_Mean"]:
    X1[c] = X1[c].clip(lower=0)
X1 = X1.join(quality_flags(raw))

skewed = [c for c in X0.columns if X0[c].nunique() > 20 and not c.endswith("_was_missing")]


def linear_prep(tr, va):
    tr, va = tr.copy(), va.copy()
    lo, hi = tr[skewed].quantile(0.01), tr[skewed].quantile(0.99)
    for d in (tr, va):
        d[skewed] = d[skewed].clip(lo, hi, axis=1)
        d[skewed] = np.sign(d[skewed]) * np.log1p(d[skewed].abs())
    sc = StandardScaler().fit(tr)
    return sc.transform(tr), sc.transform(va)


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows = []
for fold, (tr, va) in enumerate(cv.split(X0, y)):
    ytr, yva = y.iloc[tr], y.iloc[va]
    for name, X in (("XGBoost current", X0), ("XGBoost + DQ fixes", X1)):
        m = XGBClassifier(**XGB_PARAMS, tree_method="hist").fit(X.iloc[tr], ytr)
        rows.append({"fold": fold, "variant": name, "auc": roc_auc_score(yva, m.predict_proba(X.iloc[va])[:, 1])})
    sc = StandardScaler().fit(X0.iloc[tr])
    m = LogisticRegression(max_iter=2000).fit(sc.transform(X0.iloc[tr]), ytr)
    rows.append({"fold": fold, "variant": "LogReg current", "auc": roc_auc_score(yva, m.predict_proba(sc.transform(X0.iloc[va]))[:, 1])})
    a, b = linear_prep(X1.iloc[tr], X1.iloc[va])
    m = LogisticRegression(max_iter=2000).fit(a, ytr)
    rows.append({"fold": fold, "variant": "LogReg + DQ fixes + log/winsorize", "auc": roc_auc_score(yva, m.predict_proba(b)[:, 1])})
    print("fold", fold, {r["variant"]: round(r["auc"], 4) for r in rows[-4:]}, flush=True)

res = pd.DataFrame(rows)
res.to_csv(MET / "handling_cv.csv", index=False)
piv = res.pivot(index="fold", columns="variant", values="auc")
summ = pd.DataFrame({"auc_mean": piv.mean(), "auc_std": piv.std()})
summ.loc["XGBoost + DQ fixes", "delta"] = (piv["XGBoost + DQ fixes"] - piv["XGBoost current"]).mean()
summ.loc["XGBoost + DQ fixes", "delta_se"] = (piv["XGBoost + DQ fixes"] - piv["XGBoost current"]).std() / np.sqrt(5)
d = piv["LogReg + DQ fixes + log/winsorize"] - piv["LogReg current"]
summ.loc["LogReg + DQ fixes + log/winsorize", "delta"] = d.mean()
summ.loc["LogReg + DQ fixes + log/winsorize", "delta_se"] = d.std() / np.sqrt(5)
summ.round(4).to_csv(MET / "handling_cv_summary.csv")
print(summ.round(4).to_string())
