"""Do feature/encoding changes move the AUC beyond noise? 5x2 repeated stratified CV, same folds for all variants.
Entrada: data/processed/model_matrix.parquet, data/processed/merged_raw.parquet
Salida: outputs/metrics/cv_variants.csv (per-fold AUC) + outputs/metrics/cv_variants.txt (summary)

V0  current model matrix (one-hot, median-imputed, 228 columns)
V1  V0 + tenure window 11-13 / <11, near-zero usage, device-age-per-tenure features
V2  raw columns with native categoricals and no imputation (+ the V1 and engineered features)
Result (see EXPERIMENTS.md #9): differences are within noise (SE ~0.0003-0.0005), so the model side is saturated.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from xgboost import XGBClassifier

from common import MET, SEED, XGB_PARAMS, load_model_matrix, load_raw

X0, y = load_model_matrix()
raw = load_raw()

X1 = X0.copy()
X1["tenure_11_13"] = X1["months"].between(11, 13).astype(int)
X1["tenure_lt_11"] = (X1["months"] < 11).astype(int)
X1["low_usage"] = (X1["mou_Mean"] < 10).astype(int)
X1["eq_per_month"] = X1["eqpdays"] / (X1["months"] * 30.4 + 1)
X1["eq_gt_tenure"] = (X1["eqpdays"] > X1["months"] * 30.4).astype(int)

R = raw.drop(columns=["churn", "Customer_ID"]).copy()
for c in R.select_dtypes(exclude="number"):
    R[c] = R[c].astype("category")
engineered = ["tenure_11_13", "tenure_lt_11", "low_usage", "eq_per_month", "eq_gt_tenure", "old_device",
              "usage_decline", "rev_intensity", "care_rate", "fail_rate", "mou_momentum", "rev_momentum",
              "overage_ratio"]
for c in engineered:
    R[c] = X1[c]

variants = {"V0 current (one-hot, 228 cols)": (X0, False),
            "V1 + tenure/usage/device-age features": (X1, False),
            "V2 native categoricals, no imputation": (R, True)}
params = {**XGB_PARAMS, "tree_method": "hist"}
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=SEED)
res = {k: [] for k in variants}
for fold, (tr, va) in enumerate(cv.split(X0, y)):
    for name, (X, native) in variants.items():
        m = XGBClassifier(enable_categorical=native, **params).fit(X.iloc[tr], y.iloc[tr])
        res[name].append(roc_auc_score(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
    print("fold", fold, {k[:2]: round(v[-1], 4) for k, v in res.items()}, flush=True)

r = pd.DataFrame(res)
r.to_csv(MET / "cv_variants.csv", index=False)
base = r.iloc[:, 0]
lines = []
for k in r:
    d = r[k] - base
    lines.append(f"{k:42s} AUC {r[k].mean():.4f} +/- {r[k].std():.4f} | delta vs V0 {d.mean():+.4f} (SE {d.std() / np.sqrt(len(d)):.4f})")
(MET / "cv_variants.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
