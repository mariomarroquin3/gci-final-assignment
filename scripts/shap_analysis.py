"""Interpretacion SHAP del modelo final - GCI Final Assignment.
Reentrena XGBoost con la config final (seed 42) y genera:
- outputs/figures/modeling/shap_importance.png (top 20 |SHAP| medio)
- outputs/figures/modeling/shap_beeswarm.png
- outputs/metrics/shap_top20.csv
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
from pathlib import Path
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

SEED = 42
BASE = Path(__file__).resolve().parent.parent
FIG = BASE / "outputs/figures/modeling"
MET = BASE / "outputs/metrics"

df = pd.read_parquet(BASE / "data/processed/model_matrix.parquet")
X = df.drop(columns=["churn", "Customer_ID"])
y = df["churn"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)

m = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8,
                  eval_metric="logloss", random_state=SEED, n_jobs=-1)
m.fit(X_tr, y_tr)

explainer = shap.TreeExplainer(m)
sv = explainer.shap_values(X_te.iloc[:5000])

imp = pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(sv).mean(axis=0)})
imp = imp.sort_values("mean_abs_shap", ascending=False)
imp.head(20).to_csv(MET / "shap_top20.csv", index=False)
print(imp.head(20).round(4).to_string(index=False))

top = imp.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(top["feature"], top["mean_abs_shap"], color="#2c7fb0")
ax.set_xlabel("|SHAP| medio (impacto en el score)")
ax.set_title("Top 20 drivers del modelo de churn (XGBoost + SHAP)")
fig.tight_layout()
fig.savefig(FIG / "shap_importance.png", dpi=150)
plt.close(fig)

shap.summary_plot(sv, X_te.iloc[:5000], max_display=20, show=False)
fig = plt.gcf()
fig.set_size_inches(9, 7)
fig.tight_layout()
fig.savefig(FIG / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
plt.close("all")
print("\nOK -> shap_importance.png / shap_beeswarm.png / shap_top20.csv")
