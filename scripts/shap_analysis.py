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
from xgboost import XGBClassifier

from common import BASE, XGB_PARAMS, load_split

FIG = BASE / "outputs/figures/modeling"
MET = BASE / "outputs/metrics"

X_tr, X_te, y_tr, y_te = load_split()
X = X_tr

m = XGBClassifier(**XGB_PARAMS)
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
