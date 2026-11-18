# Regenerate slide figures with English labels into outputs/figures/slides/.
# Same data sources as the original (Spanish) figures: metrics CSVs + merged_raw.parquet.
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import plain
MET = os.path.join(ROOT, "outputs", "metrics")
OUT = os.path.join(ROOT, "outputs", "figures", "slides")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, ORANGE, GREY = "#1f77b4", "#d95f02", "#888888"

# 1) Correlation with churn (top 20 |r|) -------------------------------------
df = pd.read_parquet(os.path.join(ROOT, "data", "processed", "merged_raw.parquet"))
num = df.select_dtypes(include=["number"])
corr = num.corr(numeric_only=True)["churn"].drop("churn").dropna()
corr = corr[[i for i in corr.index if "Customer_ID" not in i]]
top = corr.abs().sort_values(ascending=False).head(20)
vals = corr[top.index].sort_values()
fig, ax = plt.subplots(figsize=(7.2, 5.6))
colors = [ORANGE if f == "eqpdays" else BLUE for f in vals.index]
ax.barh(range(len(vals)), vals.values, color=colors)
ax.set_yticks(range(len(vals))); ax.set_yticklabels(vals.index, fontsize=8.5)
ax.set_xlabel("Pearson r with churn")
ax.set_title("Correlation with churn (top 20 |r|)")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "corr_churn.png")); plt.close(fig)

# 2) Churn rate by device age (eqpdays) ---------------------------------------
eq = df[["eqpdays", "churn"]].dropna()
bins = np.arange(0, eq["eqpdays"].max() + 100, 100)
eq["bin"] = pd.cut(eq["eqpdays"], bins)
rate = eq.groupby("bin", observed=True)["churn"].mean()
labels = [f"({int(iv.left)}, {int(iv.right)}]" for iv in rate.index]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.plot(range(len(rate)), rate.values, marker="o", ms=4, color=ORANGE)
ax.axhline(df["churn"].mean(), ls="--", color=GREY, lw=1, label=f"average ({df['churn'].mean():.3f})")
ax.set_xticks(range(len(rate))); ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=7.5)
ax.set_ylabel("Churn rate")
ax.set_title("Churn rate by device age (eqpdays)")
ax.legend(); ax.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "churn_by_eqpdays.png")); plt.close(fig)

# 3) Model comparison ----------------------------------------------------------
mc = pd.read_csv(os.path.join(MET, "model_comparison.csv"))
metrics = ["accuracy", "roc_auc", "precision", "recall", "f1"]
fig, ax = plt.subplots(figsize=(7.2, 4.6))
x = np.arange(len(mc)); w = 0.16
for i, m in enumerate(metrics):
    ax.bar(x + (i - 2) * w, mc[m], w, label=m, color=plt.cm.viridis(i / 4))
ax.set_xticks(x); ax.set_xticklabels(mc["model"], rotation=18, ha="right", fontsize=8.5)
ax.set_ylabel("Score"); ax.set_ylim(0.40, 0.80)
ax.set_title("Model comparison (30% holdout test set)")
ax.legend(fontsize=8, ncol=2); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "model_comparison.png")); plt.close(fig)

# 4) Lift & cumulative gain ----------------------------------------------------
lift = pd.read_csv(os.path.join(MET, "lift_by_decile.csv"))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.4))
base = lift["churn_rate"].mean()
a1.bar(range(len(lift)), lift["churn_rate"],
       color=[ORANGE if i == 0 else BLUE for i in range(len(lift))])
a1.axhline(0.495, ls="--", color=GREY, lw=1, label="base rate 0.496")
a1.set_xticks(range(len(lift))); a1.set_xticklabels([f"D{d}" for d in lift["decile"]], fontsize=8)
a1.set_ylabel("Actual churn rate"); a1.set_title("Actual churn by risk decile (XGBoost)")
a1.legend(fontsize=8); a1.grid(axis="y", alpha=0.3)
a2.plot(range(1, 11), lift["cum_capture"] * 100, marker="o", ms=4, color=ORANGE, label="model")
a2.plot([0, 10], [0, 100], ls="--", color=GREY, lw=1, label="random")
a2.set_xlabel("Deciles contacted (highest risk first)")
a2.set_ylabel("% of churners captured")
a2.set_title("Cumulative capture (gain curve)")
a2.legend(fontsize=8); a2.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "lift_gain.png")); plt.close(fig)

# 5) ROI sweep -----------------------------------------------------------------
roi = pd.read_csv(os.path.join(MET, "roi_sweep.csv"))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.4))
for scope, lbl, c in [("Modelo solo", "Model only (segmented offer)", BLUE),
                      ("Modelo + equipo >400 días (Device Refresh)", "Model + device >400d (Device Refresh)", ORANGE)]:
    s = roi[roi["scope"] == scope]
    a1.plot(s["target_pct"], s["net_impact"] / 1e6, marker="o", ms=4, label=lbl, color=c)
    a2.plot(s["target_pct"], s["roi"], marker="o", ms=4, label=lbl, color=c)
a1.set_xlabel("% of customer base contacted"); a1.set_ylabel("Net impact (USD millions)")
a1.set_title("Expected net impact vs targeting depth"); a1.legend(fontsize=8); a1.grid(alpha=0.3)
a2.set_xlabel("% of customer base contacted"); a2.set_ylabel("ROI (%)")
a2.set_title("ROI vs targeting depth"); a2.legend(fontsize=8); a2.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "roi_sweep.png")); plt.close(fig)

# 6) SHAP importance -----------------------------------------------------------
sh = pd.read_csv(os.path.join(MET, "shap_top20.csv")).sort_values("mean_abs_shap")
fig, ax = plt.subplots(figsize=(7.2, 5.6))
ax.barh(range(len(sh)), sh["mean_abs_shap"], color=BLUE)
ax.set_yticks(range(len(sh))); ax.set_yticklabels([plain(f) for f in sh["feature"]], fontsize=8.5)
ax.set_xlabel("Average impact on the risk score (mean |SHAP|)")
ax.set_title("Top 20 drivers of the churn score")
ax.grid(axis="x", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "shap_importance.png")); plt.close(fig)

# 7) ROI under realistic churn prevalence + profit-based targeting -------------
rp = pd.read_csv(os.path.join(MET, "roi_prevalence.csv"))
rp = rp[rp["success"] == 0.20]
pt = pd.read_csv(os.path.join(MET, "roi_profit_targeting.csv"))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.4))
for scen, lbl, c in [("Muestra tal cual (49.6%)", "Sample as-is (49.6% churn)", GREY),
                     ("Alta (6.1% - Centroamerica, America Movil Q2-25)", "6.1% churn (high-end benchmark)", ORANGE),
                     ("Media (3.0% - Mexico, America Movil Q2-25)", "3.0% churn (mid benchmark)", BLUE)]:
    s_ = rp[rp["scenario"] == scen]
    a1.plot(s_["depth_pct"], s_["net_impact"] / 1e3, marker="o", ms=4, label=lbl, color=c)
a1.axhline(0, color="black", lw=0.8)
a1.set_xlabel("% of ranking contacted (fixed-depth campaign)"); a1.set_ylabel("Net impact (USD thousands / 30 days)")
a1.set_title("Fixed top-N% campaign: pays only if churn is high"); a1.legend(fontsize=8); a1.grid(alpha=0.3)
offers = ["Device Refresh ($40)", "Credito de lealtad ($15)"]
names = ["Device Refresh ($40 offer)", "Loyalty credit ($15 offer)"]
w = 0.35
for i, (prev, c) in enumerate([("6.1%", ORANGE), ("3.0%", BLUE)]):
    v = [pt[(pt["prevalence"] == prev) & (pt["offer"] == o)]["net_impact"].iloc[0] / 1e3 for o in offers]
    bars = a2.bar(np.arange(2) + (i - 0.5) * w, v, w, color=c, label=f"{prev} churn")
    for b, val in zip(bars, v):
        a2.text(b.get_x() + b.get_width() / 2, val + 1, f"${val:.0f}k", ha="center", fontsize=8)
a2.set_xticks(range(2)); a2.set_xticklabels(names, fontsize=9)
a2.set_ylabel("Net impact (USD thousands / 30 days)")
a2.set_title("Profit-based targeting (contact only if EP > 0)"); a2.legend(fontsize=8); a2.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "roi_prevalence.png")); plt.close(fig)

print("EN figures written to", OUT, "->", sorted(os.listdir(OUT)))
