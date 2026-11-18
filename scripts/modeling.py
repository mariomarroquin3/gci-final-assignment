"""Modelado comparativo - GCI Final Assignment.
Entrada: data/processed/model_matrix.parquet
Salida: outputs/metrics/model_comparison.csv, outputs/metrics/lift_by_decile.csv,
        outputs/figures/modeling/*.png, outputs/metrics/modeling_summary.txt
Uso: uv run python scripts/modeling.py
"""
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from common import SEED, BASE, XGB_PARAMS, load_model_matrix, split, bootstrap_ci
from lightgbm import LGBMClassifier

FIG = BASE / "outputs/figures/modeling"
FIG.mkdir(parents=True, exist_ok=True)
MET = BASE / "outputs/metrics"

X, y = load_model_matrix()
X_tr, X_te, y_tr, y_te = split(X, y)
print(f"train {X_tr.shape} / test {X_te.shape}")

models = {
    "Baseline (moda)": DummyClassifier(strategy="most_frequent", random_state=SEED),
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
    "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
    "XGBoost": XGBClassifier(**XGB_PARAMS),
    "LightGBM": LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                               subsample=0.8, colsample_bytree=0.8,
                               random_state=SEED, n_jobs=-1, verbose=-1),
}

# escalado solo para LogReg
scaler = StandardScaler()
X_tr_s = scaler.fit_transform(X_tr)
X_te_s = scaler.transform(X_te)

# Model selection uses 5-fold CV on the TRAIN set only; the test set is scored once, after choosing.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_auc = {}
for name, m in models.items():
    est = make_pipeline(StandardScaler(), m) if name == "Logistic Regression" else m
    s = cross_val_score(est, X_tr, y_tr, cv=cv, scoring="roc_auc")
    cv_auc[name] = (float(s.mean()), float(s.std()))
    print(f"{name:22s} CV AUC {s.mean():.4f} +/- {s.std():.4f}", flush=True)

rows, probas = [], {}
for name, m in models.items():
    if name == "Logistic Regression":
        m.fit(X_tr_s, y_tr)
        p = m.predict_proba(X_te_s)[:, 1]
    else:
        m.fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, 1] if hasattr(m, "predict_proba") else m.predict(X_te)
    probas[name] = p
    pred = (p >= 0.5).astype(int)
    rows.append({
        "model": name,
        "cv_auc_mean": round(cv_auc[name][0], 4),
        "cv_auc_std": round(cv_auc[name][1], 4),
        "accuracy": round(accuracy_score(y_te, pred), 4),
        "roc_auc": round(roc_auc_score(y_te, p), 4),
        "precision": round(precision_score(y_te, pred), 4),
        "recall": round(recall_score(y_te, pred), 4),
        "f1": round(f1_score(y_te, pred), 4),
    })
    print(f"{name:22s} done")

comp = pd.DataFrame(rows)
comp.to_csv(MET / "model_comparison.csv", index=False)
print(comp.to_string(index=False))

# ---------- Lift por decil (mejor modelo por AUC) ----------
best = comp.loc[comp["cv_auc_mean"].idxmax(), "model"]
print(f"\nMejor modelo por CV-AUC (train): {best}")
p_best = probas[best]

lift = pd.DataFrame({"y": y_te.values, "p": p_best})
lift["decile"] = pd.qcut(lift["p"], 10, labels=False, duplicates="drop")
dec = lift.groupby("decile").agg(n=("y", "size"), churn_rate=("y", "mean"), avg_score=("p", "mean"))
dec = dec.sort_index(ascending=False)  # decil 9 = mayor riesgo
dec["cum_churners"] = dec["churn_rate"] * dec["n"]
dec["cum_churners"] = dec["cum_churners"].cumsum()
dec["cum_capture"] = dec["cum_churners"] / (lift["y"].sum())
dec.to_csv(MET / "lift_by_decile.csv")
print(dec.round(3).to_string())

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
labels = [f"D{i}" for i in dec.index]
ax.bar(labels, dec["churn_rate"], color=["#d95f02" if i >= 8 else "#2c7fb0" for i in dec.index])
ax.axhline(y_te.mean(), color="gray", ls="--", label=f"promedio {y_te.mean():.3f}")
ax.set_ylabel("Churn rate real")
ax.set_title(f"Churn real por decil de riesgo ({best})")
ax.legend()
ax = axes[1]
ax.plot(range(1, len(dec) + 1), dec["cum_capture"] * 100, marker="o", color="#d95f02")
ax.plot([0, 10], [0, 100], color="gray", ls="--", label="aleatorio")
ax.set_xlabel("Deciles contactados (de mayor a menor riesgo)")
ax.set_ylabel("% churners capturados")
ax.set_title("Curva de captura acumulada (gain)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "lift_gain.png", dpi=150)
plt.close(fig)

# ---------- Comparación de modelos (figura) ----------
fig, ax = plt.subplots(figsize=(9, 5))
comp_plot = comp.set_index("model")[["accuracy", "roc_auc", "precision", "recall", "f1"]]
comp_plot.plot.bar(ax=ax, colormap="viridis")
ax.set_ylim(0.4, 0.8)
ax.set_ylabel("Score")
ax.set_title("Comparación de modelos (test set, 30%)")
ax.legend(loc="lower right")
plt.xticks(rotation=20, ha="right")
fig.tight_layout()
fig.savefig(FIG / "model_comparison.png", dpi=150)
plt.close(fig)

# ---------- Guardar scores para ROI ----------
np.save(BASE / "data/processed/test_scores.npy", p_best)
y_te.to_frame().assign(score=p_best).to_parquet(BASE / "data/processed/test_scored.parquet", index=True)
with open(MET / "best_model.txt", "w") as f:
    f.write(best)
ci = bootstrap_ci(y_te, p_best)
ci.update({"model": best, "test_auc": round(float(roc_auc_score(y_te, p_best)), 4),
           "top_decile_precision": round(float(dec.loc[dec.index.max(), "churn_rate"]), 4)})
(MET / "best_model_ci.json").write_text(json.dumps(ci, indent=2))
print("Test AUC 95% CI:", ci["auc_ci"], "| top-decile precision CI:", ci["top_decile_precision_ci"])

print("\nArtefactos guardados en outputs/ y data/processed/")
