"""Analisis profundo del modelo final - GCI Final Assignment.
1. Ablacion: cuanto aportan las 8 features de negocio propias.
2. Calibracion: reliability curve + Brier score (base vs isotonic).
3. Descomposicion del top decil: que palancas dominan en los clientes objetivo.
4. Fairness: AUC por subgrupos (area, income) - riesgo de sesgo.
5. Analisis de errores: perfil de falsos negativos vs verdaderos positivos.
Salida: outputs/metrics/deep_analysis.txt + outputs/figures/modeling/calibration.png
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss
from xgboost import XGBClassifier

SEED = 42
BASE = Path(__file__).resolve().parent.parent
FIG = BASE / "outputs/figures/modeling"
MET = BASE / "outputs/metrics"
out = []
def log(s=""):
    out.append(str(s)); print(s)

df = pd.read_parquet(BASE / "data/processed/model_matrix.parquet")
raw = pd.read_parquet(BASE / "data/processed/merged_raw.parquet")
X = df.drop(columns=["churn", "Customer_ID"])
y = df["churn"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)

CFG = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
           colsample_bytree=0.8, eval_metric="logloss", random_state=SEED, n_jobs=-1)

# ---------- 1. Ablacion de features propias ----------
NEW_FEATS = ["old_device", "usage_decline", "rev_intensity", "care_rate",
             "fail_rate", "mou_momentum", "rev_momentum", "overage_ratio"]
new_feats = [c for c in NEW_FEATS if c in X.columns]
m_full = XGBClassifier(**CFG).fit(X_tr, y_tr)
auc_full = roc_auc_score(y_te, m_full.predict_proba(X_te)[:, 1])
m_abl = XGBClassifier(**CFG).fit(X_tr.drop(columns=new_feats), y_tr)
auc_abl = roc_auc_score(y_te, m_abl.predict_proba(X_te.drop(columns=new_feats))[:, 1])
log("== 1. Ablacion de las 8 features de negocio ==")
log(f"AUC con FE propio:    {auc_full:.4f}")
log(f"AUC sin FE propio:    {auc_abl:.4f}")
log(f"Delta aportado:       {auc_full - auc_abl:+.4f}")

# ---------- 2. Calibracion ----------
p_base = m_full.predict_proba(X_te)[:, 1]
cal = CalibratedClassifierCV(XGBClassifier(**CFG), method="isotonic", cv=3)
cal.fit(X_tr, y_tr)
p_cal = cal.predict_proba(X_te)[:, 1]
log("\n== 2. Calibracion ==")
log(f"Brier score base:       {brier_score_loss(y_te, p_base):.4f}")
log(f"Brier score calibrado:  {brier_score_loss(y_te, p_cal):.4f}")
log(f"AUC calibrado:          {roc_auc_score(y_te, p_cal):.4f} (ranking no cambia)")

fig, ax = plt.subplots(figsize=(6.5, 6))
for p, lbl, c in [(p_base, "XGBoost base", "#d95f02"), (p_cal, "XGBoost + isotonic", "#2c7fb0")]:
    frac, mean_pred = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
    ax.plot(mean_pred, frac, marker="o", label=f"{lbl} (Brier {brier_score_loss(y_te, p):.3f})", color=c)
ax.plot([0, 1], [0, 1], "k--", label="calibracion perfecta")
ax.set_xlabel("Score medio predicho")
ax.set_ylabel("Fraccion real de churn")
ax.set_title("Curva de calibracion (test)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "calibration.png", dpi=150)
plt.close(fig)

# ---------- 3. Descomposicion del top decil ----------
scored = pd.DataFrame({"score": p_base, "churn": y_te.values}, index=X_te.index)
top = scored.sort_values("score", ascending=False).head(int(len(scored) * 0.10))
Xt = X.loc[top.index]
log(f"\n== 3. Quienes son el top 10% de riesgo (n={len(top)}) ==")
log(f"Churn real: {top['churn'].mean():.1%}")
for col, lbl in [("old_device", "equipo >400 dias"), ("usage_decline", "uso en caida >25%")]:
    log(f"  {lbl}: {Xt[col].mean():.0%}")
both = ((Xt["old_device"] == 1) & (Xt["usage_decline"] == 1)).mean()
log(f"  ambas senales: {both:.0%}")
log(f"  rev_Mean medio: ${raw.loc[top.index, 'rev_Mean'].mean():.1f} (base: ${raw['rev_Mean'].mean():.1f})")
# oferta asignada por driver dominante
seg_device = Xt["old_device"] == 1
seg_decline = (Xt["usage_decline"] == 1) & ~seg_device
seg_other = ~seg_device & ~seg_decline
log(f"  oferta Device Refresh: {seg_device.mean():.0%} | oferta engagement: {seg_decline.mean():.0%} | oferta valor/plan: {seg_other.mean():.0%}")

# ---------- 4. Fairness por subgrupos ----------
log("\n== 4. Fairness: AUC por subgrupo ==")
area = raw.loc[X_te.index, "area"]
for a in area.value_counts().head(5).index:
    mask = area == a
    if mask.sum() > 500 and y_te[mask].nunique() == 2:
        log(f"  AUC {a[:35]:37s}: {roc_auc_score(y_te[mask], p_base[mask.values]):.3f} (n={mask.sum():,})")
inc = pd.to_numeric(raw.loc[X_te.index, "income"], errors="coerce")
inc_band = pd.cut(inc, [0, 5, 8, 12, 99], labels=["<=5", "5-8", "8-12", "12+"])
for b in inc_band.cat.categories:
    mask = inc_band == b
    if mask.sum() > 500 and y_te[mask.fillna(False)].nunique() == 2:
        log(f"  AUC income {b:6s}: {roc_auc_score(y_te[mask.fillna(False)], p_base[mask.fillna(False).values]):.3f} (n={mask.sum():,})")

# ---------- 5. Analisis de errores ----------
pred = (p_base >= 0.5).astype(int)
fn = (pred == 0) & (y_te.values == 1)
tp = (pred == 1) & (y_te.values == 1)
cols = ["eqpdays", "months", "change_mou", "rev_Mean"]
cols = [c for c in cols if c in X.columns]
log("\n== 5. Errores: falsos negativos vs verdaderos positivos (medias) ==")
cmp = pd.DataFrame({"FN (se escapan)": X_te[fn][cols].mean(), "TP (detectados)": X_te[tp][cols].mean()}).round(1)
log(cmp.to_string())
log(f"\nFN totales: {fn.sum():,} de {(y_te.values == 1).sum():,} churners ({fn.mean():.1%})")

(MET / "deep_analysis.txt").write_text("\n".join(out))
print("\nOK -> deep_analysis.txt + calibration.png")
