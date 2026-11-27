"""Figures for docs/matematica/matematica_del_proyecto.pdf (the math behind the project).
Entrada: data/processed/*, models/xgboost_final.json, outputs/metrics/*
Salida: docs/matematica/fig/*.pdf (vector figures included by the LaTeX source)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import roc_auc_score, roc_curve

from common import BASE, MET, MODELS, load_raw, load_split, load_test_scored, plain

OUT = BASE / "docs/matematica/fig"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})
ORANGE, BLUE, GREY, GREEN, RED = "#d95f02", "#1f77b4", "#888888", "#1b9e77", "#c0392b"
MARGIN, MONTHS = 0.40, 12
rng = np.random.RandomState(0)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


sc = load_test_scored()
raw = load_raw()
sc["rev"] = raw.loc[sc.index, "rev_Mean"].clip(lower=0).values
y, p = sc["churn"].values, sc["score"].values
pi_s = y.mean()

# 1. logistic link and log-loss -------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
f = np.linspace(-6, 6, 300)
ax[0].plot(f, 1 / (1 + np.exp(-f)), color=BLUE)
ax[0].axhline(0.5, color=GREY, ls=":"); ax[0].axvline(0, color=GREY, ls=":")
ax[0].set_xlabel("puntaje del modelo $F(x)$ (log-odds)"); ax[0].set_ylabel(r"$p=\sigma(F)$")
ax[0].set_title("Función logística")
q = np.linspace(0.01, 0.99, 300)
ax[1].plot(q, -np.log(q), color=ORANGE, label="cliente que sí se fue ($y=1$)")
ax[1].plot(q, -np.log(1 - q), color=BLUE, label="cliente que se quedó ($y=0$)")
ax[1].set_xlabel("probabilidad predicha $p$"); ax[1].set_ylabel("pérdida")
ax[1].set_title("Log-loss: castiga la confianza equivocada"); ax[1].legend(fontsize=8)
save(fig, "logloss")

# 2. boosting toy: each tree fits what is still wrong ---------------------------------------
x = np.sort(rng.uniform(0, 10, 200)); t = np.sin(x) + 0.3 * x + rng.normal(0, 0.35, x.size)
fig, ax = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
for a, m in zip(ax, [1, 10, 60]):
    g = GradientBoostingRegressor(n_estimators=m, max_depth=2, learning_rate=0.1, random_state=0).fit(x[:, None], t)
    a.scatter(x, t, s=6, color=GREY, alpha=0.6)
    a.plot(x, g.predict(x[:, None]), color=ORANGE, lw=2)
    a.set_title(f"{m} árbol{'es' if m > 1 else ''}"); a.set_xlabel("$x$")
ax[0].set_ylabel("$y$")
fig.suptitle("Boosting: la suma de árboles pequeños se acerca a la señal", y=1.03)
save(fig, "boosting_toy")

# 3. ROC and score distributions ---------------------------------------------------------------
fpr, tpr, _ = roc_curve(y, p)
auc = roc_auc_score(y, p)
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.6))
ax[0].plot(fpr, tpr, color=ORANGE, label=f"XGBoost (AUC = {auc:.3f})")
ax[0].plot([0, 1], [0, 1], color=GREY, ls="--", label="azar (AUC = 0.5)")
ax[0].fill_between(fpr, tpr, alpha=0.12, color=ORANGE)
ax[0].set_xlabel("tasa de falsos positivos (FPR)"); ax[0].set_ylabel("tasa de verdaderos positivos (TPR)")
ax[0].set_title("Curva ROC en el test (30,000 clientes)"); ax[0].legend(fontsize=8, loc="lower right")
bins = np.linspace(0, 1, 41)
ax[1].hist(p[y == 0], bins=bins, alpha=0.6, color=BLUE, density=True, label="se quedaron")
ax[1].hist(p[y == 1], bins=bins, alpha=0.6, color=ORANGE, density=True, label="se fueron")
ax[1].set_xlabel("puntaje de riesgo"); ax[1].set_ylabel("densidad")
ax[1].set_title("Las dos poblaciones se solapan mucho"); ax[1].legend(fontsize=8)
save(fig, "roc")

# 4. bootstrap of AUC --------------------------------------------------------------------------
boot = []
for _ in range(500):
    i = rng.randint(0, len(y), len(y))
    boot.append(roc_auc_score(y[i], p[i]))
lo, hi = np.percentile(boot, [2.5, 97.5])
fig, ax = plt.subplots(figsize=(6.4, 3))
ax.hist(boot, bins=35, color=BLUE, alpha=0.75)
for v in (lo, hi):
    ax.axvline(v, color=RED, ls="--")
ax.axvline(auc, color="black")
ax.set_title(f"500 remuestreos del test: IC 95% = [{lo:.3f}, {hi:.3f}]")
ax.set_xlabel("AUC en cada remuestreo"); ax.set_ylabel("frecuencia")
save(fig, "bootstrap_auc")

# 5. calibration ---------------------------------------------------------------------------------
d = pd.DataFrame({"p": p, "y": y})
d["bin"] = pd.qcut(d["p"], 10, labels=False)
cal = d.groupby("bin").mean()
brier = np.mean((p - y) ** 2)
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.plot([0, 1], [0, 1], color=GREY, ls="--", label="calibración perfecta")
ax.plot(cal["p"], cal["y"], marker="o", color=ORANGE, label=f"XGBoost (Brier {brier:.3f})")
ax.set_xlabel("probabilidad predicha (promedio por decil)"); ax.set_ylabel("fracción real que se fue")
ax.set_title("Diagrama de calibración"); ax.legend(fontsize=8); ax.set_aspect("equal")
save(fig, "calibration")

# 6. precision of the top decile as a function of prevalence -----------------------------------
order = np.argsort(-p); k = int(len(p) * 0.10)
TPR = y[order][:k].sum() / y.sum(); FPR = (k - y[order][:k].sum()) / (len(y) - y.sum())
pis = np.linspace(0.005, 0.6, 300)
prec = pis * TPR / (pis * TPR + (1 - pis) * FPR)
fig, ax = plt.subplots(figsize=(6.6, 3.6))
ax.plot(pis * 100, prec * 100, color=ORANGE)
for v, lab in [(pi_s, "muestra"), (0.061, "6.1%"), (0.03, "3%"), (0.02, "2%")]:
    pv = v * TPR / (v * TPR + (1 - v) * FPR)
    ax.scatter(v * 100, pv * 100, color="black", zorder=3)
    ax.annotate(f"{lab}: {pv:.0%}", (v * 100, pv * 100), textcoords="offset points", xytext=(6, -12), fontsize=8)
ax.set_xlabel(r"prevalencia real de churn $\pi$ (%)"); ax.set_ylabel("precisión del top 10% (%)")
ax.set_title(f"Mismo ranking (TPR={TPR:.2f}, FPR={FPR:.2f}), distinta precisión")
save(fig, "precision_vs_prevalence")

# 7. prior shift -----------------------------------------------------------------------------------
s = np.linspace(0.01, 0.99, 300)
fig, ax = plt.subplots(figsize=(5.6, 3.6))
for pi, c in [(0.061, ORANGE), (0.03, BLUE), (0.02, GREEN)]:
    odds = s / (1 - s) * (pi / (1 - pi)) / (pi_s / (1 - pi_s))
    ax.plot(s, odds / (1 + odds), color=c, label=fr"$\pi$ = {pi:.1%}")
ax.plot(s, s, color=GREY, ls="--", label="sin ajuste (muestra)")
ax.set_xlabel("probabilidad en la muestra balanceada"); ax.set_ylabel("probabilidad en la población real")
ax.set_title("Corrección de prior (Bayes)"); ax.legend(fontsize=8)
save(fig, "prior_shift")

# 8. expected-profit frontier -----------------------------------------------------------------------
pi = 0.061
odds = p / (1 - p) * (pi / (1 - pi)) / (pi_s / (1 - pi_s)); pr = odds / (1 + odds)
sub = rng.choice(len(p), 4000, replace=False)
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(pr[sub], sc["rev"].values[sub], s=4, alpha=0.35, color=GREY, label="clientes del test")
pp = np.linspace(0.005, 0.4, 300)
for (c_off, c_con, acc, upl), lab, col in [((40, 5, 0.20, 0.20), "equipo ($40; u=a=20%)", ORANGE),
                                           ((15, 3, 0.30, 0.15), "crédito ($15; u=15%, a=30%)", BLUE)]:
    ax.plot(pp, (acc * c_off + c_con) / (upl * pp * MARGIN * MONTHS), color=col, lw=2, label=f"umbral {lab}")
ax.set_ylim(0, 250); ax.set_xlim(0, 0.35)
ax.set_xlabel(r"probabilidad real de churn $p_i$ ($\pi$ = 6.1%)"); ax.set_ylabel("factura mensual $r_i$ (USD)")
ax.set_title("Contactar solo por encima de la curva: $EP_i > 0$"); ax.legend(fontsize=8, loc="upper right")
save(fig, "ep_frontier")

# 9. SMOTE leakage toy ----------------------------------------------------------------------------
pts = rng.normal(0, 1, (12, 2))
fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharex=True, sharey=True)
for a, title in zip(ax, ["SMOTE: crear puntos entre vecinos", "Si se divide después, el test 'conoce' al train"]):
    a.scatter(pts[:, 0], pts[:, 1], color=ORANGE, s=40, zorder=3, label="churners reales")
    a.set_title(title, fontsize=10)
syn = []
for i in range(12):
    j = np.argsort(((pts - pts[i]) ** 2).sum(1))[1]
    lam = rng.uniform()
    syn.append(pts[i] + lam * (pts[j] - pts[i]))
    ax[0].plot(*zip(pts[i], pts[j]), color=GREY, lw=0.8)
syn = np.array(syn)
ax[0].scatter(syn[:, 0], syn[:, 1], marker="x", color=BLUE, s=40, label="sintéticos")
test = rng.rand(12) < 0.4
ax[1].scatter(syn[~test, 0], syn[~test, 1], marker="x", color=BLUE, s=40, label="sintético en train")
ax[1].scatter(syn[test, 0], syn[test, 1], marker="s", facecolor="none", edgecolor=RED, s=70, label="sintético en test")
for a in ax:
    a.legend(fontsize=7)
save(fig, "smote")

# 10. SHAP waterfall for one high-risk customer -----------------------------------------------------
try:
    import shap
    from xgboost import XGBClassifier
    m = XGBClassifier(); m.load_model(MODELS / "xgboost_final.json")
    X_tr, X_te, _, _ = load_split()
    i = int(np.argsort(-m.predict_proba(X_te)[:, 1])[50])
    ex = shap.TreeExplainer(m)
    sv = ex.shap_values(X_te.iloc[[i]])[0]
    base = float(np.ravel(ex.expected_value)[0])
    top = np.argsort(-np.abs(sv))[:8]
    rest = sv.sum() - sv[top].sum()
    labels = [plain(X_te.columns[j]) for j in top] + ["resto de variables"]
    vals = list(sv[top]) + [rest]
    fig, ax = plt.subplots(figsize=(7.4, 4))
    cum = base
    for k_, (lab, v) in enumerate(zip(labels, vals)):
        ax.barh(k_, v, left=cum, color=ORANGE if v > 0 else BLUE)
        ax.text(cum + v + (0.02 if v > 0 else -0.02), k_, f"{v:+.2f}", va="center", ha="left" if v > 0 else "right", fontsize=8)
        cum += v
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8.5); ax.invert_yaxis()
    ax.axvline(base, color=GREY, ls="--"); ax.axvline(cum, color="black")
    ax.set_xlabel(f"log-odds: base {base:.2f} → cliente {cum:.2f} (p = {1 / (1 + np.exp(-cum)):.2f})")
    ax.set_title("SHAP: cómo se construye el puntaje de un cliente")
    save(fig, "shap_waterfall")
except Exception as e:  # shap is optional
    print("shap waterfall skipped:", e)

# 11. paired CV differences --------------------------------------------------------------------------
h = pd.read_csv(MET / "handling_cv.csv").pivot(index="fold", columns="variant", values="auc")
fig, ax = plt.subplots(figsize=(5.6, 3.6))
for f_, r in h.iterrows():
    ax.plot([0, 1], [r["XGBoost current"], r["XGBoost + DQ fixes"]], marker="o", color=ORANGE, alpha=0.8)
ax.set_xticks([0, 1]); ax.set_xticklabels(["antes", "con correcciones\nde calidad"])
ax.set_ylabel("AUC del fold"); ax.set_xlim(-0.3, 1.3)
dlt = h["XGBoost + DQ fixes"] - h["XGBoost current"]
ax.set_title(f"Mejora pareada: {dlt.mean():+.4f} ± {dlt.std() / np.sqrt(len(dlt)):.4f} (EE)")
save(fig, "paired_cv")

# 12. sample size of the pilot ---------------------------------------------------------------------------
deltas = np.linspace(0.01, 0.08, 200)
fig, ax = plt.subplots(figsize=(6, 3.4))
for zb, lab, c in [(0.84, "potencia 80%", ORANGE), (1.28, "potencia 90%", BLUE)]:
    n = 2 * (1.96 + zb) ** 2 * 0.18 * 0.82 / deltas ** 2
    ax.plot(deltas * 100, n, color=c, label=lab)
ax.set_yscale("log"); ax.set_xlabel(r"reducción de churn a detectar $\delta$ (puntos porcentuales)")
ax.set_ylabel("clientes por grupo"); ax.set_title(r"Tamaño del piloto ($\bar p$ = 18%, $\alpha$ = 0.05)")
ax.legend(fontsize=8); ax.grid(alpha=0.3, which="both")
save(fig, "sample_size")

# 13. heavy tails: raw vs signed-log ----------------------------------------------------------------------
v = raw["change_mou"].dropna()
fig, ax = plt.subplots(1, 2, figsize=(9, 3))
ax[0].hist(v, bins=120, color=GREY); ax[0].set_title("change_mou original: colas enormes"); ax[0].set_yscale("log")
lo_, hi_ = v.quantile([0.01, 0.99])
w = v.clip(lo_, hi_); w = np.sign(w) * np.log1p(np.abs(w))
ax[1].hist(w, bins=60, color=BLUE); ax[1].set_title("recortado p1/p99 + log con signo")
save(fig, "tails")
print("figures ->", OUT)
