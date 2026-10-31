"""ROI reponderado por prevalencia real de churn - GCI Final Assignment.
Entrada: data/processed/test_scored.parquet (churn real + score), data/processed/merged_raw.parquet
Salida: outputs/metrics/roi_prevalence.csv, outputs/metrics/roi_prevalence.txt,
        outputs/figures/modeling/roi_prevalence.png

Problema que corrige: roi_model.py cuenta los churners del test (49.6% de la muestra) y los escala
a 100k clientes. Si la base real de Company A churnea 2-6% por ventana de 30 dias, la precision del
top-decil NO se mantiene (el modelo aprendio en una muestra balanceada) y el ROI queda inflado.

Metodo: del test se obtienen TPR(t) y FPR(t) por umbral de score (invariantes a la prevalencia).
En una poblacion con prevalencia pi:
    contactados  = N * (TPR*pi + FPR*(1-pi))
    churners_tgt = N * pi * TPR
    precision    = pi*TPR / (pi*TPR + (1-pi)*FPR)
Los supuestos economicos son los mismos de roi_model.py (margen 40%, 12 meses, oferta $40, contacto $5).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BASE, MET, FIG, load_test_scored, load_raw

N = 100_000
MARGIN, MONTHS, COST_OFFER, COST_CONTACT = 0.40, 12, 40.0, 5.0
SUCCESS = [0.10, 0.20, 0.30]
SCENARIOS = {  # prevalencia de churn por ventana de ~30 dias
    "Muestra tal cual (49.6%)": None,
    "Alta (6.1% - Centroamerica, America Movil Q2-25)": 0.061,
    "Media (3.0% - Mexico, America Movil Q2-25)": 0.030,
    "Baja (2.0%)": 0.020,
}
DEPTHS = [1, 2.5, 5, 10, 15, 20, 30, 50]  # % del ranking (en la muestra) usado como umbral


scored = load_test_scored()
raw = load_raw()
scored["rev_Mean"] = raw.loc[scored.index, "rev_Mean"].values
scored = scored.sort_values("score", ascending=False).reset_index(drop=True)
pi_sample = scored["churn"].mean()
P, Q = scored["churn"].sum(), (1 - scored["churn"]).sum()
cum_tp = scored["churn"].cumsum().values
cum_fp = (1 - scored["churn"]).cumsum().values
has_rev = scored["rev_Mean"].notna() & (scored["churn"] == 1)
cum_rev_ch = scored["rev_Mean"].where(has_rev, 0).cumsum().values
cum_n_rev = has_rev.cumsum().values  # churners con revenue conocido (mismo criterio que mean() de roi_model.py)

rows = []
for scen, pi in SCENARIOS.items():
    pi_eff = pi_sample if pi is None else pi
    for d in DEPTHS:
        k = int(len(scored) * d / 100)
        tpr, fpr = cum_tp[k - 1] / P, cum_fp[k - 1] / Q
        contacted = N * (tpr * pi_eff + fpr * (1 - pi_eff))
        churners_t = N * pi_eff * tpr
        precision = churners_t / contacted
        value = cum_rev_ch[k - 1] / cum_n_rev[k - 1] * MARGIN * MONTHS  # valor por churner retenido
        for s in SUCCESS:
            retained = churners_t * s
            benefit = retained * value
            cost = contacted * (COST_OFFER * s + COST_CONTACT)
            rows.append({
                "scenario": scen, "prevalence": round(pi_eff, 3), "depth_pct": d, "success": s,
                "tpr": round(tpr, 3), "fpr": round(fpr, 3), "contacted": round(contacted),
                "precision": round(precision, 3), "churners_in_target": round(churners_t),
                "retained": round(retained), "value_per_retained": round(value),
                "net_impact": round(benefit - cost), "roi_pct": round((benefit - cost) / cost * 100),
            })
res = pd.DataFrame(rows)
res.to_csv(MET / "roi_prevalence.csv", index=False)

# Mejor profundidad por escenario (exito 20%) y comparacion contra campana masiva al azar
lines = ["ROI reponderado por prevalencia (exito 20%, 100k clientes, mismos costos que roi_model.py)\n"]
base = res[res.success == 0.20]
for scen in SCENARIOS:
    d = base[base.scenario == scen]
    best = d.loc[d.net_impact.idxmax()]
    top10 = d[d.depth_pct == 10].iloc[0]
    lines.append(f"{scen}\n  top10%: contactados {top10.contacted:,.0f}, precision {top10.precision:.1%}, "
                 f"retenidos {top10.retained:,.0f}, neto ${top10.net_impact:,.0f}, ROI {top10.roi_pct:.0f}%\n"
                 f"  mejor profundidad (max neto): {best.depth_pct}% -> neto ${best.net_impact:,.0f}, ROI {best.roi_pct:.0f}%\n")
lines.append("\nSensibilidad top10% por exito y escenario (neto USD / ROI%):\n")
t = res[res.depth_pct == 10].pivot_table(index="scenario", columns="success",
                                         values=["net_impact", "roi_pct"], aggfunc="first")
lines.append(t.to_string())

# ---- Incertidumbre: bootstrap sobre los clientes del test + sensibilidad con ingreso acotado (p99) ----
REV_CAP = float(raw["rev_Mean"].quantile(0.99))


def net_at(sc, pi, depth, success, rev_cap=None):
    sc = sc.sort_values("score", ascending=False)
    k = int(len(sc) * depth / 100)
    top = sc.head(k)
    tp = top["churn"].sum()
    tpr, fpr = tp / sc["churn"].sum(), (k - tp) / (1 - sc["churn"]).sum()
    rev = top.loc[top["churn"] == 1, "rev_Mean"]
    if rev_cap is not None:
        rev = rev.clip(upper=rev_cap)
    value = rev.mean() * MARGIN * MONTHS
    contacted = N * (tpr * pi + fpr * (1 - pi))
    return N * pi * tpr * success * value - contacted * (COST_OFFER * success + COST_CONTACT)


raw_df = scored[["score", "churn", "rev_Mean"]].reset_index(drop=True)
rng = np.random.RandomState(0)
boots = [raw_df.iloc[rng.randint(0, len(raw_df), len(raw_df))] for _ in range(300)]
ci_rows = []
for scen, pi in SCENARIOS.items():
    pi_eff = pi_sample if pi is None else pi
    draws = [net_at(b, pi_eff, 10, 0.20) for b in boots]
    ci_rows.append({"scenario": scen, "depth_pct": 10, "success": 0.20,
                    "net_impact": round(net_at(raw_df, pi_eff, 10, 0.20)),
                    "ci95_low": round(float(np.percentile(draws, 2.5))),
                    "ci95_high": round(float(np.percentile(draws, 97.5))),
                    "net_impact_rev_capped_p99": round(net_at(raw_df, pi_eff, 10, 0.20, REV_CAP))})
ci = pd.DataFrame(ci_rows)
ci.to_csv(MET / "roi_prevalence_ci.csv", index=False)
lines.append(f"\nIncertidumbre top10%, exito 20% (bootstrap 300 sobre clientes del test; ingreso acotado a p99 = ${REV_CAP:,.0f}):\n")
lines.append(ci.to_string(index=False))
(MET / "roi_prevalence.txt").write_text("\n".join(lines))
print("\n".join(lines))

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for scen, c in zip(SCENARIOS, ["#999999", "#d95f02", "#2c7fb0", "#1b9e77"]):
    d = base[base.scenario == scen]
    ax[0].plot(d.depth_pct, d.net_impact, marker="o", color=c, label=scen)
    ax[1].plot(d.depth_pct, d.precision * 100, marker="o", color=c, label=scen)
ax[0].set_title("Impacto neto vs profundidad (exito 20%)"); ax[0].set_ylabel("USD por ventana de 30 dias")
ax[1].set_title("Precision del target (% de contactados que son churners)"); ax[1].set_ylabel("%")
for a in ax:
    a.set_xlabel("% del ranking contactado"); a.axhline(0, color="gray", lw=.8); a.legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "roi_prevalence.png", dpi=150)
