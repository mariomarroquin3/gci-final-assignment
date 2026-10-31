"""Modelo de ROI para la propuesta Device Refresh - GCI Final Assignment.
Entrada: data/processed/test_scored.parquet (y_true + score del mejor modelo),
         data/processed/merged_raw.parquet (para eqpdays y rev_Mean de test)
Salida: outputs/metrics/roi_sweep.csv, outputs/figures/modeling/roi_sweep.png,
        outputs/metrics/roi_summary.txt

SUPUESTOS (declarados en slides):
- Margen de contribucion sobre revenue: 40% (EBITDA margin telco LatAm ~35-45%, GSMA).
- Horizonte de retencion: 12 meses adicionales por cliente retenido.
- Oferta Device Refresh: upgrade con FINANCIAMIENTO + trade-in (no subsidio puro):
  costo efectivo al operador $40 por aceptacion (descuento/subsidio parcial; el resto se
  financia, creando 'stickiness' contractual - GSMA Intelligence) + $5 costo de contacto.
- Tasa de exito de la oferta (uplift asumido): 20% base, sensibilidad 10%-30%.
  Justificacion: a ser validada con piloto A/B (Ascarza 2018); rango consistente con
  tasas de aceptacion de campanas de retencion telco reportadas (10-30%).
- Escala: el sweep se estima en el test set (30k) y se reporta ESCALADO a la base
  completa de 100k clientes (factor 100/30), asumiendo mismas tasas por decil.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

SEED = 42
BASE = Path(__file__).resolve().parent.parent
FIG = BASE / "outputs/figures/modeling"
MET = BASE / "outputs/metrics"

# --- supuestos ---
MARGIN = 0.40
MONTHS_RETAINED = 12
COST_OFFER = 40.0
COST_CONTACT = 5.0
SUCCESS_BASE = 0.20
SUCCESS_RANGE = (0.10, 0.30)
SCALE = 100_000 / 30_000  # test -> base completa


def restore_test_index(scored, base):
    """test_scored.parquet no guarda el indice original: se reconstruye con el mismo split de modeling.py."""
    from sklearn.model_selection import train_test_split
    mm = pd.read_parquet(base / "data/processed/model_matrix.parquet", columns=["churn"])
    _, te = train_test_split(mm.index, test_size=0.30, stratify=mm["churn"], random_state=42)
    assert len(te) == len(scored) and (mm.loc[te, "churn"].values == scored["churn"].values).all(), "split no coincide"
    scored = scored.copy()
    scored.index = te
    return scored

scored = pd.read_parquet(BASE / "data/processed/test_scored.parquet")
if (scored.index == pd.RangeIndex(len(scored))).all():
    scored = restore_test_index(scored, BASE)
raw = pd.read_parquet(BASE / "data/processed/merged_raw.parquet")
test_idx = scored.index
raw_test = raw.loc[raw.index.isin(test_idx)] if len(raw) != len(scored) else raw
# reconstruir eqpdays/rev_Mean alineados: test_scored conserva el orden de y_te (index original)
meta = raw.loc[scored.index, ["eqpdays", "rev_Mean"]].reset_index(drop=True)
scored = scored.reset_index(drop=True)
scored["eqpdays"] = meta["eqpdays"].values
scored["rev_Mean"] = meta["rev_Mean"].values

def sweep(df_scope, label, success=SUCCESS_BASE):
    df_scope = df_scope.sort_values("score", ascending=False).reset_index(drop=True)
    rows = []
    n = len(df_scope)
    for pct in [1, 2.5, 5, 10, 15, 20, 30, 50]:
        k = max(1, int(n * pct / 100))
        top = df_scope.head(k)
        contacted = k
        churners = int(top["churn"].sum())
        retained = churners * success
        value = (top.loc[top["churn"] == 1, "rev_Mean"].mean() if churners else 0) * MARGIN * MONTHS_RETAINED
        benefit = retained * value
        cost = contacted * (COST_OFFER * success + COST_CONTACT)  # subsidio solo si acepta
        rows.append({
            "scope": label, "target_pct": pct,
            "contacted": round(contacted * SCALE),
            "churners_in_target": round(churners * SCALE),
            "churn_rate": round(churners / contacted, 3),
            "retained": round(retained * SCALE),
            "value_per_retained": round(value, 0),
            "net_impact": round((benefit - cost) * SCALE),
            "roi": round((benefit - cost) / cost * 100, 0) if cost else np.nan,
        })
    return pd.DataFrame(rows)

all_c = sweep(scored, "Modelo solo")
old_c = sweep(scored[scored["eqpdays"] > 400], "Modelo + equipo >400 días (Device Refresh)")
res = pd.concat([all_c, old_c])
res.to_csv(MET / "roi_sweep.csv", index=False)
print(res.to_string(index=False))

# sensibilidad de la tasa de exito para el punto recomendado (top 10%, Device Refresh)
base_row = old_c[old_c["target_pct"] == 10].iloc[0]
sens = []
for s in SUCCESS_RANGE:
    retained = base_row["churners_in_target"] * s
    benefit = retained * base_row["value_per_retained"]
    cost = base_row["contacted"] * (COST_OFFER * s + COST_CONTACT)
    sens.append({"success_rate": s, "net_impact": round(benefit - cost),
                 "roi": round((benefit - cost) / cost * 100, 0)})
sens_df = pd.DataFrame(sens)
sens_df.to_csv(MET / "roi_sensitivity.csv", index=False)
print("\nSensibilidad (top 10% Device Refresh):")
print(sens_df.to_string(index=False))

# --- figura ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for label, color in [("Modelo solo", "#2c7fb0"), ("Modelo + equipo >400 días (Device Refresh)", "#d95f02")]:
    d = res[res["scope"] == label]
    axes[0].plot(d["target_pct"], d["net_impact"], marker="o", label=label, color=color)
    axes[1].plot(d["target_pct"], d["roi"], marker="o", label=label, color=color)
axes[0].set_title("Impacto neto esperado vs profundidad de targeting")
axes[0].set_ylabel("USD (por periodo)")
axes[1].set_title("ROI vs profundidad de targeting")
axes[1].set_ylabel("ROI %")
for ax in axes:
    ax.set_xlabel("% de clientes contactados")
    ax.legend()
    ax.axhline(0, color="gray", lw=0.8)
fig.tight_layout()
fig.savefig(FIG / "roi_sweep.png", dpi=150)
plt.close(fig)

summary = f"""ROI - supuestos
Margen: {MARGIN:.0%} | Horizonte: {MONTHS_RETAINED} meses | Subsidio: ${COST_OFFER} | Contacto: ${COST_CONTACT} | Exito: {SUCCESS_BASE:.0%} (rango {SUCCESS_RANGE[0]:.0%}-{SUCCESS_RANGE[1]:.0%})

Punto recomendado: top 10% Device Refresh
{base_row.to_string()}

Sensibilidad:
{sens_df.to_string(index=False)}
"""
(MET / "roi_summary.txt").write_text(summary)
print("\nOK -> roi_sweep.csv / roi_sensitivity.csv / roi_sweep.png / roi_summary.txt")
