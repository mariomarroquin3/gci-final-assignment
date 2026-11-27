"""Targeting por profit esperado bajo prevalencia realista - GCI Final Assignment.
Entrada: data/processed/test_scored.parquet, data/processed/merged_raw.parquet
Salida: outputs/metrics/roi_profit_targeting.csv, outputs/metrics/roi_profit_targeting.txt

Idea (Lemmens & Gupta, Marketing Science): contactar a cada cliente solo si su beneficio esperado
supera el costo, en vez de cortar en un decil fijo.
    EP_i = success * p_i * V_i  -  (success * costo_oferta + costo_contacto)
    p_i  = probabilidad de churn en la poblacion real (ajuste de prior: odds * [pi/(1-pi)] / [pi_s/(1-pi_s)])
    V_i  = rev_Mean_i * margen * 12 meses
El ajuste de prior asume que el score del modelo esta bien calibrado en la muestra (Brier 0.2197,
ver EXPERIMENTS.md #3). Mismos supuestos de margen/horizonte que roi_model.py.
Tambien reporta el precision minima (break-even) que necesita un target para cerrar.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from common import MET, OFFER_TERMS, expected_profit, load_test_scored, load_raw, population_weights
N, MARGIN, MONTHS = 100_000, 0.40, 12
SCALE = N / 30_000
PREVALENCE = {"6.1%": 0.061, "3.0%": 0.030, "2.0%": 0.020}
OFFERS = {  # (costo si acepta, costo de contacto, aceptacion, uplift) - SUPUESTOS a validar en el piloto (common.OFFER_TERMS)
    "Device Refresh ($40)": OFFER_TERMS["device"],
    "Credito de lealtad ($15)": OFFER_TERMS["credit"],
    "Contacto proactivo ($0 + $2)": OFFER_TERMS["contact"],
}


df = load_test_scored()
raw = load_raw()
df["rev"] = raw.loc[df.index, "rev_Mean"].clip(lower=0).values
pi_s = df["churn"].mean()
score = df["score"].clip(1e-6, 1 - 1e-6)
odds_s = score / (1 - score)

rows = []
for pname, pi in PREVALENCE.items():
    odds = odds_s * (pi / (1 - pi)) / (pi_s / (1 - pi_s))
    p = odds / (1 + odds)
    for oname, terms in OFFERS.items():
        ep, dp, exp_cost = expected_profit(p.values, df["rev"].values, terms)
        sel = ep > 0
        # la muestra esta balanceada: cada cliente del test pesa segun su clase para representar 100k clientes reales
        w = population_weights(df["churn"].values, pi, N)
        n_c = int(w[sel].sum())
        expected_retained = float((w * dp)[sel].sum())
        net = float((w * ep)[sel].sum())
        cost = float(exp_cost * w[sel].sum())
        rows.append({
            "prevalence": pname, "offer": oname, "contacted": n_c,
            "pct_base": round(100 * n_c / N, 2), "expected_retained": round(expected_retained),
            "net_impact": round(net), "roi_pct": round(100 * net / cost) if cost else np.nan,
            "breakeven_precision": round(exp_cost / (terms[3] * df.loc[sel, "rev"].mean() * MARGIN * MONTHS), 3) if sel.any() else np.nan,
        })
res = pd.DataFrame(rows)
res.to_csv(MET / "roi_profit_targeting.csv", index=False)
out = ("Targeting por profit esperado (100k clientes, ventana 30 dias)\n"
       "Contacta solo si EP_i > 0. Supuestos de oferta a validar en piloto.\n\n" + res.to_string(index=False) + "\n")
(MET / "roi_profit_targeting.txt").write_text(out)
print(out)
