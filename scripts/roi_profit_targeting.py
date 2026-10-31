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

BASE = Path(__file__).resolve().parent.parent
MET = BASE / "outputs/metrics"
N, MARGIN, MONTHS = 100_000, 0.40, 12
SCALE = N / 30_000
PREVALENCE = {"6.1%": 0.061, "3.0%": 0.030, "2.0%": 0.020}
OFFERS = {  # (costo por aceptacion, costo de contacto, tasa de exito) - SUPUESTOS a validar en piloto
    "Device Refresh ($40)": (40.0, 5.0, 0.20),
    "Credito de lealtad ($15)": (15.0, 3.0, 0.15),
    "Contacto proactivo ($0 + $2)": (0.0, 2.0, 0.05),
}


def restore_test_index(scored, base):
    """test_scored.parquet no guarda el indice original: se reconstruye con el mismo split de modeling.py."""
    from sklearn.model_selection import train_test_split
    mm = pd.read_parquet(base / "data/processed/model_matrix.parquet", columns=["churn"])
    _, te = train_test_split(mm.index, test_size=0.30, stratify=mm["churn"], random_state=42)
    assert len(te) == len(scored) and (mm.loc[te, "churn"].values == scored["churn"].values).all(), "split no coincide"
    scored = scored.copy()
    scored.index = te
    return scored

df = pd.read_parquet(BASE / "data/processed/test_scored.parquet")
if (df.index == pd.RangeIndex(len(df))).all():
    df = restore_test_index(df, BASE)
raw = pd.read_parquet(BASE / "data/processed/merged_raw.parquet")
df["rev"] = raw.loc[df.index, "rev_Mean"].clip(lower=0).values
pi_s = df["churn"].mean()
score = df["score"].clip(1e-6, 1 - 1e-6)
odds_s = score / (1 - score)

rows = []
for pname, pi in PREVALENCE.items():
    odds = odds_s * (pi / (1 - pi)) / (pi_s / (1 - pi_s))
    p = odds / (1 + odds)
    for oname, (c_off, c_con, s) in OFFERS.items():
        V = df["rev"] * MARGIN * MONTHS
        ep = s * p * V - (s * c_off + c_con)
        sel = ep > 0
        n_c = int(sel.sum() * SCALE)
        expected_retained = float((s * p[sel]).sum() * SCALE)
        # beneficio realizado esperado usando churn real del test reponderado: se usa la prob. ajustada
        net = float(ep[sel].sum() * SCALE)
        cost = float((s * c_off + c_con) * sel.sum() * SCALE)
        rows.append({
            "prevalence": pname, "offer": oname, "contacted": n_c,
            "pct_base": round(100 * n_c / N, 2), "expected_retained": round(expected_retained),
            "net_impact": round(net), "roi_pct": round(100 * net / cost) if cost else np.nan,
            "breakeven_precision": round((s * c_off + c_con) / (s * df.loc[sel, "rev"].mean() * MARGIN * MONTHS), 3) if sel.any() else np.nan,
        })
res = pd.DataFrame(rows)
res.to_csv(MET / "roi_profit_targeting.csv", index=False)
out = ("Targeting por profit esperado (100k clientes, ventana 30 dias)\n"
       "Contacta solo si EP_i > 0. Supuestos de oferta a validar en piloto.\n\n" + res.to_string(index=False) + "\n")
(MET / "roi_profit_targeting.txt").write_text(out)
print(out)
