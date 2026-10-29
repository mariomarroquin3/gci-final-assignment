"""Feature engineering - GCI Final Assignment.
Entrada: data/processed/merged_raw.parquet
Salida: data/processed/model_matrix.parquet + resumen en outputs/metrics/features_summary.txt

Decisiones documentadas:
- Drop de near-duplicados (|r|>0.95, EDA fase 1): nos quedamos con la versión ajustada/interpretable.
- Missing policy: numéricas -> mediana + flag *_was_missing si >5% faltantes; categóricas -> 'MISSING'.
- Nuevas features de negocio, cada una con hipótesis (ver NEW FEATURES).
- Sin target encoding (riesgo de leakage); one-hot para categóricas.
"""
import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
df = pd.read_parquet(BASE / "data/processed/merged_raw.parquet")

# ---------- 1. Drop near-duplicados (EDA: 19 pares |r|>0.95) ----------
DROP_DUPES = [
    "totcalls", "totmou", "totrev",            # ~adjqty/adjmou/adjrev
    "attempt_Mean", "complete_Mean",           # ~plcd_vce/comp_vce
    "vceovr_Mean",                             # ~ovrrev_Mean
    "ccrndmou_Mean",                           # ~cc_mou_Mean
    "comp_dat_Mean",                           # ~plcd_dat_Mean
    "avg3mou",                                 # ~mou_Mean
    "avg3qty",                                 # ~avg6qty
    "inonemin_Mean",                           # ~recv_vce_Mean
]
df = df.drop(columns=[c for c in DROP_DUPES if c in df.columns])

# ---------- 2. Nuevas features de negocio ----------
# H1: equipo viejo -> necesidad de upgrade (palanca Device Refresh)
df["old_device"] = (df["eqpdays"] > 400).astype(int)
# H2: caida de uso reciente -> desenganche (alerta temprana)
df["usage_decline"] = (df["change_mou"] < -25).astype(int)
# H3: intensidad de ingreso relativa al cargo fijo (cliente de alto uso extra)
df["rev_intensity"] = df["rev_Mean"] / (df["totmrc_Mean"].abs() + 1)
# H4: friccion con servicio (llamadas a customer care por mes de tenure)
df["care_rate"] = df["custcare_Mean"] / (df["months"] + 1)
# H5: calidad de red percibida (caidas+bloqueadas por llamada completada)
df["fail_rate"] = df["drop_blk_Mean"] / (df["comp_vce_Mean"] + 1)
# H6: momentum de uso e ingreso (3 meses recientes vs 6 meses)
df["mou_momentum"] = df["mou_Mean"] / (df["avg6mou"] + 1)
df["rev_momentum"] = df["avg3rev"] / (df["avg6rev"] + 1)
# H7: sobrepaso de plan (frustracion por factura)
df["overage_ratio"] = df["ovrmou_Mean"] / (df["mou_Mean"] + 1)

# ---------- 3. Missing policy ----------
# divisiones con denominador ~0 generan inf -> tratarlos como missing e imputar
df = df.replace([np.inf, -np.inf], np.nan)
num_cols = df.select_dtypes(include=[np.number]).columns.drop(["churn", "Customer_ID"])
for c in num_cols:
    if df[c].isna().mean() > 0.05:
        df[f"{c}_was_missing"] = df[c].isna().astype(int)
    df[c] = df[c].fillna(df[c].median())

cat_cols = df.select_dtypes(include=["str", "object"]).columns
for c in cat_cols:
    df[c] = df[c].fillna("MISSING")

# ---------- 4. One-hot encoding ----------
df = pd.get_dummies(df, columns=list(cat_cols), drop_first=True, dtype=int)

df.to_parquet(BASE / "data/processed/model_matrix.parquet", index=False)

summary = f"""Features - resumen
Matriz final: {df.shape}
Duplicados eliminados: {len(DROP_DUPES)}
Features nuevas: old_device, usage_decline, rev_intensity, care_rate, fail_rate, mou_momentum, rev_momentum, overage_ratio
Flags de missing creados: {sum(1 for c in df.columns if c.endswith('_was_missing'))}
NAs restantes: {int(df.isna().sum().sum())}
"""
(BASE / "outputs/metrics/features_summary.txt").write_text(summary)
print(summary)
