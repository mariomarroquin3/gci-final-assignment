"""Perfilado inicial de Client.csv (GCI Final Assignment).
Uso: uv run python scripts/eda_client_profile.py
Salida: outputs/metrics/client_profile.txt
"""
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
out = []

df = pd.read_csv(BASE / "data/raw/Client.csv")
out.append(f"shape: {df.shape}")
out.append(f"Customer_ID duplicados: {df['Customer_ID'].duplicated().sum()}")

miss = df.isna().sum().sort_values(ascending=False)
out.append("\nMissing values (columnas con >0):")
out.append(miss[miss > 0].to_string())

out.append("\nCardinalidad de categóricas:")
for c in df.select_dtypes(include=["str", "object"]).columns:
    out.append(f"  {c}: {df[c].nunique()} valores")

out.append("\nResumen numérico:")
out.append(df.describe().T[["mean", "std", "min", "max"]].round(2).to_string())

text = "\n".join(out)
(BASE / "outputs/metrics").mkdir(parents=True, exist_ok=True)
(BASE / "outputs/metrics/client_profile.txt").write_text(text)
print(text)
