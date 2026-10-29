"""EDA completo Fase 1 - GCI Final Assignment.
Genera: data/processed/merged_raw.parquet, figuras en outputs/figures/eda/,
resumen en outputs/metrics/eda_summary.txt
Uso: uv run python scripts/eda_full.py
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
FIG = BASE / "outputs/figures/eda"
FIG.mkdir(parents=True, exist_ok=True)
MET = BASE / "outputs/metrics"
MET.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")

client = pd.read_csv(BASE / "data/raw/Client.csv")
record = pd.read_csv(BASE / "data/raw/Record.csv")
df = record.merge(client, on="Customer_ID", how="inner")
df.to_parquet(BASE / "data/processed/merged_raw.parquet", index=False)

report = []
def log(s=""):
    report.append(str(s))
    print(s)

log(f"Merged shape: {df.shape}")
log(f"Churn balance:\n{df['churn'].value_counts(normalize=True).round(4)}")

# ---------- 1. Missingness ----------
miss = df.isna().sum().sort_values(ascending=False)
miss_pct = (miss / len(df) * 100).round(1)
top_miss = miss_pct[miss_pct > 0].head(25)
log(f"\nColumnas con missing: {(miss > 0).sum()} de {df.shape[1]}")
log(top_miss.to_string())

fig, ax = plt.subplots(figsize=(8, 7))
top_miss.sort_values().plot.barh(ax=ax, color="#c0392b")
ax.set_xlabel("% missing")
ax.set_title("Top columnas por % de valores faltantes")
fig.tight_layout()
fig.savefig(FIG / "missingness.png", dpi=140)
plt.close(fig)

# ---------- 2. Target ----------
fig, ax = plt.subplots(figsize=(5, 4))
counts = df["churn"].value_counts().sort_index()
ax.bar(["se queda (0)", "churn (1)"], counts.values, color=["#2c7fb0", "#d95f02"])
ax.set_ylabel("Clientes")
ax.set_title("Distribución de churn")
for i, v in enumerate(counts.values):
    ax.text(i, v + 500, f"{v:,}", ha="center")
fig.tight_layout()
fig.savefig(FIG / "churn_balance.png", dpi=140)
plt.close(fig)

# ---------- 3. Numéricas clave vs churn ----------
key_num = ["rev_Mean", "mou_Mean", "totmrc_Mean", "eqpdays", "months",
           "custcare_Mean", "drop_blk_Mean", "change_mou", "change_rev",
           "ovrmou_Mean", "roam_Mean", "hnd_price", "adjrev", "avg3mou"]
key_num = [c for c in key_num if c in df.columns]

stats = df.groupby("churn")[key_num].mean().T
stats["diff_%"] = ((stats[1] - stats[0]) / stats[0].abs().replace(0, np.nan) * 100).round(1)
log("\nMedia por clase (0=se queda, 1=churn) y % diferencia:")
log(stats.round(2).to_string())

fig, axes = plt.subplots(4, 4, figsize=(16, 13))
for ax, col in zip(axes.ravel(), key_num):
    for label, grp, color in [(0, "se queda", "#2c7fb0"), (1, "churn", "#d95f02")]:
        vals = df.loc[df["churn"] == label, col].dropna()
        lo, hi = vals.quantile([0.01, 0.99])
        ax.hist(vals.clip(lo, hi), bins=40, alpha=0.55, label=grp, color=color, density=True)
    ax.set_title(col, fontsize=10)
    ax.legend(fontsize=8)
for ax in axes.ravel()[len(key_num):]:
    ax.axis("off")
fig.suptitle("Distribución por clase (recortado a percentiles 1–99)", y=1.0)
fig.tight_layout()
fig.savefig(FIG / "numeric_vs_churn.png", dpi=140)
plt.close(fig)

# ---------- 4. Correlación con churn (point-biserial) ----------
num_df = df.select_dtypes(include=[np.number]).drop(columns=["Customer_ID"], errors="ignore")
corr = num_df.corr(numeric_only=True)["churn"].drop("churn").sort_values(key=abs, ascending=False)
log("\nTop 20 correlaciones absolutas con churn:")
log(corr.head(20).round(3).to_string())

fig, ax = plt.subplots(figsize=(8, 6))
top_corr = corr.head(20).sort_values()
colors = ["#d95f02" if v > 0 else "#2c7fb0" for v in top_corr]
top_corr.plot.barh(ax=ax, color=colors)
ax.set_title("Correlación con churn (top 20 |r|)")
ax.axvline(0, color="black", lw=0.8)
fig.tight_layout()
fig.savefig(FIG / "corr_churn.png", dpi=140)
plt.close(fig)

# ---------- 5. Near-duplicados (correlación entre features) ----------
feat_corr = num_df.drop(columns=["churn"]).corr().abs()
upper = feat_corr.where(np.triu(np.ones(feat_corr.shape), k=1).astype(bool))
pairs = [(c, r, upper.loc[r, c]) for c in upper.columns for r in upper.index if upper.loc[r, c] > 0.95]
log(f"\nPares de features con |r|>0.95 (near-duplicados): {len(pairs)}")
for r, c, v in sorted(pairs, key=lambda x: -x[2])[:15]:
    log(f"  {r} ~ {c}: {v:.3f}")

# ---------- 6. Segmentos vs churn ----------
log("\nChurn rate por segmento:")
for seg in ["area", "crclscod", "prizm_social_one", "creditcd", "refurb_new", "new_cell", "asl_flag"]:
    if seg in df.columns:
        t = df.groupby(seg)["churn"].agg(["mean", "count"])
        t = t[t["count"] > 500].sort_values("mean", ascending=False)
        log(f"\n[{seg}]")
        log(t.head(8).round(3).to_string())

# churn por area (figura)
if "area" in df.columns:
    area_churn = df.groupby("area")["churn"].mean().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(9, 6))
    area_churn.plot.barh(ax=ax, color="#2c7fb0")
    ax.axvline(df["churn"].mean(), color="#d95f02", ls="--", label=f"promedio {df['churn'].mean():.3f}")
    ax.set_xlabel("Churn rate")
    ax.set_title("Churn por área geográfica")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "churn_by_area.png", dpi=140)
    plt.close(fig)

# ---------- 7. eqpdays detalle (señal del tutorial) ----------
fig, ax = plt.subplots(figsize=(8, 5))
bins = np.arange(0, df["eqpdays"].max() + 100, 100)
df["eqpdays_bin"] = pd.cut(df["eqpdays"], bins=bins)
eq = df.groupby("eqpdays_bin", observed=True)["churn"].agg(["mean", "count"])
eq = eq[eq["count"] > 100]
ax.plot(range(len(eq)), eq["mean"], marker="o", color="#d95f02")
ax.set_xticks(range(len(eq)))
ax.set_xticklabels([str(b) for b in eq.index], rotation=60, ha="right", fontsize=8)
ax.axhline(df["churn"].mean(), color="gray", ls="--", label="promedio")
ax.set_ylabel("Churn rate")
ax.set_title("Churn rate por antigüedad del equipo (eqpdays)")
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "churn_by_eqpdays.png", dpi=140)
plt.close(fig)
df = df.drop(columns=["eqpdays_bin"])

(MET / "eda_summary.txt").write_text("\n".join(report))
print("\nFiguras en:", FIG)
print("Resumen en:", MET / "eda_summary.txt")
