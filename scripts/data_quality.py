"""Data-quality audit of the merged table: what is missing, invalid, inconsistent or extreme, and whether
it matters for churn.
Entrada: data/processed/merged_raw.parquet
Salida: outputs/metrics/dq_issues.csv (one row per check), dq_missing_blocks.csv, dq_columns.csv,
        outputs/figures/slides/dq_missing_signal.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import BASE, MET, load_raw

df = load_raw()
y = df["churn"]
base = y.mean()
KIDS = ["kid0_2", "kid3_5", "kid6_10", "kid11_15", "kid16_17"]
rows = []


def check(category, name, mask, handling, note=""):
    mask = mask.fillna(False)
    rows.append({"category": category, "check": name, "n": int(mask.sum()), "pct_of_base": mask.mean(),
                 "churn_rate": y[mask].mean() if mask.any() else np.nan,
                 "lift_vs_base": (y[mask].mean() / base) if mask.any() else np.nan,
                 "handling": handling, "note": note})


# --- Missing blocks (structured, not random) ---
check("missing", "All usage averages missing (rev_Mean ... roam_Mean)", df["rev_Mean"].isna(),
      "flag usage_missing; keep as missing (no median fill)", "same 357 rows miss every *_Mean billing field")
check("missing", "Usage-change fields missing while usage present", df["change_mou"].isna() & df["rev_Mean"].notna(),
      "flag change_missing", "no previous 3-month window to compare against")
check("missing", "6-month averages missing (avg6*)", df["avg6mou"].isna(), "flag (already >5% rule: no)",
      "mostly customers with 6-7 months")
check("missing", "Handset price missing", df["hnd_price"].isna(), "flag price_missing")
check("missing", "Handset web capability missing", df["hnd_webcap"].isna(), "kept as its own category")
check("missing", "Whole demographic block missing (truck ... creditcd)", df["truck"].isna(), "flag (structured block)",
      "the same 1,732 rows miss 12 demographic fields together")
for c in ["numbcars", "dwllsize", "HHstatin", "ownrent", "lor", "income", "adults", "infobase"]:
    check("missing", f"{c} missing (third-party demographics)", df[c].isna(), "median / 'MISSING' + flag",
          "missingness carries almost no churn signal")

# --- Unknown codes that are really 'missing' ---
check("unknown_code", "All five kid flags = 'U' (unknown)", (df[KIDS] == "U").all(axis=1),
      "read 'U' as unknown, keep only 'Y' as information", "kid flags are Y/U, never N")
check("unknown_code", "marital = 'U'", df["marital"] == "U", "kept as category")
check("unknown_code", "new_cell = 'U'", df["new_cell"] == "U", "kept as category")
check("unknown_code", "hnd_webcap = 'UNKW'", df["hnd_webcap"] == "UNKW", "kept as category")
check("unknown_code", "dualband = 'U'", df["dualband"] == "U", "kept as category")

# --- Invalid values ---
check("invalid", "Negative handset age (eqpdays < 0)", df["eqpdays"] < 0, "set to 0 (cannot be negative)")
check("invalid", "Negative monthly revenue (rev_Mean < 0)", df["rev_Mean"] < 0, "set to 0 for value calculations")
check("invalid", "Negative plan fee (totmrc_Mean < 0)", df["totmrc_Mean"] < 0, "set to 0")
check("invalid", "No active subscriber on the account (actvsubs = 0)", df["actvsubs"] == 0, "kept, flagged in report")
check("invalid", "Adjusted revenue above total revenue (adjrev > totrev)", df["adjrev"] > df["totrev"], "kept (billing adjustments)")

# --- Behavioural edge cases worth a flag ---
check("behaviour", "Paying but not using: 0 minutes with a positive bill", (df["mou_Mean"] == 0) & (df["rev_Mean"] > 0),
      "flag zero_usage_paid", "dormant lines: strongest single flag in the data")
check("behaviour", "Near-zero usage (< 10 min/month)", df["mou_Mean"] < 10, "flag low_usage")
check("behaviour", "Multi-line accounts (> 7 subscribers)", df["uniqsubs"] > 7, "kept; tree models are robust to the tail")

# --- Extreme values (p99.9) ---
for c in ["rev_Mean", "mou_Mean", "change_mou", "change_rev", "roam_Mean", "ovrrev_Mean"]:
    q = df[c].quantile(0.999)
    check("extreme", f"{c} above p99.9 ({q:,.0f})", df[c] > q, "kept for trees; log/winsorize for linear models")

issues = pd.DataFrame(rows)
issues.to_csv(MET / "dq_issues.csv", index=False)

# column-level profile
prof = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing_pct": df.isna().mean(), "n_unique": df.nunique()})
num = df.select_dtypes("number")
prof.loc[num.columns, "min"] = num.min()
prof.loc[num.columns, "max"] = num.max()
prof.loc[num.columns, "negatives"] = (num < 0).sum()
prof.loc[num.columns, "zeros_pct"] = (num == 0).mean()
prof.rename_axis("column").to_csv(MET / "dq_columns.csv")

# Customer_ID order vs tenure (acquisition order, not leakage)
dec = df.groupby(pd.qcut(df["Customer_ID"], 10, labels=False)).agg(
    churn_rate=("churn", "mean"), median_months=("months", "median"), median_eqpdays=("eqpdays", "median"))
dec.rename_axis("customer_id_decile").to_csv(MET / "dq_customer_id_order.csv")

# figure: which data gaps / edge cases carry churn signal
show = issues[issues["category"].isin(["missing", "behaviour", "unknown_code"]) & (issues["n"] >= 200)].copy()
show = show[~show["check"].str.contains("third-party")].sort_values("churn_rate")
fig, ax = plt.subplots(figsize=(9.2, 5.2))
col = ["#d95f02" if r > base + 0.05 else ("#1f77b4" if r < base - 0.05 else "#888888") for r in show["churn_rate"]]
ax.barh(range(len(show)), show["churn_rate"] * 100, color=col)
ax.set_yticks(range(len(show)))
ax.set_yticklabels([f"{c}  (n={n:,})" for c, n in zip(show["check"], show["n"])], fontsize=8.5)
ax.axvline(base * 100, color="black", ls="--", lw=1)
ax.text(base * 100 + 0.5, len(show) - 0.5, f"average {base:.0%}", fontsize=8)
for i, v in enumerate(show["churn_rate"] * 100):
    ax.text(v + 0.6, i, f"{v:.0f}%", va="center", fontsize=8)
ax.set_xlim(0, 95); ax.set_xlabel("Churn rate (%)")
ax.set_title("Data gaps are not random: some of them predict churn")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(BASE / "outputs/figures/slides/dq_missing_signal.png", dpi=150); plt.close(fig)

print(issues[["category", "check", "n", "churn_rate", "handling"]].round(3).to_string(index=False))
print(dec.round(3).to_string())
