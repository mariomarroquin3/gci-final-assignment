"""Construye notebooks/final_assignment.ipynb (entregable 2, autocontenido).
Uso: uv run python scripts/build_notebook.py
Luego: uv run jupyter nbconvert --to notebook --execute notebooks/final_assignment.ipynb --inplace
"""
import re
import sys
import nbformat as nbf
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from deck_numbers import N  # figures quoted in markdown come from outputs/metrics


def fill(text):
    """Replace <<key>> / <<key.sub>> tokens with values from deck_numbers.N."""
    def get(m):
        v = N
        for part in m.group(1).split('.'):
            v = v[part]
        return str(v)
    return re.sub(r'<<([\w.]+)>>', get, text)


BASE = Path(__file__).resolve().parent.parent
import base64 as _b64, json as _json, zlib as _zlib
NB_TABLES = ["smote_leakage.csv", "insights_renewal_heatmap.csv", "insights_playbook.csv", "insights_breakeven.csv",
             "insights_effect.csv", "insights_effect_curve.csv", "parsimony_summary.csv", "parsimony_top_features.csv",
             "churn_by_tenure_month.csv", "validation_cohort.csv", "calibration_summary.csv", "ranking_at_k.csv"]
_blob = _b64.b64encode(_zlib.compress(_json.dumps(
    {f: (BASE / "outputs/metrics" / f).read_text(encoding="utf8") for f in NB_TABLES}).encode(), 9)).decode()
EMBEDDED_BLOB = "\n".join(f'    "{_blob[i:i + 100]}"' for i in range(0, len(_blob), 100))

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(fill(s)))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# GCI Final Assignment — Telecom Churn: From Prediction to a Retention Playbook

**GCI World 2026 · Matsuo-Iwasawa Laboratory, The University of Tokyo**
Author: Mario Alejandro Marroquín

**Scenario.** We are associates on a proof-of-concept (PoC) engagement for *Company A*, an anonymous wireless operator (~100,000 subscribers). The task: run EDA, build at least one machine learning model, and turn both into a **business proposal with quantified impact**.

**This notebook** is the reproducible technical backbone of the slide deck:
1. Data loading & problem definition
2. EDA — the signals behind the proposal
3. Feature engineering (hypothesis-driven)
4. Model comparison (5 models, same split, seed 42)
5. Final model evaluation: lift, calibration, fairness, error analysis
6. SHAP interpretation — actionable levers vs. descriptors
7. Business translation: ROI model with sensitivity analysis
8. Proposal summary, limitations, next steps

> **Data note.** `Client.csv` and `Record.csv` are provided by the GCI course and are **not redistributed** (data-protection terms). Place them under `data/raw/` to run this notebook end-to-end.""")

md("""## 1. Setup & data loading

The two tables join 1:1 on `Customer_ID`: account/demographics (`Client.csv`) and usage/billing means plus the `churn` label (`Record.csv`). **Target definition (per Company A): churn = the customer left 31–60 days after the observation date.**""")

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

sns.set_theme(style="whitegrid")
SEED = 42

BASE = Path.cwd()
if BASE.name == "notebooks":
    BASE = BASE.parent

def find_data(names):
    # look for the course CSVs in data/raw/, next to the notebook or in telecom/
    for folder in [BASE / "data/raw", BASE, BASE / "telecom", BASE / "data"]:
        for n in names:
            if (folder / n).exists():
                return folder / n
    raise FileNotFoundError(f"Put {names[0]} next to this notebook, in data/raw/ or in telecom/")


client = pd.read_csv(find_data(["Client.csv"]))
record = pd.read_csv(find_data(["Record.csv", "Record (1).csv"]))
df = record.merge(client, on="Customer_ID", how="inner")
print(f"Client {client.shape} | Record {record.shape} | merged {df.shape}")
print("Duplicate Customer_IDs:", df["Customer_ID"].duplicated().sum())
print("\\nChurn balance:")
print(df["churn"].value_counts(normalize=True).round(4))""")

md("""**Precomputed tables.** A few sections (SMOTE leakage test, parsimony CV, segment insights, validation checks) read tables produced by longer scripts in the project repository (`scripts/*.py`, minutes to hours of CPU). So that this single notebook runs on its own, compressed copies of those tables are embedded below and written to `outputs/metrics/` **only if they are not already there**; with the full repository, the scripts regenerate them (`python scripts/run_all.py`).""")

code(f"""import base64, json, zlib
EMBEDDED_TABLES = (
{EMBEDDED_BLOB}
)
metrics_dir = BASE / "outputs/metrics"
written = []
for name, text in json.loads(zlib.decompress(base64.b64decode(EMBEDDED_TABLES))).items():
    if not (metrics_dir / name).exists():
        metrics_dir.mkdir(parents=True, exist_ok=True)
        (metrics_dir / name).write_text(text, encoding="utf8")
        written.append(name)
print(f"precomputed tables written: {{len(written)}} (already present: {{len(json.loads(zlib.decompress(base64.b64decode(EMBEDDED_TABLES)))) - len(written)}})")""")

md("""The target is almost perfectly balanced (≈50/50) — unusual for churn data, so **accuracy is meaningful here** and no resampling (SMOTE/weights) is needed. With ~100 columns, we first check missingness and redundancy.""")

code("""miss = (df.isna().sum() / len(df) * 100).sort_values(ascending=False)
top_miss = miss[miss > 0].head(20)
fig, ax = plt.subplots(figsize=(8, 6))
top_miss.sort_values().plot.barh(ax=ax, color="#c0392b")
ax.set_xlabel("% missing"); ax.set_title("Top columns by missingness")
plt.tight_layout(); plt.show()

# Near-duplicate numeric features (|r| > 0.95)
num = df.select_dtypes(include=[np.number]).drop(columns=["Customer_ID", "churn"])
corr = num.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
pairs = [(r, c, upper.loc[r, c]) for c in upper.columns for r in upper.index if upper.loc[r, c] > 0.95]
print(f"Near-duplicate pairs (|r|>0.95): {len(pairs)}")
for r, c, v in sorted(pairs, key=lambda x: -x[2])[:8]:
    print(f"  {r} ~ {c}: {v:.3f}")""")

md("""**EDA takeaways so far:**
- Heavy missingness is concentrated in third-party demographics (`numbcars` 49%, `dwllsize`/`HHstatin` ~38%) → candidates for median imputation + missingness flags, not row drops.
- ~19 near-duplicate column pairs (e.g. `totcalls`≈`adjqty`, r=1.000) → we keep the interpretable version of each pair.
- **Leakage check:** no feature has a suspiciously high correlation with churn (max |r| ≈ 0.11), consistent with a legitimately hard prediction task — not a leaked label.""")

md("""### 1.1 Data-quality audit — gaps that are not random

Full audit: `scripts/data_quality.py` (`outputs/metrics/dq_issues.csv`). The checks below matter for modeling because their churn rate differs from the 49.6% average: **a data gap can itself be a signal**, and filling it with the median would erase it.""")

code("""base = df["churn"].mean()
checks = {
    "All usage averages missing (357 rows)": df["rev_Mean"].isna(),
    "Usage-change fields missing, usage present": df["change_mou"].isna() & df["rev_Mean"].notna(),
    "Handset price missing": df["hnd_price"].isna(),
    "Handset web capability missing": df["hnd_webcap"].isna(),
    "Whole demographic block missing": df["truck"].isna(),
    "Paying but 0 minutes used (dormant line)": (df["mou_Mean"] == 0) & (df["rev_Mean"] > 0),
    "Negative handset age (invalid)": df["eqpdays"] < 0,
    "Negative revenue or plan fee (invalid)": (df["rev_Mean"] < 0) | (df["totmrc_Mean"] < 0),
    "Income missing (third-party demographics)": df["income"].isna(),
}
dq = pd.DataFrame([{"check": k, "customers": int(m.sum()), "churn_rate": round(df.loc[m, "churn"].mean(), 3)}
                   for k, m in checks.items()])
dq["vs_average"] = (dq["churn_rate"] - base).round(3)
print(dq.to_string(index=False))
print("\\nCustomer_ID follows acquisition order (median tenure by ID decile):",
      df.groupby(pd.qcut(df["Customer_ID"], 10, labels=False))["months"].median().tolist())""")

md("""**Reading:** dormant lines (paying with zero minutes, <<dq_dormant_n>> customers) churn at **<<dq_dormant>>**, and customers whose usage-change fields are missing churn at <<dq_change>>; third-party demographic gaps are neutral. So the pipeline adds explicit flags for these gaps *before* imputing, and sets the invalid negative values to 0. With the same CV folds this lifts XGBoost by <<dq_xgb_delta>> AUC (consistent in all 5 folds) and logistic regression by <<dq_lr_delta>> once its heavy tails are clipped and log-transformed. `Customer_ID` follows the acquisition order (the newest IDs have ~9 months of tenure), so it is never used as a feature.""")

md("""## 2. EDA — the two signals behind the proposal

### Signal 1: handset age (`eqpdays`) — the #1 churn driver""")

code("""fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

# churn by handset-age band
bins = np.arange(0, df["eqpdays"].max() + 100, 100)
eq = df.groupby(pd.cut(df["eqpdays"], bins=bins), observed=True)["churn"].agg(["mean", "count"])
eq = eq[eq["count"] > 100]
axes[0].plot(range(len(eq)), eq["mean"], marker="o", color="#d95f02")
axes[0].set_xticks(range(len(eq)))
axes[0].set_xticklabels([str(b) for b in eq.index], rotation=60, ha="right", fontsize=8)
axes[0].axhline(df["churn"].mean(), color="gray", ls="--", label=f"base rate {df['churn'].mean():.3f}")
axes[0].set_ylabel("Churn rate"); axes[0].set_title("Churn by handset age (eqpdays)")
axes[0].legend()

# churn by usage-change band
cb = df.groupby(pd.cut(df["change_mou"], [-np.inf, -50, -25, 0, 25, 50, np.inf]), observed=True)["churn"].agg(["mean", "count"])
axes[1].bar(range(len(cb)), cb["mean"], color="#2c7fb0")
axes[1].set_xticks(range(len(cb)))
axes[1].set_xticklabels([str(b) for b in cb.index], rotation=45, ha="right", fontsize=8)
axes[1].axhline(df["churn"].mean(), color="gray", ls="--")
axes[1].set_ylabel("Churn rate"); axes[1].set_title("Churn by % change in minutes of use (change_mou)")
plt.tight_layout(); plt.show()

# Independence from tenure: handset age predicts churn *within* tenure bands
df["months_q"] = pd.qcut(df["months"], 4, duplicates="drop")
df["eqp_q"] = pd.qcut(df["eqpdays"], 4, duplicates="drop")
t = df.groupby(["months_q", "eqp_q"], observed=True)["churn"].mean().unstack().round(3)
print("Churn rate: tenure quartiles (rows) x handset-age quartiles (cols)")
print(t)
print(f"\\ncorr(eqpdays, months) = {df[['eqpdays','months']].corr().iloc[0,1]:.3f}  -> related but NOT redundant")
df = df.drop(columns=["months_q", "eqp_q"])""")

md("""**Signal 1 is robust:** within *every* tenure band, older handsets churn more (e.g. 24+-month customers: **<<t24_old>>** churn with a >530-day device vs **<<t24_new>>** with the newest quartile of devices). This is not a tenure proxy (corr 0.48).

### Signal 2: usage decline (`change_mou`) — churn is preceded by disengagement
Churners' recent minutes dropped **−22.8%** vs their own 3-month baseline (stayers: −5.3%). Combined with signal 1:

| Segment | Churn rate |
|---|---|
| Old device (>400d) **and** usage declining (>−25%) | **56.9%** |
| New device, stable usage | 44.4% |

**Business reading:** churn in this base is *baked in over time* — aging devices and fading engagement — which means it can be **detected early and acted upon**. That is the core of our proposal (Section 7).""")

md("""### 2.1 Two mechanisms inside "device age" (from `scripts/insights.py`)

Crossing tenure with device age separates a **renewal cliff** (months 11-13) from **handset-age decay** among long-tenure customers.""")

code("""heat = pd.read_csv(BASE / "outputs/metrics/insights_renewal_heatmap.csv")
print("Churn rate by tenure band (rows) and device-age quartile (columns):")
print(heat.pivot(index="tenure_band", columns="device_band", values="churn_rate").round(3))
print("\\nCustomers per cell:")
print(heat.pivot(index="tenure_band", columns="device_band", values="n"))""")

md("""**Reading:** customers in months 11-13 (<<cliff_share>> of the base) churn at <<cliff_churn>> **even with the newest handsets (<<cliff_newest>>)**, so this is a contract-end effect (hypothesis), not a device problem. Among customers with 24+ months, churn rises from <<t24_new>> (newest handsets) to <<t24_old>> (oldest): the device-age mechanism. Two mechanisms call for two offers.""")

md("""## 3. Feature engineering — hypothesis-driven

| Feature | Hypothesis |
|---|---|
| `old_device` = eqpdays > 400 | Device age drives upgrade-driven churn (lever: handset offer for valuable customers) |
| `usage_decline` = change_mou < −25% | Disengagement precedes churn (lever: early-warning outreach) |
| `rev_intensity` = rev_Mean / totmrc_Mean | Value beyond base plan |
| `care_rate` = custcare_Mean / months | Service friction |
| `fail_rate` = drop_blk_Mean / comp_vce_Mean | Perceived network quality |
| `mou_momentum` = mou_Mean / avg6mou | Recent vs. historical engagement |
| `rev_momentum` = avg3rev / avg6rev | Revenue momentum |
| `overage_ratio` = ovrmou_Mean / mou_Mean | Bill-shock frustration |

Plus: drop 11 near-duplicate columns; **data-quality fixes** (flags for missing usage/change/price/demographic blocks and for dormant lines paying with zero minutes; negative handset age, revenue and plan fee set to 0); median-impute numerics (+flags for >5% missing); one-hot encode categoricals. The data-quality audit is in section 1.1.""")

code("""DROP_DUPES = ["totcalls", "totmou", "totrev", "attempt_Mean", "complete_Mean",
              "vceovr_Mean", "ccrndmou_Mean", "comp_dat_Mean", "avg3mou", "avg3qty", "inonemin_Mean"]
df = df.drop(columns=[c for c in DROP_DUPES if c in df.columns])

# data-quality fixes: flag missing blocks and dormant lines before imputing; negative values are invalid
df["usage_missing"] = df["rev_Mean"].isna().astype(int)
df["change_missing"] = (df["change_mou"].isna() & df["rev_Mean"].notna()).astype(int)
df["price_missing"] = df["hnd_price"].isna().astype(int)
df["demo_block_missing"] = df["truck"].isna().astype(int)
df["zero_usage_paid"] = ((df["mou_Mean"] == 0) & (df["rev_Mean"] > 0)).astype(int)
df["low_usage"] = (df["mou_Mean"] < 10).astype(int)
for c in ["eqpdays", "rev_Mean", "totmrc_Mean"]:
    df[c] = df[c].clip(lower=0)

df["old_device"] = (df["eqpdays"] > 400).astype(int)
df["usage_decline"] = (df["change_mou"] < -25).astype(int)
df["rev_intensity"] = df["rev_Mean"] / (df["totmrc_Mean"].abs() + 1)
df["care_rate"] = df["custcare_Mean"] / (df["months"] + 1)
df["fail_rate"] = df["drop_blk_Mean"] / (df["comp_vce_Mean"] + 1)
df["mou_momentum"] = df["mou_Mean"] / (df["avg6mou"] + 1)
df["rev_momentum"] = df["avg3rev"] / (df["avg6rev"] + 1)
df["overage_ratio"] = df["ovrmou_Mean"] / (df["mou_Mean"] + 1)

df = df.replace([np.inf, -np.inf], np.nan)
num_cols = df.select_dtypes(include=[np.number]).columns.drop(["churn", "Customer_ID"])
for c in num_cols:
    if df[c].isna().mean() > 0.05:
        df[f"{c}_was_missing"] = df[c].isna().astype(int)
    df[c] = df[c].fillna(df[c].median())
cat_cols = df.select_dtypes(include=["str", "object"]).columns
for c in cat_cols:
    df[c] = df[c].fillna("MISSING")
df = pd.get_dummies(df, columns=list(cat_cols), drop_first=True, dtype=int)

print("Model matrix:", df.shape, "| remaining NAs:", int(df.isna().sum().sum()))""")

md("""## 4. Model comparison

Five models on the **same 70/30 stratified split (seed 42)**. Churn here is genuinely hard to predict (weak per-customer signal), so we compare honestly and pick by ROC-AUC — the model will be used to **rank** customers, not to make binary verdicts.""")

code("""from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

class SkewWinsorizer(BaseEstimator, TransformerMixin):
    # linear model only: clip heavy-tailed columns to the training p1/p99 and apply a signed log
    def __init__(self, min_unique=20):
        self.min_unique = min_unique
    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.cols_ = [c for c in X.columns if X[c].nunique() > self.min_unique and not str(c).endswith("_was_missing")]
        self.lo_, self.hi_ = X[self.cols_].quantile(0.01), X[self.cols_].quantile(0.99)
        return self
    def transform(self, X):
        X = pd.DataFrame(X).copy()
        v = X[self.cols_].clip(self.lo_, self.hi_, axis=1)
        X[self.cols_] = np.sign(v) * np.log1p(v.abs())
        return X

X = df.drop(columns=["churn", "Customer_ID"])
y = df["churn"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
print(f"train {X_tr.shape} / test {X_te.shape}")

models = {
    "Baseline (most-frequent)": DummyClassifier(strategy="most_frequent", random_state=SEED),
    "Logistic Regression": make_pipeline(SkewWinsorizer(), StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
    "Random Forest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8,
                             eval_metric="logloss", random_state=SEED, n_jobs=-1),
    "LightGBM": LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31,
                               subsample=0.8, colsample_bytree=0.8,
                               random_state=SEED, n_jobs=-1, verbose=-1),
}
rows, probas = [], {}
for name, m in models.items():
    m.fit(X_tr, y_tr)
    p = m.predict_proba(X_te)[:, 1]
    probas[name] = p
    pred = (p >= 0.5).astype(int)
    rows.append({"model": name, "accuracy": round(accuracy_score(y_te, pred), 4),
                 "roc_auc": round(roc_auc_score(y_te, p), 4),
                 "precision": round(precision_score(y_te, pred), 4),
                 "recall": round(recall_score(y_te, pred), 4),
                 "f1": round(f1_score(y_te, pred), 4)})

comp = pd.DataFrame(rows)
comp""")

md("""**Chosen model: XGBoost** — best CV-AUC on the training set (<<cv_auc>>); test ROC-AUC <<auc>> (95% CI <<auc_ci>>), accuracy <<acc>>. We keep LightGBM as a near-tied alternative and Logistic Regression as the interpretable reference. All hyperparameter choices and the optimization log are in `scripts/optimize.py` / `outputs/metrics/optimization.txt`.

## 5. Final model evaluation — as a ranking tool

With ~50/50 classes but weak individual signal, the right question is not \"is each prediction right?\" but **\"if we only contact k% of the base, how many churners do we catch?\"**""")

code("""best_name = comp.loc[comp["roc_auc"].idxmax(), "model"]
p_best = probas[best_name]

lift = pd.DataFrame({"y": y_te.values, "p": p_best})
lift["decile"] = pd.qcut(lift["p"], 10, labels=False, duplicates="drop")
dec = lift.groupby("decile").agg(n=("y", "size"), churn_rate=("y", "mean"))
dec = dec.sort_index(ascending=False)
dec["cum_capture"] = (dec["churn_rate"] * dec["n"]).cumsum() / lift["y"].sum()

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].bar([f"D{i}" for i in dec.index], dec["churn_rate"],
            color=["#d95f02" if i >= 8 else "#2c7fb0" for i in dec.index])
axes[0].axhline(y_te.mean(), color="gray", ls="--", label=f"base rate {y_te.mean():.3f}")
axes[0].set_ylabel("Real churn rate"); axes[0].set_title(f"Real churn by risk decile ({best_name})")
axes[0].legend()
axes[1].plot(range(1, 11), dec["cum_capture"] * 100, marker="o", color="#d95f02")
axes[1].plot([0, 10], [0, 100], color="gray", ls="--", label="random targeting")
axes[1].set_xlabel("Deciles contacted (highest risk first)"); axes[1].set_ylabel("% churners captured")
axes[1].set_title("Cumulative gain"); axes[1].legend()
plt.tight_layout(); plt.show()
print(dec.round(3))
print(f"\\nprecision@10% (share of contacted who churn): {dec['churn_rate'].iloc[0]:.1%} | "
      f"recall@30% (share of all churners reached): {dec['cum_capture'].iloc[2]:.0%}  [balanced sample]")""")

code("""# Robustness checks: calibration, ablation, fairness, error profile
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

fig, ax = plt.subplots(figsize=(6, 5.5))
frac, mean_pred = calibration_curve(y_te, p_best, n_bins=10, strategy="quantile")
ax.plot(mean_pred, frac, marker="o", color="#d95f02",
        label=f"XGBoost (Brier {brier_score_loss(y_te, p_best):.3f})")
ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
ax.set_xlabel("Mean predicted score"); ax.set_ylabel("Real churn fraction")
ax.set_title("Calibration — scores are usable as probabilities"); ax.legend()
plt.tight_layout(); plt.show()

# Ablation: what do our 8 engineered features add?
NEW_FEATS = ["old_device", "usage_decline", "rev_intensity", "care_rate",
             "fail_rate", "mou_momentum", "rev_momentum", "overage_ratio"]
m_abl = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                    colsample_bytree=0.8, eval_metric="logloss", random_state=SEED, n_jobs=-1)
m_abl.fit(X_tr.drop(columns=NEW_FEATS), y_tr)
auc_abl = roc_auc_score(y_te, m_abl.predict_proba(X_te.drop(columns=NEW_FEATS))[:, 1])
print(f"Ablation — AUC with business FE: {roc_auc_score(y_te, p_best):.4f} | without: {auc_abl:.4f} "
      f"(their value is interpretability: 4 of the SHAP top-20 are engineered features)")

# Fairness: stable AUC across geography and income bands
raw_meta = record.merge(client, on="Customer_ID", how="inner")
area = raw_meta.loc[X_te.index, "area"]
print("\\nAUC by area (top 5):")
for a in area.value_counts().head(5).index:
    mask = (area == a).values
    print(f"  {a[:35]:37s}: {roc_auc_score(y_te[mask], p_best[mask]):.3f} (n={mask.sum():,})")

# Error profile: which churners do we miss?
pred = (p_best >= 0.5).astype(int)
fn = (pred == 0) & (y_te.values == 1); tp = (pred == 1) & (y_te.values == 1)
cols = [c for c in ["eqpdays", "months", "change_mou", "rev_Mean"] if c in X.columns]
print("\\nMissed churners (FN) vs detected (TP), means:")
print(pd.DataFrame({"FN (missed)": X_te[fn][cols].mean(), "TP (caught)": X_te[tp][cols].mean()}).round(1))
print(f"FN share of churners: {fn.sum() / (y_te.values == 1).sum():.1%} — 'silent' churn (newer device, *rising* usage): our model catches decay-driven churn; abrupt churn stays a declared limitation")""")

md("""## 6. SHAP — separating actionable levers from descriptors

For executives, what matters is not the full driver list but **which drivers the company can act on**.""")

code("""import shap

best_model = models[best_name]
explainer = shap.TreeExplainer(best_model)
sv = explainer.shap_values(X_te.iloc[:5000])
imp = pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(sv).mean(axis=0)}) 
imp = imp.sort_values("mean_abs_shap", ascending=False)

ACTIONABLE = {"eqpdays", "old_device", "usage_decline", "change_mou", "mou_momentum",
              "fail_rate", "drop_blk_Mean", "care_rate", "custcare_Mean", "overage_ratio",
              "ovrmou_Mean", "rev_intensity", "totmrc_Mean", "rev_momentum", "hnd_price", "refurb_new_R"}
top20 = imp.head(20).copy()
top20["type"] = ["ACTIONABLE lever" if f in ACTIONABLE else "descriptor" for f in top20["feature"]]

fig, ax = plt.subplots(figsize=(9, 7))
top20.iloc[::-1].plot.barh(x="feature", y="mean_abs_shap", ax=ax,
    color=["#d95f02" if t == "ACTIONABLE lever" else "#8c8c8c" for t in top20.iloc[::-1]["type"]], legend=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#d95f02", label="actionable lever"), Patch(color="#8c8c8c", label="descriptor")])
ax.set_xlabel("mean |SHAP| (impact on churn score)")
ax.set_title("Top 20 churn drivers — levers vs. descriptors")
plt.tight_layout(); plt.show()
top20""")

md("""### 6.1 Validation for use: newer customers, calibration and ranking metrics (from `scripts/validation_checks.py`)

1. **Out-of-cohort test.** The data are one snapshot with no dates, so a true time split is impossible. `Customer_ID` follows the acquisition order, so the closest proxy is to train on the oldest 70% of IDs and test on the newest 30%, a later cohort than any the model saw.
2. **Calibration.** Reliability by decile, Brier score and expected calibration error (ECE): the expected-profit rule uses the probabilities themselves, not only their order.
3. **Ranking metrics at k.** precision@k = share of contacted customers who churn; recall@k = share of all churners reached; lift@k = precision@k / base rate. Shown on the balanced sample and on a real base with 6.1% churn (customers weighted by class, k = share of that base).""")

code("""for f in ["validation_cohort.csv", "calibration_summary.csv", "ranking_at_k.csv"]:
    print(f); print(pd.read_csv(BASE / "outputs/metrics" / f).round(3).to_string(index=False)); print()""")

md("""**Reading:** on the newest cohort (median tenure <<cohort_months>> months vs <<random_months>>) the AUC is <<auc_cohort>>, so the model does not degrade on customers acquired after its training data. Brier <<brier>> vs 0.250 for the base rate and a calibration error of <<ece>> (<<ece_new>> on the newest cohort) mean the probabilities can feed the expected-profit rule. For the top 10%, "80%" is the **precision on the balanced sample** (<<prec10_s>> of contacted churn; recall <<rec10_s>>, lift <<lift10_s>>). In a real base with 6.1% churn the same model gives precision <<prec10_r>>, recall <<rec10_r>> and lift <<lift10_r>>.""")

md("""**Reading:** `eqpdays` dominates (2× the second driver) — and it is *actionable*: you cannot change a customer's region or tenure, but you **can** change their device. Usage momentum (`change_mou`, `mou_momentum`) is the second actionable family. Geography/tenure/credit descriptors inform *who* is risky but have no direct lever.

## 7. Business translation — from risk scores to money

**Starting point:** a *pure subsidy* ($150/handset) destroys ROI, so the first offer studied is a **device upgrade with financing + trade-in** (~$40 effective cost per acceptance; 48% of industry executives name financing as its #1 retention benefit, Trustonic 2026). Sections 7.1–7.4 then show why a fixed top-10% campaign with this offer only works on the balanced sample, and how targeting by expected profit fixes it.

**Assumptions (all stated):** 40% contribution margin · 12-month retention horizon · $40 offer cost + $5 contact cost · 20% offer success (sensitivity 10–30%; to be validated by an A/B pilot — Ascarza 2018).""")

code("""MARGIN, MONTHS_RET = 0.40, 12
COST_OFFER, COST_CONTACT = 40.0, 5.0
SUCCESS = 0.20
SCALE = 100_000 / 30_000  # test-set results scaled to the full 100k base

scored = pd.DataFrame({"score": p_best, "churn": y_te.values}, index=X_te.index)
scored["rev_Mean"] = raw_meta.loc[X_te.index, "rev_Mean"].values
scored["eqpdays"] = raw_meta.loc[X_te.index, "eqpdays"].values
scored = scored.sort_values("score", ascending=False).reset_index(drop=True)

rows = []
for pct in [1, 2.5, 5, 10, 15, 20, 30]:
    k = max(1, int(len(scored) * pct / 100))
    topk = scored.head(k)
    churners = int(topk["churn"].sum())
    value = topk.loc[topk["churn"] == 1, "rev_Mean"].mean() * MARGIN * MONTHS_RET
    benefit = churners * SUCCESS * value
    cost = k * (COST_OFFER * SUCCESS + COST_CONTACT)
    rows.append({"target_%": pct, "contacted": round(k * SCALE),
                 "churn_rate": round(churners / k, 3),
                 "retained": round(churners * SUCCESS * SCALE),
                 "net_impact_$": round((benefit - cost) * SCALE),
                 "ROI_%": round((benefit - cost) / cost * 100)})
roi = pd.DataFrame(rows)
roi""")

code("""fig, ax = plt.subplots(figsize=(8, 4.5))
ax2 = ax.twinx()
ax.bar(roi["target_%"].astype(str), roi["net_impact_$"], color="#2c7fb0", alpha=0.8)
ax2.plot(roi["target_%"].astype(str), roi["ROI_%"], marker="o", color="#d95f02", label="ROI %")
ax.set_xlabel("% of customer base contacted (highest risk first)")
ax.set_ylabel("Net impact per period (USD)"); ax2.set_ylabel("ROI %")
ax.set_title("Fixed top-N% campaign on the balanced sample: impact and ROI by depth")
ax2.legend(loc="upper left")
plt.tight_layout(); plt.show()

# Sensitivity at the recommended point (top 10%), recomputed from first principles
top10 = scored.head(int(len(scored) * 0.10))
churners10 = int(top10["churn"].sum())
value10 = top10.loc[top10["churn"] == 1, "rev_Mean"].mean() * MARGIN * MONTHS_RET
sens = []
for s in [0.10, 0.20, 0.30]:
    benefit = churners10 * s * value10
    cost = len(top10) * (COST_OFFER * s + COST_CONTACT)
    sens.append({"success_rate": f"{s:.0%}", "net_impact_$": round((benefit - cost) * SCALE),
                 "ROI_%": round((benefit - cost) / cost * 100)})
print("Sensitivity at top-10% targeting (scaled to full base):")
print(pd.DataFrame(sens).to_string(index=False))

print("\\nThese figures assume the sample's 49.6% churn; section 7.1 re-scales them to realistic churn.")""")

md("""### 7.1 Stress test: the sample is balanced, the real base is not

The tables above treat the sample's 49.6% churn as Company A's true churn rate. Operators typically lose 2–6% of subscribers per month (América Móvil Q2-2025: 6.1% Central America, 3.0% Mexico). The model's **TPR/FPR at each score cut-off do not depend on prevalence, but precision does**. We reweight to a given prevalence π:

`contacted = N·(TPR·π + FPR·(1−π))`, `churners targeted = N·π·TPR`, `precision = π·TPR / contacted/N`.""")

code("""N_BASE = 100_000
P_pos, P_neg = scored["churn"].sum(), (1 - scored["churn"]).sum()
cum_tp = scored["churn"].cumsum().values
cum_fp = (1 - scored["churn"]).cumsum().values
cum_rev = (scored["rev_Mean"] * scored["churn"]).cumsum().values

rows = []
for label, pi in [("sample as-is", scored["churn"].mean()), ("6.1% churn", 0.061), ("3.0% churn", 0.030), ("2.0% churn", 0.020)]:
    for pct in [2.5, 5, 10, 20, 30]:
        k = int(len(scored) * pct / 100)
        tpr, fpr = cum_tp[k - 1] / P_pos, cum_fp[k - 1] / P_neg
        contacted = N_BASE * (tpr * pi + fpr * (1 - pi))
        churners = N_BASE * pi * tpr
        value = cum_rev[k - 1] / cum_tp[k - 1] * MARGIN * MONTHS_RET
        benefit = churners * SUCCESS * value
        cost = contacted * (COST_OFFER * SUCCESS + COST_CONTACT)
        rows.append({"churn": label, "target_%": pct, "precision": round(churners / contacted, 3),
                     "net_impact_$": round(benefit - cost), "ROI_%": round((benefit - cost) / cost * 100)})
prev = pd.DataFrame(rows)
print(prev.pivot(index="target_%", columns="churn", values="net_impact_$")[["sample as-is", "6.1% churn", "3.0% churn", "2.0% churn"]])
print("\\nPrecision at top 10%:", prev[prev["target_%"] == 10].set_index("churn")["precision"].to_dict())""")

md("""**Reading:** the same fixed top-10% campaign that nets ~<<asis_net>> on the balanced sample **loses money at 2–6% real churn**, because most contacted customers would have stayed (precision falls from <<asis_prec>> to <<hi_prec>> at 6.1% churn and <<mid_prec>> at 3.0%). The headline ROI therefore cannot be used as a forecast; it needs (a) Company A's true churn rate and (b) a smarter selection rule.""")

md("""### 7.2 Profit-based targeting (Lemmens & Gupta)

Instead of a fixed decile, contact customer *i* only if expected profit is positive:
`EP_i = Δp_i · V_i − (acceptance · offer_cost + contact_cost)`, where `Δp_i = P(retained | offer) − P(retained | no offer)` is the **incremental** effect of the offer, assumed equal to `uplift · p_i` (the offer keeps a share *uplift* of the customers who would otherwise leave), and *acceptance* is the share of contacted customers who take the offer — we pay for every taker, churner or not, so acceptance ≥ uplift. `p_i` is the prevalence-adjusted churn probability (odds shift, assuming the score is calibrated on the sample, Brier 0.2197) and `V_i = revenue · margin · 12 months`. Totals are **weighted** so the balanced test set represents 100k real customers (churners weigh π/π_s, stayers (1−π)/(1−π_s)). Uplift (credits 15%, handset 20%) and acceptance (30% / 20%) are **assumptions the randomized pilot measures**: uplift is the churn difference between control and offer groups.""")

code("""OFFERS = {"Device Refresh ($40; uplift 20%, acceptance 20%)": (40.0, 5.0, 0.20, 0.20),   # cost, contact, acceptance, uplift
          "Loyalty credit ($15; uplift 15%, acceptance 30%)": (15.0, 3.0, 0.30, 0.15)}
pi_s = scored["churn"].mean()
odds_s = scored["score"].clip(1e-6, 1 - 1e-6) / (1 - scored["score"].clip(1e-6, 1 - 1e-6))
V = scored["rev_Mean"].clip(lower=0) * MARGIN * MONTHS_RET
res = []
for pi in [0.061, 0.030]:
    odds = odds_s * (pi / (1 - pi)) / (pi_s / (1 - pi_s))
    p = odds / (1 + odds)
    y_ = scored["churn"].values
    w = np.where(y_ == 1, pi / pi_s, (1 - pi) / (1 - pi_s)); w = w / w.sum() * N_BASE   # sample -> 100k real customers
    for name, (c_off, c_con, acc, upl) in OFFERS.items():
        dp = (upl * p).values                                 # incremental retention Δp_i
        ep = dp * V.values - (acc * c_off + c_con)
        sel = ep > 0
        cost = (acc * c_off + c_con) * w[sel].sum()
        res.append({"churn": f"{pi:.1%}", "offer": name, "contacted_%_of_base": round(100 * w[sel].sum() / N_BASE, 1),
                    "kept_per_month": round((w * dp)[sel].sum()),
                    "net_impact_$_per_30d": round((w * ep)[sel].sum()), "ROI_%": round(100 * (w * ep)[sel].sum() / cost)})
pd.DataFrame(res)""")

md("""### 7.3 Why not the 85–90% accuracies reported in some papers?

Some studies report 85–90% accuracy with GWO-attention-ConvLSTM or hybrid ensembles "depending on down-sampling/synthetic balancing". We reproduced the *setup* (not the architectures) on this data with `scripts/smote_leakage_experiment.py`: churners subsampled to 10%, then models trained under four protocols. Results are read from `outputs/metrics/smote_leakage.csv`.""")

code("""leak = pd.read_csv(BASE / "outputs/metrics/smote_leakage.csv")
leak[["scenario", "model", "test_churn_share", "majority_acc", "accuracy", "auc", "pr_auc", "recall_churn"]]""")

md("""**Reading:** with an honest split the accuracy equals the "always predict stay" baseline and AUC is <<honest_auc>> (XGBoost). Applying SMOTE or duplication **before** the split lifts accuracy to <<smote_acc>> (XGBoost; 0.998 with duplication + Random Forest) and AUC to <<smote_auc>>–1.00 — the test set then contains synthetic or duplicated copies of training points. Those headline numbers measure leakage, not skill. Our target is already balanced, so no resampling is used, and ~0.70 AUC (confirmed by Optuna tuning and a 3-model blend) is the honest signal ceiling.""")

md("""### 7.4 Churn is value-neutral; segment playbook (from `scripts/insights.py`)

Churners pay <<rev_churners>> on average vs <<rev_stayers>> for stayers, and churn is flat across revenue tiers (<<tier_low_churn>> low tier vs <<tier_high_churn>> high tier, with <<tier_x>> the revenue). So the budget has to follow value.

Segments are mutually exclusive and checked in this order; the two "handset > 300 days" segments come from a depth-3 decision tree on the customers left after the first three rules. Churn probabilities are prior-shifted to 6.1% monthly churn, and **every total is weighted** so the balanced sample represents 100k real customers (churners weigh π/π_s, stayers (1−π)/(1−π_s)); unweighted sums would overstate the value by ~35–40%.""")

code("""play = pd.read_csv(BASE / "outputs/metrics/insights_playbook.csv").set_index("segment")
order = ["Renewal window (months 11-13)", "Near-zero usage", "Aged handset (> 540d)", "Usage falling, handset > 300d",
         "Paying overage, handset > 300d", "No clear mechanism"]
cols = ["offer", "pct_of_churners", "churn_rate_sample", "churn_adj_6.1%", "contacted_6.1%", "retained_6.1%", "net_per_30d_6.1%", "roi_pct_6.1%"]
print(play.loc[order, cols].round(3).to_string())
tot61, tot30 = play["net_per_30d_6.1%"].sum(), play["net_per_30d_3.0%"].sum()
print(f"\\nTotal net per 30 days (100k customers): 6.1% churn ${tot61:,.0f} | 3.0% churn ${tot30:,.0f}")

be = pd.read_csv(BASE / "outputs/metrics/insights_breakeven.csv")
print("\\nBreak-even monthly revenue for expected profit > 0 (6.1% churn):")
print(be[be.prevalence == 0.061][["offer", "churn_assumed", "p", "breakeven_monthly_revenue"]].to_string(index=False))""")

md("""**Reading:** a $15 renewal credit pays for customers paying at least <<be_renewal>>/month (<<be_renewal_top>> in the top-risk quintile); a $40 device offer needs <<be_device>>/month (<<be_device_top>> in the top-risk quintile). Handset subsidies are a premium-tier tool, while renewal and reactivation credits are the volume lever. Total: +<<play_total61>> net per 30 days at 6.1% churn (+<<play_total30>> at 3.0%), offer costs and success rates being assumptions for the pilot.""")

md("""### 7.4b How much churn does the playbook remove?

Retained customers per month = Σ (weight × Δp_i) over the contacted customers, with Δp_i = uplift × p_i. The second table varies the (unknown) uplift of the offers.""")

code("""eff = pd.read_csv(BASE / "outputs/metrics/insights_effect.csv")
print(eff.round(4).to_string(index=False))
curve = pd.read_csv(BASE / "outputs/metrics/insights_effect_curve.csv")
print("\\nEffect at 6.1% churn vs uplift of the credit offers (device offer scales in proportion):")
print(curve.iloc[::2][["credit_uplift", "contacted", "retained", "reduction_relative", "net_per_30d"]].round(3).to_string(index=False))""")

md("""**Reading:** with today's assumed uplift and acceptance the playbook keeps ~<<eff_retained61>> customers a month per 100k, cutting monthly churn by <<eff_rel61>> (to <<eff_after61>>) at <<eff_cpr61>> per customer kept. It pays, but it does not remove much churn: a 10% cut needs an uplift of ~<<succ_for_10>> (5% needs ~<<succ_for_5>>). That uplift — churn in the control group minus churn in the offer group — is exactly what the randomized pilot measures. <<unexplained>> of churners fall in no mechanism (newer handsets, stable usage, often first-year customers); explaining them needs exit reasons, porting requests, contract end dates and payment history.""")

md("""### 7.5 How few variables does the ranking need? (from `scripts/parsimony_cv.py`)

5-fold CV with the same folds. For each fold the variables are ranked by gain on the training part only, then a model is refit with the top *k*. A second variant adds contract-cycle features (months to the nearest 12-month anniversary, renewal-window flags).""")

code("""ps = pd.read_csv(BASE / "outputs/metrics/parsimony_summary.csv")
print(ps.to_string(index=False))
print("\\nVariables in the top 10 and number of folds (of 5) that selected them:")
print(pd.read_csv(BASE / "outputs/metrics/parsimony_top_features.csv").to_string(index=False))
bm = pd.read_csv(BASE / "outputs/metrics/churn_by_tenure_month.csv").set_index("months")
print("\\nChurn around the first and second contract anniversaries:")
print(bm.loc[[10, 11, 12, 13, 14, 22, 23, 24, 25, 26]].round(3).T.to_string())""")

md("""**Reading:** ten variables reach AUC <<k10_auc>> vs <<full_cv_auc>> with all <<n_features>> (<<k10_share>> of it) and almost the same top-decile precision (<<k10_top>> vs <<full_top>>); the same <<k10_stable>> variables are chosen in every fold. Five variables are not enough (AUC <<k5_auc>>). Contract-cycle features change AUC by <<cycle_delta>>, i.e. nothing, and there is no second cliff at months 23–25 (<<second_cliff>>): the renewal cliff is a one-time event the model already captures. For the pilot, a 10-variable scorecard is enough.""")

md("""## 8. Proposal summary

**Problem.** Company A has no early-warning system for churn. In this balanced sample 49.6% of customers churn within 31–60 days, but that is *not* the true churn rate (industry: 2–6% per month). Churn has two distinct mechanisms: a renewal cliff at 11–13 months of tenure (<<cliff_churn>>, <<cliff_newest>> even with the newest handsets) and handset-age decay among long-tenure customers (<<t24_new>> to <<t24_old>>), plus near-zero usage. Network quality, overage and care calls do not separate churn.

**Proposal.** A **retention engine**: score the full base monthly with XGBoost (AUC <<auc>>, accuracy <<acc>>, calibrated), contact a customer only when expected profit is positive, and match the offer to the dominant driver: a renewal credit before month 11 (the largest pool of avoidable churn), low-cost reactivation for disengaged customers, and handset offers only for valuable customers with old handsets (break-even <<be_device>>/month). Segment playbook: +<<play_total61>> net per 30 days at 6.1% churn.

**Quantified impact** (assumptions above, 100k base): on the balanced sample a fixed top-10% campaign shows ~<<asis_net>> net / <<asis_roi>> ROI, but that **does not survive realistic churn** (<<hi_net>> at 6.1%, <<mid_net>> at 3.0%). With profit-based targeting at 6.1% churn: Device Refresh ~<<dr61.net>> net per 30 days (ROI ~<<dr61.roi>>), loyalty credit ~<<lc61.net>> (ROI ~<<lc61.roi>>); at 3.0% churn ~<<dr30.net>>–<<lc30.net>>.

**Honest limitations.** (0) The true churn rate is unknown — the sample is balanced; ROI is shown at 3% and 6.1% and must be re-run with Company A's real figure. (1) Per-customer signal is weak — the model ranks, it does not issue verdicts. (2) At the 0.5 threshold the model misses ~<<missed_share>> of churners (newer devices, rising usage: abrupt rather than decay-driven churn) — a declared blind spot. (3) Risk concentrates in mid-low revenue customers ($<<rev_top>> vs $<<rev_base>> base). (4) Observational data cannot prove the offer *causes* retention.

**Next step (why this PoC earns the contract).** A 2-cell **A/B pilot** (offer vs. no-contact holdout) on customers with EP > 0 — ~<<n4>> per arm detects a 4-point churn reduction (~<<n2>> for 2 points) — to measure true churn, uplift and cost per retained customer — per Ascarza (2018), high-risk customers are not necessarily the most persuadable — then scale with measured, not assumed, economics.

---
*Reproducibility: all seeds fixed to 42; pipeline scripts under `scripts/`; experiment log in `EXPERIMENTS.md`.*""")

nb["cells"] = cells
(BASE / "notebooks").mkdir(exist_ok=True)
nbf.write(nb, BASE / "notebooks/final_assignment.ipynb")
print(f"Notebook escrito: {len(cells)} celdas")
