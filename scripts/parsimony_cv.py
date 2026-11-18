"""How few variables does the ranking need, and do contract-cycle features help? 5-fold CV, same folds.
Entrada: data/processed/model_matrix.parquet, merged_raw.parquet
Salida: outputs/metrics/parsimony_cv.csv, parsimony_top_features.csv, churn_by_tenure_month.csv,
        outputs/figures/slides/ins_parsimony.png

Variants
  full        current model matrix (228 columns)
  cycle       full + contract-cycle features (months to the nearest 12-month anniversary, in-window flags)
  top-k       only the k features with the highest gain; the ranking is computed on each training fold,
              so the selection never sees the validation fold
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from common import BASE, MET, SEED, XGB_PARAMS, load_model_matrix, load_raw

KS = [5, 10, 20, 40]
X, y = load_model_matrix()
raw = load_raw()

# churn by tenure month: is there a second cliff at the 24-month anniversary?
bym = raw.groupby("months")["churn"].agg(["mean", "size"]).rename(columns={"mean": "churn_rate", "size": "n"})
bym[bym["n"] >= 300].to_csv(MET / "churn_by_tenure_month.csv")

Xc = X.copy()
m = Xc["months"]
Xc["months_to_anniv"] = np.minimum(m % 12, 12 - m % 12)          # 0 = on a 12-month anniversary
Xc["months_since_anniv"] = m % 12
Xc["in_renewal_window"] = m.between(11, 13).astype(int)
Xc["in_second_window"] = m.between(23, 25).astype(int)
Xc["first_cycle"] = (m < 11).astype(int)

params = {**XGB_PARAMS, "tree_method": "hist"}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
rows, picked = [], []
for fold, (tr, va) in enumerate(cv.split(X, y)):
    def fit_auc(M):
        mdl = XGBClassifier(**params).fit(M.iloc[tr], y.iloc[tr])
        p = mdl.predict_proba(M.iloc[va])[:, 1]
        k = int(len(va) * 0.10)
        return mdl, roc_auc_score(y.iloc[va], p), y.iloc[va].values[np.argsort(-p)][:k].mean()

    full, auc, top = fit_auc(X)
    rows.append({"fold": fold, "variant": "full", "n_features": X.shape[1], "auc": auc, "top_decile_precision": top})
    _, auc, top = fit_auc(Xc)
    rows.append({"fold": fold, "variant": "cycle", "n_features": Xc.shape[1], "auc": auc, "top_decile_precision": top})
    gain = pd.Series(full.get_booster().get_score(importance_type="total_gain")).sort_values(ascending=False)
    for k in KS:
        cols = list(gain.index[:k])
        _, auc, top = fit_auc(X[cols])
        rows.append({"fold": fold, "variant": f"top-{k}", "n_features": k, "auc": auc, "top_decile_precision": top})
        if k == 10:
            picked += cols
    print("fold", fold, {r["variant"]: round(r["auc"], 4) for r in rows[-(2 + len(KS)):]}, flush=True)

res = pd.DataFrame(rows)
res.to_csv(MET / "parsimony_cv.csv", index=False)
summ = res.groupby("variant").agg(n_features=("n_features", "first"), auc=("auc", "mean"), auc_std=("auc", "std"),
                                  top_decile_precision=("top_decile_precision", "mean")).sort_values("n_features")
base = res[res.variant == "full"].set_index("fold").auc
summ["delta_vs_full"] = [(res[res.variant == v].set_index("fold").auc - base).mean() for v in summ.index]
summ.round(4).to_csv(MET / "parsimony_summary.csv")
pd.Series(picked).value_counts().rename("folds_selected").rename_axis("feature").to_csv(MET / "parsimony_top_features.csv")
print(summ.round(4).to_string())
print(pd.Series(picked).value_counts().to_string())

d = summ[summ.index.str.startswith("top") | (summ.index == "full")]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ax.errorbar(range(len(d)), d["auc"], yerr=d["auc_std"], marker="o", color="#d95f02", capsize=3)
ax.set_xticks(range(len(d))); ax.set_xticklabels([f"{int(n)} variables" for n in d["n_features"]])
for i, v in enumerate(d["auc"]):
    ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=9)
ax.set_ylim(0.62, 0.72); ax.set_ylabel("ROC-AUC (5-fold CV)")
ax.set_title("Ranking quality vs number of variables used")
ax.grid(axis="y", alpha=.3); ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(BASE / "outputs/figures/slides/ins_parsimony.png", dpi=150); plt.close(fig)
