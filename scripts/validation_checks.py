"""Three checks on how the model would behave in use: out-of-cohort validation, calibration, ranking metrics.
Entrada: data/processed/model_matrix.parquet, merged_raw.parquet, test_scored.parquet
Salida: outputs/metrics/validation_cohort.csv, calibration_bins.csv, calibration_summary.csv, ranking_at_k.csv,
        outputs/figures/slides/val_calibration_ranking.png

1. Out-of-cohort validation. The data are one snapshot with no dates, so a true time split is impossible.
   Customer_ID follows acquisition order (newest IDs ~9 months of tenure), so the closest proxy is to train on
   the oldest 70% of IDs and test on the newest 30%: the model then scores customers from a later cohort than
   any it was trained on, as it would in production. Compared with the random stratified split.
2. Calibration. Reliability by decile, Brier score (vs 0.25 for predicting the base rate) and expected
   calibration error (ECE), on the random test set and on the newest cohort.
3. Ranking metrics at k = 5/10/20/30% of the base: precision@k (share of contacted who churn), recall@k (share
   of all churners reached) and lift@k (precision / base rate), on the balanced sample and on a real base
   with 6.1% monthly churn (customers weighted by class; k is then a share of the real base).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from xgboost import XGBClassifier

from common import BASE, MET, XGB_PARAMS, load_model_matrix, load_raw, load_test_scored, population_weights, prior_shift

SLIDES = BASE / "outputs/figures/slides"
X, y = load_model_matrix()
raw = load_raw()
ids = pd.read_parquet(BASE / "data/processed/model_matrix.parquet", columns=["Customer_ID"])["Customer_ID"]


def topk(y_true, score, k, w=None):
    """precision, recall and lift when contacting the top k share of the (weighted) base."""
    y_true, score = np.asarray(y_true), np.asarray(score)
    w = np.ones_like(score, dtype=float) if w is None else np.asarray(w, dtype=float)
    o = np.argsort(-score)
    cw = np.cumsum(w[o])
    sel = o[cw <= k * w.sum()]
    prec = (w[sel] * y_true[sel]).sum() / w[sel].sum()
    rec = (w[sel] * y_true[sel]).sum() / (w * y_true).sum()
    base = (w * y_true).sum() / w.sum()
    return prec, rec, prec / base


def ece(y_true, p, bins=10):
    b = pd.qcut(p, bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"p": p, "y": y_true, "b": b}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return float((d["n"] * (d["p"] - d["y"]).abs()).sum() / d["n"].sum()), d


# ---------- 1. out-of-cohort validation ----------
order = ids.rank(method="first")
old = order <= 0.70 * len(ids)
new = ~old
m = XGBClassifier(**XGB_PARAMS).fit(X[old], y[old])
p_new = m.predict_proba(X[new])[:, 1]
sc = load_test_scored()
rows = [{"split": "random stratified 70/30 (test set)", "n_test": len(sc), "test_churn": sc["churn"].mean(),
         "auc": roc_auc_score(sc["churn"], sc["score"]), "brier": brier_score_loss(sc["churn"], sc["score"])},
        {"split": "oldest 70% of IDs -> newest 30%", "n_test": int(new.sum()), "test_churn": y[new].mean(),
         "auc": roc_auc_score(y[new], p_new), "brier": brier_score_loss(y[new], p_new)}]
# newest cohort scored by the random-split model restricted to customers it never saw? (test ∩ newest)
inter = sc.index.isin(X.index[new])
rows.append({"split": "random split, newest-30% customers only", "n_test": int(inter.sum()),
             "test_churn": sc["churn"][inter].mean(), "auc": roc_auc_score(sc["churn"][inter], sc["score"][inter]),
             "brier": brier_score_loss(sc["churn"][inter], sc["score"][inter])})
cohort = pd.DataFrame(rows)
# tenure of each cohort, to show the shift the model has to bridge
cohort["median_months_test"] = [raw.loc[sc.index, "months"].median(), raw.loc[new, "months"].median(),
                                raw.loc[sc.index[inter], "months"].median()]
cohort.to_csv(MET / "validation_cohort.csv", index=False)

# ---------- 2. calibration ----------
e_rand, bins_rand = ece(sc["churn"].values, sc["score"].values)
e_new, bins_new = ece(y[new].values, p_new)
bins_rand.assign(split="random test").to_csv(MET / "calibration_bins.csv")
pd.DataFrame([{"split": "random test", "brier": brier_score_loss(sc["churn"], sc["score"]), "brier_base_rate": 0.25,
               "ece": e_rand},
              {"split": "newest cohort", "brier": brier_score_loss(y[new], p_new), "brier_base_rate":
               y[new].mean() * (1 - y[new].mean()), "ece": e_new}]).to_csv(MET / "calibration_summary.csv", index=False)

# ---------- 3. ranking metrics ----------
w61 = population_weights(sc["churn"].values, 0.061)
rk = []
for k in (0.05, 0.10, 0.20, 0.30):
    for name, w in (("balanced sample (49.6% churn)", None), ("real base (6.1% churn)", w61)):
        pr, rc, lf = topk(sc["churn"].values, sc["score"].values, k, w)
        rk.append({"base": name, "k": k, "precision_at_k": pr, "recall_at_k": rc, "lift_at_k": lf})
    pr, rc, lf = topk(y[new].values, p_new, k)
    rk.append({"base": "newest cohort (balanced)", "k": k, "precision_at_k": pr, "recall_at_k": rc, "lift_at_k": lf})
rank = pd.DataFrame(rk)
rank.to_csv(MET / "ranking_at_k.csv", index=False)

# ---------- figure: reliability diagram + metrics at k ----------
fig, ax = plt.subplots(1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1, 1.25]})
ax[0].plot([0, 1], [0, 1], color="#888888", ls="--", lw=1, label="perfect calibration")
ax[0].plot(bins_rand["p"], bins_rand["y"], marker="o", color="#d95f02",
           label=f"random test · Brier {brier_score_loss(sc['churn'], sc['score']):.3f} · ECE {e_rand:.3f}")
ax[0].plot(bins_new["p"], bins_new["y"], marker="s", color="#1f77b4", alpha=0.8,
           label=f"newest cohort · Brier {brier_score_loss(y[new], p_new):.3f} · ECE {e_new:.3f}")
ax[0].set_xlabel("Predicted churn probability (decile mean)"); ax[0].set_ylabel("Observed churn rate")
ax[0].set_title("Reliability diagram"); ax[0].legend(fontsize=7.5, loc="upper left"); ax[0].set_aspect("equal")
ax[0].set_xlim(0, 1); ax[0].set_ylim(0, 1); ax[0].grid(alpha=.3)
r10 = rank[rank.base == "real base (6.1% churn)"]
s10 = rank[rank.base == "balanced sample (49.6% churn)"]
xs = np.arange(len(r10)); wbar = 0.38
ax[1].bar(xs - wbar / 2, r10["precision_at_k"] * 100, wbar, color="#d95f02", label="precision@k (real base, 6.1%)")
ax[1].bar(xs + wbar / 2, r10["recall_at_k"] * 100, wbar, color="#1f77b4", label="recall@k (real base)")
for i, (pv, rv, lv) in enumerate(zip(r10["precision_at_k"], r10["recall_at_k"], r10["lift_at_k"])):
    ax[1].text(i - wbar / 2, pv * 100 + 1, f"{pv:.0%}", ha="center", fontsize=8)
    ax[1].text(i + wbar / 2, rv * 100 + 1, f"{rv:.0%}", ha="center", fontsize=8)
    ax[1].text(i, -9, f"lift {lv:.1f}×", ha="center", fontsize=8, color="#444444")
ax[1].plot(xs, s10["precision_at_k"].values * 100, color="#d95f02", ls=":", marker="o", ms=3,
           label="precision@k on balanced sample")
ax[1].set_xticks(xs); ax[1].set_xticklabels([f"top {k:.0%}" for k in r10["k"]])
ax[1].set_ylim(-12, 100); ax[1].set_ylabel("%"); ax[1].legend(fontsize=7.5, loc="upper right")
ax[1].set_title("Contacting the top k% of a real base"); ax[1].spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(SLIDES / "val_calibration_ranking.png", dpi=150); plt.close(fig)

print(cohort.round(4).to_string(index=False))
print(pd.read_csv(MET / "calibration_summary.csv").round(4).to_string(index=False))
print(rank.round(3).to_string(index=False))
