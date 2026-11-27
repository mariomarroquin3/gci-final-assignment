"""Shared paths, data loading and helpers for the pipeline scripts.

Every script that needs the model matrix, the train/test split or the scored test set imports
from here, so the split (70/30, stratified, seed 42) and the index handling are defined once.
Scripts are run as `python scripts/<name>.py`, so `from common import ...` resolves to this file.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.30
BASE = Path(__file__).resolve().parent.parent
PROC = BASE / "data/processed"
MET = BASE / "outputs/metrics"
FIG = BASE / "outputs/figures/modeling"
MODELS = BASE / "models"

# Final XGBoost configuration, shared by modeling, train_final, shap_analysis and analysis_deep.
XGB_PARAMS = dict(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                  colsample_bytree=0.8, eval_metric="logloss", random_state=SEED, n_jobs=-1)


def load_model_matrix():
    """Return (X, y) from data/processed/model_matrix.parquet (index = original row position)."""
    df = pd.read_parquet(PROC / "model_matrix.parquet")
    return df.drop(columns=["churn", "Customer_ID"]), df["churn"]


def load_raw():
    return pd.read_parquet(PROC / "merged_raw.parquet")


def split(X, y):
    """The one train/test split used everywhere. X_te.index are original row positions."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def load_split():
    X, y = load_model_matrix()
    return split(X, y)


def load_test_scored():
    """Scored test set (columns: churn, score) indexed by the original customer row.

    Older versions of modeling.py saved the file without the index. In that case the index is
    rebuilt from the same split and the labels are checked against the model matrix.
    """
    scored = pd.read_parquet(PROC / "test_scored.parquet")
    if (scored.index == pd.RangeIndex(len(scored))).all():
        y = pd.read_parquet(PROC / "model_matrix.parquet", columns=["churn"])["churn"]
        _, te = train_test_split(y.index, test_size=TEST_SIZE, stratify=y, random_state=SEED)
        assert len(te) == len(scored) and (y.loc[te].values == scored["churn"].values).all(), \
            "test_scored.parquet does not match the split: re-run modeling.py"
        scored = scored.copy()
        scored.index = te
    return scored


def bootstrap_ci(y, p, n_boot=500, seed=0, top_frac=0.10):
    """95% bootstrap CIs for AUC and for the precision of the top `top_frac` of the ranking."""
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.RandomState(seed)
    k = int(len(y) * top_frac)
    aucs, tops = [], []
    for _ in range(n_boot):
        i = rng.randint(0, len(y), len(y))
        aucs.append(roc_auc_score(y[i], p[i]))
        tops.append(y[i][np.argsort(-p[i])][:k].mean())
    q = [2.5, 97.5]
    return {"auc_ci": [round(float(v), 4) for v in np.percentile(aucs, q)],
            "top_decile_precision_ci": [round(float(v), 4) for v in np.percentile(tops, q)]}


# Plain-language names for the variables shown to a non-technical audience (deck figures and text).
PLAIN_LABELS = {
    "eqpdays": "Handset age (days)", "months": "Months with the operator", "change_mou": "Recent change in minutes used",
    "mou_momentum": "Usage trend (last month vs 6-month avg)", "uniqsubs": "Subscribers in the household",
    "hnd_price": "Handset price", "avgqty": "Calls per month (lifetime avg)", "mou_Mean": "Minutes used per month",
    "overage_ratio": "Share of minutes over the plan", "totmrc_Mean": "Monthly plan fee", "lor": "Years at current address",
    "rev_intensity": "Bill relative to plan fee", "drop_vce_Mean": "Dropped calls", "avgrev": "Monthly bill (lifetime avg)",
    "fail_rate": "Failed-call rate", "avg6mou": "Minutes per month (6-month avg)", "iwylis_vce_Mean": "Incoming mobile-to-mobile calls",
    "avgmou": "Minutes per month (lifetime avg)", "asl_flag_Y": "Account spending limit", "mou_cvce_Mean": "Minutes of completed calls",
    "avg6qty": "Calls per month (6-month avg)", "avg3rev": "Monthly bill (3-month avg)", "rev_Mean": "Monthly bill",
    "phones": "Handsets issued", "models": "Handset models issued", "adjrev": "Lifetime revenue", "adjmou": "Lifetime minutes",
    "adjqty": "Lifetime calls", "old_device": "Handset older than 400 days", "usage_decline": "Usage fell more than 25%",
    "rev_momentum": "Bill trend (3 vs 6 months)", "care_rate": "Care calls per month of tenure", "avg6rev": "Monthly bill (6-month avg)",
    "refurb_new_R": "Refurbished handset", "ovrmou_Mean": "Minutes over the plan", "ovrrev_Mean": "Overage charges",
    "change_rev": "Recent change in bill", "mou_rvce_Mean": "Minutes of received calls", "peak_vce_Mean": "Peak-hour calls",
    "opk_vce_Mean": "Off-peak calls", "mou_opkv_Mean": "Off-peak minutes", "mou_peav_Mean": "Peak-hour minutes",
    "actvsubs": "Active subscribers in the household",
    "change_missing": "Usage-change data missing", "usage_missing": "Usage data missing",
    "zero_usage_paid": "Paying with zero minutes", "low_usage": "Under 10 minutes a month",
    "price_missing": "Handset price missing", "demo_block_missing": "Demographics missing", "hnd_webcap_WCMB": "Web-capable handset", "creditcd_Y": "Has a credit card",
}


def plain(name):
    return PLAIN_LABELS.get(name, name)


class SkewWinsorizer(BaseEstimator, TransformerMixin):
    """For linear models only: clip heavy-tailed columns to the training p1/p99 and apply a signed log.
    Limits are learned in fit(), so inside a pipeline the validation fold never informs them."""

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


def prior_shift(score, pi_sample, pi_real):
    """Probability in a population with churn pi_real, from a score calibrated on the balanced sample (Bayes)."""
    s = np.clip(score, 1e-6, 1 - 1e-6)
    odds = s / (1 - s) * (pi_real / (1 - pi_real)) / (pi_sample / (1 - pi_sample))
    return odds / (1 + odds)


def population_weights(y, pi_real, n=100_000):
    """Weights that turn the balanced sample into a population of n customers with churn pi_real.

    Churners in the sample are over-represented (49.6% vs 2-6%), so every total (contacted, retained, net value)
    must weight churners by pi_real/pi_sample and stayers by (1-pi_real)/(1-pi_sample). Unweighted sums over the
    sample overstate the value of targeting by ~35-40%.
    """
    y = np.asarray(y)
    pi_s = y.mean()
    w = np.where(y == 1, pi_real / pi_s, (1 - pi_real) / (1 - pi_s))
    return w / w.sum() * n


# Offer economics, ASSUMPTIONS to be measured in the pilot. Two different rates (they are not the same thing):
#   accept = share of contacted customers who take the offer (we pay `cost` for each of them, churner or not)
#   uplift = Δp / p: the offer cuts a customer's churn probability from p to (1 - uplift)·p, i.e.
#            Δp_i = P(retained | offer) - P(retained | no offer) = uplift · p_i  (what the A/B test estimates)
# uplift can never exceed accept: only customers who take the offer can be retained by it.
OFFER_TERMS = {  # (cost if accepted, contact cost, accept, uplift)
    "credit": (15.0, 3.0, 0.30, 0.15),
    "device": (40.0, 5.0, 0.20, 0.20),
    "contact": (0.0, 2.0, 0.00, 0.05),
}
MARGIN, MONTHS = 0.40, 12


def expected_profit(p, rev, terms, uplift_scale=1.0):
    """EP_i = Δp_i · V_i − (accept · cost + contact), with Δp_i = uplift · p_i and V_i = rev_i · margin · 12 months.

    Returns (ep, delta_p, expected_cost_per_contact)."""
    cost, contact, accept, uplift = terms
    uplift = min(uplift * uplift_scale, 1.0)
    accept = max(accept, uplift) if cost > 0 else accept
    delta_p = uplift * np.asarray(p)
    exp_cost = accept * cost + contact
    return delta_p * np.asarray(rev) * MARGIN * MONTHS - exp_cost, delta_p, exp_cost
