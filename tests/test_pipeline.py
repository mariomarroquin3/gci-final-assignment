"""Sanity checks for the pipeline outputs. They need data/processed/* (not versioned) and skip otherwise.

    pip install pytest pymupdf     # pymupdf only for the deck check
    pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from common import MET, MODELS, PROC, BASE, load_model_matrix, load_raw, load_test_scored, split

pytestmark = pytest.mark.skipif(not (PROC / "test_scored.parquet").exists(),
                                reason="run the pipeline first (data/processed is not versioned)")


def test_test_scored_aligned_with_customers():
    """Guards the bug where revenue/device age were looked up with a 0..n index instead of customer rows."""
    sc, raw = load_test_scored(), load_raw()
    assert sc.index.is_unique and sc.index.isin(raw.index).all()
    assert (raw.loc[sc.index, "churn"].values == sc["churn"].values).all()
    _, X_te, _, _ = split(*load_model_matrix())
    assert (sc.index == X_te.index).all()


def test_scores_are_probabilities():
    s = load_test_scored()["score"]
    assert s.between(0, 1).all() and s.nunique() > 1000


def test_no_duplicate_feature_rows():
    X, _ = load_model_matrix()
    assert X.duplicated().sum() == 0


def test_no_missing_values_in_model_matrix():
    X, _ = load_model_matrix()
    assert int(X.isna().sum().sum()) == 0


def test_saved_model_reloads_and_predicts():
    xgboost = pytest.importorskip("xgboost")
    path = MODELS / "xgboost_final.json"
    assert path.exists(), "run train_final.py"
    m = xgboost.XGBClassifier()
    m.load_model(path)
    X, _ = load_model_matrix()
    p = m.predict_proba(X.head(200))[:, 1]
    assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1


def test_model_comparison_matches_ci_file():
    comp = pd.read_csv(MET / "model_comparison.csv").set_index("model")
    ci = pd.read_json(MET / "best_model_ci.json", typ="series")
    best = comp.loc[ci["model"]]
    assert abs(best.roc_auc - ci["test_auc"]) < 1e-3
    assert ci["auc_ci"][0] <= ci["test_auc"] <= ci["auc_ci"][1]


def test_prevalence_roi_is_monotone_in_prevalence():
    r = pd.read_csv(MET / "roi_prevalence.csv")
    r = r[(r.depth_pct == 10) & (r.success == 0.20)].sort_values("prevalence")
    assert r.net_impact.is_monotonic_increasing, "net impact must not fall as churn prevalence rises"


def test_deck_numbers_appear_in_pdf():
    fitz = pytest.importorskip("pymupdf")
    pdf = BASE / "submissions/MarioMarroquin.pdf"
    if not pdf.exists():
        pytest.skip("deck not built")
    from deck_numbers import N
    text = " ".join(" ".join(page.get_text().split()) for page in fitz.open(pdf))
    for key in ["auc", "top10", "asis_net", "hi_net", "mid_net", "t24_old", "t24_new", "t6_10", "low_use"]:
        assert N[key] in text, f"{key}={N[key]} not found in the deck: rebuild with build_slides.py"
    for key in ["cliff_churn", "cliff_newest", "rev_churners", "rev_stayers", "tier_x", "coi_hi_month", "play_total61",
                "be_device", "be_renewal", "price_low", "price_high", "k10_auc", "full_cv_auc", "k10_top", "second_cliff",
                "unexplained", "explained", "eff_retained61", "eff_rel61", "succ_for_10", "n_features"]:
        assert N[key] in text, f"{key}={N[key]} not found in the deck"


def test_insights_outputs_are_consistent():
    heat = pd.read_csv(MET / "insights_renewal_heatmap.csv")
    assert heat.n.sum() <= 100_000 and heat.churn_rate.between(0, 1).all()
    play = pd.read_csv(MET / "insights_playbook.csv")
    assert abs(play.pct_of_base.sum() - 1) < 1e-6, "playbook segments must be mutually exclusive and exhaustive"
    cost = pd.read_csv(MET / "insights_cost_of_inaction.csv")
    assert cost.revenue_leaving_per_month.is_monotonic_increasing
    be = pd.read_csv(MET / "insights_breakeven.csv")
    top = be[(be.prevalence == 0.061) & (be.churn_assumed == "top-quintile churn")]
    assert (top.breakeven_monthly_revenue > 0).all()


def test_parsimony_is_monotone_and_small_model_is_close():
    ps = pd.read_csv(MET / "parsimony_summary.csv").set_index("variant")
    topk = ps[ps.index.str.startswith("top")].sort_values("n_features")
    assert topk.auc.is_monotonic_increasing
    assert ps.loc["full", "auc"] - ps.loc["top-10", "auc"] < 0.02



def test_population_weights_reproduce_prevalence():
    """Totals must be weighted: the balanced sample has to represent a real base with the target churn rate."""
    from common import population_weights, prior_shift
    sc = load_test_scored()
    for pi in (0.061, 0.03):
        w = population_weights(sc["churn"].values, pi)
        assert abs(w.sum() - 100_000) < 1
        assert abs((w * sc["churn"].values).sum() / w.sum() - pi) < 1e-9
        p = prior_shift(sc["score"].values, sc["churn"].mean(), pi)
        assert abs((w * p).sum() / w.sum() - pi) < 0.01, "calibrated scores should average the target churn"


def test_churn_sources_and_effect():
    play = pd.read_csv(MET / "insights_playbook.csv")
    assert abs(play.pct_of_churners.sum() - 1) < 1e-6
    eff = pd.read_csv(MET / "insights_effect.csv").set_index("monthly_churn")
    for pi in (0.061, 0.03):
        r = eff.loc[pi]
        assert 0 < r.retained < r.churners_per_month and 0 < r.reduction_relative < 1
    curve = pd.read_csv(MET / "insights_effect_curve.csv")
    assert curve.reduction_relative.is_monotonic_increasing


def test_ranking_metrics_are_consistent():
    """precision, recall and lift at k are different quantities; check their definitions hold."""
    rk = pd.read_csv(MET / "ranking_at_k.csv")
    for base, g in rk.groupby("base"):
        g = g.sort_values("k")
        assert g.recall_at_k.is_monotonic_increasing, base
        assert (g.precision_at_k.between(0, 1)).all() and (g.lift_at_k > 1).all(), base
    real = rk[rk.base.str.startswith("real base") & (rk.k == 0.10)].iloc[0]
    assert abs(real.lift_at_k - real.precision_at_k / 0.061) < 0.01
    cs = pd.read_csv(MET / "calibration_summary.csv")
    assert (cs.brier < cs.brier_base_rate).all() and (cs.ece < 0.05).all()


def test_expected_profit_separates_uplift_and_acceptance():
    """EP = Δp·V − (acceptance·cost + contact); the offer cost is paid by every taker, not only by saved churners."""
    from common import OFFER_TERMS, expected_profit
    import numpy as np
    for name, (cost, contact, accept, uplift) in OFFER_TERMS.items():
        assert uplift <= max(accept, uplift if cost == 0 else accept), name
        ep, dp, exp_cost = expected_profit(np.array([0.1]), np.array([50.0]), OFFER_TERMS[name])
        assert abs(dp[0] - uplift * 0.1) < 1e-12 and abs(exp_cost - (accept * cost + contact)) < 1e-12
        assert abs(ep[0] - (dp[0] * 50 * 0.4 * 12 - exp_cost)) < 1e-9


def test_monitoring_outputs():
    drift = pd.read_csv(MET / "monitoring_drift.csv")
    assert {"model_score", "eqpdays"} <= set(drift.variable) and (drift.psi.dropna() >= 0).all()
    plan = pd.read_csv(MET / "monitoring_plan.csv")
    assert len(plan) == 7 and plan.alert_threshold.notna().all()
