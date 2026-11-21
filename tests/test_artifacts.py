"""Checks on the versioned artifacts only (no data needed), so they run anywhere."""
import json

import pandas as pd

from common import BASE, MET, MODELS


def test_blend_file_matches_cv_selection():
    d = json.loads((MODELS / "best_blend.json").read_text())
    assert d["winner"] in {"XGBoost", "LightGBM", "CatBoost"}, "winner must be a single model chosen by CV"
    assert "blend" not in d["winner"].lower()
    assert 0.5 < d["cv_auc"] < d["blend_test_auc"] < 1


def test_optimization_log_agrees_with_blend_file():
    d = json.loads((MODELS / "best_blend.json").read_text())
    txt = (MET / "optimization.txt").read_text(encoding="utf8")
    assert f"GANADOR (por CV-AUC): {d['winner']}" in txt


def test_model_comparison_matches_ci_file():
    comp = pd.read_csv(MET / "model_comparison.csv").set_index("model")
    ci = json.loads((MET / "best_model_ci.json").read_text())
    assert abs(comp.loc[ci["model"], "roc_auc"] - ci["test_auc"]) < 1e-3
    assert ci["auc_ci"][0] <= ci["test_auc"] <= ci["auc_ci"][1]


def test_model_card_metrics_match_comparison():
    card = json.loads((MODELS / "model_card.json").read_text())
    comp = pd.read_csv(MET / "model_comparison.csv").set_index("model")
    assert abs(card["metrics_test"]["roc_auc"] - comp.loc["XGBoost", "roc_auc"]) < 1e-3


def test_realistic_prevalence_roi_is_negative_for_blanket_top_decile():
    r = pd.read_csv(MET / "roi_prevalence.csv")
    r = r[(r.depth_pct == 10) & (r.success == 0.20)].set_index("prevalence")
    assert r.loc[0.061, "net_impact"] < 0 < r.loc[r.index.max(), "net_impact"]


def test_playbook_segments_exhaustive_and_headline_positive():
    play = pd.read_csv(MET / "insights_playbook.csv")
    assert abs(play.pct_of_base.sum() - 1) < 1e-6
    eff = pd.read_csv(MET / "insights_effect.csv").set_index("monthly_churn")
    assert 0 < eff.loc[0.061, "reduction_relative"] < 1 and eff.loc[0.061, "net_per_30d"] > 0


def test_no_training_logs_committed():
    assert "catboost_info/" in (BASE / ".gitignore").read_text()
