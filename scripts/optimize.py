"""Optimizacion de modelos (Optuna) + blend - GCI Final Assignment.
Objetivo: maximizar ROC-AUC en 3-fold estratificado (seed 42), acotado en tiempo.
Salida: outputs/metrics/optimization.txt + models/best_blend.json
"""
import json
import sys
import numpy as np
import pandas as pd
import optuna
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from common import SEED, BASE, MET, load_split

optuna.logging.set_verbosity(optuna.logging.WARNING)
SMOKE = "--smoke" in sys.argv  # 2 trials, writes nothing: quick check that the script runs
out = []
def log(s=""):
    out.append(str(s)); print(s, flush=True)

X_tr, X_te, y_tr, y_te = load_split()
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

def cv_auc(make_model):
    scores = []
    for tr, va in cv.split(X_tr, y_tr):
        m = make_model()
        m.fit(X_tr.iloc[tr], y_tr.iloc[tr])
        p = m.predict_proba(X_tr.iloc[va])[:, 1]
        scores.append(roc_auc_score(y_tr.iloc[va], p))
    return float(np.mean(scores))

# ---------- XGBoost ----------
def xgb_obj(trial):
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 200, 800),
        max_depth=trial.suggest_int("max_depth", 3, 9),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        min_child_weight=trial.suggest_int("min_child_weight", 1, 20),
        reg_lambda=trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
        eval_metric="logloss", random_state=SEED, n_jobs=-1,
    )
    return cv_auc(lambda: XGBClassifier(**params))

# ---------- LightGBM ----------
def lgbm_obj(trial):
    params = dict(
        n_estimators=trial.suggest_int("n_estimators", 200, 800),
        num_leaves=trial.suggest_int("num_leaves", 15, 127),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        subsample=trial.suggest_float("subsample", 0.6, 1.0),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
        min_child_samples=trial.suggest_int("min_child_samples", 10, 100),
        reg_lambda=trial.suggest_float("reg_lambda", 0.5, 10.0, log=True),
        random_state=SEED, n_jobs=-1, verbose=-1,
    )
    return cv_auc(lambda: LGBMClassifier(**params))

# ---------- CatBoost ----------
def cb_obj(trial):
    params = dict(
        iterations=trial.suggest_int("iterations", 200, 700),
        depth=trial.suggest_int("depth", 4, 8),
        learning_rate=trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
        random_seed=SEED, verbose=0, thread_count=-1,
    )
    return cv_auc(lambda: CatBoostClassifier(**params))

results, cv_best = {}, {}
for name, obj, n in [("XGBoost", xgb_obj, 30), ("LightGBM", lgbm_obj, 30), ("CatBoost", cb_obj, 15)]:
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(obj, n_trials=2 if SMOKE else n, show_progress_bar=False)
    results[name] = study.best_params
    cv_best[name] = study.best_value
    log(f"{name}: mejor CV-AUC {study.best_value:.4f} | {study.best_params}")

# ---------- Evaluacion en test de los tuneados ----------
def build(name, params):
    if name == "XGBoost":
        return XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1, **params)
    if name == "LightGBM":
        return LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1, **params)
    return CatBoostClassifier(random_seed=SEED, verbose=0, thread_count=-1, **params)

probas = {}
for name, params in results.items():
    m = build(name, params).fit(X_tr, y_tr)
    p = m.predict_proba(X_te)[:, 1]
    probas[name] = p
    log(f"TEST {name} tuneado: AUC {roc_auc_score(y_te, p):.4f}")

p_blend = np.mean([probas[k] for k in probas], axis=0)
log(f"TEST blend (promedio 3): AUC {roc_auc_score(y_te, p_blend):.4f}")

# Winner is chosen on CV-AUC (train only), not on the test set. The blend has no CV estimate here,
# so it is reported as a robustness check and is never the 'winner'.
winner = max(cv_best, key=cv_best.get)
best_name = (winner, roc_auc_score(y_te, probas[winner]))
log(f"\nGANADOR (por CV-AUC): {winner} | CV {cv_best[winner]:.4f} | test AUC {best_name[1]:.4f}")

if SMOKE:
    log("--smoke: nothing written")
    sys.exit(0)
np.save(BASE / "data/processed/test_scores_optimized.npy", probas[winner])
(BASE / "models/best_blend.json").write_text(json.dumps(
    {"winner": winner, "cv_auc": round(cv_best[winner], 4), "test_auc": round(best_name[1], 4),
     "blend_test_auc": round(roc_auc_score(y_te, p_blend), 4), "params": results}, indent=2, default=str))
(MET / "optimization.txt").write_text("\n".join(out))
