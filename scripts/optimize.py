"""Optimizacion de modelos (Optuna) + blend - GCI Final Assignment.
Objetivo: maximizar ROC-AUC en 3-fold estratificado (seed 42), acotado en tiempo.
Salida: outputs/metrics/optimization.txt + models/best_blend.json
"""
import json
import numpy as np
import pandas as pd
import optuna
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

optuna.logging.set_verbosity(optuna.logging.WARNING)
SEED = 42
BASE = Path(__file__).resolve().parent.parent
MET = BASE / "outputs/metrics"
out = []
def log(s=""):
    out.append(str(s)); print(s, flush=True)

df = pd.read_parquet(BASE / "data/processed/model_matrix.parquet")
X = df.drop(columns=["churn", "Customer_ID"])
y = df["churn"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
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

results = {}
for name, obj, n in [("XGBoost", xgb_obj, 30), ("LightGBM", lgbm_obj, 30), ("CatBoost", cb_obj, 15)]:
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(obj, n_trials=n, show_progress_bar=False)
    results[name] = study.best_params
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

best_name = max({**{k: roc_auc_score(y_te, v) for k, v in probas.items()},
                 "blend": roc_auc_score(y_te, p_blend)}.items(), key=lambda kv: kv[1])
log(f"\nGANADOR: {best_name[0]} con test AUC {best_name[1]:.4f}")

np.save(BASE / "data/processed/test_scores_optimized.npy", probas[best_name[0]] if best_name[0] != "blend" else p_blend)
(BASE / "models/best_blend.json").write_text(json.dumps(
    {"winner": best_name[0], "test_auc": round(best_name[1], 4), "params": results}, indent=2, default=str))
(MET / "optimization.txt").write_text("\n".join(out))
