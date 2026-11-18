"""Entrena y guarda el modelo final (XGBoost) - GCI Final Assignment.
Salida: models/xgboost_final.json (formato portable de XGBoost) + models/model_card.json (config + metricas)
Cargar: xgboost.XGBClassifier().load_model("models/xgboost_final.json")
"""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
import xgboost

from common import MODELS, XGB_PARAMS, load_split, bootstrap_ci

MODELS.mkdir(exist_ok=True)

X_tr, X_te, y_tr, y_te = load_split()

model = XGBClassifier(**XGB_PARAMS)
model.fit(X_tr, y_tr)
p = model.predict_proba(X_te)[:, 1]
pred = (p >= 0.5).astype(int)

k = int(len(y_te) * 0.10)
top_decile_precision = float(y_te.values[np.argsort(-p)][:k].mean())

metrics = {
    "accuracy": round(accuracy_score(y_te, pred), 4),
    "roc_auc": round(roc_auc_score(y_te, p), 4),
    "precision": round(precision_score(y_te, pred), 4),
    "recall": round(recall_score(y_te, pred), 4),
    "f1": round(f1_score(y_te, pred), 4),
    "lift_top_decile_churn_rate": round(top_decile_precision, 4),  # computed, not hard-coded
    "bootstrap_95ci": bootstrap_ci(y_te, p),
}

model.save_model(MODELS / "xgboost_final.json")
card = {
    "model": "XGBoost classifier",
    "task": "Telecom customer churn (binary classification, ranking use case)",
    "framework": f"xgboost {xgboost.__version__}",
    "artifact": "xgboost_final.json (load with XGBClassifier().load_model)",
    "hyperparameters": model.get_params(),
    "data": f"Company A telecom (GCI course): 100,000 customers, {X_tr.shape[1]} features after FE; "
            "train/test 70/30 stratified, random_state=42",
    "metrics_test": metrics,
    "features": list(X_tr.columns),
    "notes": "Model used as a risk-ranking tool for targeted retention (Device Refresh proposal). "
             "Raw data NOT redistributed (GCI course data-protection terms).",
}
(MODELS / "model_card.json").write_text(json.dumps(card, indent=2, default=str))

# round-trip check: the saved artifact must reproduce the in-memory predictions
reloaded = XGBClassifier()
reloaded.load_model(MODELS / "xgboost_final.json")
assert np.allclose(reloaded.predict_proba(X_te)[:, 1], p, atol=1e-6), "reloaded model differs"
print("Modelo guardado y verificado:", MODELS / "xgboost_final.json")
print(json.dumps(metrics, indent=2))
