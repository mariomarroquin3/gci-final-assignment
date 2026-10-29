"""Entrena y guarda el modelo final (XGBoost) - GCI Final Assignment.
Salida: models/xgboost_final.joblib + models/model_card.json (config + metricas)
"""
import json
import joblib
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

SEED = 42
BASE = Path(__file__).resolve().parent.parent
MODELS = BASE / "models"
MODELS.mkdir(exist_ok=True)

df = pd.read_parquet(BASE / "data/processed/model_matrix.parquet")
X = df.drop(columns=["churn", "Customer_ID"])
y = df["churn"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)

model = XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8,
                      eval_metric="logloss", random_state=SEED, n_jobs=-1)
model.fit(X_tr, y_tr)
p = model.predict_proba(X_te)[:, 1]
pred = (p >= 0.5).astype(int)

metrics = {
    "accuracy": round(accuracy_score(y_te, pred), 4),
    "roc_auc": round(roc_auc_score(y_te, p), 4),
    "precision": round(precision_score(y_te, pred), 4),
    "recall": round(recall_score(y_te, pred), 4),
    "f1": round(f1_score(y_te, pred), 4),
    "lift_top_decile_churn_rate": 0.792,  # outputs/metrics/lift_by_decile.csv
}

joblib.dump(model, MODELS / "xgboost_final.joblib")
card = {
    "model": "XGBoost classifier",
    "task": "Telecom customer churn (binary classification, ranking use case)",
    "framework": f"xgboost {__import__('xgboost').__version__}",
    "hyperparameters": model.get_params(),
    "data": "Company A telecom (GCI course): 100,000 customers, 228 features after FE; "
            "train/test 70/30 stratified, random_state=42",
    "metrics_test": metrics,
    "features": list(X.columns),
    "notes": "Model used as a risk-ranking tool for targeted retention (Device Refresh proposal). "
             "Raw data NOT redistributed (GCI course data-protection terms).",
}
(MODELS / "model_card.json").write_text(json.dumps(card, indent=2, default=str))
print("Modelo guardado:", MODELS / "xgboost_final.joblib")
print(json.dumps(metrics, indent=2))
