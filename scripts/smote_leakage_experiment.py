"""Experimento: por que los 85-90% de accuracy de papers con balanceo sintetico no son comparables.
Entrada: Client.csv y Record.csv del curso (ruta en env GCI_DATA o argv[1]).
Salida: outputs/metrics/smote_leakage.csv, outputs/metrics/smote_leakage.txt

Diseno:
- El dataset ya esta ~50/50. Para reproducir el escenario de los papers se submuestrea
  la clase churn hasta 10% (imbalance realista), conservando todos los no-churn.
- A) Sin balanceo, split primero (honesto).
- B) SMOTE solo sobre train, test real (honesto).
- C) SMOTE sobre TODO el dataset y luego split (fuga: el test contiene puntos sinteticos
  interpolados entre vecinos que estan en train).
- D) Oversampling por duplicacion antes del split (fuga: filas identicas en train y test).
Metricas: accuracy, AUC, PR-AUC, recall de churn. Baseline: accuracy de predecir siempre 'no churn'.
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, RandomOverSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, average_precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
SEED = 42
BASE = Path(__file__).resolve().parent.parent
MET = BASE / "outputs/metrics"
DATA = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("GCI_DATA", "."))
CHURN_SHARE = 0.10


def load():
    c = pd.read_csv(DATA / "Client.csv")
    r = pd.read_csv(DATA / "Record (1).csv")
    df = r.merge(c, on="Customer_ID", how="inner")
    y = df.pop("churn")
    df = df.drop(columns=["Customer_ID"])
    cats = [k for k in df.columns if not pd.api.types.is_numeric_dtype(df[k])]
    X = pd.get_dummies(df, columns=cats, dummy_na=True, dtype=float)
    X = X.fillna(X.median())
    return X, y


def imbalance(X, y):
    rng = np.random.RandomState(SEED)
    neg = y.index[y == 0]
    pos = y.index[y == 1]
    n_pos = int(len(neg) * CHURN_SHARE / (1 - CHURN_SHARE))
    keep = np.concatenate([neg, rng.choice(pos, n_pos, replace=False)])
    keep = rng.permutation(keep)
    return X.loc[keep].reset_index(drop=True), y.loc[keep].reset_index(drop=True)


def models():
    return {
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=.8,
                                 colsample_bytree=.7, tree_method="hist", n_jobs=-1, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED),
    }


def score(name, scenario, model, Xtr, ytr, Xte, yte):
    model.fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    pred = p > 0.5
    return {
        "scenario": scenario, "model": name,
        "test_churn_share": round(yte.mean(), 3),
        "majority_acc": round(1 - yte.mean() if yte.mean() < .5 else yte.mean(), 3),
        "accuracy": round(accuracy_score(yte, pred), 3),
        "auc": round(roc_auc_score(yte, p), 3),
        "pr_auc": round(average_precision_score(yte, p), 3),
        "recall_churn": round(recall_score(yte, pred), 3),
    }


X0, y0 = load()
X, y = imbalance(X0, y0)
print(f"dataset simulado: {X.shape}, churn {y.mean():.1%}")

rows = []
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)

# A) honesto, sin balanceo
for n, m in models().items():
    rows.append(score(n, "A. Sin balanceo (honesto)", m, Xtr, ytr, Xte, yte))

# B) SMOTE solo en train
Xs, ys = SMOTE(random_state=SEED).fit_resample(Xtr, ytr)
for n, m in models().items():
    rows.append(score(n, "B. SMOTE solo en train (honesto)", m, Xs, ys, Xte, yte))

# C) SMOTE antes del split (fuga)
Xa, ya = SMOTE(random_state=SEED).fit_resample(X, y)
Xtr2, Xte2, ytr2, yte2 = train_test_split(Xa, ya, test_size=0.30, stratify=ya, random_state=SEED)
for n, m in models().items():
    rows.append(score(n, "C. SMOTE antes del split (FUGA)", m, Xtr2, ytr2, Xte2, yte2))

# D) duplicacion antes del split (fuga)
Xd, yd = RandomOverSampler(random_state=SEED).fit_resample(X, y)
Xtr3, Xte3, ytr3, yte3 = train_test_split(Xd, yd, test_size=0.30, stratify=yd, random_state=SEED)
for n, m in models().items():
    rows.append(score(n, "D. Duplicar antes del split (FUGA)", m, Xtr3, ytr3, Xte3, yte3))

res = pd.DataFrame(rows)
res.to_csv(MET / "smote_leakage.csv", index=False)
txt = res.to_string(index=False)
(MET / "smote_leakage.txt").write_text(
    f"Dataset simulado con {CHURN_SHARE:.0%} de churn ({len(X)} filas). Seed {SEED}.\n\n{txt}\n")
print(txt)
