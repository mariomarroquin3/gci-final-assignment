"""Monitoring baseline for production (MLOps): data drift with PSI, plus the monitoring plan with thresholds.
Entrada: data/processed/model_matrix.parquet, oof_scores.parquet, outputs/metrics/parsimony_top_features.csv
Salida: outputs/metrics/monitoring_drift.csv, outputs/metrics/monitoring_plan.csv

PSI (population stability index) compares a variable's distribution in a reference period with the current one:
    PSI = Σ_b (cur_b − ref_b) · ln(cur_b / ref_b), over 10 quantile bins of the reference.
Rule of thumb: < 0.10 stable, 0.10–0.25 moderate shift, > 0.25 major shift.
With one snapshot, the drill uses the oldest 70% of customer IDs as "reference" and the newest 30% as "current":
it shows what the monthly check would report when a newer cohort arrives.
"""
import numpy as np
import pandas as pd

from common import MET, PROC, load_model_matrix, plain


def psi(ref, cur, bins=10):
    ref, cur = pd.Series(ref).dropna(), pd.Series(cur).dropna()
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(((c - r) * np.log(c / r)).sum())


X, y = load_model_matrix()
ids = pd.read_parquet(PROC / "model_matrix.parquet", columns=["Customer_ID"])["Customer_ID"]
ref = ids.rank(method="first") <= 0.70 * len(ids)
cur = ~ref
score = pd.read_parquet(PROC / "oof_scores.parquet")["score"].values

top = pd.read_csv(MET / "parsimony_top_features.csv")["feature"].tolist()
rows = [{"variable": f, "label": plain(f), "psi": psi(X.loc[ref, f], X.loc[cur, f])} for f in top]
rows.append({"variable": "model_score", "label": "Model score", "psi": psi(score[ref.values], score[cur.values])})
rows.append({"variable": "churn_rate", "label": "Observed churn rate", "psi": np.nan,
             "ref_value": y[ref].mean(), "cur_value": y[cur].mean()})
drift = pd.DataFrame(rows)
drift["status"] = pd.cut(drift["psi"], [-1, 0.10, 0.25, np.inf], labels=["stable", "moderate", "major"]).astype(str)
drift.to_csv(MET / "monitoring_drift.csv", index=False)

plan = pd.DataFrame([
    ("Data drift", "PSI of the 10 scorecard variables and of the score, current month vs training data",
     "PSI > 0.25 on any variable or > 0.10 on the score", "Investigate source; retrain if it persists 2 months"),
    ("Concept drift", "AUC and precision@10% on the control group once churn is observed (31–60 days later)",
     "AUC < 0.67 (drop > 0.03 vs 0.698) or precision@10% falls 20%", "Retrain on the latest labelled months"),
    ("Model performance", "Champion vs challenger (retrained or new model) on the same labelled month",
     "Challenger better by > 0.01 AUC for 2 months", "Promote the challenger"),
    ("Calibration drift", "Brier score and calibration error on the control group; mean score vs observed churn",
     "Calibration error > 3%", "Re-estimate the prior shift with the observed churn; recalibrate (isotonic)"),
    ("Business performance", "Churn of offer vs control group (uplift Δp), acceptance, cost per customer kept, ROI per offer",
     "ROI < 0 or uplift not significant for 2 months", "Stop or redesign that offer"),
    ("Pipeline monitoring", "Row counts, schema, null rates per column, score distribution, job success and runtime",
     "Rows ±5% vs last month, new nulls, failed job", "Block the scoring run and alert the owner"),
    ("Model versioning", "Model, data snapshot and code version (git commit + requirements-lock) stored with every score",
     "Any score without a version", "Reject the batch; every contact list must be reproducible"),
], columns=["component", "what_to_measure", "alert_threshold", "action"])
plan["slide_measure"] = ["PSI of the 10 scorecard variables and the score", "AUC, precision@10% on the control group",
                         "Champion vs challenger on the same month", "Brier, calibration error vs observed churn",
                         "Uplift (offer vs control), cost per kept, ROI", "Row counts, schema, nulls, job status",
                         "Model + data + code version on every score"]
plan["slide_rule"] = ["PSI > 0.25 → investigate; retrain if 2 months", "AUC < 0.67 → retrain on latest labels",
                      "+0.01 AUC for 2 months → promote", "Error > 3% → re-estimate prior, recalibrate",
                      "ROI < 0 for 2 months → stop the offer", "Rows ±5% or failed job → block run",
                      "No version → reject the batch"]
plan.to_csv(MET / "monitoring_plan.csv", index=False)
print(drift.round(3).to_string(index=False))
