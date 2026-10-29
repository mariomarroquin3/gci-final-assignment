# EXPERIMENTS — Registro de experimentos

Semilla global: `random_state=42`. Datos: `data/processed/merged_raw.parquet` (100,000 × 100, join 1:1 Client+Record por Customer_ID).

| # | Fecha | Experimento | Configuración | Score local | Score oficial | Notas |
|---|-------|-------------|---------------|-------------|---------------|-------|
| 0 | 2026-10-29 | Setup + EDA fase 1 | eda_full.py | — | — | Churn 50.4/49.6 balanceado; ver outputs/metrics/eda_summary.txt |
| 0.1 | 2026-10-29 | Deep-dive señales | eqpdays/change_mou vs churn | — | — | eqpdays robusto dentro de bandas de tenure (no es proxy: corr=0.48); eqp>400d + uso en caída → 56.9% churn vs 44.4% baseline bajo; asl_flag=Y retiene (40.9% vs 51.0%) |
| 1 | 2026-10-29 | Comparativa 5 modelos | features.py (11 dupes drop, 8 FE negocio, 4 flags missing, one-hot 228 cols) + modeling.py; split 70/30 estratificado seed 42 | Baseline 0.504/0.500 · LogReg 0.598/0.631 · RF 0.624/0.676 · **XGBoost 0.641/0.697** · LGBM 0.638/0.696 (acc/AUC) | — | Supera benchmark público (0.635/0.691). Lift: top decil 79.2% churn real; top 5 deciles capturan 64.2% de churners. Best=XGBoost |
| 1.1 | 2026-10-29 | ROI v1 (subsidio $150) | roi_model.py | ROI top10% Device Refresh solo 7% | — | RECHAZADO: subsidio puro no cierra ($150 vs valor retenido ~$236) → oferta rediseñada a financiamiento+trade-in (costo $40) + escalado a base 100k |
| 2 | 2026-10-29 | ROI v2 (financiamiento $40, escalado 100k) | roi_model.py | **Top 10% modelo solo: neto $310.5k/periodo, ROI 239%**; top 30%: neto $762k, ROI 195%; Device Refresh filtrado top 10%: neto $149.9k, ROI 188% | — | Sensibilidad exito 10%/20%/30% → ROI 108%/188%/230%. Hallazgo: filtrar por equipo viejo acota el universo sin mejorar precision (79.2% igual) → oferta segmentada por driver, no campana exclusiva de equipos |
| 2.1 | 2026-10-29 | SHAP XGBoost final | shap_analysis.py (TreeExplainer, 5k test) | — | — | Top drivers: eqpdays 0.231, months 0.174, change_mou 0.125, mou_momentum 0.120 (FE nueva), uniqsubs, hnd_price. 4 de mis 8 FE entran al top 20 |
