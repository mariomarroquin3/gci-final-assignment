# RESEARCH — Soluciones que han funcionado en problemas como este

> Investigación previa al modelado (2026-10-29). Fuentes verificadas vía Exa. Marcas: ✅ aplica a nuestro reto · ⚠️ aplica con cautela · ❌ no aplicar.

## 1. Soluciones del MISMO reto (GCI Final Assignment, mismo dataset)

### ✅ Diego Araujo — GCI World 2026 (la referencia más sólida encontrada)
Repo: https://github.com/diegoarz02/GCI-Final-Telecom-Churn
- Mismo brief, mismo dataset (100k × 100, Client+Record, sin redistribuir datos).
- **Pipeline**: EDA → 5 features de negocio con hipótesis (handset-age buckets, usage-decline flag, revenue intensity, complaint rate, dropped/blocked-call rate) → Baseline/LogReg/RF/XGBoost en el mismo split estratificado (`random_state=42`) → ROC-AUC + SHAP separando **palancas accionables de descriptores no accionables** → modelo de ROI transparente con supuestos nombrados y sweep de profundidad de targeting.
- **Benchmarks realistas en este dataset**: Baseline 0.504 acc / LogReg 0.592 (AUC 0.627) / RF 0.622 (AUC 0.677) / XGBoost 0.635 (AUC 0.691). **El churn aquí es genuinamente difícil de predecir** (señal débil por cliente) → el modelo se usa como **herramienta de ranking**: top decil de riesgo = ~79% churn real (84% en top 5%).
- **Propuesta**: targeting top 10% → ~2,400 clientes retenidos/periodo, **~$0.5M neto, ~100% ROI** bajo supuestos declarados.
- Lección: la calidad está en la narrativa modelo→negocio, no en exprimir AUC.

### ⚠️ Shubhayu Kundu — GCI World 2026
Repo: https://github.com/Shubhayu15/smart-telecom-growth-experience-platform-gci-world-2026
- SMOTE + RF + XGBoost, pipeline técnico estándar. **SMOTE no aplica aquí** (target ya ~50/50) — evitar. Sirve como referencia de "entrega promedio" a superar.

### 📌 Señal de dificultad
Post de egresado GCI 2026: "My churn model's AUC was stuck at 0.61" (LinkedIn, sep 2026). Confirma: AUC ~0.6–0.7 es el techo práctico; **la diferenciación está en la propuesta**.

## 2. Competencias de churn telco (Kaggle) — qué gana en el modelo

Fuentes: [9th place Playground S6E3](https://www.kaggle.com/competitions/playground-series-s6e3/writeups/9th-place-solution) · [34th place Ridge Multi-View Ensemble](https://www.kaggle.com/competitions/playground-series-s6e3/writeups/34th-place-solution-ridge-multi-view-ensemble) · [Hybrid Ensemble Advanced FE](https://www.kaggle.com/code/manasi197/s6e3-hybrid-ensemble-advanced-fe) · [Telco Churn Prediction with Big Data (Huawei, SIGMOD 2015)](http://dl.acm.org/doi/10.1145/2723372.2742794)

- ✅ **GBDT como núcleo** (XGBoost/LightGBM/CatBoost). Es lo que entrenaremos.
- ✅ **Feature engineering temporal** (actividad relativa a ventanas: ratios 3m/6m, deltas vs promedio propio) — nuestro `change_mou` ya captura esto; podemos añadir ratios `avg3mou/avg6mou`.
- ✅ **Validación estratificada** (10-fold en Kaggle; 70/30 estratificado basta para nuestro informe, seed 42).
- ⚠️ Target encoding y clustering features: potentes pero riesgo de leakage → solo con OOF si los usamos.
- ❌ Deep learning tabular (TabTransformer/FT-Transformer) y hill-climbing ensembles: ganan décimas de AUC pero son inexplicables para ejecutivos y la rúbrica premia claridad. No aplican.

## 3. Economía de la retención — cómo cuantificar el impacto (clave de la rúbrica)

- ✅ **Ranking por profit esperado, no por riesgo bruto**: expected profit = CLV residual neto − costo de contacto − costo de oferta; rankear por profit incremental. Fuente: [Lemmens & Gupta, "Managing Churn to Maximize Profits", Marketing Science](https://dl.acm.org/doi/abs/10.1287/mksc.2020.1229).
- ✅ **Métrica financiera vs baseline "sin modelo"**: savings = CLV de churners evitados − costo de campaña; reportar ROI%. Fuente: [Bahnsen et al., cost-sensitive churn framework](https://link.springer.com/article/10.1186/s40165-015-0014-6).
- ✅ **Retention vs acquisition economics explícito**: retener cuesta ~10x menos que adquirir. Fuente: [Simon-Kucher 2025 Telco Study](https://www.simon-kucher.com/en/insights/loyalty-pays-monetization-insights-global-telecommunications-study-2025).
- ✅ En mercados prepaid, hasta **90% del presupuesto de adquisición se gasta reemplazando churners**; reducir churn 20% reduce ~18% el gasto de adquisición. Fuente: [Juvo/Strategy Analytics vía Developing Telecoms](https://developingtelecoms.com/telecom-technology/customer-management/8305-juvo-and-strategy-analytics-highlight-prepaid-churn-in-new-report.html).
- ⚠️ Predict-and-optimize (entrenar el modelo directamente contra profit): elegante pero añade complejidad; lo citamos como extensión. [arxiv 2310.07047](https://arxiv.org/html/2310.07047v2).

## 4. Diferenciador académico: uplift / Retention Futility

- ✅ **Ascarza (2018, Journal of Marketing Research, HBS)**: targeting a churners de alto riesgo es casi aleatorio en términos de sensibilidad a la intervención (overlap ~50%); lo correcto es un **piloto con grupo de control y medición de uplift** antes de escalar. [Retention Futility (PDF HBS)](https://www.hbs.edu/ris/Publication%20Files/ascarza_jmr_18_783d54d4-e548-41ed-b1d7-8a180f1ae85a.pdf)
- ✅ Esto encaja perfecto con el brief ("una buena propuesta lleva a un contrato formal de consultoría"): proponemos el PoC → modelo de riesgo → **piloto A/B acotado para estimar uplift real** → escalar. Convierte una limitación (no podemos medir causalidad con datos observacionales) en un plan de negocio creíble y defendible.

## 5. Datos de mercado citables (para slides, fase análisis de mercado)

| Dato | Cifra | Fuente |
|---|---|---|
| Churn mensual Centroamérica (América Móvil, Q2-2025) | **6.1%** (vs 2.6–3.0% Brasil/México) | [TelecomLead](https://telecomlead.com/telecom-services/america-movil-q2-2025-results-revenue-jumps-14-arpu-rises-churn-steady-subscriber-base-expands-121857) |
| Ciclo de reemplazo de handset global | ~**4.2 años** y alargándose | Gartner vía [GSMA "Rethinking Mobile Phones"](https://www.gsma.com/solutions-and-impact/connectivity-for-good/external-affairs/wp-content/uploads/2025/04/Rethinking-Mobile-Phones_Web.pdf) |
| Financiamiento de equipos como herramienta anti-churn | 48% de la industria lo cita como beneficio #1 de retención; 32% reporta churn reducido; 74% de usuarios en planes de upgrade declara intención de renovar | [GSMA Intelligence](https://prod-cms.gsmaintelligence.com/research-file-download?confluenceId=18809389&filename=risks-and-impact-of-handset-financing%3A-lessons-from-the-us-1482140001339.pdf) · [Trustonic](https://www.trustonic.com/opinion/what-can-operators-do-as-the-latam-smartphone-renewal-cycle-extends/) |
| Economía móvil LatAm 2025 | Contexto regional | [GSMA Mobile Economy 2025 LatAm](https://www.gsma.com/solutions-and-impact/connectivity-for-good/mobile-economy/wp-content/uploads/2025/05/GSMA_Latam_ME2025_R_Web.pdf) |

## 6. Síntesis: qué haremos distinto para el top 20%

1. **Modelo como ranking + comparación honesta de 4 modelos** (baseline, LogReg, RF, XGBoost/LightGBM) en split estratificado 42. Reportar accuracy + AUC + precision/recall y lift por decil (la métrica que vende).
2. **FE de negocio con hipótesis** (device age, usage decline, revenue intensity, care/complaints, red quality) — como Diego, pero con nuestra palanca original.
3. **Propuesta Device Refresh dirigido** (equipo viejo + uso en caída = 56.9% churn): apoyada en mercado (Gartner 4.2 años, GSMA financing stickiness) — nadie de los encontrados la usó como eje.
4. **ROI transparente con sweep de targeting depth** (como Diego) **+ piloto A/B de uplift** (Ascarza) como fase 2 de la propuesta → respuesta directa al brief del PoC.
5. **SHAP separando palancas accionables vs descriptores** para el slide de interpretación ejecutiva.
