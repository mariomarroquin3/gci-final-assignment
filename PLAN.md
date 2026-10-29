# PLAN — GCI Final Assignment (Telecom / Company A)

> Curso: GCI World 2026 September (Matsuo-Iwasawa Lab, U. Tokyo)
> Meta declarada de Mario: **Top 20% (Honors)**; aspiracional Top 10% (Outstanding).

## 1. Qué es el reto

Somos un consultor IT en un proyecto **PoC** para "Company A", operadora de telecomunicaciones anónima con ~100,000 clientes y sin capacidad interna de ML. El trabajo: EDA + ≥1 modelo de ML sobre sus datos, definir el problema de negocio central del cliente y producir una **propuesta de negocio data-driven con impacto cuantificado** (revenue lift, ahorro, reducción de riesgo).

**La rúbrica evalúa la propuesta de negocio, no el modelo.** Un modelo sin recomendación accionable no aprueba. La originalidad (divergir del tutorial) es recompensada explícitamente.

## 2. Datos

| Archivo | Granularidad | Contenido | Estado |
|---|---|---|---|
| `telecom/Client.csv` | 1 fila/cliente (100,000 × 52) | Cuenta: tenencia, plan, demografía, equipo (`eqpdays`, `hnd_price`, `refurb_new`), crédito | ✅ Descargado |
| `telecom/Record.csv` | 1 fila/cliente | Medias mensuales de uso/billing/calidad de llamada (`rev_Mean`, `mou_Mean`, `drop_vce_Mean`, `custcare_Mean`, …) + **`churn`** (target: se fue 31–60 días post-observación) | ⚠️ Descarga MCP falla (error de transporte; probablemente >20 MiB). Pendiente: Mario lo sube al chat o lo comprime a .zip en Drive |

Join 1:1 por `Customer_ID`. Diccionario de columnas: `data/raw/ENG_Company_A_Dataset_Overview.txt`.

Puntos clave del tutorial (`data/raw/tutorial.ipynb`):
- Churn ≈ 50/50 (inusualmente balanceado; accuracy es métrica válida aquí).
- `eqpdays` (edad del handset) ya muestra señal: churners tienen equipos más viejos.
- Baseline del tutorial: XGBoost (300 árboles, depth 6, lr 0.05), split 70/30 estratificado, `random_state=42`.
- **El tutorial advierte: las mejores entregas divergen** (otro target, otro segmento, otra palanca).

## 3. Entregables y reglas

| Entregable | Formato | Reglas |
|---|---|---|
| Slides | PDF, **≤15 páginas** (incluye portada, índice, divisores, referencias), **≤10 MB** | Nombre: `[OmnicampusAccountName].pdf` |
| Notebook | `.ipynb` / `.py` / `.zip` reproducible | Nombre: `[OmnicampusAccountName].ipynb` |
| Lista de referencias | Campo en Omnicampus (1 referencia/fila) | Debe coincidir con citas en slides; **incluir URL del historial de chat si se usa IA generativa** |

- **Deadline: 2026-11-28 11:30 UTC** (hoy 2026-10-29 → ~30 días). Sin prórroga. Reenvíos ilimitados antes del deadline (se evalúa el último; cada envío debe incluir todo).
- Portal: Omnicampus https://edu.omnicamp.us/en/courses/170/reports/125/
- Se permite datos públicos externos (citándolos) y discutir con compañeros (copiar = plagio).

### Requisitos de evaluación (checklist)
1. Propuesta de negocio clara, no reporte técnico.
2. Basada en EDA real del dataset, con retos específicos del cliente.
3. ≥1 modelo ML/estadístico: **nombre, métrica y score escritos explícitamente en el slide**; explicar cómo los insights cuantitativos alimentan la propuesta; comparar varios modelos es preferible; modelo apropiado a los datos.
4. Análisis de mercado con fuentes externas citadas (también en slides como footnotes).
5. Comprensible para ejecutivos sin background ML (traducir métodos, diagramas conceptuales).
6. Múltiples visualizaciones pulidas (no números crudos).
7. Consistencia lógica análisis → propuesta; impacto cuantificado con supuestos declarados.

## 4. Hipótesis de dirección (a validar en EDA)

El tutorial usa churn como ejemplo. Para destacar (top 20%), candidatos:
- **A. Churn con palanca específica y original**: p. ej. programa de renovación de handsets (`eqpdays`), intervención por calidad de red (`drop_vce/blk_vce`), o retención focalizada en segmentos de alto valor (rev_Mean alto + riesgo alto). Más original que "modelo de churn genérico".
- **B. Revenue/ARPU**: regresión sobre `rev_Mean` o detección de clientes con compresión de ingresos (`change_rev` negativo) → propuesta de upsell/pricing.
- **C. Segmentación**: clustering de comportamiento de uso → propuesta de planes/campañas por segmento.
- Decisión final tras EDA, justificada con datos + contexto de mercado (mercado telecom El Salvador/LatAm como ancla local, p. ej. fuentes de GSMA, reguladores, reportes de operadoras).

## 5. Plan de fases

| Fase | Contenido | Criterio de éxito |
|---|---|---|
| **0. Setup** (hecho) | Estructura de carpetas, descarga de materiales, lectura completa de enunciado | Carpeta completa + este PLAN aprobado |
| **1. EDA riguroso** | Perfilado de ambas tablas, missingness, outliers, distribuciones, balance del target, chequeo de leakage (columnas "demasiado buenas"), near-duplicados, señales por segmento. Comparación churn vs no-churn en 4–6 features candidatas | Informe EDA con figuras en `outputs/figures/`; lista de 3–5 hipótesis priorizadas; target y métrica elegidos y justificados |
| **2. Análisis de mercado** | 4–6 fuentes citables sobre churn/ARPU/costos de adquisición en telecom (idealmente LatAm/El Salvador) | Tabla de fuentes con cifras concretas para slides |
| **3. Problem definition + FE** | Definir pregunta de negocio en 1 frase, target, tarea ML; feature engineering (ratios, deltas, features derivadas tipo eqpdays/tenure) | Definición escrita; dataset modelable en `data/processed/` |
| **4. Modelado** | ≥3 modelos comparados (p. ej. LogReg interpretable, XGBoost, LightGBM), validación estratificada, métricas alineadas (accuracy + AUC + precision/recall según costo de errores), feature importance/gain, chequeo anti-leakage | Tabla comparativa de modelos con scores en `outputs/metrics/`; modelo final + insights accionables |
| **5. Propuesta + cuantificación** | Traducir modelo a palanca de negocio: a quién se actúa, con qué acción, costo, tasa de éxito asumida, impacto $ esperado (clientes × éxito × valor − costo campaña) | Modelo económico con supuestos explícitos |
| **6. Slides** | ≤15 páginas, narrativa ejecutiva, visualizaciones pulidas, modelo+métrica+score explícitos, citas en slides | PDF ≤10 MB que cumple los 7 requisitos |
| **7. Notebook final + referencias + entrega** | Notebook reproducible (semilla 42), renombrado con nombre Omnicampus; lista de referencias (incl. URL de este chat); envío en Omnicampus | Entrega confirmada antes del 28-nov |

## 6. Convenciones de trabajo

- Semilla fija `random_state=42` en todo.
- Cada experimento se registra en `EXPERIMENTS.md`: configuración, score local, notas.
- Datos crudos en `data/raw/`, procesados en `data/processed/`, scripts en `scripts/`, figuras/métricas en `outputs/`, entregables en `submissions/`.
- Entorno Python: `uv` con `pyproject.toml` en esta carpeta (pandas, scikit-learn, xgboost, lightgbm, seaborn, jupyter).
- No inventar cifras de mercado: todo dato externo con fuente citable.

## 7. Riesgos / abiertos

1. **Record.csv no descargable vía MCP** (error de transporte, 3 intentos). → Mario lo sube al chat o lo comprime a .zip en la carpeta de Drive.
2. Nombre de cuenta Omnicampus de Mario (para nombrar archivos) — confirmar antes de la entrega.
3. Target final (churn vs alternativa) se decide con evidencia del EDA en fase 1.
4. El dataset no documenta todo (política de Company A); la ambigüedad es parte del ejercicio — documentar supuestos.
