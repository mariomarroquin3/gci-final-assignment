# MARKET — Análisis de mercado para los slides (fuentes citables)

> Fase 2 del plan. Todo dato tiene fuente con URL para citar en footnotes de slides y en la lista de referencias de Omnicampus.

## 1. Por qué la retención es EL problema (contexto regional)

| Dato | Cifra | Fuente |
|---|---|---|
| Churn mensual Centroamérica (América Móvil, Q2-2025) | **6.1%** — el más alto de sus mercados (Brasil/Colombia 2.6%, México 3.0%, Perú 4.1%) | [TelecomLead, ago 2025](https://telecomlead.com/telecom-services/america-movil-q2-2025-results-revenue-jumps-14-arpu-rises-churn-steady-subscriber-base-expands-121857) |
| El Salvador: líneas móviles activas (cierre 2025) | **12,031,743** (~1.9 líneas por habitante; crecieron 7.5% en 2025) | [Diario El Mundo](https://diario.elmundo.sv/economia/los-salvadorenos-tenian-mas-de-12-millones-de-lineas-moviles-al-cierre-de-2025) · [Convergencia Latina](https://www.convergencialatina.com/News-Detail/373507-3-8-Mobile_lines_grew_7_5_and_fixed_lines_0_3_in_2025?Lang=EN) |
| El Salvador: estructura prepago/postpago | **~85% prepago** (88% usa celular con saldo prepago) | [Diario El Mundo](https://diario.elmundo.sv/economia/el-88-de-los-salvadorenos-utiliza-el-celular-con-saldo-prepago) · [TeleSemana](https://www.telesemana.com/panorama-de-mercado/el-salvador/) |
| El Salvador: consolidación del mercado (sep 2026) | Digicel vende a GIT (Movistar) → quedan **3 operadores**: Claro (~32%), Tigo (~27%), Movistar (~27%+Digicel) | [TeleSemana, sep 2026](https://www.telesemana.com/blog/2026/09/17/digicel-se-va-de-el-salvador-que-ahora-se-queda-con-tres-operadores-moviles/) |

**Lectura ejecutiva**: mercados saturados (penetración ~200%) con dominio prepago compiten por *robar* clientes, no por clientes nuevos; en ese entorno cada punto de churn es margen perdido. La consolidación a 3 jugadores en El Salvador intensifica la batalla por retención.

## 2. La economía: retener vs adquirir

| Dato | Cifra | Fuente |
|---|---|---|
| Costo de retener vs adquirir | Retener es ~**10x más barato** | [Simon-Kucher 2025 Telco Study](https://www.simon-kucher.com/en/insights/loyalty-pays-monetization-insights-global-telecommunications-study-2025) |
| Presupuesto de adquisición en mercados prepago | Hasta **90% se gasta reemplazando churners** (no en crecimiento) | [Juvo/Strategy Analytics](https://developingtelecoms.com/telecom-technology/customer-management/8305-juvo-and-strategy-analytics-highlight-prepaid-churn-in-new-report.html) |
| Efecto de reducir churn 20% | Reduce ~**18%** el gasto de adquisición | [Juvo/Strategy Analytics](https://developingtelecoms.com/telecom-technology/customer-management/8305-juvo-and-strategy-analytics-highlight-prepaid-churn-in-new-report.html) |

## 3. Por qué Device Refresh es la palanca correcta (validación externa)

| Dato | Cifra | Fuente |
|---|---|---|
| Ciclo de reemplazo de handset global | ~**4.2 años** y alargándose (antes ~2) | Gartner vía [GSMA "Rethinking Mobile Phones", 2025](https://www.gsma.com/solutions-and-impact/connectivity-for-good/external-affairs/wp-content/uploads/2025/04/Rethinking-Mobile-Phones_Web.pdf) |
| Financiamiento de equipos como herramienta de retención | **48%** de ejecutivos lo citan como beneficio #1; **32%** reporta churn reducido | [Trustonic whitepaper, MWC](https://www.trustonic.com/wp-content/uploads/2026/02/Trustonic_MWC_Whitepaper_Compressed.pdf) |
| Intención de renovación en planes de upgrade | **74%** de consumidores en planes de upgrade declara intención de renovar | [Altman Solon](https://www.altmansolon.com/thought-leadership/mobile-device-upgrade-protection-options-mobile-plan-decisions) |
| Handset financing y churn en EE.UU. | Lecciones de subsidios/financiamiento (riesgos y sticky effect) | [GSMA Intelligence](https://prod-cms.gsmaintelligence.com/research-file-download?confluenceId=18809389&filename=risks-and-impact-of-handset-financing%3A-lessons-from-the-us-1482140001339.pdf) |
| LatAm: ciclo de renovación de smartphones | Se extiende; operadores buscan cómo acelerarlo | [Trustonic / LATAM](https://www.trustonic.com/opinion/what-can-operators-do-as-the-latam-smartphone-renewal-cycle-extends/) |
| Contexto regional general | The Mobile Economy LatAm 2025 | [GSMA](https://www.gsma.com/solutions-and-impact/connectivity-for-good/mobile-economy/wp-content/uploads/2025/05/GSMA_Latam_ME2025_R_Web.pdf) |

**Conexión con nuestros datos**: el ciclo de reemplazo se alarga a 4+ años justo cuando `eqpdays` (antigüedad del equipo) es nuestro **predictor #1 de churn** (SHAP 0.231, el doble del segundo) y los churners llevan ~58 días más con el mismo equipo (421 vs 363). La industria ya validó que el upgrade financiado retiene (32–48%); nuestro modelo dice **a quién ofrecérselo**.

## 4. Rigor metodológico (defensa académica de la propuesta)

- **Ascarza (2018), Journal of Marketing Research**: targeting por riesgo de churn es ~aleatorio en sensibilidad a la intervención → nuestra fase 2 propone **piloto A/B para medir uplift real**. [PDF HBS](https://www.hbs.edu/ris/Publication%20Files/ascarza_jmr_18_783d54d4-e548-41ed-b1d7-8a180f1ae85a.pdf)
- **Lemmens & Gupta, Marketing Science**: rankear campañas por **profit esperado neto**, no por riesgo. [Artículo](https://dl.acm.org/doi/abs/10.1287/mksc.2020.1229)
- **Bahnsen et al.**: framework cost-sensitive para churn. [Springer](https://link.springer.com/article/10.1186/s40165-015-0014-6)
