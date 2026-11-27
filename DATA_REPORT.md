# Informe de datos — Company A (churn)

> Auditoría completa de los datos (2026-11-18). Cifras reproducibles con `scripts/data_quality.py`,
> `scripts/handling_cv.py`, `scripts/segment_signals.py` e `scripts/insights.py`; resultados en `outputs/metrics/`.
> Todas las tasas de churn son de la muestra balanceada (49.6 %): sirven para **comparar grupos**, no como churn real.

## 1. Resumen en 6 puntos

1. **Los datos son sólidos para modelar:** 100,000 clientes, unión 1:1 sin duplicados, sin fuga del objetivo
   (ninguna variable correlaciona más de |r| = 0.11 con el churn).
2. **Los huecos no son aleatorios, y algunos predicen churn.** Las líneas que pagan sin usar (0 minutos y factura
   positiva, 1,610 clientes) se van en un **80 %**; cuando falta el cambio de uso reciente, en un **81 %**.
   Rellenar esos huecos con la mediana borraba la señal.
3. **Los faltantes demográficos de terceros no importan:** faltan en el 22–49 % de los clientes, pero su churn es
   el promedio (50–52 %).
4. **Hay pocos valores inválidos** (161 en total: edad de equipo, ingreso o cuota negativos) y se corrigieron a 0.
5. **`Customer_ID` sigue el orden de alta:** los IDs más nuevos tienen ~9 meses de antigüedad y 38 % de churn.
   No es fuga, pero nunca debe usarse como variable.
6. **Corregir el manejo de datos mejoró los modelos de forma medible:** XGBoost +0.0018 de AUC (mejora en los 5
   folds) y regresión logística +0.017.

## 2. Qué contienen los datos

| | |
|---|---|
| Fuentes | `Client.csv` (50 columnas de cuenta y demografía) + `Record.csv` (51 de uso y facturación) |
| Unión | 1:1 por `Customer_ID`; 100,000 filas, 100 columnas (79 numéricas, 21 categóricas) |
| Objetivo | `churn`: el cliente se fue entre 31 y 60 días después de la fecha de observación |
| Balance | 49.6 % churn / 50.4 % permanencia (muestra balanceada, no la tasa real) |
| Faltantes | 3.4 % de las celdas; 43 columnas con algún faltante, 9 con más de 20 % |
| Filas completas | 26,705 (27 %); sin contar los demográficos de terceros, 84,074 (84 %) |
| Matriz del modelo | 236 columnas tras quitar duplicados, añadir variables de negocio y de calidad, y codificar |

## 3. Calidad de los datos

![Huecos que predicen churn](outputs/figures/slides/dq_missing_signal.png)

### 3.1 Faltantes estructurados (no aleatorios)

| Qué falta | Clientes | Churn | Lectura | Tratamiento |
|---|---:|---:|---|---|
| Cambio de uso reciente (con uso presente) | 534 | 81 % | sin ventana previa para comparar | bandera `change_missing` |
| Todos los promedios de uso y facturación | 357 | 69 % | líneas sin actividad registrada | bandera `usage_missing` |
| Capacidad web del equipo | 10,189 | 59 % | equipos viejos o sin registro | categoría propia |
| Promedios de 6 meses | 2,839 | 40 % | sobre todo clientes de 6–7 meses | imputación + bandera |
| Precio del equipo | 847 | 37 % | | bandera `price_missing` |
| Bloque demográfico completo (12 campos) | 1,732 | 48 % | faltan juntos | bandera `demo_block_missing` |
| Demográficos de terceros (ingreso, vivienda, autos…) | 22k–49k | 50–52 % | neutros | mediana + bandera |

### 3.2 Comportamientos extremos que merecen bandera

| Caso | Clientes | Churn | Tratamiento |
|---|---:|---:|---|
| Paga pero no usa (0 minutos, factura > 0) | 1,610 | **80 %** | bandera `zero_usage_paid` |
| Uso casi nulo (< 10 min/mes) | 3,794 | 65 % | bandera `low_usage` |
| Cuentas multilínea (> 7 suscriptores) | 82 | 71 % | se mantiene; los árboles toleran la cola |

### 3.3 Códigos de "desconocido"

Los indicadores de hijos solo toman `Y` o `U` (nunca `N`): en el 75 % de los clientes los cinco son `U`, así que
solo `Y` aporta información. `marital = U` (37 %) y `new_cell = U` (67 %) son neutros. `hnd_webcap = UNKW` (235)
y `dualband = U` (222) tienen churn bajo (35–37 %) y se dejan como categoría propia.

### 3.4 Valores inválidos y extremos

| Caso | Clientes | Tratamiento |
|---|---:|---|
| Edad de equipo negativa (`eqpdays < 0`) | 133 | a 0 |
| Cuota del plan negativa | 23 | a 0 |
| Ingreso mensual negativo | 5 | a 0 |
| Ingreso ajustado mayor que el total | 49 | se mantiene (ajustes de facturación) |
| Valores por encima del percentil 99.9 (ingreso, minutos, roaming…) | ~100 por variable | se mantienen para árboles; recorte p1/p99 + log solo para el modelo lineal |

### 3.5 Orden de `Customer_ID`

| Decil de ID | 1 | 3 | 5 | 7 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| Antigüedad mediana (meses) | 36 | 23 | 17 | 12 | 10 | 9 |
| Churn | 49 % | 49 % | 52 % | 54 % | 46 % | 38 % |

El ID refleja el orden de alta, no un muestreo aleatorio. La partición train/test es estratificada y aleatoria, y
el ID se excluye del modelo.

## 4. Qué se corrigió y cuánto mejoró

Comparación con los mismos 5 folds sobre la matriz anterior (`scripts/handling_cv.py`):

| Modelo | Antes | Después | Diferencia |
|---|---:|---:|---:|
| XGBoost: banderas de calidad + negativos a 0 | 0.6967 | 0.6985 | **+0.0018** (error estándar 0.0003; mejora en los 5 folds) |
| Regresión logística: + recorte p1/p99 y log con signo | 0.632 | 0.648 | **+0.017** |

Con el pipeline completo re-ejecutado: AUC de test 0.698 (IC 95 % 0.692–0.703), CV en train 0.696 y 79.9 % de
de precisión en el 10 % de mayor riesgo de la muestra balanceada (en una base real con 6.1 % de churn: precisión 17 %, recall 27 %, lift 2.7×). La mejora es pequeña porque el modelo ya está en el techo de señal
(~0.70), pero ahora los huecos se tratan correctamente y la regresión logística es una referencia justa.

## 5. Qué dicen los datos sobre el negocio

| Hallazgo | Cifra | Dónde |
|---|---|---|
| Pico de renovación en los meses 11–13 | 61 % de churn (58 % con equipos nuevos), 20 % de la base | slide 5 |
| Desgaste del equipo en clientes antiguos (24+ meses) | 34 % → 57 % del equipo más nuevo al más viejo | slide 5 |
| Equipos baratos y reacondicionados | ≤ $30: 57 % vs > $150: 41 %; reacondicionado 53 % vs nuevo 49 % | slide 6 |
| Red, sobreconsumo y llamadas a servicio no separan | 47–53 % en todos los cortes | slide 7 |
| El churn es neutral al valor | quienes se van pagan $58 vs $59; nivel bajo 51 % vs alto 49 % | slide 8 |
| Líneas dormidas | pagan con 0 minutos: 80 % de churn | este informe, slide 4 |
| Con 10 variables basta | AUC 0.683 vs 0.698 con todas; las mismas 10 en cada fold | slide 11 |

## 6. Limitaciones

- La muestra está balanceada: el churn real no se conoce y todas las cifras económicas se re-escalan a 2–6 % mensual.
- Es una foto única, sin fechas: no se puede validar en el tiempo ni ver estacionalidad.
- No hay identificador de hogar, así que clientes del mismo hogar pueden quedar en train y test a la vez.
- El diccionario no describe tres columnas (`recv_sms_Mean`, `iwylis_vce_Mean`, `Customer_ID`) y algunos códigos
  (`crclscod`, `prizm_social_one`) no tienen significado documentado.
