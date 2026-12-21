# Evaluación de Riesgo Crediticio — API de Scoring (CRISP-DM)

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Pydantic](https://img.shields.io/badge/Pydantic-v2-E92063?logo=pydantic&logoColor=white)
![OpenAPI](https://img.shields.io/badge/OpenAPI-3.0.3-6BA539?logo=openapiinitiative&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-8%20passing-0A9EDC?logo=pytest&logoColor=white)

Solución integral de **Ciencia de Datos y Machine Learning en producción** para estimar la probabilidad calibrada de mora mayor a 90 días (`mora_90d`) en nuevas solicitudes de préstamos personales y traducirla en una política operativa consistente (`APROBAR`, `REVISAR` o `RECHAZAR`).

El proyecto recorre las **6 fases de CRISP-DM** —desde la auditoría de calidad de datos, ingeniería de atributos y comparación/calibración de modelos hasta una auditoría de no discriminación y el despliegue como **API REST con FastAPI** validada contra el contrato [`openapi.yaml`](openapi.yaml).

---

## Resultados Clave e Impacto de Negocio

Frente a una cartera histórica con **12,30% de morosidad** y criterios subjetivos entre sucursales, la solución calibrada con doble umbral `(0,12; 0,25)` evaluada *out-of-fold* sobre las **6.000 solicitudes únicas** alcanza simultáneamente todas las metas de negocio y ética:

| Indicador | Resultado obtenido | Meta de negocio | Impacto |
| :--- | :---: | :---: | :--- |
| **Mora en préstamos aprobados** | **5,60%** | `<= 10%` | **-54%** frente al 12,30% histórico |
| **Aprobación automática directa** | **61,9%** *(3.714 casos)* | Agilizar otorgamiento | Respuesta instantánea sin demora manual |
| **Buenos pagadores preservados** | **92,65%** *(FPR: 7,35%)* | Rechazo a buenos `<= 10%` | Minimiza pérdida de clientes cumplidores |
| **Calibración (Brier Score)** | **0,0959** *(antes: 0,1983)* | Probabilidades reales | Media predicha **12,35%** vs. **12,30%** real |
| **Paridad entre grupos sensibles** | **61,6%–62,8%** *(género)* | Sin discriminación | Criterio unificado en todas las sucursales |

---

## Arquitectura del Flujo de Inferencia

```mermaid
flowchart LR
    A["Solicitud JSON<br/>(Sucursal / Web / App)"] --> B["Validación Pydantic v2<br/>(app/schemas.py)"]
    B --> C["Descarte de PII,<br/>sensibles y leakage"]
    C --> D["Limpieza determinista<br/>+ FeatureEngineer"]
    D --> E["Preprocesamiento<br/>(Mediana / RobustScaler / OHE)"]
    E --> F["Regresión Logística<br/>+ Calibración Sigmoide"]
    F --> G{"Política de umbrales<br/>(0,12 / 0,25)"}
    G -->|"< 0,12"| H["APROBAR"]
    G -->|"0,12 a 0,25"| I["REVISAR"]
    G -->|">= 0,25"| J["RECHAZAR"]
```

---

## Proceso de Ciencia de Datos (CRISP-DM)

### 1. Auditoría de Calidad, Prevención de *Data Leakage* e Ingeniería de Atributos

El análisis exploratorio sobre las `6.060` solicitudes históricas detectó problemas típicos de planillas operativas reales y guió decisiones críticas de preparación (todas encapsuladas en [`app/pipeline.py`](app/pipeline.py) para garantizar cero fuga entre folds y consistencia entrenamiento/inferencia):

- **Deduplicación y limpieza de valores imposibles:** eliminación de `60` duplicados exactos (`6.000` registros únicos) y conversión a `NaN` de centinelas y anomalías (`edad` fuera de `[18, 100]`, `score_buro` fuera de `[0, 1000]`, ingresos `<= 0` o `>= 90M`, montos `> 50M` y `9` casos con `antiguedad_laboral_meses / 12 > edad`).
- **Prevención estricta de *data leakage*:** se excluyó `cant_gestiones_cobranza` (correlación Spearman `0,76` con `mora_90d`, con 0% de mora en 0 gestiones y 100% en 5+), ya que es información posterior al otorgamiento y no existe al evaluar una solicitud nueva.
- **Exclusión ética y temporal:** se descartaron identificadores (`dni`, `nombre_apellido`, `email`), variables sensibles (`genero`, `estado_civil`, `localidad`) y `fecha_solicitud` (evitando sesgo por período macroeconómico).
- **Señal de dato faltante e indicadores financieros:** al detectar que omitir el ingreso eleva la mora real (`14,25%` vs. `12,10%`) y que la carga relativa discrimina mejor que el ingreso bruto, se construyeron `ingreso_faltante`, `cuota_estimada`, `ratio_cuota_ingreso`, `ratio_monto_ingreso` y `ratio_deuda_ingreso`.
- **Imputación y escalado robusto:** mediana + `RobustScaler` para numéricas (por la fuerte asimetría y presencia de outliers), moda + codificación ordinal para `nivel_educativo` y constante `"Desconocido"` + `OneHotEncoder` para nominales.

---

### 2. Comparación de Modelos y Calibración de Probabilidades

Se evaluaron **5 familias de clasificadores** con validación cruzada estratificada (`StratifiedKFold(5)`) y ajuste de hiperparámetros (`GridSearchCV` optimizando `ROC-AUC`):

| Modelo (ajustado) | ROC-AUC (CV) | PR-AUC (CV) | Brecha Train–Val | Observación |
| :--- | :---: | :---: | :---: | :--- |
| **Regresión Logística (`C=0.05`, `balanced`)** | **0,7527** | **0,3337** | **0,0159** | **Seleccionado:** mejor generalización, explicable y liviano (`5,2 KB`) |
| SVM (`RBF`, `C=0.1`, `gamma=0.01`) | 0,7508 | 0,3255 | 0,0138 | Rendimiento similar, menor interpretabilidad y mayor costo |
| Gradient Boosting | 0,7423 | 0,3209 | 0,0603 | Mayor brecha de sobreajuste sin superar a LogReg |
| Random Forest (`balanced`) | 0,7400 | 0,3146 | 0,1436 | Sobreajuste marcado (`AUC Train = 0,8839`) |
| Árbol CART (podado) | 0,6955 | 0,2560 | 0,0694 | Menor capacidad discriminativa |

![Curvas ROC y Precision-Recall de los 5 modelos](docs/images/curvas_roc_pr.png)

Al entrenar con `class_weight="balanced"`, la Regresión Logística ordenaba muy bien el riesgo pero desplazaba la probabilidad media predicha al **42,29%** frente a una mora real del **12,30%**. Aplicando **calibración sigmoide (Platt)** con `CalibratedClassifierCV(cv=3)` dentro de los mismos pliegues, el **Brier Score se redujo a menos de la mitad** sin sacrificar discriminación:

| Versión del modelo (*out-of-fold*) | ROC-AUC | PR-AUC | Brier Score | Prob. media predicha | Mora real |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Regresión Logística (`balanced` sin calibrar) | 0,7527 | 0,3337 | 0,1983 | 42,29% | 12,30% |
| **Regresión Logística + Calibración Sigmoide** | **0,7522** | **0,3330** | **0,0959** | **12,35%** | **12,30%** |

![Curva de calibración Platt](docs/images/curva_calibracion.png)

#### Explicabilidad del Modelo

El modelo expone sus principales impulsores de riesgo (disponibles también vía `GET /modelo/info`):

| Variable / Factor | Efecto sobre el riesgo | Interpretación de negocio |
| :--- | :---: | :--- |
| `score_buro` | Reduce riesgo | Principal señal protectora de cumplimiento |
| `situacion_laboral = Autónomo / Jubilado` | Reduce riesgo | Menor tasa histórica de incumplimiento |
| `tipo_vivienda = Propia` | Reduce riesgo | Mayor respaldo patrimonial |
| `situacion_laboral = Desempleado / Informal` | Aumenta riesgo | Mayor inestabilidad de ingresos |
| `ratio_cuota_ingreso` y `ratio_monto_ingreso` | Aumenta riesgo | Mayor presión financiera relativa al ingreso |
| `destino_credito = Cancelación de deudas` | Aumenta riesgo | Señal de estrés financiero previo |

---

### 3. Política de Decisión de Doble Umbral

En lugar de un corte binario, se definieron **dos umbrales calibrados** (`0,12` y `0,25`) para equilibrar control de morosidad, tasa de aprobación directa y carga de revisión manual:

| Decisión sugerida | Rango de probabilidad | Solicitudes | % del total | Morosos reales | Mora real en franja |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`APROBAR`** | `< 0,12` | 3.714 | **61,9%** | 208 | **5,60%** |
| **`REVISAR`** | `[0,12; 0,25)` | 1.674 | **27,9%** | 305 | **18,22%** |
| **`RECHAZAR`** | `>= 0,25` | 612 | **10,2%** | 225 | **36,76%** |

> **Flexibilidad operativa sin reentrenar:** si se prioriza menor carga de análisis manual, subir el corte de aprobación a `0,15` eleva las aprobaciones directas a **72,9%** y reduce revisiones a **16,9%**, manteniendo la mora en aprobados en **7,07%** (aún por debajo del tope del 10%).

![Distribución de probabilidad calibrada y zonas de decisión](docs/images/distribucion_umbrales.png)

---

### 4. Auditoría de Ética, Privacidad y Equidad entre Sucursales

Se evaluó *post-hoc* el comportamiento de la política `(0,12; 0,25)` sobre los atributos sensibles excluidos del entrenamiento para verificar ausencia de discriminación indirecta y criterio homogéneo entre plazas:

| Atributo auditado | Mora real observada | Rango `% APROBAR` | Rango `% RECHAZAR` | Conclusión |
| :--- | :---: | :---: | :---: | :--- |
| **`genero`** *(Femenino, Masculino, No binario)* | 11,7% – 13,1% | **61,6% – 62,8%** | 9,7% – 11,7% | Paridad total (variación de 1,2 pp) |
| **`estado_civil`** *(5 categorías + nulos)* | 9,5% – 12,8% | **60,6% – 65,5%** | 8,6% – 10,7% | Comportamiento homogéneo |
| **`localidad`** *(12 ciudades normalizadas)* | 9,2% – 19,0% | **58,9% – 64,8%** | 9,0% – 12,6% | Sin castigo geográfico por sucursal |
| **`canal_origen`** *(Sucursal, Web, Comercio, App, Referido)* | 11,6% – 13,0% | **56,6% – 63,9%** | 8,9% – 13,2% | Acorde al perfil de riesgo real |

![Auditoría de equidad por género, estado civil y canal](docs/images/auditoria_equidad.png)

---

## Documentación del Proyecto

- **Informe técnico completo (CRISP-DM, 39 páginas):** [`docs/TP Final Grupo 7.pdf`](docs/TP%20Final%20Grupo%207.pdf)
- **Presentación ejecutiva para audiencia de negocio:** [`docs/Presentacion_Mutual_del_Litoral.pptx`](docs/Presentacion_Mutual_del_Litoral.pptx)
- **Notebook reproducible (EDA, comparación CV, calibración y equidad):** [`notebooks/final-cdd.ipynb`](notebooks/final-cdd.ipynb)
- **Contrato OpenAPI 3.0.3:** [`openapi.yaml`](openapi.yaml)

---

## Estructura del Repositorio

- [`app/`](app): código fuente de la API **FastAPI** (`main.py` carga el modelo una única vez al iniciar vía `lifespan`, `pipeline.py` encapsula limpieza/feature engineering/umbrales y `schemas.py` define validaciones Pydantic v2 sin exposición de PII).
- [`models/`](models): artefacto serializado [`modelo_riesgo_mutual.joblib`](models/modelo_riesgo_mutual.joblib) (`5,2 KB`).
- [`notebooks/`](notebooks): [`final-cdd.ipynb`](notebooks/final-cdd.ipynb) con EDA, preparación, comparativa CV, calibración y auditoría ética/negocio.
- [`data/`](data): dataset sintético con fines académicos [`solicitudes_prestamos_mutual.csv`](data/solicitudes_prestamos_mutual.csv) *(simula columnas de PII en origen para ejercitar su exclusión y resguardo en el pipeline y la API)*.
- [`docs/`](docs): informe técnico final, presentación ejecutiva e imágenes de resultados ([`docs/images/`](docs/images)).
- [`tests/`](tests): suite automatizada [`test_api.py`](tests/test_api.py) (`8` casos cubriendo contrato, invariancia a PII/sensibles/leakage, orden de lotes y códigos `400`/`422`/`500`).
- [`train_model.py`](train_model.py): script reproducible para entrenar con `StratifiedKFold(5)` + calibración sigmoide (`CalibratedClassifierCV`) y regenerar el modelo.
- [`ejemplos_requests.json`](ejemplos_requests.json): lote con 6 solicitudes de prueba, incluyendo casos con datos faltantes y cobertura de `APROBAR`, `REVISAR` y `RECHAZAR`.
- [`openapi.yaml`](openapi.yaml), [`requirements.txt`](requirements.txt) y [`pytest.ini`](pytest.ini).

---

## Instalación y Ejecución de la API

En un entorno virtual con Python `3.11+` desde la raíz del repositorio:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Arrancar el servicio (un único comando)

La API carga el artefacto pre-entrenado [`models/modelo_riesgo_mutual.joblib`](models/modelo_riesgo_mutual.joblib) una sola vez en memoria al iniciar y queda escuchando en `http://localhost:8000`:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

*(Documentación interactiva Swagger UI disponible en `http://localhost:8000/docs`.)*

### Reentrenamiento reproducible del modelo

El artefacto serializado ya se incluye en [`models/`](models). Para regenerarlo desde [`data/solicitudes_prestamos_mutual.csv`](data/solicitudes_prestamos_mutual.csv):

```bash
python train_model.py
```

---

## Descripción de Endpoints

| Método y Ruta | Descripción | Respuestas |
| :--- | :--- | :--- |
| `GET /health` | Verifica que la API está activa. | `200` (`{"status": "ok"}`) |
| `GET /modelo/info` | Metadatos del modelo en producción: versión, algoritmo, metodología (`CRISP-DM`), fecha de entrenamiento, métricas CV calibradas (`auc = 0.7522`, `recall = 0.7182`, `precision = 0.2318` al corte `>= 0.12`) y top 5 factores explicativos. | `200` |
| `POST /predict` | Evalúa una solicitud individual. Solo `id_solicitud` es obligatorio; los valores ausentes se imputan dentro del pipeline. | `200`, `400`, `422`, `500` |
| `POST /predict/batch` | Evalúa entre `1` y `100` solicitudes respetando exactamente el orden de entrada. | `200`, `400`, `422`, `500` |

### Validación de Entrada, Privacidad y Manejo de Errores

- **Privacidad y equidad:** los campos identificatorios (`dni`, `nombre_apellido`, `email`), sensibles (`genero`, `estado_civil`, `localidad`), `fecha_solicitud` y `cant_gestiones_cobranza` se aceptan por compatibilidad con [`openapi.yaml`](openapi.yaml), pero **se descartan antes de la inferencia** y no se exponen en logs ni respuestas de error.
- **Política de decisión:** `< 0,12` → `APROBAR`; `[0,12; 0,25)` → `REVISAR`; `>= 0,25` → `RECHAZAR`.
- **`400 Bad Request` (`Error`):** JSON mal formado o lote de `/predict/batch` vacío (`0`) o superior a `100` solicitudes.
- **`422 Unprocessable Entity` (`Error`):** tipos incorrectos (incluidos booleanos en campos numéricos), falta de `id_solicitud`, valores fuera de rango operativo (`edad` fuera de `[18, 100]`, `score_buro` fuera de `[0, 1000]`, montos o ingresos `<= 0`, `cuotas <= 0`, `deuda_vigente_sistema < 0`) o incoherencia física (`antiguedad_laboral_meses / 12 > edad`).
- **`500 Internal Server Error` (`Error`):** falla interna controlada sin filtrar trazas ni datos personales.

---

## Ejemplos de Uso con `curl`

### 1. Estado y metadatos del modelo

```bash
curl -s http://localhost:8000/health
curl -s http://localhost:8000/modelo/info
```

### 2. Predicción individual (con `score_buro: null` y campos opcionales omitidos)

```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "id_solicitud": 200015,
    "edad": 34,
    "genero": "Femenino",
    "situacion_laboral": "Monotributista",
    "ingreso_mensual": 520000,
    "destino_credito": "Mejoras del hogar",
    "monto_solicitado": 900000,
    "cuotas": 12,
    "score_buro": null,
    "canal_origen": "Web"
  }'
```

### 3. Predicción por lote usando `ejemplos_requests.json`

```bash
curl -s -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d @ejemplos_requests.json
```

### 4. Ejemplos de casos de excepción (`400` y `422`)

```bash
# 400 - Lote vacío
curl -i -s -X POST http://localhost:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"solicitudes": []}'

# 422 - Inconsistencia edad vs antigüedad laboral
curl -i -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"id_solicitud": 999001, "edad": 22, "antiguedad_laboral_meses": 360}'
```

---

## Pruebas Automatizadas

```bash
pytest -v
```

La suite [`tests/test_api.py`](tests/test_api.py) verifica:
- Disponibilidad (`/health`) y contrato de metadatos (`/modelo/info`).
- Cobertura de las tres decisiones (`APROBAR`, `REVISAR`, `RECHAZAR`) y tolerancia a valores faltantes sobre [`ejemplos_requests.json`](ejemplos_requests.json).
- **Invariancia total** de la predicción al modificar PII, atributos sensibles o `cant_gestiones_cobranza`.
- Identidad de resultados y preservación del orden entre `POST /predict` y `POST /predict/batch`.
- Manejo controlado de errores `400`, `422` (sin reflejar PII) y `500`.

---

## Limitaciones Conocidas y Plan de Monitoreo en Producción

- **Sesgo de selección histórico:** el dataset de entrenamiento solo contiene solicitudes previamente otorgadas; en producción se recomienda registrar también solicitudes derivadas y rechazadas para próximas iteraciones CRISP-DM.
- **Deriva de datos (*data drift*) por inflación:** monitorear mediana y dispersión de variables monetarias nominales (`ingreso_mensual`, `monto_solicitado`, `deuda_vigente_sistema`), además del porcentaje de nulos en `score_buro`.
- **Criterios de alerta y reentrenamiento:** si en una ventana trimestral la mora en `APROBAR` supera el **8,5%**, el `ROC-AUC` cae por debajo de **0,70** o cambian las políticas comerciales de plazos/montos, reentrenar con préstamos madurados (`> 90 días`) ejecutando `python train_model.py` y recalibrar umbrales.
