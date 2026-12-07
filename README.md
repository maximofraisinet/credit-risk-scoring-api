# Evaluación de Riesgo Crediticio — La Mutual del Litoral

Solución de Ciencia de Datos y API REST para estimar la probabilidad calibrada de mora mayor a 90 días (`mora_90d`) en nuevas solicitudes de préstamos personales, siguiendo la metodología **CRISP-DM** y el contrato [`openapi.yaml`](openapi.yaml).

---

## Estructura del Repositorio

- [`app/`](app): código fuente de la API **FastAPI** (`main.py` carga el modelo una única vez al iniciar vía `lifespan`, `pipeline.py` encapsula limpieza/feature engineering/umbrales y `schemas.py` define validaciones Pydantic v2 sin exposición de PII).
- [`models/`](models): artefacto serializado [`modelo_riesgo_mutual.joblib`](models/modelo_riesgo_mutual.joblib) (`5,2 KB`).
- [`notebooks/`](notebooks): [`final-cdd.ipynb`](notebooks/final-cdd.ipynb) con EDA, preparación, comparativa CV y evaluación ética/negocio.
- [`data/`](data): dataset histórico [`solicitudes_prestamos_mutual.csv`](data/solicitudes_prestamos_mutual.csv) *(resguardar acceso privado por contener columnas de PII en origen)*.
- [`docs/`](docs): carpeta destinada al informe técnico final y la presentación para audiencia de negocio.
- [`tests/`](tests): suite automatizada [`test_api.py`](tests/test_api.py).
- [`train_model.py`](train_model.py): script reproducible para entrenar con `StratifiedKFold(5)` + calibración sigmoide (`CalibratedClassifierCV`) y regenerar el modelo.
- [`ejemplos_requests.json`](ejemplos_requests.json): lote con 6 solicitudes de prueba, incluyendo casos con datos faltantes y cobertura de `APROBAR`, `REVISAR` y `RECHAZAR`.
- [`openapi.yaml`](openapi.yaml), [`requirements.txt`](requirements.txt) y [`pytest.ini`](pytest.ini).

---

## Instalación

En un entorno virtual con Python `3.11+` desde la raíz del repositorio:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Ejecución de la API (un único comando)

Desde la raíz del repositorio, la API carga el artefacto pre-entrenado [`models/modelo_riesgo_mutual.joblib`](models/modelo_riesgo_mutual.joblib) al iniciar y queda escuchando en `http://localhost:8000`:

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
| `GET /modelo/info` | Metadatos del modelo en producción: versión, algoritmo, metodología (`CRISP-DM`), fecha de entrenamiento, métricas de validación CV calibradas (`auc = 0.7522`, `recall = 0.7182`, `precision = 0.2318` al corte de alerta `>= 0.12`) y top 5 factores explicativos. | `200` |
| `POST /predict` | Evalúa una solicitud individual. Solo `id_solicitud` es obligatorio; los valores ausentes se imputan dentro del pipeline. | `200`, `400`, `422`, `500` |
| `POST /predict/batch` | Evalúa entre `1` y `100` solicitudes respetando exactamente el orden de entrada. | `200`, `400`, `422`, `500` |

### Validación de Entrada, Privacidad y Manejo de Errores

- **Privacidad y equidad:** los campos identificatorios (`dni`, `nombre_apellido`, `email`), sensibles (`genero`, `estado_civil`, `localidad`), `fecha_solicitud` y `cant_gestiones_cobranza` se aceptan por compatibilidad con `openapi.yaml`, pero **se descartan antes de la inferencia** y no se exponen en logs ni respuestas.
- **Política de decisión:** `< 0,12` $\to$ `APROBAR`; `[0,12; 0,25)` $\to$ `REVISAR`; `>= 0,25` $\to$ `RECHAZAR`.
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
