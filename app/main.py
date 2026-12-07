"""Aplicación FastAPI para evaluación de riesgo crediticio."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.pipeline import decidir_riesgo, limpiar_solicitudes
from app.schemas import (
    BatchPrediccionesResponse,
    BatchSolicitudesRequest,
    ErrorResponse,
    HealthResponse,
    ModeloInfo,
    Prediccion,
    Solicitud,
)

logger = logging.getLogger("mutual_api")

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "modelo_riesgo_mutual.joblib"


def _get_model_path() -> Path:
    env_path = os.getenv("MUTUAL_MODEL_PATH")
    return Path(env_path) if env_path else DEFAULT_MODEL_PATH


def _load_bundle(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"No se encontró el artefacto del modelo en '{path}'. Ejecutá 'python train_model.py'."
        )
    bundle = joblib.load(path)
    if "model" not in bundle or "metadata" not in bundle:
        raise ValueError("El artefacto serializado no contiene las claves 'model' y 'metadata'.")
    return bundle


def _format_validation_details(exc: RequestValidationError) -> list[dict[str, str]]:
    details: list[dict[str, str]] = []
    for err in exc.errors():
        loc_parts = [str(part) for part in err.get("loc", ()) if part != "body"]
        details.append(
            {
                "campo": ".".join(loc_parts) if loc_parts else "body",
                "mensaje": str(err.get("msg", "Valor inválido")),
                "tipo": str(err.get("type", "validation_error")),
            }
        )
    return details


def _predict_batch_rows(bundle: dict[str, Any], solicitudes: list[Solicitud]) -> list[Prediccion]:
    model = bundle["model"]
    version = str(bundle["metadata"]["version"])

    df_in = pd.DataFrame([s.to_model_row() for s in solicitudes])
    df_clean = limpiar_solicitudes(df_in)
    probs = model.predict_proba(df_clean)[:, 1]

    resultados: list[Prediccion] = []
    for sol, prob_raw in zip(solicitudes, probs):
        prob = round(float(np.clip(prob_raw, 0.0, 1.0)), 4)
        resultados.append(
            Prediccion(
                id_solicitud=sol.id_solicitud,
                probabilidad_mora=prob,
                decision_sugerida=decidir_riesgo(prob),
                version_modelo=version,
            )
        )
    return resultados


def create_app(model_path: Path | None = None) -> FastAPI:
    """Crea la instancia FastAPI cargando el modelo serializado una única vez al iniciar."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        target_path = model_path or _get_model_path()
        try:
            application.state.bundle = _load_bundle(target_path)
            application.state.model_error = None
            logger.info(
                "Modelo cargado correctamente (versión %s)",
                application.state.bundle["metadata"]["version"],
            )
        except Exception as exc:  # pragma: no cover - verificado en tests de falla interna
            application.state.bundle = None
            application.state.model_error = str(exc)
            logger.error("No se pudo cargar el modelo al iniciar: %s", exc)
        yield

    application = FastAPI(
        title="API de Evaluación de Riesgo Crediticio - Mutual del Litoral",
        version="1.0.0",
        description=(
            "Servicio de inferencia para estimar probabilidad de mora > 90 días "
            "según el contrato OpenAPI 3.0.3."
        ),
        lifespan=lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        is_json_invalid = any(err.get("type") == "json_invalid" for err in errors)
        is_batch_size_error = any(
            err.get("loc") == ("body", "solicitudes")
            and err.get("type") in ("too_short", "too_long")
            for err in errors
        )

        detalles = _format_validation_details(exc)
        if is_json_invalid:
            payload = ErrorResponse(error="JSON mal formado", detalle=detalles)
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST, content=payload.model_dump()
            )
        if is_batch_size_error:
            payload = ErrorResponse(
                error="El lote debe contener entre 1 y 100 solicitudes", detalle=detalles
            )
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST, content=payload.model_dump()
            )

        payload = ErrorResponse(error="Datos de solicitud inválidos", detalle=detalles)
        return JSONResponse(status_code=422, content=payload.model_dump())

    @application.exception_handler(Exception)
    async def internal_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Error interno en %s: %s", request.url.path, type(exc).__name__)
        payload = ErrorResponse(
            error="Error interno del servidor",
            detalle=["Ocurrió una falla inesperada al procesar la solicitud."],
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )

    def _require_bundle() -> dict[str, Any]:
        bundle = getattr(application.state, "bundle", None)
        if bundle is None:
            raise RuntimeError(
                getattr(application.state, "model_error", None)
                or "El modelo no está disponible en memoria."
            )
        return bundle

    @application.get("/health", response_model=HealthResponse, tags=["Sistema"])
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @application.get("/modelo/info", response_model=ModeloInfo, tags=["Modelo"])
    async def modelo_info() -> ModeloInfo:
        bundle = _require_bundle()
        return ModeloInfo(**bundle["metadata"])

    @application.post("/predict", response_model=Prediccion, tags=["Inferencia"])
    async def predict(solicitud: Solicitud) -> Prediccion:
        bundle = _require_bundle()
        return _predict_batch_rows(bundle, [solicitud])[0]

    @application.post("/predict/batch", response_model=BatchPrediccionesResponse, tags=["Inferencia"])
    async def predict_batch(payload: BatchSolicitudesRequest) -> BatchPrediccionesResponse:
        bundle = _require_bundle()
        resultados = _predict_batch_rows(bundle, payload.solicitudes)
        return BatchPrediccionesResponse(resultados=resultados)

    return application


app = create_app()
