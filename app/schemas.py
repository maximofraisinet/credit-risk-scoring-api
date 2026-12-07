"""Esquemas Pydantic v2 alineados al contrato openapi.yaml."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

from app.pipeline import FEATURE_INPUT_COLS

_CANONICAL_MAPS: dict[str, dict[str, str]] = {
    "nivel_educativo": {
        "primario": "Primario",
        "secundario": "Secundario",
        "terciario": "Terciario",
        "universitario": "Universitario",
        "posgrado": "Posgrado",
    },
    "situacion_laboral": {
        "monotributista": "Monotributista",
        "informal": "Informal",
        "empleado privado": "Empleado privado",
        "empleado público": "Empleado público",
        "empleado publico": "Empleado público",
        "jubilado/pensionado": "Jubilado/Pensionado",
        "autónomo": "Autónomo",
        "autonomo": "Autónomo",
        "desempleado": "Desempleado",
    },
    "tipo_vivienda": {
        "propia": "Propia",
        "alquilada": "Alquilada",
        "familiar": "Familiar",
        "hipotecada": "Hipotecada",
    },
    "destino_credito": {
        "vehículo": "Vehículo",
        "vehiculo": "Vehículo",
        "consumo": "Consumo",
        "mejoras del hogar": "Mejoras del hogar",
        "capital de trabajo": "Capital de trabajo",
        "salud": "Salud",
        "cancelación de deudas": "Cancelación de deudas",
        "cancelacion de deudas": "Cancelación de deudas",
        "educación": "Educación",
        "educacion": "Educación",
    },
    "canal_origen": {
        "comercio adherido": "Comercio adherido",
        "web": "Web",
        "app": "App",
        "sucursal": "Sucursal",
        "referido": "Referido",
    },
}


def _reject_bool_number(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("No se admite un valor booleano en un campo numérico")
    return value


NonBoolFloat = Annotated[float, BeforeValidator(_reject_bool_number)]


class HealthResponse(BaseModel):
    status: str = "ok"


class Solicitud(BaseModel):
    """Esquema de entrada para evaluación de riesgo crediticio (solo id_solicitud obligatorio)."""

    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    id_solicitud: StrictInt = Field(..., gt=0, description="Identificador de trazabilidad")
    dni: StrictStr | None = None
    nombre_apellido: StrictStr | None = None
    email: StrictStr | None = None
    fecha_solicitud: StrictStr | None = None
    edad: StrictInt | None = Field(default=None, ge=18, le=100)
    genero: StrictStr | None = None
    estado_civil: StrictStr | None = None
    localidad: StrictStr | None = None
    nivel_educativo: StrictStr | None = None
    situacion_laboral: StrictStr | None = None
    antiguedad_laboral_meses: StrictInt | None = Field(default=None, ge=0, le=720)
    ingreso_mensual: NonBoolFloat | None = Field(default=None, gt=0, lt=90_000_000)
    cant_dependientes: StrictInt | None = Field(default=None, ge=0, le=20)
    tipo_vivienda: StrictStr | None = None
    destino_credito: StrictStr | None = None
    monto_solicitado: NonBoolFloat | None = Field(default=None, gt=0, le=50_000_000)
    cuotas: StrictInt | None = Field(default=None, ge=1, le=120)
    score_buro: NonBoolFloat | None = Field(default=None, ge=0, le=1000)
    cant_prestamos_previos: StrictInt | None = Field(default=None, ge=0, le=50)
    max_dias_atraso_previo: NonBoolFloat | None = Field(default=None, ge=0, le=3650)
    deuda_vigente_sistema: NonBoolFloat | None = Field(default=None, ge=0, le=500_000_000)
    canal_origen: StrictStr | None = None
    cant_gestiones_cobranza: StrictInt | None = Field(default=None, ge=0)

    @field_validator(
        "nivel_educativo",
        "situacion_laboral",
        "tipo_vivienda",
        "destino_credito",
        "canal_origen",
        mode="before",
    )
    @classmethod
    def _normalize_operational_category(cls, v: Any, info: Any) -> Any:
        if v is None:
            return None
        if not isinstance(v, str):
            return v
        cleaned = v.strip()
        if not cleaned:
            return None
        mapping = _CANONICAL_MAPS.get(info.field_name, {})
        return mapping.get(cleaned.lower(), cleaned)

    @model_validator(mode="after")
    def _check_age_tenure_coherence(self) -> "Solicitud":
        if self.edad is not None and self.antiguedad_laboral_meses is not None:
            if (self.antiguedad_laboral_meses / 12.0) > self.edad:
                raise ValueError(
                    "antiguedad_laboral_meses no puede superar la edad total del solicitante"
                )
        return self

    def to_model_row(self) -> dict[str, Any]:
        """Extrae únicamente las columnas operativas permitidas (sin PII ni sensibles)."""
        data = self.model_dump()
        return {col: data.get(col) for col in FEATURE_INPUT_COLS}


class BatchSolicitudesRequest(BaseModel):
    model_config = ConfigDict(extra="ignore", allow_inf_nan=False)

    solicitudes: list[Solicitud] = Field(..., min_length=1, max_length=100)


class Prediccion(BaseModel):
    id_solicitud: int
    probabilidad_mora: float = Field(..., ge=0.0, le=1.0)
    decision_sugerida: Literal["APROBAR", "REVISAR", "RECHAZAR"]
    version_modelo: str


class BatchPrediccionesResponse(BaseModel):
    resultados: list[Prediccion]


class FactorPrincipal(BaseModel):
    variable: str
    efecto: Literal["aumenta_riesgo", "reduce_riesgo"]


class MetricasValidacion(BaseModel):
    recall: float
    precision: float
    auc: float


class ModeloInfo(BaseModel):
    version: str
    tipo_modelo: str
    metodologia: str
    fecha_entrenamiento: date
    metricas_validacion: MetricasValidacion
    factores_principales: list[FactorPrincipal] = Field(..., min_length=2, max_length=5)


class ErrorResponse(BaseModel):
    error: str
    detalle: list[Any] = Field(default_factory=list)
