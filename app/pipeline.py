"""Preprocesamiento reproducible, ingeniería de atributos y reglas de decisión."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, RobustScaler

MODEL_VERSION = "1.0.0"
METHODOLOGY = "CRISP-DM"

TARGET_COL = "mora_90d"
COLS_PII = ["dni", "nombre_apellido", "email"]
COLS_ID = ["id_solicitud"]
COLS_LEAKAGE = ["cant_gestiones_cobranza"]
COLS_SENSIBLES = ["genero", "estado_civil", "localidad"]
COLS_FECHA = ["fecha_solicitud"]
COLS_EXCLUIDAS = COLS_PII + COLS_ID + COLS_LEAKAGE + COLS_SENSIBLES + COLS_FECHA + [TARGET_COL]

# Umbrales calibrados definidos en Fase 5 (Evaluación)
T_APROBAR = 0.12
T_RECHAZAR = 0.25

NUM_RAW = [
    "edad",
    "antiguedad_laboral_meses",
    "ingreso_mensual",
    "cant_dependientes",
    "monto_solicitado",
    "cuotas",
    "score_buro",
    "cant_prestamos_previos",
    "max_dias_atraso_previo",
    "deuda_vigente_sistema",
]

FEATURE_INPUT_COLS = [
    "edad",
    "nivel_educativo",
    "situacion_laboral",
    "antiguedad_laboral_meses",
    "ingreso_mensual",
    "cant_dependientes",
    "tipo_vivienda",
    "destino_credito",
    "monto_solicitado",
    "cuotas",
    "score_buro",
    "cant_prestamos_previos",
    "max_dias_atraso_previo",
    "deuda_vigente_sistema",
    "canal_origen",
]

NUM_FEATURES = NUM_RAW + [
    "ingreso_faltante",
    "cuota_estimada",
    "ratio_cuota_ingreso",
    "ratio_monto_ingreso",
    "ratio_deuda_ingreso",
]
ORD_FEATURES = ["nivel_educativo"]
NOM_FEATURES = ["situacion_laboral", "tipo_vivienda", "destino_credito", "canal_origen"]

NIVEL_EDUCATIVO_ORDEN = ["Primario", "Secundario", "Terciario", "Universitario", "Posgrado"]


def limpiar_solicitudes(data: pd.DataFrame) -> pd.DataFrame:
    """Limpieza determinista fila a fila compartida entre entrenamiento e inferencia."""
    d = data.copy()
    for col in NUM_RAW:
        if col in d.columns:
            d[col] = pd.to_numeric(d[col], errors="coerce")

    for col in ORD_FEATURES + NOM_FEATURES:
        if col in d.columns:
            d[col] = d[col].astype("object").where(d[col].notna(), np.nan)

    d.loc[(d["edad"] < 18) | (d["edad"] > 100), "edad"] = np.nan
    d.loc[
        (d["antiguedad_laboral_meses"] < 0) | (d["antiguedad_laboral_meses"] > 720),
        "antiguedad_laboral_meses",
    ] = np.nan
    d.loc[(d["ingreso_mensual"] <= 0) | (d["ingreso_mensual"] >= 9e7), "ingreso_mensual"] = np.nan
    d.loc[(d["score_buro"] < 0) | (d["score_buro"] > 1000), "score_buro"] = np.nan
    d.loc[(d["monto_solicitado"] <= 0) | (d["monto_solicitado"] > 5e7), "monto_solicitado"] = np.nan
    d.loc[d["cuotas"] <= 0, "cuotas"] = np.nan
    d.loc[d["deuda_vigente_sistema"] < 0, "deuda_vigente_sistema"] = np.nan

    mask_incoh = (
        d["edad"].notna()
        & d["antiguedad_laboral_meses"].notna()
        & (d["antiguedad_laboral_meses"] / 12 > d["edad"])
    )
    d.loc[mask_incoh, "antiguedad_laboral_meses"] = np.nan
    return d


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Genera indicador de ingreso ausente y ratios financieros sin fuga entre particiones."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "FeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        d = X.copy()
        d["ingreso_faltante"] = d["ingreso_mensual"].isna().astype(int)
        d["cuota_estimada"] = np.where(
            d["monto_solicitado"].notna() & d["cuotas"].notna() & (d["cuotas"] > 0),
            d["monto_solicitado"] / d["cuotas"],
            np.nan,
        )
        d["ratio_cuota_ingreso"] = np.where(
            d["cuota_estimada"].notna() & d["ingreso_mensual"].notna() & (d["ingreso_mensual"] > 0),
            d["cuota_estimada"] / d["ingreso_mensual"],
            np.nan,
        )
        d["ratio_monto_ingreso"] = np.where(
            d["monto_solicitado"].notna() & d["ingreso_mensual"].notna() & (d["ingreso_mensual"] > 0),
            d["monto_solicitado"] / d["ingreso_mensual"],
            np.nan,
        )
        d["ratio_deuda_ingreso"] = np.where(
            d["deuda_vigente_sistema"].notna()
            & d["ingreso_mensual"].notna()
            & (d["ingreso_mensual"] > 0),
            d["deuda_vigente_sistema"] / d["ingreso_mensual"],
            np.nan,
        )
        return d


def build_preprocessor() -> Pipeline:
    """Construye el Pipeline de ingeniería de atributos, imputación, codificación y escalado."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    ord_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(
                categories=[NIVEL_EDUCATIVO_ORDEN],
                handle_unknown="use_encoded_value",
                unknown_value=-1,
            ),
        ),
    ])
    nom_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Desconocido")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return Pipeline([
        ("fe", FeatureEngineer()),
        (
            "cols",
            ColumnTransformer([
                ("num", num_pipe, NUM_FEATURES),
                ("ord", ord_pipe, ORD_FEATURES),
                ("nom", nom_pipe, NOM_FEATURES),
            ]),
        ),
    ])


def build_base_pipeline(random_state: int = 42) -> Pipeline:
    """Pipeline ganador de Fase 4: preprocesamiento + Regresión Logística regularizada."""
    return Pipeline([
        ("prep", build_preprocessor()),
        (
            "clf",
            LogisticRegression(
                C=0.05,
                class_weight="balanced",
                max_iter=1000,
                random_state=random_state,
            ),
        ),
    ])


def decidir_riesgo(probabilidad_mora: float) -> str:
    """Aplica la política de umbrales (0,12; 0,25) definida en Fase 5."""
    if probabilidad_mora < T_APROBAR:
        return "APROBAR"
    if probabilidad_mora < T_RECHAZAR:
        return "REVISAR"
    return "RECHAZAR"
