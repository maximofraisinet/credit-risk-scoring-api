"""Entrenamiento reproducible y serialización del modelo calibrado (Fase 6 — CRISP-DM)."""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from app.pipeline import (
    FEATURE_INPUT_COLS,
    METHODOLOGY,
    MODEL_VERSION,
    T_APROBAR,
    T_RECHAZAR,
    TARGET_COL,
    build_base_pipeline,
    limpiar_solicitudes,
)

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = ROOT_DIR / "data" / "solicitudes_prestamos_mutual.csv"
DEFAULT_OUTPUT_PATH = ROOT_DIR / "models" / "modelo_riesgo_mutual.joblib"


def _clean_feature_name(raw_name: str) -> str:
    if raw_name.startswith(("num__", "ord__", "nom__")):
        return raw_name.split("__", 1)[1]
    return raw_name


def _extract_top_factors(calibrated_model: CalibratedClassifierCV, top_n: int = 5) -> list[dict[str, str]]:
    """Extrae los principales factores explicativos promediando coeficientes de los folds calibrados."""
    first_est = calibrated_model.calibrated_classifiers_[0].estimator
    feat_names = first_est.named_steps["prep"].named_steps["cols"].get_feature_names_out()
    coef_matrix = np.vstack(
        [cc.estimator.named_steps["clf"].coef_[0] for cc in calibrated_model.calibrated_classifiers_]
    )
    mean_coefs = coef_matrix.mean(axis=0)

    ranked = sorted(
        zip(feat_names, mean_coefs),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:top_n]
    return [
        {
            "variable": _clean_feature_name(name),
            "efecto": "aumenta_riesgo" if coef > 0 else "reduce_riesgo",
        }
        for name, coef in ranked
    ]


def train_and_serialize(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Entrena, evalúa por validación cruzada estratificada y serializa el artefacto final."""
    df_raw = pd.read_csv(dataset_path)
    df_prep = df_raw.drop_duplicates().reset_index(drop=True)
    df_clean = limpiar_solicitudes(df_prep)

    X = df_clean[FEATURE_INPUT_COLS]
    y = df_clean[TARGET_COL].astype(int)

    calibrated = CalibratedClassifierCV(
        estimator=build_base_pipeline(random_state=42),
        method="sigmoid",
        cv=3,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs_oof = cross_val_predict(calibrated, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]

    # Métricas de validación out-of-fold al umbral operativo de alerta (>= T_APROBAR)
    preds_alerta = (probs_oof >= T_APROBAR).astype(int)
    auc = round(float(roc_auc_score(y, probs_oof)), 4)
    recall_alerta = round(float(recall_score(y, preds_alerta)), 4)
    precision_alerta = round(float(precision_score(y, preds_alerta)), 4)
    brier = round(float(brier_score_loss(y, probs_oof)), 4)

    # Entrenamiento final sobre las 6.000 solicitudes preparadas
    calibrated.fit(X, y)
    factores = _extract_top_factors(calibrated, top_n=5)

    metadata: dict[str, Any] = {
        "version": MODEL_VERSION,
        "tipo_modelo": "Regresión Logística (C=0.05, class_weight=balanced) + Calibración Sigmoide",
        "metodologia": METHODOLOGY,
        "fecha_entrenamiento": date.today().isoformat(),
        "metricas_validacion": {
            "recall": recall_alerta,
            "precision": precision_alerta,
            "auc": auc,
        },
        "factores_principales": factores,
    }

    bundle: dict[str, Any] = {
        "model": calibrated,
        "metadata": metadata,
        "umbrales": {"aprobar_lt": T_APROBAR, "rechazar_ge": T_RECHAZAR},
        "feature_columns": FEATURE_INPUT_COLS,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_path, compress=3)

    print(f"Dataset deduplicado: {len(df_clean)} filas | Mora positiva: {y.mean()*100:.2f}%")
    print(
        f"CV OOF calibrado -> AUC: {auc:.4f} | Brier: {brier:.4f} | "
        f"Recall (p>={T_APROBAR}): {recall_alerta:.4f} | Precision (p>={T_APROBAR}): {precision_alerta:.4f}"
    )
    print(f"Factores principales: {factores}")
    print(f"Artefacto guardado en: {output_path} ({output_path.stat().st_size / 1024:.1f} KB)")
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena y serializa el modelo de riesgo crediticio.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()
    train_and_serialize(dataset_path=args.dataset, output_path=args.output)


if __name__ == "__main__":
    main()
