"""Tests automatizados para validar contrato OpenAPI, privacidad y manejo de errores."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app, create_app

ROOT_DIR = Path(__file__).resolve().parent.parent
EJEMPLOS_PATH = ROOT_DIR / "ejemplos_requests.json"


def test_health() -> None:
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_modelo_info_contract() -> None:
    with TestClient(app) as client:
        resp = client.get("/modelo/info")
    assert resp.status_code == 200
    data = resp.json()
    assert data["version"] == "1.0.0"
    assert data["metodologia"] == "CRISP-DM"
    assert "tipo_modelo" in data and data["tipo_modelo"]
    assert "fecha_entrenamiento" in data
    metrics = data["metricas_validacion"]
    assert 0.0 <= metrics["recall"] <= 1.0
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.5 <= metrics["auc"] <= 1.0
    factores = data["factores_principales"]
    assert 2 <= len(factores) <= 5
    for factor in factores:
        assert factor["efecto"] in {"aumenta_riesgo", "reduce_riesgo"}
        assert isinstance(factor["variable"], str) and factor["variable"]


def test_predict_ejemplos_and_decision_coverage() -> None:
    payload = json.loads(EJEMPLOS_PATH.read_text(encoding="utf-8"))
    solicitudes = payload["solicitudes"]
    assert len(solicitudes) >= 5

    decisiones = set()
    with TestClient(app) as client:
        for sol in solicitudes:
            resp = client.post("/predict", json=sol)
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["id_solicitud"] == sol["id_solicitud"]
            assert 0.0 <= body["probabilidad_mora"] <= 1.0
            assert body["decision_sugerida"] in {"APROBAR", "REVISAR", "RECHAZAR"}
            assert body["version_modelo"] == "1.0.0"
            decisiones.add(body["decision_sugerida"])

    assert decisiones == {"APROBAR", "REVISAR", "RECHAZAR"}


def test_predict_invariance_to_pii_sensibles_and_leakage() -> None:
    base = {
        "id_solicitud": 300001,
        "edad": 40,
        "situacion_laboral": "Monotributista",
        "ingreso_mensual": 650000,
        "monto_solicitado": 800000,
        "cuotas": 12,
        "score_buro": 620,
        "canal_origen": "web",
    }
    con_extras = {
        **base,
        "dni": "99999999",
        "nombre_apellido": "Persona Ficticia",
        "email": "no-usar@ejemplo.invalid",
        "fecha_solicitud": "2026-12-04",
        "genero": "Femenino",
        "estado_civil": "Divorciado/a",
        "localidad": "San José",
        "cant_gestiones_cobranza": 25,
    }
    with TestClient(app) as client:
        r1 = client.post("/predict", json=base)
        r2 = client.post("/predict", json=con_extras)
    assert r1.status_code == 200 and r2.status_code == 200
    assert r1.json() == r2.json()


def test_predict_batch_preserves_order() -> None:
    payload = json.loads(EJEMPLOS_PATH.read_text(encoding="utf-8"))
    with TestClient(app) as client:
        batch_resp = client.post("/predict/batch", json=payload)
        assert batch_resp.status_code == 200
        resultados = batch_resp.json()["resultados"]
        assert [r["id_solicitud"] for r in resultados] == [
            s["id_solicitud"] for s in payload["solicitudes"]
        ]
        for sol, pred in zip(payload["solicitudes"], resultados):
            single_resp = client.post("/predict", json=sol)
            assert single_resp.json() == pred


def test_400_malformed_json_and_batch_limits() -> None:
    with TestClient(app) as client:
        r_bad_json = client.post(
            "/predict",
            content="{malformed_json",
            headers={"Content-Type": "application/json"},
        )
        assert r_bad_json.status_code == 400
        assert "error" in r_bad_json.json() and "detalle" in r_bad_json.json()

        r_empty = client.post("/predict/batch", json={"solicitudes": []})
        assert r_empty.status_code == 400
        assert "error" in r_empty.json() and "detalle" in r_empty.json()

        lote_101 = {"solicitudes": [{"id_solicitud": i + 1} for i in range(101)]}
        r_over = client.post("/predict/batch", json=lote_101)
        assert r_over.status_code == 400
        assert "error" in r_over.json() and "detalle" in r_over.json()


def test_422_validation_rules_and_pii_not_echoed() -> None:
    casos_invalidos = [
        {"edad": 35},  # falta id_solicitud
        {"id_solicitud": "abc"},  # tipo incorrecto
        {"id_solicitud": 1, "edad": 16},  # menor de edad
        {"id_solicitud": 2, "score_buro": 1200},  # fuera de [0, 1000]
        {"id_solicitud": 3, "ingreso_mensual": -5000},  # no positivo
        {"id_solicitud": 4, "monto_solicitado": True},  # booleano en numérico
        {"id_solicitud": 5, "edad": 22, "antiguedad_laboral_meses": 360},  # incoherencia física
    ]
    with TestClient(app) as client:
        for caso in casos_invalidos:
            resp = client.post("/predict", json=caso)
            assert resp.status_code == 422, f"Falló para {caso}: {resp.status_code} {resp.text}"
            body = resp.json()
            assert "error" in body and isinstance(body["detalle"], list)

        # Verificar que un error en un campo de PII no refleja el dato en la respuesta
        resp_pii = client.post("/predict", json={"id_solicitud": 9, "dni": 12345678})
        assert resp_pii.status_code == 422
        assert "12345678" not in resp_pii.text


def test_500_when_model_missing() -> None:
    broken_app = create_app(model_path=ROOT_DIR / "models" / "no_existe.joblib")
    with TestClient(broken_app, raise_server_exceptions=False) as client:
        resp = client.post("/predict", json={"id_solicitud": 1})
    assert resp.status_code == 500
    body = resp.json()
    assert body["error"] == "Error interno del servidor"
    assert isinstance(body["detalle"], list)
