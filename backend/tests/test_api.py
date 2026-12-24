"""API endpoint verification tests for FACEPRINT Phase 1."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["service"] == "Faceprint API"
    assert body["version"] == "1.0.0"
    assert body["phase"] == 5
    assert body["database_connected"] is True
    assert body["status"] in ("ok", "degraded")
    assert "storage_outside_cloud_sync" in body
    assert "X-Request-ID" in response.headers
    assert body["request_id"] == response.headers["X-Request-ID"]


def test_system_endpoint_returns_real_diagnostics() -> None:
    with TestClient(app) as client:
        response = client.get("/api/system")
    assert response.status_code == 200
    body = response.json()
    assert body["local_processing_only"] is True
    assert body["hardware"]["inference_mode"] == "cpu"
    assert body["database"]["connected"] is True
    assert body["database"]["engine"] == "sqlite"
    assert "participants" in body["database"]["tables"]
    assert "face_images" in body["database"]["tables"]
    assert "face_embeddings" in body["database"]["tables"]
    dep_names = {d["name"] for d in body["dependencies"]}
    assert {"fastapi", "numpy", "pandas", "scipy", "scikit-learn", "opencv-contrib-python"}.issubset(dep_names)


def test_models_status_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/api/models/status")
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["all_ready"], bool)
    model_keys = {m["key"] for m in body["models"]}
    assert model_keys == {"yunet", "sface", "face_landmarker"}
    for model in body["models"]:
        assert model["license"] in ("MIT", "Apache-2.0")
        assert "integrity" in model
        assert model["opencv_load_status"] in ("loaded", "missing", "invalid", "error")


def test_structured_404_error_format() -> None:
    with TestClient(app) as client:
        response = client.get("/api/does-not-exist")
    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "http_404"
    assert "request_id" in body
    assert "timestamp" in body
