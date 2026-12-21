"""Tests for the Starlette REST API microservice."""

from __future__ import annotations

from starlette.testclient import TestClient

from src.agent import SpamExplanationAgent
from src.api import create_app


def _make_client() -> TestClient:
    app = create_app(agent_factory=lambda model: SpamExplanationAgent(api_key="", model=model))
    return TestClient(app)


def test_api_health_endpoint():
    client = _make_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_name"] == "Random Forest"


def test_api_predict_and_validation_errors():
    client = _make_client()
    ok_resp = client.post(
        "/predict",
        json={"text": "FREE $5000 CASH PRIZE!! Click now to remove!", "threshold": 0.5},
    )
    assert ok_resp.status_code == 200
    data = ok_resp.json()
    assert data["prediction"]["label"] == "spam"
    assert "modern_risk" in data
    assert "security_signals" in data

    bad_schema = client.post("/predict", json={"text": "   "})
    assert bad_schema.status_code == 422

    bad_json = client.post("/predict", content="{not-json", headers={"Content-Type": "application/json"})
    assert bad_json.status_code == 400


def test_api_analyze_endpoint():
    client = _make_client()
    resp = client.post(
        "/analyze",
        json={"text": "Hi George, please send the HP Labs project report.", "threshold": 0.5},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["prediction"]["label"] == "ham"
    assert data["analysis"]["used_fallback"] is True
    assert data["analysis"]["ml_label"] == "ham"


def test_api_batch_endpoint():
    client = _make_client()
    resp = client.post(
        "/batch",
        json={
            "threshold": 0.5,
            "emails": [
                {"id": "e1", "text": "FREE MONEY!! Win $1000 cash now!!"},
                {"id": "e2", "text": "Hi George, conference schedule attached."},
            ],
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_scanned"] == 2
    assert len(body["results"]) == 2
