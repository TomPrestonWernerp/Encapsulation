import json
import os

os.environ.setdefault("API_KEY", "test-fixed-api-key-1234567890")

from fastapi.testclient import TestClient

from app.main import app
from tests.test_inversion import sample_payload


def test_health_is_public():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


def test_authentication_and_json_endpoint():
    with TestClient(app) as client:
        assert client.post("/api/v1/inversions", json=sample_payload()).status_code == 401
        assert client.post("/api/v1/inversions", headers={"X-API-Key": "wrong"}, json=sample_payload()).status_code == 401
        response = client.post(
            "/api/v1/inversions",
            headers={"X-API-Key": os.environ["API_KEY"]},
            json=sample_payload(),
        )
        assert response.status_code == 200
        assert response.headers["X-Request-ID"]
        assert len(response.json()["results"]["PM25"]) == 3


def test_period_mismatch_returns_contract_error():
    payload = sample_payload()
    payload["weather"][0]["PeriodId"] = "20250801010000_84"
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/inversions",
            headers={"Authorization": f"Bearer {os.environ['API_KEY']}"},
            json=payload,
        )
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "INPUT_CONTRACT_ERROR"


def test_three_file_endpoint():
    payload = sample_payload()
    files = {
        "radar_file": ("radar.json", json.dumps(payload["radar"]).encode(), "application/json"),
        "air_quality_file": ("air.json", json.dumps(payload["air_quality"]).encode(), "application/json"),
        "weather_file": ("weather.json", json.dumps(payload["weather"], ensure_ascii=False).encode(), "application/json"),
    }
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/inversions/files",
            headers={"X-API-Key": os.environ["API_KEY"]},
            files=files,
        )
        assert response.status_code == 200
        assert response.json()["period_id"] == payload["radar"][0]["PeriodId"]
