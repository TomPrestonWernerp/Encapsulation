from dataclasses import replace
import json
import threading
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest
from app.config import Settings
from app.main import create_app
from app.services.inversion import ComputationError
from tests.test_inversion import sample_payload
from tests.test_inversion import synthetic_bundle
from tests.test_flexible_inputs import flexible_payload, manifest
from app.services.inputs import select_inputs, input_contract

KEY = "unit-test-fixed-key-not-a-production-secret"
HEADERS = {"X-API-Key": KEY}


@pytest.fixture
def client(tmp_path):
    config = Settings("test", KEY, 64, 7.5, 4, True, str(tmp_path))
    with TestClient(create_app(config)) as c:
        yield c


def test_health_readiness_and_model_status(client):
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 503
    assert client.get("/api/v2/model/status").status_code == 401
    response = client.get("/api/v2/model/status", headers=HEADERS)
    assert not response.json()["ready"]
    assert "manifest" in response.json()["reason"]


def test_auth_before_body_parsing(client):
    for headers in ({}, {"X-API-Key": "wrong"}):
        r = client.post("/api/v2/inversions", content=b"not JSON", headers=headers)
        assert r.status_code == 401
    assert client.post("/api/v2/validate", headers=HEADERS, json=sample_payload()).status_code == 200
    r = client.post("/api/v2/validate", headers={"Authorization": f"Bearer {KEY}"}, json=sample_payload())
    assert r.status_code == 200 and r.json()["model_ready"] is False


def test_calculation_without_model_cannot_succeed(client):
    r = client.post("/api/v2/inversions", headers=HEADERS, json=sample_payload())
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "MODEL_NOT_READY"
    assert "results" not in r.json()
    assert client.post("/api/v1/inversions", headers=HEADERS, json={}).status_code == 410


def test_three_files(client):
    d = sample_payload()
    files = {key+"_file": (key+".json", json.dumps(d[key], ensure_ascii=False).encode("utf-8"), "application/json")
             for key in ("radar", "air_quality", "weather")}
    r = client.post("/api/v2/inversions/files", headers=HEADERS, files=files)
    assert r.status_code == 503


def test_validation_error_does_not_echo_arrays(client):
    d = sample_payload()
    d["weather"]["Date"] = "2025-11-17T02:00:00"
    r = client.post("/api/v2/validate", headers=HEADERS, json=d)
    assert r.status_code == 422
    assert len(r.content) < 3000
    assert all("input" not in e for e in r.json()["error"]["details"])


def test_duplicate_json_keys_and_nonfinite_rejected(client):
    for body in ('{"radar":1,"radar":2}', '{"radar":NaN}'):
        r = client.post("/api/v2/inversions", headers={**HEADERS, "Content-Type": "application/json"}, content=body)
        assert r.status_code == 400


def test_body_size_limit_including_chunked(tmp_path):
    config = Settings("test", KEY, 1, 7.5, 4, False, str(tmp_path))
    with TestClient(create_app(config)) as c:
        assert c.post("/api/v2/inversions", headers=HEADERS, content=b"x"*1048577).status_code == 413
        chunks = (b"x"*600000 for _ in range(2))
        assert c.post("/api/v2/inversions", headers=HEADERS, content=chunks).status_code == 413
        assert c.get("/docs").status_code == 404


def test_busy_does_not_block_health(tmp_path):
    entered, release = threading.Event(), threading.Event()
    class SlowRuntime:
        manifest = SimpleNamespace(model_id="TEST-ONLY")
        def __init__(self, directory):
            pass
        def compute(self, *args):
            entered.set()
            assert release.wait(10)
            raise ComputationError("test end")
    config = Settings("test", KEY, 64, 7.5, 4, False, str(tmp_path))
    with TestClient(create_app(config, SlowRuntime)) as c:
        results = []
        thread = threading.Thread(target=lambda: results.append(c.post("/api/v2/inversions", headers=HEADERS, json=sample_payload())))
        thread.start()
        try:
            assert entered.wait(10)
            assert c.get("/health").status_code == 200
            r = c.post("/api/v2/inversions", headers=HEADERS, json=sample_payload())
            assert r.status_code == 429
            assert r.headers["Retry-After"] == "5"
        finally:
            release.set()
            thread.join(15)
        assert results[0].status_code == 500


def test_openapi_three_part_contract(client):
    schema = client.get("/openapi.json").json()
    fields = schema["components"]["schemas"]["InversionRequest"]
    assert set(fields["properties"]) == {"radar", "air_quality", "weather"}
    assert "/api/v2/inversions/files" in schema["paths"]
    assert "APIKeyHeader" in schema["components"]["securitySchemes"]
    assert fields["properties"]["air_quality"]["maxItems"] == 256
    assert any(s.get("type") == "array" for s in fields["properties"]["weather"]["anyOf"])


def test_swagger_does_not_expand_or_highlight_large_payloads(client):
    html = client.get("/docs").text
    assert '"syntaxHighlight": false' in html
    assert '"defaultModelsExpandDepth": -1' in html
    assert '"docExpansion": "none"' in html
    assert '"deepLinking": false' in html
    assert '"validatorUrl": null' in html


def test_flexible_validation_and_missing_model(client):
    raw = flexible_payload()
    assert client.post("/api/v2/validate", headers=HEADERS, json=raw).status_code == 200
    assert client.post("/api/v2/inversions", headers=HEADERS, json=raw).status_code == 503


@pytest.mark.parametrize("upload", [False, True])
def test_missing_inputs_report_422_before_compute(tmp_path, upload):
    class ContractOnlyRuntime:
        manifest = manifest()
        def __init__(self, directory):
            pass
        def input_contract(self):
            return input_contract(self.manifest)
        def compute(self, payload, *args):
            select_inputs(payload, self.manifest)
            raise AssertionError("Incomplete model inputs must never reach computation")
    config = Settings("test", KEY, 64, 7.5, 4, True, str(tmp_path))
    with TestClient(create_app(config, ContractOnlyRuntime)) as c:
        raw = sample_payload()
        raw["air_quality"] = raw["air_quality"][:1]
        raw["air_quality"][0].update(AirArray=["TSP"], ValueArray=[88])
        assert c.post("/api/v2/validate", headers=HEADERS, json=raw).status_code == 200
        if upload:
            files = {k+"_file": (k+".json", json.dumps(raw[k]), "application/json") for k in raw}
            response = c.post("/api/v2/inversions/files", headers=HEADERS, files=files)
        else:
            response = c.post("/api/v2/inversions", headers=HEADERS, json=raw)
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "INPUT_CONTRACT_ERROR"
        assert len(response.json()["error"]["details"]) == 2


def test_success_response_with_disposable_test_model(synthetic_bundle):
    # Only this test has temporary non-trained weights; production has no fallback model.
    config = Settings("test", KEY, 64, 7.5, 4, True, str(synthetic_bundle))
    with TestClient(create_app(config)) as c:
        assert c.get("/ready").status_code == 200
        r = c.post("/api/v2/inversions", headers=HEADERS, json=sample_payload())
        assert r.status_code == 200, r.text[:1000]
        assert r.json()["algorithm"]["model_id"] == "SYNTHETIC-TEST-ONLY-NOT-TRAINED"
        assert len(r.json()["results"]) == 500
        assert r.json()["results"][0]["AlphaArray"][0] is not None
        contract = c.get("/api/v2/model/status", headers=HEADERS).json()["input_contract"]
        assert contract["lidar_sn"] == "TEST-LIDAR"
        raw = flexible_payload()
        files = {k+"_file": (k+".json", json.dumps(raw[k]), "application/json") for k in raw}
        extended = c.post("/api/v2/inversions/files", headers=HEADERS, files=files)
        assert extended.status_code == 200, extended.text[:1000]
        assert extended.json()["results"] == r.json()["results"]
        assert any("EXTRA-W" in w for w in extended.json()["warnings"])
        assert any("TSP" in w for w in extended.json()["warnings"])
