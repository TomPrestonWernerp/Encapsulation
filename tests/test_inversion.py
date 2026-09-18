import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import math

import numpy as np
from pydantic import ValidationError
import pytest

from app.schemas import InversionRequest
from app.services.bundle import BundleError, FEATURES, Manifest
from app.services.inversion import OriginalRuntime, SOURCE_DIR, load_original_modules, serialize_grid

# SYNTHETIC TEST INPUT ONLY. These values and generated weights are never deployed.
def sample_payload():
    period = "20251117010011_84"
    distances = np.linspace(0, 7.5, 250).tolist()
    rays = []
    for j, angle in enumerate(np.linspace(-90, 270, 500)):
        values = [(10000 * math.exp(-d / 1.4) + 80) * (1 + 0.08 * math.cos(j / 30)) for d in distances]
        rays.append({"LidarSN": "TEST-LIDAR", "PeriodId": period, "ScanMode": "PPI",
                     "HAngle": float(angle), "VAngle": 90.2, "Date": "2025-11-17T01:00:11",
                     "DistanceArray": distances, "ValueArray": values, "ValueArray2": None})
    air = [{"AirSN": sn, "PeriodId": period, "Date": "2025-11-17T01:00:00+08:00",
            "AirArray": ["SO2", "NO2", "CO*10", "O3", "PM25", "PM10"],
            "ValueArray": [9, 37, 5, 11, pm, pm+25]} for sn, pm in [("TEST-A", 38), ("TEST-B", 42)]]
    weather = {"WeatherSN": "TEST-W", "PeriodId": period, "Date": "2025-11-17T01:00:00",
               "WeatherArray": ["precipitation", "pressure", "relative_humidity", "wind_speed", "wind_direction", "temperature"],
               "ValueArray": [0, 1008, 68, 1.7, 75, 13.2]}
    return {"radar": {"complete": True, "expected_ray_count": 500, "rays": rays},
            "air_quality": air, "weather": weather}


def synthetic_config():
    return {
        "RADAR_RANGE": 7.5, "RADAR_RESOLUTION": .03, "DISTANCE_GATES": 250,
        "ANGLE_GATES": 500, "ANGLE_MIN": -90, "ANGLE_MAX": 270, "ANGLE_RESOLUTION": .72,
        "YAW_ANGLE": 84, "S_MIN": 20, "S_MAX": 70, "K_PM25_MIN": 1, "K_PM25_MAX": 10,
        "K_PM10_MIN": .5, "K_PM10_MAX": 8, "STATION_FEATURE_DIM": 19, "FEATURE_ORDER": FEATURES,
        "STATIONS": {
            "东阳环保大楼": {"air_sn": "TEST-A", "distance": 3.055, "azimuth": 151.964},
            "广厦学院": {"air_sn": "TEST-B", "distance": 2.262, "azimuth": 209.597}},
        "REGION_A": {"min": 130, "max": 180, "center": 155},
        "REGION_B": {"min": 190, "max": 230, "center": 210},
        "HARDWARE_PARAMS": {"detector_quantum_efficiency": .1},
        "MOLECULAR_LIDAR_RATIO": 8*math.pi/3, "USE_SEGMENTED_INVERSION": False,
    }


@pytest.fixture
def synthetic_bundle(tmp_path):
    """Technical plumbing fixture, not trained or validated scientific assets."""
    import torch
    config = synthetic_config()
    n = {"signal_mean": 0, "signal_std": 1000, "feature_mean": [0]*19, "feature_std": [1]*19}
    c = {"background_noise": {"median": 3},
         "afterpulse": {"final_afterpulse_probability": .001},
         "overlap_function": {r: {"r0": 600} for r in ("north_blocked", "south_blocked", "other")}}
    b = {"blocked_angles": [], "occlusion_intervals_geo": []}
    paths, files = {}, {}
    for name, content in (("normalization", n), ("calibration", c), ("blocked", b)):
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(content), encoding="utf-8")
        paths[name] = path
    _, grid = load_original_modules(config, paths)
    torch.manual_seed(42)
    model = grid.CombinedActor()
    # Fix output parameters only in this disposable fixture to avoid random test variation.
    for parameter in model.parameters():
        parameter.data.zero_()
    paths["pretrained"] = tmp_path / "test_only.pth"
    torch.save(model.state_dict(), paths["pretrained"])
    for name, path in paths.items():
        files[name] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = {"schema_version": 1, "model_id": "SYNTHETIC-TEST-ONLY-NOT-TRAINED",
                "lidar_sn": "TEST-LIDAR", "weather_sn": "TEST-W", "model_type": "pretrain",
                "distance_policy": "require_native_grid", "reviewed_by_algorithm_owner": True,
                "config": config, "files": files}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return tmp_path


def test_valid_input_and_timezone():
    payload = InversionRequest.model_validate(sample_payload())
    assert payload.air_quality[0].Date == datetime(2025, 11, 17, 1)
    raw = sample_payload()
    raw["weather"]["Date"] = "2025-11-16T17:00:00Z"
    assert InversionRequest.model_validate(raw).weather.Date == datetime(2025, 11, 17, 1)


@pytest.mark.parametrize("change", [
    lambda d: d["radar"].update(complete=False),
    lambda d: d["radar"].update(expected_ray_count=499),
    lambda d: d["radar"]["rays"][1].update(LidarSN="OTHER"),
    lambda d: d["radar"]["rays"][1].update(Date="2026-01-01T00:00:00"),
    lambda d: d["radar"]["rays"][0].update(ValueArray2=[1]*250),
    lambda d: d["weather"].update(Date="2025-11-17T01"),
    lambda d: d["weather"].update(Date="2025-11-17T02:00:00"),
    lambda d: d["weather"].update(PeriodId="20251117020011_84"),
    lambda d: d.update(air_quality=[]),
    lambda d: d["air_quality"][1].update(AirSN="TEST-A"),
    lambda d: d["air_quality"][0].update(AirArray=["SO2"]*6),
])
def test_bad_contract(change):
    raw = sample_payload()
    change(raw)
    with pytest.raises(ValidationError):
        InversionRequest.model_validate(raw)


def test_missing_assets(tmp_path):
    with pytest.raises(BundleError, match="manifest"):
        OriginalRuntime(str(tmp_path))


def test_duplicate_radar_angles_are_preserved_for_0917_compatibility():
    raw = sample_payload()
    raw["radar"]["rays"][1]["HAngle"] = raw["radar"]["rays"][0]["HAngle"]
    payload = InversionRequest.model_validate(raw)
    assert len(payload.radar.rays) == payload.radar.expected_ray_count == 500
    assert payload.radar.rays[0].HAngle == payload.radar.rays[1].HAngle


def test_bad_sha_is_rejected(synthetic_bundle):
    (synthetic_bundle / "normalization.json").write_text("{}", encoding="utf-8")
    with pytest.raises(BundleError, match="SHA256"):
        OriginalRuntime(str(synthetic_bundle))


def test_original_code_compute_and_serialization(synthetic_bundle, monkeypatch):
    runtime = OriginalRuntime(str(synthetic_bundle))
    captured = {}
    original = runtime.grid.GridInverter.run_grid_inversion
    def spy(instance, radar_data, time):
        captured["instance"] = instance
        captured["result"] = original(instance, radar_data, time)
        return captured["result"]
    monkeypatch.setattr(runtime.grid.GridInverter, "run_grid_inversion", spy)
    response = runtime.compute(InversionRequest.model_validate(sample_payload()), "test", 4)
    assert response["algorithm"]["engine"] == "model-test-11-compatible"
    assert response["grid"]["valid_cells"] > 0
    assert len(response["results"]) == 500
    assert captured["instance"].station_features_A[2] == pytest.approx(.5)  # CO*10
    assert captured["instance"].station_pm25_A == 38
    assert captured["instance"].station_pm25_B == 42
    assert captured["instance"].model_pretrain is runtime.models["pretrained"]
    expected_distances = np.asarray(sample_payload()["radar"]["rays"][0]["DistanceArray"], dtype=np.float32).astype(float)
    assert np.array_equal(captured["instance"].distances, expected_distances)
    source = captured["result"]["pm25_grid"]
    for j, row in enumerate(response["results"]):
        assert len(row["AlphaArray"]) == len(row["PM25Array"]) == len(row["PM10Array"]) == 250
        for i, value in enumerate(row["PM25Array"]):
            if value is not None:
                assert value == round(float(source[i, j]), 4)
    json.dumps(response, allow_nan=False)
    assert np.isfinite(source).any()


def test_distance_policy_rejects_august_raw_axis(synthetic_bundle):
    runtime = OriginalRuntime(str(synthetic_bundle))
    raw = sample_payload()
    for ray in raw["radar"]["rays"]:
        ray["DistanceArray"] = [round(-.24 + i*.03, 2) for i in range(250)]
    from app.services.inversion import InputContractError
    with pytest.raises(InputContractError, match="距离门"):
        runtime.compute(InversionRequest.model_validate(raw), "test", 4)


def test_serialization_matches_model_test_11_nan_and_zero_policy():
    result = {key: np.ones((250, 500)) for key in ("alpha_grid", "pm25_grid", "pm10_grid")}
    for key in ("alpha_grid", "pm25_grid", "pm10_grid"):
        result[key][:, 3] = 0
    result["alpha_grid"][7, 8] = np.nan
    result.update(time=datetime(2025, 1, 1), angles=np.linspace(-90, 270, 500), distances=np.linspace(0, 7.5, 250))
    rays = serialize_grid(result, 4)
    assert rays[8]["AlphaArray"][7] is None
    assert rays[8]["PM25Array"][7] == 1
    assert rays[8]["PM10Array"][7] == 1
    for key in ("AlphaArray", "PM25Array", "PM10Array"):
        assert rays[3][key] == [0.0]*250
    assert rays[0]["DistanceArray"][0] == 0
    assert rays[-1]["HAngle"] == 270


def test_original_sources_unchanged():
    manifest = json.loads((SOURCE_DIR.parent / "source_manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["sha256"]) == 11
    for name, expected in manifest["sha256"].items():
        assert hashlib.sha256((SOURCE_DIR / name).read_bytes()).hexdigest() == expected
    source07 = (SOURCE_DIR / "RLTraining_07.py").read_text(encoding="utf-8")
    source09 = (SOURCE_DIR / "GridInversion_09.py").read_text(encoding="utf-8")
    assert "self.actor_head" in source07 and "self.actor_head" not in source09


def test_supplied_config_static_audit():
    from scripts.audit_sources import audit
    report = audit()
    missing = {entry["file"]: entry["config_symbols_missing"] for entry in report["scripts"]}
    assert all(not symbols for symbols in missing.values())
    assert "ModelTest_11.py" in missing


def test_rl_architecture_mismatch_is_not_silently_loaded(synthetic_bundle):
    import torch
    path = synthetic_bundle / "test_only.pth"
    torch.save({"actor_head.0.weight": torch.zeros((1, 1))}, path)
    manifest_path = synthetic_bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["pretrained"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(BundleError, match="07.*09"):
        OriginalRuntime(str(synthetic_bundle))


def test_templates_are_not_deployable_models():
    path = SOURCE_DIR.parents[1] / "bundle_templates" / "manifest.example.json"
    with pytest.raises(ValidationError):
        Manifest.model_validate_json(path.read_bytes())
