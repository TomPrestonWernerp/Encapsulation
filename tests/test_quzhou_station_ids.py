"""The platform's real Quzhou IDs select the same five trained anchors."""
from copy import deepcopy
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas import InversionRequest
from app.services.inputs import InputContractError
from app.services.quzhou import QuzhouManifest, QuzhouRuntime, select_quzhou_inputs


ROOT = Path(__file__).resolve().parents[1]
LEGACY_TO_PLATFORM = {
    "QZ_03_KANGPENG": "02260800003",
    "QZ_12_JIANCHENG": "02260800012",
    "QZ_14_HUAYOU": "02260800014",
    "QZ_16_MANAGEMENT": "02260800016",
    "QZ_20_FOREST_PARK": "02260800020",
}


@pytest.fixture(scope="module")
def manifest():
    return QuzhouManifest.model_validate_json(
        (ROOT / "model_bundles/quzhou/manifest.json").read_bytes()
    )


@pytest.fixture(scope="module")
def legacy_request():
    return json.loads((ROOT / "tmp/quzhou-reference-request.json").read_text(encoding="utf-8"))


def platform_request(legacy_request):
    request = deepcopy(legacy_request)
    for record in request["air_quality"]:
        record["AirSN"] = LEGACY_TO_PLATFORM[record["AirSN"]]
    for record in request["weather"]:
        record["WeatherSN"] = "02260800014"
    return request


def test_real_equipment_ids_are_the_public_contract(manifest):
    assert {station["air_sn"] for station in manifest.config["STATIONS"].values()} == set(LEGACY_TO_PLATFORM.values())
    assert manifest.weather_sn == "02260800014"
    assert {station["legacy_air_sn"]: station["air_sn"] for station in manifest.config["STATIONS"].values()} == LEGACY_TO_PLATFORM


def test_real_ids_and_old_aliases_select_identical_model_inputs(manifest, legacy_request):
    old = InversionRequest.model_validate(legacy_request)
    actual = InversionRequest.model_validate(platform_request(legacy_request))
    old_air, old_weather, _, _ = select_quzhou_inputs(old, manifest)
    actual_air, actual_weather, warnings, matched_records = select_quzhou_inputs(actual, manifest)
    assert old_air == actual_air
    assert old_weather == actual_weather
    assert not warnings
    assert set(matched_records) == set(LEGACY_TO_PLATFORM.values())


def test_other_equipment_is_optional_and_does_not_change_model_inputs(manifest, legacy_request):
    actual = platform_request(legacy_request)
    extra = deepcopy(actual["air_quality"][0])
    extra["AirSN"] = "02260800018"
    actual["air_quality"].append(extra)
    selected, _, warnings, _ = select_quzhou_inputs(InversionRequest.model_validate(actual), manifest)
    assert set(selected) == set(LEGACY_TO_PLATFORM.values())
    assert any("02260800018 未参与当前模型计算" in warning for warning in warnings)


def test_real_and_legacy_id_for_one_station_cannot_be_submitted_together(manifest, legacy_request):
    actual = platform_request(legacy_request)
    duplicate = deepcopy(actual["air_quality"][0])
    duplicate["AirSN"] = "QZ_14_HUAYOU"
    actual["air_quality"].append(duplicate)
    with pytest.raises(InputContractError, match="同一衢州模型站点") as error:
        select_quzhou_inputs(InversionRequest.model_validate(actual), manifest)
    assert error.value.details[0]["type"] == "duplicate_model_station"


def test_real_ids_do_not_hide_missing_model_metrics(manifest, legacy_request):
    actual = platform_request(legacy_request)
    station = next(record for record in actual["air_quality"] if record["AirSN"] == "02260800003")
    pairs = [(name, value) for name, value in zip(station["AirArray"], station["ValueArray"])
             if name not in {"VOCs", "PM1_0", "TSP"}]
    station["AirArray"] = [name for name, _ in pairs]
    station["ValueArray"] = [value for _, value in pairs]
    with pytest.raises(InputContractError) as error:
        select_quzhou_inputs(InversionRequest.model_validate(actual), manifest)
    details = error.value.details
    assert any(item["loc"] == ["air_quality", "02260800003", "AirArray"] and
               "VOCs" in item["message"] and "PM1_0" not in item["message"] and
               "TSP" not in item["message"] for item in details)
    assert not any(item["loc"] == ["air_quality", "02260800003"] for item in details)


def test_weather_real_id_and_alias_cannot_be_submitted_together(manifest, legacy_request):
    actual = platform_request(legacy_request)
    duplicate = deepcopy(actual["weather"][0])
    duplicate["WeatherSN"] = "QZ_14_HUAYOU_WEATHER"
    actual["weather"].append(duplicate)
    with pytest.raises(InputContractError, match="同一衢州气象站") as error:
        select_quzhou_inputs(InversionRequest.model_validate(actual), manifest)
    assert error.value.details[0]["type"] == "duplicate_model_station"


@pytest.mark.parametrize("spelling", ["VOCs", "vocs", "VOCS"])
def test_vocs_spellings_select_the_same_feature(manifest, legacy_request, spelling):
    actual = platform_request(legacy_request)
    record = next(item for item in actual["air_quality"] if item["AirSN"] == "02260800003")
    record["AirArray"] = [spelling if name == "VOCs" else name for name in record["AirArray"]]
    selected, _, _, _ = select_quzhou_inputs(InversionRequest.model_validate(actual), manifest)
    assert selected["02260800003"]["VOCs"] == dict(zip(record["AirArray"], record["ValueArray"]))[spelling]


def test_vocs_aliases_cannot_be_submitted_twice(legacy_request):
    actual = platform_request(legacy_request)
    record = next(item for item in actual["air_quality"] if item["AirSN"] == "02260800003")
    record["AirArray"].append("VOCS")
    record["ValueArray"].append(1.0)
    with pytest.raises(ValueError, match="别名"):
        InversionRequest.model_validate(actual)


def actual_factor_request(legacy_request):
    request = platform_request(legacy_request)
    air_aliases = {"SO2": "so2", "NO2": "no2", "VOCs": "vocs",
                   "PM2.5": "pm2.5", "PM10": "pm10"}
    for record in request["air_quality"]:
        pairs = [(air_aliases.get(name, name), value)
                 for name, value in zip(record["AirArray"], record["ValueArray"])
                 if name not in {"PM1_0", "TSP"}]
        record["AirArray"] = [name for name, _ in pairs]
        record["ValueArray"] = [value for _, value in pairs]
    weather = request["weather"][0]
    weather_pairs = [("humidity" if name == "relative_humidity" else name, value)
                     for name, value in zip(weather["WeatherArray"], weather["ValueArray"])
                     if name in {"temperature", "relative_humidity"}]
    weather["WeatherArray"] = [name for name, _ in weather_pairs]
    weather["ValueArray"] = [value for _, value in weather_pairs]
    # 16号站的气压/风场不能暗中替换原算法指定的14号站来源。
    other_weather = deepcopy(weather)
    other_weather["WeatherSN"] = "02260800016"
    other_weather["WeatherArray"] = ["pressure", "wind_speed", "wind_direction"]
    other_weather["ValueArray"] = [100.0, 1.7, 75.0]
    request["weather"].append(other_weather)
    return request


def test_actual_factor_lists_use_source_defaults_and_ignore_16_weather(manifest, legacy_request):
    actual = InversionRequest.model_validate(actual_factor_request(legacy_request))
    selected_air, selected_weather, warnings, _ = select_quzhou_inputs(actual, manifest)
    assert all("PM1_0" not in values and "TSP" not in values for values in selected_air.values())
    assert set(selected_weather) == {"温度", "湿度"}
    assert sum("原特征构建器使用 0" in warning for warning in warnings) == 10
    assert sum("原特征构建器使用默认值" in warning for warning in warnings) == 3
    assert any("02260800016 未参与" in warning for warning in warnings)


def test_actual_factor_lists_calculate_without_422(legacy_request):
    runtime = QuzhouRuntime(str(ROOT / "model_bundles/quzhou"))
    result = runtime.compute(InversionRequest.model_validate(actual_factor_request(legacy_request)), "actual-factors", 4)
    assert len(result["results"]) == 500
    assert any("原特征构建器使用默认值" in warning for warning in result["warnings"])


def test_real_id_request_matches_legacy_reference_model_output(legacy_request):
    runtime = QuzhouRuntime(str(ROOT / "model_bundles/quzhou"))
    legacy = runtime.compute(InversionRequest.model_validate(legacy_request), "legacy-test", 4)
    actual = runtime.compute(InversionRequest.model_validate(platform_request(legacy_request)), "platform-test", 4)
    assert actual["results"] == legacy["results"]
    assert actual["grid"] == legacy["grid"]


def test_authenticated_http_api_accepts_real_equipment_ids(legacy_request):
    key = "quzhou-id-regression-test-key"
    settings = Settings("test", key, 64, 7.5, 4, False, str(ROOT / "model_bundles/quzhou"))
    with TestClient(create_app(settings)) as client:
        headers = {"X-API-Key": key}
        status = client.get("/api/v2/model/status", headers=headers)
        assert status.status_code == 200
        contract = status.json()["input_contract"]
        assert {entry["AirSN"] for entry in contract["air_quality"]} == set(LEGACY_TO_PLATFORM.values())
        assert contract["weather"][0]["WeatherSN"] == "02260800014"
        response = client.post("/api/v2/inversions", headers=headers, json=platform_request(legacy_request))
        assert response.status_code == 200, response.text[:1000]
        assert len(response.json()["results"]) == 500
        actual = client.post("/api/v2/inversions", headers=headers,
                             json=actual_factor_request(legacy_request))
        assert actual.status_code == 200, actual.text[:1000]
        assert len(actual.json()["results"]) == 500
