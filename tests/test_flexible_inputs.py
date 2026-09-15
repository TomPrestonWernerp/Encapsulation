"""Contract and adapter regression tests; observations are synthetic, not field data."""
import copy
import json
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError
from app.schemas import InversionRequest
from app.services.bundle import AlgorithmConfig
from app.services.inputs import InputContractError, input_contract, select_inputs
from app.services.inversion import serialize_grid, ComputationError
from datetime import datetime
from tests.test_inversion import sample_payload, synthetic_config


def manifest():
    return SimpleNamespace(model_id="TEST-MODEL", lidar_sn="TEST-LIDAR", weather_sn="TEST-W",
                           distance_policy="require_native_grid", reviewed_by_algorithm_owner=True,
                           assumptions=[], unmapped_blocked_default_km=None,
                           config=AlgorithmConfig.model_validate(synthetic_config()))


def flexible_payload():
    raw = sample_payload()
    for r in raw["air_quality"]:
        r["AirArray"] += ["TSP", "PM1.0", "VOCs"]
        r["ValueArray"] += [88, 12, 3]
    extra_air = copy.deepcopy(raw["air_quality"][0])
    extra_air.update(AirSN="EXTRA-A", AirArray=["TSP"], ValueArray=[88])
    raw["air_quality"].insert(0, extra_air)
    extra_weather = copy.deepcopy(raw["weather"])
    extra_weather.update(WeatherSN="EXTRA-W", WeatherArray=["辐射"], ValueArray=[11])
    raw["weather"] = [extra_weather, raw["weather"]]
    return raw


def test_flexible_selection_matches_legacy():
    base = select_inputs(InversionRequest.model_validate(sample_payload()), manifest())
    raw = flexible_payload()
    for r in raw["air_quality"]:
        r["AirArray"].reverse()
        r["ValueArray"].reverse()
    current = select_inputs(InversionRequest.model_validate(raw), manifest())
    assert current[:2] == base[:2]
    assert any("TSP, PM1.0, VOCs" in w or "VOCs, PM1.0, TSP" in w for w in current[2])
    assert any("EXTRA-A" in w for w in current[2])
    assert any("EXTRA-W" in w for w in current[2])
    assert set(current[1]) == {"温度", "相对湿度", "风速", "风向角度"}


def test_variable_metrics_do_not_require_unused_rain_or_pressure():
    raw = sample_payload()
    raw["weather"]["WeatherArray"] = raw["weather"]["WeatherArray"][2:]
    raw["weather"]["ValueArray"] = raw["weather"]["ValueArray"][2:]
    selected = select_inputs(InversionRequest.model_validate(raw), manifest())
    assert selected[2] == []


def test_partial_observations_pass_envelope_but_fail_model_contract():
    raw = sample_payload()
    raw["air_quality"] = raw["air_quality"][:1]
    raw["air_quality"][0].update(AirArray=["TSP"], ValueArray=[11])
    raw["weather"].update(WeatherSN="OTHER", WeatherArray=["辐射"], ValueArray=[1])
    payload = InversionRequest.model_validate(raw)
    with pytest.raises(InputContractError) as caught:
        select_inputs(payload, manifest())
    details = caught.value.details
    assert len(details) == 3
    assert any(d["loc"] == ["air_quality", "TEST-B"] for d in details)
    assert any("PM2.5" in d["message"] for d in details)
    assert any(d["loc"] == ["weather", "TEST-W"] for d in details)


@pytest.mark.parametrize("change", [
    lambda d: d.update(weather=[]),
    lambda d: d.update(weather=[d["weather"], copy.deepcopy(d["weather"])]),
    lambda d: d["air_quality"][0].update(AirArray=["PM25", "PM2.5"], ValueArray=[1, 1]),
    lambda d: d["air_quality"][0].update(AirArray=["CO", "CO*10"], ValueArray=[1, 10]),
    lambda d: d["air_quality"][0].update(AirArray=["TSP", "TSP"], ValueArray=[1, 2]),
    lambda d: d["air_quality"][0].update(AirArray=[" "], ValueArray=[1]),
    lambda d: d["air_quality"][0].update(AirArray=[" TSP"], ValueArray=[1]),
    lambda d: d["air_quality"][0].update(AirArray=["TSP"], ValueArray=[1, 2]),
    lambda d: d["air_quality"][0].update(AirArray=["TSP"], ValueArray=[-1]),
    lambda d: d["air_quality"][0].update(AirArray=["TSP"], ValueArray=["1"]),
    lambda d: d["air_quality"][0].update(AirArray=["TSP"], ValueArray=[True]),
    lambda d: d["air_quality"][0].update(AirArray=["TSP"], ValueArray=[float("inf")]),
    lambda d: d["weather"].update(WeatherArray=["温度", "温度"], ValueArray=[1, 2]),
    lambda d: d["weather"].update(WeatherArray=["辐射"], ValueArray=[]),
    lambda d: d["weather"].update(WeatherArray=["气压"], ValueArray=[0]),
    lambda d: d["weather"].update(WeatherArray=["相对湿度"], ValueArray=[101]),
    lambda d: d["weather"].update(WeatherArray=["温度"], ValueArray=[None]),
])
def test_invalid_extensible_records(change):
    raw = sample_payload()
    change(raw)
    with pytest.raises(ValidationError):
        InversionRequest.model_validate(raw)


@pytest.mark.parametrize("field,value", [("Date", "2025-11-17T02:00:00"), ("PeriodId", "20251117020011_84")])
def test_extra_station_still_needs_matching_cycle(field, value):
    raw = flexible_payload()
    raw["weather"][0][field] = value
    with pytest.raises(ValidationError):
        InversionRequest.model_validate(raw)


def test_limits_and_declared_contract():
    contract = input_contract(manifest())
    assert contract["weather"][0]["required_metrics"] == ["temperature", "relative_humidity", "wind_speed", "wind_direction"]
    assert contract["air_quality"][0]["required_metrics"][0] == "PM2.5"
    raw = sample_payload()
    raw["air_quality"][0].update(AirArray=[f"item{i}" for i in range(257)], ValueArray=[1]*257)
    with pytest.raises(ValidationError):
        InversionRequest.model_validate(raw)


def test_generic_output_serializer_does_not_fix_future_model_dimensions():
    result = {k: np.ones((2, 3)) for k in ("alpha_grid", "pm25_grid", "pm10_grid")}
    result.update(time=datetime(2025, 1, 1), angles=[0, 1, 2], distances=[0, 1])
    rows = serialize_grid(result, np.zeros((2, 3), dtype=bool), 4)
    assert len(rows) == 3 and len(rows[0]["AlphaArray"]) == 2
    with pytest.raises(ComputationError, match="掩码"):
        serialize_grid(result, np.zeros((2, 1), dtype=bool), 4)
    result["pm25_grid"] = np.ones((3, 3))
    with pytest.raises(ComputationError, match="相同尺寸"):
        serialize_grid(result, np.zeros((2, 3), dtype=bool), 4)
