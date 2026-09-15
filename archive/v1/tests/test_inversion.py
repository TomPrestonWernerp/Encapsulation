import math

import pytest

from app.config import Settings, validate_startup_settings
from app.schemas import InversionRequest
from app.services.inversion import run_inversion


def sample_payload(period_id: str = "20250801000501_84") -> dict:
    distances = [round(-0.24 + i * 0.03, 2) for i in range(60)]
    rays = []
    for index, angle in enumerate([-88.0, -87.2, -86.4]):
        values = [float(1000 + index * 20 + i * 3 + (i % 7) * 8) for i in range(60)]
        rays.append({
            "LidarSN": "DONGY_322100_03_03", "PeriodId": period_id, "ScanMode": "PPI",
            "HAngle": angle, "VAngle": 90.2, "Date": "2025-08-01T00:05:01",
            "DistanceArray": distances, "ValueArray": values, "ValueArray2": None,
        })
    return {
        "radar": rays,
        "air_quality": {
            "AirSN": "330783002", "PeriodId": period_id, "Date": "2025-08-01T00",
            "AirArray": ["SO2", "NO2", "CO*10", "O3", "PM25", "PM10"],
            "ValueArray": [9, 37, 5, 11, 38, 62],
        },
        "weather": [{
            "WeatherSN": "58558", "PeriodId": period_id, "Date": "2025-08-01T00",
            "WeatherArray": ["降水量", "气压", "相对湿度", "风速", "风向角度", "温度"],
            "ValueArray": [0, 1008, 78, 1.7, 75, 13.2],
        }],
    }


def settings() -> Settings:
    return Settings("test", "x" * 32, 64, 7.5, 3, True)


def test_example_api_key_is_rejected():
    invalid = Settings("test", "replace-with-a-long-random-fixed-key", 64, 7.5, 3, True)
    with pytest.raises(RuntimeError):
        validate_startup_settings(invalid)


def test_output_contract_and_values_are_finite():
    payload = InversionRequest.model_validate(sample_payload())
    result = run_inversion(payload, "request-1", settings())
    assert result["period_id"] == "20250801000501_84"
    assert result["input_summary"]["scan_angle_field"] == "HAngle"
    assert set(result["results"]) == {"PM25", "PM10"}
    assert len(result["results"]["PM25"]) == len(payload.radar)
    for pollutant in ("PM25", "PM10"):
        for output_ray in result["results"][pollutant]:
            assert len(output_ray["DistanceArray"]) == len(output_ray["ValueArray"])
            assert output_ray["ValueArray2"] is None
            assert min(output_ray["DistanceArray"]) >= 0
            assert all(math.isfinite(v) and v >= 0 for v in output_ray["ValueArray"])


def test_can_request_single_pollutant():
    raw = sample_payload()
    raw["options"] = {"pollutants": ["PM25"], "max_range_km": 1.0, "output_precision": 2}
    result = run_inversion(InversionRequest.model_validate(raw), "request-2", settings())
    assert set(result["results"]) == {"PM25"}
    assert max(result["results"]["PM25"][0]["DistanceArray"]) <= 1.0
