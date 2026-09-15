"""English API identifiers map to the unchanged original algorithm columns."""
import pytest
from pydantic import ValidationError
from app.schemas import InversionRequest, WEATHER_TO_ORIGINAL
from app.services.inputs import InputContractError, select_inputs, input_contract
from tests.test_inversion import sample_payload
from tests.test_flexible_inputs import manifest


def test_english_and_legacy_weather_produce_identical_features():
    raw = sample_payload()
    english = select_inputs(InversionRequest.model_validate(raw), manifest())
    raw["weather"]["WeatherArray"] = [WEATHER_TO_ORIGINAL[k] for k in raw["weather"]["WeatherArray"]]
    legacy = select_inputs(InversionRequest.model_validate(raw), manifest())
    assert english == legacy
    assert english[1] == {"温度": 13.2, "相对湿度": 68, "风速": 1.7, "风向角度": 75}
    contract = input_contract(manifest())
    assert all(k.isascii() for k in contract["weather_units"])
    assert [s["role"] for s in contract["air_quality"]] == ["reference_a", "reference_b"]


@pytest.mark.parametrize("names,values", [
    (["temperature", "温度"], [13, 13]),
    (["relative_humidity", "相对湿度"], [68, 68]),
    (["pressure"], [0]),
    (["precipitation"], [-1]),
    (["relative_humidity"], [101]),
    (["wind_speed"], [-1]),
    (["wind_direction"], [361]),
    (["temperature"], [66]),
])
def test_english_ranges_and_alias_duplicates(names, values):
    raw = sample_payload()
    raw["weather"].update(WeatherArray=names, ValueArray=values)
    with pytest.raises(ValidationError):
        InversionRequest.model_validate(raw)


def test_missing_required_weather_reports_english_identifier():
    raw = sample_payload()
    raw["weather"].update(WeatherArray=["relative_humidity", "wind_speed", "wind_direction"],
                          ValueArray=[68, 1.7, 75])
    with pytest.raises(InputContractError) as caught:
        select_inputs(InversionRequest.model_validate(raw), manifest())
    assert "temperature" in caught.value.details[0]["message"]


def test_minimal_current_weather_input():
    raw = sample_payload()
    raw["weather"].update(WeatherArray=["temperature", "relative_humidity", "wind_speed", "wind_direction"],
                          ValueArray=[13.2, 68, 1.7, 75])
    assert select_inputs(InversionRequest.model_validate(raw), manifest())[2] == []
