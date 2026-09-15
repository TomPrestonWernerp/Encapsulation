from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RadarRay(StrictModel):
    LidarSN: str = Field(min_length=1, max_length=128)
    PeriodId: str = Field(min_length=14, max_length=64)
    ScanMode: str = Field(min_length=1, max_length=32)
    HAngle: float
    VAngle: float
    Date: str = Field(min_length=10, max_length=64)
    DistanceArray: list[float] = Field(min_length=10, max_length=5000)
    ValueArray: list[float] = Field(min_length=10, max_length=5000)
    # Present as null in the supplied real PPI sample but absent from the Word contract.
    # It is accepted and preserved for device compatibility; inversion uses ValueArray.
    ValueArray2: list[float] | None = Field(default=None, max_length=5000)

    @model_validator(mode="after")
    def validate_arrays(self) -> "RadarRay":
        if len(self.DistanceArray) != len(self.ValueArray):
            raise ValueError("DistanceArray 与 ValueArray 长度必须相同")
        if not all(math.isfinite(x) for x in self.DistanceArray + self.ValueArray):
            raise ValueError("DistanceArray 与 ValueArray 只能包含有限数值")
        if self.ValueArray2 is not None and not all(math.isfinite(x) for x in self.ValueArray2):
            raise ValueError("ValueArray2 只能包含有限数值或 null")
        if not math.isfinite(self.HAngle) or not math.isfinite(self.VAngle):
            raise ValueError("HAngle 与 VAngle 必须是有限数值")
        return self


class AirQualityRecord(StrictModel):
    AirSN: str = Field(min_length=1, max_length=128)
    PeriodId: str = Field(min_length=14, max_length=64)
    Date: str = Field(min_length=10, max_length=64)
    AirArray: list[str] = Field(min_length=2, max_length=64)
    ValueArray: list[float] = Field(min_length=2, max_length=64)

    @model_validator(mode="after")
    def validate_arrays(self) -> "AirQualityRecord":
        if len(self.AirArray) != len(self.ValueArray):
            raise ValueError("AirArray 与 ValueArray 长度必须相同")
        if not all(math.isfinite(x) for x in self.ValueArray):
            raise ValueError("空气质量 ValueArray 只能包含有限数值")
        return self


class WeatherRecord(StrictModel):
    WeatherSN: str = Field(min_length=1, max_length=128)
    PeriodId: str = Field(min_length=14, max_length=64)
    Date: str = Field(min_length=10, max_length=64)
    WeatherArray: list[str] = Field(min_length=4, max_length=64)
    ValueArray: list[float] = Field(min_length=4, max_length=64)

    @model_validator(mode="after")
    def validate_arrays(self) -> "WeatherRecord":
        if len(self.WeatherArray) != len(self.ValueArray):
            raise ValueError("WeatherArray 与 ValueArray 长度必须相同")
        if not all(math.isfinite(x) for x in self.ValueArray):
            raise ValueError("气象 ValueArray 只能包含有限数值")
        return self


class InversionOptions(StrictModel):
    pollutants: list[Literal["PM25", "PM10"]] = Field(
        default_factory=lambda: ["PM25", "PM10"], min_length=1, max_length=2
    )
    max_range_km: float | None = Field(default=None, ge=0.3, le=15.0)
    output_precision: int | None = Field(default=None, ge=0, le=8)

    @field_validator("pollutants")
    @classmethod
    def pollutants_must_be_unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("pollutants 不能重复")
        return value


class InversionRequest(StrictModel):
    radar: list[RadarRay] = Field(min_length=1, max_length=2000)
    air_quality: AirQualityRecord | list[AirQualityRecord]
    weather: WeatherRecord | list[WeatherRecord]
    options: InversionOptions = Field(default_factory=InversionOptions)


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None
    details: object | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class InversionResponse(BaseModel):
    request_id: str
    period_id: str
    algorithm: dict
    input_summary: dict
    parameters: dict
    results: dict[str, list[dict]]
    warnings: list[str]
    processing_ms: float
