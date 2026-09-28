"""Version 2: complete PPI cycle and extensible station observations (UTC+8)."""
from __future__ import annotations
from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LOCAL_TZ = timezone(timedelta(hours=8))
Finite = Annotated[float, Field(allow_inf_nan=False)]
Nonnegative = Annotated[float, Field(ge=0, allow_inf_nan=False)]
MetricNumber = Annotated[float, Field(strict=True, allow_inf_nan=False)]
MetricName = Annotated[str, Field(min_length=1, max_length=128)]

# Public identifiers are English; Chinese names are legacy aliases only.
WEATHER_TO_ORIGINAL = {
    "precipitation": "降水量", "pressure": "气压",
    "relative_humidity": "相对湿度", "wind_speed": "风速",
    "wind_direction": "风向角度", "temperature": "温度",
}
WEATHER_ALIASES = {original: public for public, original in WEATHER_TO_ORIGINAL.items()}
WEATHER_ALIASES["humidity"] = "relative_humidity"


def weather_name(name: str) -> str:
    return WEATHER_ALIASES.get(name, name)


def air_name(name: str) -> str:
    aliases = {"PM25": "PM2.5", "pm2.5": "PM2.5", "pm25": "PM2.5",
               "pm10": "PM10", "so2": "SO2", "no2": "NO2", "vocs": "VOCs", "VOCS": "VOCs",
               "CO*10": "CO", "CO×10": "CO"}
    return aliases.get(name, name)


def metric_names(names, values, canonical=lambda name: name):
    if len(names) != len(values):
        raise ValueError("指标名称数组与 ValueArray 长度必须一致")
    if any(name != name.strip() or not name.strip() for name in names):
        raise ValueError("指标名称不得为空或带首尾空白")
    if len({canonical(name) for name in names}) != len(names):
        raise ValueError("指标名称不得重复，同一指标的别名也不可同时出现")


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TimedRecord(StrictModel):
    PeriodId: str = Field(pattern=r"^\d{14}_[A-Za-z0-9_-]+$", max_length=64)
    Date: datetime

    @field_validator("Date", mode="before")
    @classmethod
    def parse_timestamp(cls, value):
        if isinstance(value, str):
            if "/" in value:
                value = datetime.strptime(value, "%Y/%m/%d %H:%M:%S")
            elif len(value) < 16:
                raise ValueError("Date 至少精确到分钟，不接收仅小时或日期")
        elif not isinstance(value, datetime):
            raise ValueError("Date 必须为日期时间字符串")
        return value

    @field_validator("Date")
    @classmethod
    def local_time(cls, value):
        if value.tzinfo is not None:
            value = value.astimezone(LOCAL_TZ).replace(tzinfo=None)
        return value


class RadarRay(TimedRecord):
    LidarSN: str = Field(min_length=1, max_length=128)
    ScanMode: Literal["PPI"]
    HAngle: Annotated[float, Field(ge=-90, le=270)]
    VAngle: Finite
    DistanceArray: list[Finite] = Field(min_length=250, max_length=5000)
    ValueArray: list[Nonnegative] = Field(min_length=250, max_length=5000)
    # Original algorithm only defines one raw channel; do not silently discard a second.
    ValueArray2: None = None

    @model_validator(mode="after")
    def arrays(self):
        if len(self.DistanceArray) != len(self.ValueArray):
            raise ValueError("DistanceArray 与 ValueArray 长度必须一致")
        if any(a >= b for a, b in zip(self.DistanceArray, self.DistanceArray[1:])):
            raise ValueError("距离必须严格递增，单位 km")
        if max(self.ValueArray) >= 20_000_000:
            raise ValueError("信号达到原算法 50ns 死时间公式奇点，拒绝计算")
        return self


class RadarCycle(StrictModel):
    complete: Literal[True] = Field(description="调用方确认周期消息已收齐；服务不缓存拼包")
    expected_ray_count: int = Field(ge=400, le=2000)
    rays: list[RadarRay] = Field(min_length=400, max_length=2000)

    @field_validator("complete", mode="before")
    @classmethod
    def explicit_complete(cls, value):
        if value is not True:
            raise ValueError("complete 必须显式为 JSON 布尔值 true")
        return value

    @model_validator(mode="after")
    def full_cycle(self):
        if self.expected_ray_count != len(self.rays):
            raise ValueError("实际射线数量与 expected_ray_count 不一致")
        first = self.rays[0]
        if len({(r.LidarSN, r.PeriodId) for r in self.rays}) != 1:
            raise ValueError("一次请求只能包含同一设备的同一 PeriodId")
        # The delivered 0917 ModelTest_11 loader preserves every raw record.
        # Some supplied cycles contain repeated HAngle values, so rejecting or
        # silently deduplicating them would make the HTTP path differ from the
        # algorithm owner's executable entry point.
        if any(r.DistanceArray != first.DistanceArray for r in self.rays):
            raise ValueError("同周期所有射线的距离数组必须相同")
        if max(r.VAngle for r in self.rays) - min(r.VAngle for r in self.rays) > 1.0:
            raise ValueError("仅支持固定俯仰角 PPI")
        angles = sorted(set(r.HAngle for r in self.rays))
        if angles[0] > -85 or angles[-1] < 265 or max(b-a for a,b in zip(angles, angles[1:])) > 3:
            raise ValueError("扫描覆盖不足：需覆盖 -90..270 度，端部容差 5 度，内部缺口不超过 3 度")
        start = datetime.strptime(first.PeriodId[:14], "%Y%m%d%H%M%S")
        if any(not -60 <= (r.Date-start).total_seconds() <= 1800 for r in self.rays):
            raise ValueError("雷达 Date 不在 PeriodId 起始时间前 60 秒至后 30 分钟内")
        return self


class AirQualityRecord(TimedRecord):
    AirSN: str = Field(min_length=1, max_length=128)
    AirArray: list[MetricName] = Field(min_length=1, max_length=256,
        description="可变监测指标名称，参考项非白名单；必需指标由部署模型确定")
    ValueArray: list[MetricNumber] = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def names(self):
        metric_names(self.AirArray, self.ValueArray, air_name)
        names = [air_name(n) for n in self.AirArray]
        values = dict(zip(names, self.ValueArray))
        if any(value < 0 for value in self.ValueArray):
            raise ValueError("空气质量指标必须为非负数")
        if {"PM2.5", "PM10"} <= values.keys() and values["PM2.5"] > values["PM10"]:
            raise ValueError("PM2.5 不可大于 PM10")
        return self


class WeatherRecord(TimedRecord):
    WeatherSN: str = Field(min_length=1, max_length=128)
    WeatherArray: list[MetricName] = Field(min_length=1, max_length=256,
        description="English metric identifiers include temperature, relative_humidity, wind_speed, wind_direction, precipitation and pressure. Required metrics are selected by the deployed model contract for LidarSN; legacy Chinese aliases remain accepted.")
    ValueArray: list[MetricNumber] = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def names(self):
        metric_names(self.WeatherArray, self.ValueArray, weather_name)
        d = {weather_name(k): v for k, v in zip(self.WeatherArray, self.ValueArray)}
        bounds = {"relative_humidity": (0, 100), "wind_direction": (0, 360), "wind_speed": (0, float("inf")),
                  "precipitation": (0, float("inf")), "pressure": (0, 1200), "temperature": (-90, 65)}
        if any(not low <= d[name] <= high for name, (low, high) in bounds.items() if name in d) or d.get("pressure", 1) <= 0:
            raise ValueError("气象值超出允许范围，请核对单位")
        return self


class InversionRequest(StrictModel):
    radar: RadarCycle
    air_quality: list[AirQualityRecord] = Field(min_length=1, max_length=256)
    weather: Annotated[list[WeatherRecord], Field(min_length=1, max_length=256)] | WeatherRecord = Field(
        description="推荐站点数组；兼容旧版单气象站对象。模型必需站点由部署配置确定。")

    @property
    def weather_records(self) -> list[WeatherRecord]:
        return self.weather if isinstance(self.weather, list) else [self.weather]

    @model_validator(mode="after")
    def match(self):
        period = self.radar.rays[0].PeriodId
        start = datetime.strptime(period[:14], "%Y%m%d%H%M%S")
        if len({a.AirSN for a in self.air_quality}) != len(self.air_quality):
            raise ValueError("AirSN 不得重复")
        if len({w.WeatherSN for w in self.weather_records}) != len(self.weather_records):
            raise ValueError("WeatherSN 不得重复")
        for record in [*self.air_quality, *self.weather_records]:
            if record.PeriodId != period:
                raise ValueError("三部分数据必须使用同一 PeriodId")
            if record.Date.replace(second=0, microsecond=0) != start.replace(second=0):
                raise ValueError("站点与气象 Date 必须匹配 PeriodId 起始时间所在分钟，不自动小时平均")
        return self


class OutputRay(StrictModel):
    Date: str
    HAngle: Finite
    DistanceArray: list[Finite]
    AlphaArray: list[Finite | None]
    PM25Array: list[Finite | None]
    PM10Array: list[Finite | None]


class InversionResponse(StrictModel):
    request_id: str
    period_id: str
    lidar_sn: str
    algorithm: dict
    grid: dict
    results: list[OutputRay]
    warnings: list[str]
    processing_ms: float
