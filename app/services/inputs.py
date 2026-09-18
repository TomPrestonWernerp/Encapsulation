"""Select the current engine's inputs without constraining the public station envelope.

New network architectures need their own validated adapter and weights. Do not change
these requirements to make an incompatible model appear supported.
"""
from app.schemas import InversionRequest, air_name, weather_name, WEATHER_TO_ORIGINAL

AIR_REQUIRED = ("PM2.5", "PM10", "CO", "NO2", "O3", "SO2")
WEATHER_REQUIRED = ("temperature", "relative_humidity", "wind_speed", "wind_direction")


class InputContractError(ValueError):
    def __init__(self, message, details=None):
        super().__init__(message)
        self.details = details


def input_contract(manifest):
    return {
        "engine": "model-test-11-compatible", "lidar_sn": manifest.lidar_sn,
        "model_id": manifest.model_id,
        "distance_policy": manifest.distance_policy,
        "reviewed_by_algorithm_owner": manifest.reviewed_by_algorithm_owner,
        "assumptions": manifest.assumptions,
        "unmapped_blocked_default_km": manifest.unmapped_blocked_default_km,
        "air_quality": [{"AirSN": manifest.config.STATIONS[name].air_sn,
                         "role": role, "required_metrics": list(AIR_REQUIRED)}
                        for name, role in (("东阳环保大楼", "reference_a"), ("广厦学院", "reference_b"))],
        "weather": [{"WeatherSN": manifest.weather_sn, "required_metrics": list(WEATHER_REQUIRED)}],
        "air_units": {key: "mg/m^3" if key == "CO" else "ug/m^3" for key in AIR_REQUIRED},
        "weather_units": dict(zip(WEATHER_REQUIRED, ("degC", "%", "m/s", "degree"))),
        "aliases": {"PM25": "PM2.5", "CO*10": "CO / 10", "CO×10": "CO / 10"},
        "extra_input_policy": "ignore_with_warning",
        "missing_input_policy": "reject_422",
        "grid": {"angle_count": 500, "distance_count": 250},
    }


def select_inputs(payload: InversionRequest, manifest):
    """Return normalized selected air/weather values plus explicit unused-input warnings."""
    if payload.radar.rays[0].LidarSN != manifest.lidar_sn:
        raise InputContractError("LidarSN 不匹配已部署模型；不能把一个设备标定直接用于其他设备")
    air = {r.AirSN: r for r in payload.air_quality}
    weather = {r.WeatherSN: r for r in payload.weather_records}
    expected_air = {s.air_sn for s in manifest.config.STATIONS.values()}
    details, warnings, selected = [], [], {}

    def missing(loc, names):
        details.append({"loc": loc, "message": "缺少当前模型必需输入: " + ", ".join(names),
                        "type": "missing_model_input"})

    for sn in sorted(expected_air):
        if sn not in air:
            missing(["air_quality", sn], ["站点记录"])
            continue
        record = air[sn]
        values = {air_name(k): v / 10.0 if k in ("CO*10", "CO×10") else v
                  for k, v in zip(record.AirArray, record.ValueArray)}
        absent = sorted(set(AIR_REQUIRED) - values.keys())
        if absent:
            missing(["air_quality", sn, "AirArray"], absent)
        selected[sn] = {k: values[k] for k in AIR_REQUIRED if k in values}
        extra = [k for k in record.AirArray if air_name(k) not in AIR_REQUIRED]
        if extra:
            warnings.append(f"空气质量站 {sn} 的指标未参与当前模型计算: {', '.join(extra)}")

    sn = manifest.weather_sn
    selected_weather = {}
    if sn not in weather:
        missing(["weather", sn], ["站点记录"])
    else:
        record = weather[sn]
        values = {weather_name(k): v for k, v in zip(record.WeatherArray, record.ValueArray)}
        absent = sorted(set(WEATHER_REQUIRED) - values.keys())
        if absent:
            missing(["weather", sn, "WeatherArray"], absent)
        # The original feature builder still reads Chinese columns; keep it unmodified.
        selected_weather = {WEATHER_TO_ORIGINAL[k]: values[k] for k in WEATHER_REQUIRED if k in values}
        extra = [weather_name(k) for k in record.WeatherArray if weather_name(k) not in WEATHER_REQUIRED]
        if extra:
            warnings.append(f"气象站 {sn} 的指标未参与当前模型计算: {', '.join(extra)}")

    for sn in sorted(air.keys() - expected_air):
        warnings.append(f"空气质量站 {sn} 未参与当前模型计算（该站全部指标未使用）")
    for sn in sorted(weather.keys() - {manifest.weather_sn}):
        warnings.append(f"气象站 {sn} 未参与当前模型计算（该站全部指标未使用）")
    if details:
        raise InputContractError("缺少当前模型必需站点或监测指标，请查看 details；不自动补零或替换站点", details)
    return selected, selected_weather, warnings
