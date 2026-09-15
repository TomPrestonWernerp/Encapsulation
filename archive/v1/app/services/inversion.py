from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from app.config import Settings
from app.schemas import AirQualityRecord, InversionRequest, RadarRay, WeatherRecord


class InputContractError(ValueError):
    """Raised when individually valid records violate the cross-input contract."""


@dataclass(frozen=True)
class PhysicalParameters:
    aerosol_type: str
    lidar_ratio_s: float
    k_pm25: float
    k_pm10: float
    pm25_reference: float
    pm10_reference: float
    relative_humidity: float
    temperature: float
    wind_speed: float
    wind_direction: float


AIR_ALIASES = {
    "PM25": {"PM25", "PM2.5", "PM2_5", "PM₂.₅"},
    "PM10": {"PM10", "PM₁₀"},
    "CO": {"CO"},
    "CO*10": {"CO*10"},
    "NO2": {"NO2", "NO₂"},
    "O3": {"O3", "O₃", "臭氧"},
    "SO2": {"SO2", "SO₂"},
}

WEATHER_ALIASES = {
    "temperature": {"温度", "TEMPERATURE", "TEMP"},
    "rh": {"相对湿度", "RH", "RELATIVEHUMIDITY"},
    "wind_speed": {"风速", "WINDSPEED", "WS"},
    "wind_direction": {"风向角度", "风向", "WINDDIRECTION", "WD"},
    "pressure": {"气压", "PRESSURE"},
    "precipitation": {"降水量", "PRECIPITATION"},
}


def _normalize_name(value: str) -> str:
    return value.strip().upper().replace(" ", "")


def _as_list(value):
    return value if isinstance(value, list) else [value]


def _lookup(mapping: dict[str, float], aliases: Iterable[str], label: str) -> float:
    for alias in aliases:
        key = _normalize_name(alias)
        if key in mapping:
            return float(mapping[key])
    raise InputContractError(f"输入数据缺少必需字段: {label}")


def _mean(values: list[float], label: str) -> float:
    if not values:
        raise InputContractError(f"没有可用于计算的 {label} 数据")
    result = float(np.mean(values))
    if not math.isfinite(result):
        raise InputContractError(f"{label} 聚合结果不是有限数值")
    return result


def aggregate_air(records: list[AirQualityRecord]) -> dict[str, float]:
    collected: dict[str, list[float]] = {"PM25": [], "PM10": []}
    for record in records:
        row = {_normalize_name(k): float(v) for k, v in zip(record.AirArray, record.ValueArray)}
        collected["PM25"].append(_lookup(row, AIR_ALIASES["PM25"], "PM25"))
        collected["PM10"].append(_lookup(row, AIR_ALIASES["PM10"], "PM10"))
    pm25 = _mean(collected["PM25"], "PM25")
    pm10 = _mean(collected["PM10"], "PM10")
    if pm25 < 0 or pm10 <= 0:
        raise InputContractError("PM25 必须大于等于 0，PM10 必须大于 0")
    if pm25 > pm10 * 1.2:
        raise InputContractError("PM25 显著大于 PM10，请检查空气质量输入单位或字段映射")
    return {"PM25": pm25, "PM10": pm10}


def aggregate_weather(records: list[WeatherRecord]) -> dict[str, float]:
    collected: dict[str, list[float]] = {
        "temperature": [], "rh": [], "wind_speed": [], "wind_direction": []
    }
    for record in records:
        row = {_normalize_name(k): float(v) for k, v in zip(record.WeatherArray, record.ValueArray)}
        for key in collected:
            collected[key].append(_lookup(row, WEATHER_ALIASES[key], key))

    temperature = _mean(collected["temperature"], "temperature")
    rh = _mean(collected["rh"], "relative humidity")
    wind_speed = _mean(collected["wind_speed"], "wind speed")
    # Circular average prevents 359° and 1° from averaging to 180°.
    radians = np.deg2rad(collected["wind_direction"])
    wind_direction = float(np.rad2deg(np.arctan2(np.mean(np.sin(radians)), np.mean(np.cos(radians)))) % 360)
    if not 0 <= rh <= 100:
        raise InputContractError("相对湿度必须在 0 到 100 之间")
    if wind_speed < 0:
        raise InputContractError("风速不能为负数")
    return {
        "temperature": temperature,
        "rh": rh,
        "wind_speed": wind_speed,
        "wind_direction": wind_direction,
    }


def derive_parameters(air: dict[str, float], weather: dict[str, float]) -> PhysicalParameters:
    pm25 = max(air["PM25"], 0.1)
    pm10 = max(air["PM10"], 0.1)
    rh = weather["rh"]
    ratio = pm25 / pm10

    if ratio < 0.4 and pm10 > 100:
        aerosol_type, s_min, s_max = "沙尘", 35.0, 55.0
    elif ratio > 0.85 and pm25 > 100:
        aerosol_type, s_min, s_max = "黑碳主导", 45.0, 70.0
    elif rh > 75 and ratio > 0.5:
        aerosol_type, s_min, s_max = "硫酸盐", 35.0, 50.0
    else:
        aerosol_type, s_min, s_max = "混合型", 40.0, 60.0

    if rh > 50:
        f_rh = min((1.0 - min(rh / 100.0, 0.90)) ** -0.25, 1.8)
        s_min *= f_rh
        s_max *= f_rh
    s_min = max(35.0, min(s_min, 45.0))
    s_max = max(50.0, min(s_max, 70.0))
    lidar_ratio_s = (s_min + s_max) / 2.0

    if pm25 < 20:
        k_center, k_range = 3.0, 1.5
    elif pm25 < 40:
        k_center, k_range = 3.0, 2.0
    elif pm25 < 70:
        k_center, k_range = 2.8, 1.5
    elif pm25 < 100:
        k_center, k_range = 2.5, 1.0
    else:
        k_center, k_range = 2.2, 0.8

    k_max_boost = 0.0
    if rh > 70:
        k_center *= min(1.0 + (rh - 70.0) / 30.0, 1.3)
        k_max_boost = 0.5 * (rh - 70.0) / 30.0
    elif rh < 40:
        k_center *= max(0.8, 1.0 - (40.0 - rh) / 40.0 * 0.2)

    # The missing original config.py is reconstructed from ranges used by the
    # supplied algorithm: PM2.5 k is constrained to [1, 5] m²/g.
    k_min = max(1.0, k_center - k_range)
    k_max = min(5.0, k_center + k_range + k_max_boost)
    k_pm25 = (k_min + k_max) / 2.0
    # Station anchoring: select k10 so the shared extinction boundary agrees
    # with both observed PM values, then enforce the supplied 0.85 constraint.
    k_pm10 = float(np.clip(k_pm25 * ratio, 0.3, k_pm25 * 0.85))

    return PhysicalParameters(
        aerosol_type=aerosol_type,
        lidar_ratio_s=float(lidar_ratio_s),
        k_pm25=float(k_pm25),
        k_pm10=k_pm10,
        pm25_reference=float(pm25),
        pm10_reference=float(pm10),
        relative_humidity=float(rh),
        temperature=float(weather["temperature"]),
        wind_speed=float(weather["wind_speed"]),
        wind_direction=float(weather["wind_direction"]),
    )


class FernaldInversionEngine:
    alpha_mol_km = 3.6e-4
    molecular_lidar_ratio = 8.0 * math.pi / 3.0
    beta_mol = alpha_mol_km / molecular_lidar_ratio

    @staticmethod
    def correct_signal(signal: np.ndarray, distances: np.ndarray) -> tuple[np.ndarray, float]:
        corrected = np.maximum(signal.astype(np.float64), 0.0)
        dead_time = 50e-9
        denominator = np.maximum(1.0 - corrected * dead_time, 0.1)
        corrected = np.minimum(corrected / denominator, 0.9 / dead_time)

        afterpulse = corrected.mean() * 0.001 * np.exp(-np.maximum(distances, 0.0) / 0.15)
        corrected = np.maximum(corrected - afterpulse, 0.0)

        far = corrected[distances >= 4.0]
        if not np.any(far > 0):
            far = corrected[max(0, int(len(corrected) * 0.8)):]
        positive_far = far[far > 0]
        background = float(np.percentile(positive_far, 4)) if positive_far.size else 0.0
        corrected = np.maximum(corrected - background, 0.0)

        corrected /= 0.1  # Detector quantum efficiency from supplied implementation.
        r_m = np.maximum(distances, 0.0) * 1000.0
        overlap = np.maximum(1.0 - np.exp(-((r_m / 600.0) ** 2)), 0.01)
        corrected = corrected / overlap
        corrected *= np.maximum(distances, 0.0) ** 2
        nonzero_ratio = float(np.count_nonzero(corrected > 0) / max(len(corrected), 1))
        return corrected, nonzero_ratio

    @staticmethod
    def preprocess(signal: np.ndarray) -> np.ndarray:
        clean = np.maximum(np.nan_to_num(signal, nan=1e-10), 1e-10)
        valid = clean[clean > 1e-8]
        median = float(np.median(valid)) if valid.size > 10 else float(np.median(clean))
        upper = max(median * 15.0, 1e-5) if median > 1e-8 else 1e-2
        return np.clip(clean, 1e-10, upper)

    def find_reference_point(self, signal: np.ndarray) -> int:
        clean = self.preprocess(signal)
        n = len(clean)
        start, end = int(n * 0.75), int(n * 0.95)
        if end - start < 10:
            start, end = int(n * 0.70), max(int(n * 0.70) + 1, n - 5)
        best_idx, best_cv = min(start, n - 1), math.inf
        for idx in range(start, min(end, n)):
            window = clean[max(0, idx - 8):min(n, idx + 9)]
            valid = window[window > 1e-5]
            if valid.size < 3:
                continue
            cv = float(np.std(valid) / np.mean(valid))
            if cv < best_cv:
                best_idx, best_cv = idx, cv
        return best_idx

    def invert(
        self,
        corrected_signal: np.ndarray,
        distances: np.ndarray,
        lidar_ratio_s: float,
        k_pm25: float,
        reference_pm25: float,
    ) -> tuple[np.ndarray, int]:
        clean = self.preprocess(corrected_signal)
        ref_idx = self.find_reference_point(clean)
        alpha_aer = float(np.clip(reference_pm25 * k_pm25 / 1000.0, 0.01, 0.35))
        alpha_ref = alpha_aer + self.alpha_mol_km
        beta_ref = alpha_aer / lidar_ratio_s + self.beta_mol

        alpha = np.zeros_like(clean)
        beta = np.zeros_like(clean)
        alpha[ref_idx], beta[ref_idx] = alpha_ref, beta_ref
        x_ref = max(float(clean[ref_idx]), 1e-10)

        for i in range(ref_idx - 1, -1, -1):
            dr = float(distances[ref_idx] - distances[i])
            exponent = float(np.clip(2.0 * (lidar_ratio_s - self.molecular_lidar_ratio) * self.beta_mol * dr, -30, 30))
            g = (clean[i] / x_ref) * math.exp(exponent)
            denominator = 1.0 / beta_ref + 2.0 * lidar_ratio_s * dr
            beta[i] = np.clip(g / denominator, self.beta_mol, beta_ref * 2.0) if denominator > 1e-10 else beta[i + 1]
            alpha[i] = np.clip(lidar_ratio_s * max(0.0, beta[i] - self.beta_mol) + self.alpha_mol_km, self.alpha_mol_km, 1.0)

        for i in range(ref_idx + 1, len(clean)):
            dr = float(distances[i] - distances[ref_idx])
            exponent = float(np.clip(2.0 * (lidar_ratio_s - self.molecular_lidar_ratio) * self.beta_mol * dr, -30, 30))
            g = (clean[i] / x_ref) * math.exp(exponent)
            denominator = 1.0 / beta_ref + 2.0 * lidar_ratio_s * dr
            beta[i] = np.clip(g / denominator, self.beta_mol, beta_ref) if denominator > 1e-10 else beta[i - 1]
            alpha[i] = np.clip(lidar_ratio_s * max(0.0, beta[i] - self.beta_mol) + self.alpha_mol_km, self.alpha_mol_km, 1.0)

        if len(alpha) >= 3:
            smoothed = alpha.copy()
            smoothed[1:-1] = 0.1065 * alpha[:-2] + 0.7870 * alpha[1:-1] + 0.1065 * alpha[2:]
            alpha = smoothed
        alpha[ref_idx] = alpha_ref
        return alpha, ref_idx


def _scan_angle_field(rays: list[RadarRay]) -> str:
    h = np.asarray([r.HAngle for r in rays], dtype=float)
    v = np.asarray([r.VAngle for r in rays], dtype=float)
    h_score = (len(np.unique(np.round(h, 5))), float(np.ptp(h)))
    v_score = (len(np.unique(np.round(v, 5))), float(np.ptp(v)))
    return "HAngle" if h_score >= v_score else "VAngle"


def validate_periods(request: InversionRequest) -> str:
    radar_periods = {ray.PeriodId for ray in request.radar}
    if len(radar_periods) != 1:
        raise InputContractError("一个请求内的所有雷达记录必须具有相同 PeriodId")
    period_id = next(iter(radar_periods))
    air_records = _as_list(request.air_quality)
    weather_records = _as_list(request.weather)
    mismatched = [r.PeriodId for r in [*air_records, *weather_records] if r.PeriodId != period_id]
    if mismatched:
        raise InputContractError("雷达、空气质量和气象数据的 PeriodId 必须完全一致")
    return period_id


def _prepare_ray(ray: RadarRay, max_range_km: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    distances = np.asarray(ray.DistanceArray, dtype=np.float64)
    signal = np.asarray(ray.ValueArray, dtype=np.float64)
    mask = (distances >= 0.0) & (distances <= max_range_km)
    if np.count_nonzero(mask) < 10:
        raise InputContractError(f"雷达记录 {ray.Date} 在 0~{max_range_km} km 内少于 10 个距离门")
    original_indices = np.flatnonzero(mask)
    order = np.argsort(distances[mask], kind="stable")
    return distances[mask][order], signal[mask][order], original_indices[order]


def run_inversion(request: InversionRequest, request_id: str, settings: Settings) -> dict:
    started = time.perf_counter()
    period_id = validate_periods(request)
    air_records = _as_list(request.air_quality)
    weather_records = _as_list(request.weather)
    air = aggregate_air(air_records)
    weather = aggregate_weather(weather_records)
    params = derive_parameters(air, weather)
    angle_field = _scan_angle_field(request.radar)
    max_range = request.options.max_range_km or settings.default_max_range_km
    precision = request.options.output_precision if request.options.output_precision is not None else settings.output_precision
    engine = FernaldInversionEngine()

    results: dict[str, list[dict]] = {p: [] for p in request.options.pollutants}
    quality_scores: list[float] = []
    reference_distances: list[float] = []
    retained_gates: list[int] = []

    for ray in request.radar:
        distances, raw_signal, _ = _prepare_ray(ray, max_range)
        corrected, quality = engine.correct_signal(raw_signal, distances)
        alpha, ref_idx = engine.invert(
            corrected, distances, params.lidar_ratio_s, params.k_pm25, params.pm25_reference
        )
        quality_scores.append(quality)
        reference_distances.append(float(distances[ref_idx]))
        retained_gates.append(len(distances))
        base = ray.model_dump(exclude={"DistanceArray", "ValueArray"})
        base["DistanceArray"] = [round(float(x), 6) for x in distances]

        if "PM25" in results:
            pm25 = np.clip(alpha * 1000.0 / params.k_pm25, 0.0, 2000.0)
            results["PM25"].append({**base, "ValueArray": np.round(pm25, precision).tolist()})
        if "PM10" in results:
            pm10 = np.clip(alpha * 1000.0 / params.k_pm10, 0.0, 3000.0)
            results["PM10"].append({**base, "ValueArray": np.round(pm10, precision).tolist()})

    warnings = [
        "未提供原算法依赖的 config.py、标定产物和训练权重；本服务运行可复现的物理引导 Fernald 在线反演链路。",
        f"扫描角字段由数据离散度自动识别为 {angle_field}；HAngle/VAngle 均在输出中原样保留。",
    ]
    return {
        "request_id": request_id,
        "period_id": period_id,
        "algorithm": {
            "name": "physics-guided-fernald-grid-inversion",
            "version": "1.0.0",
            "mode": "station-anchored-physics-runtime",
        },
        "input_summary": {
            "lidar_sn": sorted({r.LidarSN for r in request.radar}),
            "scan_mode": sorted({r.ScanMode for r in request.radar}),
            "scan_angle_field": angle_field,
            "ray_count": len(request.radar),
            "air_station_count": len(air_records),
            "weather_station_count": len(weather_records),
            "retained_distance_gates_min": min(retained_gates),
            "retained_distance_gates_max": max(retained_gates),
            "max_range_km": max_range,
            "mean_signal_quality": round(float(np.mean(quality_scores)), 4),
            "mean_reference_distance_km": round(float(np.mean(reference_distances)), 4),
        },
        "parameters": {
            "aerosol_type": params.aerosol_type,
            "lidar_ratio_s_sr": round(params.lidar_ratio_s, 6),
            "k_pm25_m2_g": round(params.k_pm25, 6),
            "k_pm10_m2_g": round(params.k_pm10, 6),
            "reference_pm25_ug_m3": round(params.pm25_reference, 6),
            "reference_pm10_ug_m3": round(params.pm10_reference, 6),
            "relative_humidity_percent": round(params.relative_humidity, 6),
            "temperature_c": round(params.temperature, 6),
            "wind_speed_m_s": round(params.wind_speed, 6),
            "wind_direction_deg": round(params.wind_direction, 6),
        },
        "results": results,
        "warnings": warnings,
        "processing_ms": round((time.perf_counter() - started) * 1000.0, 3),
    }
