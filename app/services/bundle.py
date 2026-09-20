"""Trusted, read-only deployment assets. No models or Python config are accepted over HTTP."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from app.schemas import Finite, StrictModel

STATION_NAMES = {"东阳环保大楼", "广厦学院"}
FEATURES = ["PM2.5", "PM10", "CO", "NO2", "O3", "SO2", "Temp", "RH", "WS", "WD",
            "VPD", "High_RH", "Polluted", "SO2_NO2_ratio", "Hour", "Is_Morning_Peak",
            "Is_Evening_Peak", "Season", "WS_category"]


class BundleError(RuntimeError):
    pass


class Station(StrictModel):
    air_sn: str = Field(min_length=1)
    distance: float = Field(gt=0, lt=7.5, allow_inf_nan=False)
    azimuth: float = Field(ge=-75, le=255, allow_inf_nan=False)
    sector_width: float = Field(default=15.0, gt=0, le=45, allow_inf_nan=False)


class Region(StrictModel):
    min: Finite
    max: Finite
    center: Finite

    @model_validator(mode="after")
    def bounds(self):
        if not -90 <= self.min <= self.center <= self.max <= 270:
            raise ValueError("区域范围必须位于 -90..270 度且 min <= center <= max")
        return self


class Hardware(StrictModel):
    detector_quantum_efficiency: float = Field(gt=0, le=1, allow_inf_nan=False)


class AlgorithmConfig(StrictModel):
    RADAR_RANGE: Literal[7.5]
    RADAR_RESOLUTION: float = Field(gt=0, le=0.1, allow_inf_nan=False)
    DISTANCE_GATES: Literal[250]
    ANGLE_GATES: Literal[500]
    ANGLE_MIN: Literal[-90]
    ANGLE_MAX: Literal[270]
    ANGLE_RESOLUTION: float = Field(gt=0, le=1, allow_inf_nan=False)
    YAW_ANGLE: Finite
    S_MIN: Finite
    S_MAX: Finite
    K_PM25_MIN: Finite
    K_PM25_MAX: Finite
    K_PM10_MIN: Finite
    K_PM10_MAX: Finite
    STATION_FEATURE_DIM: Literal[19]
    FEATURE_ORDER: list[str]
    STATIONS: dict[str, Station]
    REGION_A: Region
    REGION_B: Region
    HARDWARE_PARAMS: Hardware
    MOLECULAR_LIDAR_RATIO: float = Field(gt=0, allow_inf_nan=False)
    USE_SEGMENTED_INVERSION: bool

    @model_validator(mode="after")
    def known_layout(self):
        if self.FEATURE_ORDER != FEATURES:
            raise ValueError("FEATURE_ORDER 必须与 09 固定索引兼容，见模板中 19 维顺序")
        if set(self.STATIONS) != STATION_NAMES:
            raise ValueError("原 09 模型固定使用东阳环保大楼和广厦学院两个参考站")
        if len({s.air_sn for s in self.STATIONS.values()}) != 2:
            raise ValueError("两个参考站必须映射不同 AirSN")
        for low, high in [(self.S_MIN, self.S_MAX), (self.K_PM25_MIN, self.K_PM25_MAX),
                          (self.K_PM10_MIN, self.K_PM10_MAX)]:
            if not 0 < low < high:
                raise ValueError("模型参数物理范围必须满足 0 < min < max")
        return self


class FileSpec(StrictModel):
    file: str = Field(pattern=r"^[A-Za-z0-9_-]+\.(json|pth)$")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class Manifest(StrictModel):
    schema_version: Literal[1]
    runtime_adapter: Literal["dongyang_0917"] = "dongyang_0917"
    region_id: str = Field(default="dongyang", min_length=1, max_length=64)
    model_id: str = Field(min_length=1, max_length=128)
    lidar_sn: str = Field(min_length=1, max_length=128)
    weather_sn: str = Field(min_length=1, max_length=128)
    model_type: Literal["pretrain", "rl"]
    # The service can reproduce the delivered source path before the remaining
    # scientific assumptions are signed off.  This flag is therefore reported
    # to callers instead of being forged merely to make the process start.
    distance_policy: Literal[
        "require_native_grid",
        "legacy_first_250_mixed_axes",
        "source_frame_first_250",
    ]
    reviewed_by_algorithm_owner: bool
    assumptions: list[str] = Field(default_factory=list, max_length=32)
    unmapped_blocked_default_km: float | None = Field(default=None, gt=0, le=7.5, allow_inf_nan=False)
    config: AlgorithmConfig
    files: dict[str, FileSpec]

    @model_validator(mode="after")
    def required_files(self):
        expected = {"normalization", "calibration", "blocked"}
        expected |= {"pretrained"} if self.model_type == "pretrain" else {"model_a", "model_b"}
        if set(self.files) != expected:
            raise ValueError(f"files 必须包含且仅包含 {sorted(expected)}，不允许缺模型时回退")
        if len({s.file for s in self.files.values()}) != len(self.files):
            raise ValueError("每项资产必须使用独立文件名")
        if not self.reviewed_by_algorithm_owner and not self.assumptions:
            raise ValueError("算法口径未确认时必须在 assumptions 中登记运行假设")
        return self


def strict_json(raw: bytes):
    def no_constant(value):
        raise ValueError(f"JSON 不允许 {value}")
    def unique_keys(pairs):
        d = {}
        for key, value in pairs:
            if key in d:
                raise ValueError(f"JSON 重复键: {key}")
            d[key] = value
        return d
    return json.loads(raw.decode("utf-8-sig"), parse_constant=no_constant, object_pairs_hook=unique_keys)


def load_bundle(directory: str):
    root = Path(directory).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise BundleError("缺少 model_bundle/manifest.json；已收到源码与 config.py，仍需确认版本并提供权重、归一化、标定和遮挡资产")
    try:
        raw = manifest_path.read_bytes()
        manifest = Manifest.model_validate(strict_json(raw))
        assets, paths = {}, {}
        for name, spec in manifest.files.items():
            path = (root / spec.file).resolve()
            if path.parent != root or not path.is_file():
                raise BundleError(f"资产缺失或路径越界: {name}")
            if path.stat().st_size > 256 * 1024 * 1024:
                raise BundleError(f"资产过大: {name}")
            content = path.read_bytes()
            if hashlib.sha256(content).hexdigest() != spec.sha256:
                raise BundleError(f"资产 SHA256 不匹配: {name}")
            paths[name] = path
            if name in {"normalization", "calibration", "blocked"}:
                if path.suffix != ".json":
                    raise BundleError(f"{name} 必须转换为 JSON，不在线加载 pickle")
                assets[name] = strict_json(content)
        validate_assets(assets)
        return manifest, assets, paths, hashlib.sha256(raw).hexdigest()
    except BundleError:
        raise
    except Exception as exc:
        raise BundleError(f"模型包校验失败: {exc}") from exc


def validate_assets(assets):
    import math
    def finite(value, label, lower=None, upper=None):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise BundleError(f"{label} 必须为有限数值")
        if (lower is not None and value < lower) or (upper is not None and value > upper):
            raise BundleError(f"{label} 超出范围")
    n = assets["normalization"]
    finite(n["signal_mean"], "signal_mean")
    finite(n["signal_std"], "signal_std", 1e-12)
    for key in ("feature_mean", "feature_std"):
        if len(n[key]) != 19:
            raise BundleError(f"{key} 必须为 19 维训练集统计量")
        for value in n[key]:
            finite(value, key, 0 if key.endswith("std") else None)
    c = assets["calibration"]
    bg = c["background_noise"].get("recommendation", {}).get("value")
    if bg is None:
        bg = c["background_noise"]["median"]
    finite(bg, "background_noise", 0)
    finite(c["afterpulse"]["final_afterpulse_probability"], "afterpulse", 0, 1)
    for region in ("north_blocked", "south_blocked", "other"):
        finite(c["overlap_function"][region]["r0"], "overlap r0", 1e-12)
    b = assets["blocked"]
    if not isinstance(b["blocked_angles"], list) or not isinstance(b["occlusion_intervals_geo"], list):
        raise BundleError("遮挡文件必须显式含两个数组；确无已识别遮挡才可为空")
    for angle in b["blocked_angles"]:
        finite(angle, "blocked_angle", -90, 270)
    for interval in b["occlusion_intervals_geo"]:
        finite(interval["geo_start"], "geo_start", 0, 360)
        finite(interval["geo_end"], "geo_end", 0, 360)
        finite(interval["occl_start"], "occl_start", 0, 7.5)
