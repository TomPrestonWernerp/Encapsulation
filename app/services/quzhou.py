"""Versioned adapters for the supplied Quzhou five-region ModelTest_11 runtimes."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from datetime import datetime
from pathlib import Path
import sys
import tempfile
import threading
from time import perf_counter
from types import ModuleType
import uuid

import numpy as np
from pydantic import Field, model_validator

from app.schemas import InversionRequest, StrictModel, air_name, weather_name
from app.services.bundle import BundleError, FileSpec, strict_json
from app.services.inputs import InputContractError
from app.services.inversion import ComputationError, serialize_grid

SOURCE_DIR = Path(__file__).resolve().parents[2] / "vendor" / "quzhou"
SOURCE_DIR_1026 = SOURCE_DIR.with_name("quzhou_1026")
SOURCE_DIRS = {"quzhou_0920": SOURCE_DIR, "quzhou_1026": SOURCE_DIR_1026}
_IMPORT_LOCK = threading.Lock()

AIR_REQUIRED_BY_TYPE = {
    "A": ("PM2.5", "PM10", "SO2", "NO2", "VOCs"),
    # The supplied 14-Huayou test workbook has no SO2/NO2 columns. The original
    # TypeBFeatureBuilder therefore produces zero for both; they are not public
    # required inputs for this exact trained version.
    "B": ("PM2.5", "PM10", "VOCs"),
    "C": ("PM2.5", "PM10", "VOCs"),
}
AIR_OPTIONAL_ZERO_FILLED = ("PM1_0", "TSP")
WEATHER_REQUIRED = ("temperature", "relative_humidity")
WEATHER_OPTIONAL_DEFAULTED = {"pressure": 101.3, "wind_speed": 2.0, "wind_direction": 180.0}
WEATHER_INTERNAL = {
    "temperature": "温度", "relative_humidity": "湿度", "pressure": "气压",
    "wind_speed": "风速", "wind_direction": "风向",
}
AIR_INTERNAL = {"PM2.5": "PM25"}


class QuzhouManifest(StrictModel):
    schema_version: int = Field(ge=2, le=2)
    runtime_adapter: str
    region_id: str = Field(min_length=1, max_length=64)
    model_id: str = Field(min_length=1, max_length=128)
    lidar_sn: str = Field(min_length=1, max_length=128)
    weather_sn: str = Field(min_length=1, max_length=128)
    legacy_weather_sn: str | None = Field(default=None, min_length=1, max_length=128)
    model_type: str
    distance_policy: str
    reviewed_by_algorithm_owner: bool
    assumptions: list[str] = Field(default_factory=list, max_length=32)
    unmapped_blocked_default_km: float | None = Field(default=None, gt=0, le=7.5)
    config: dict
    files: dict[str, FileSpec]

    @model_validator(mode="after")
    def known_layout(self):
        if self.runtime_adapter not in SOURCE_DIRS or self.model_type != "pretrain":
            raise ValueError("衢州模型包必须使用已支持的衢州/pretrain 适配器")
        if self.distance_policy != "native_grid_ignore_source_distance":
            raise ValueError("衢州 ModelTest_11 必须使用原生 250 距离门")
        expected_files = {"normalization", "calibration", "blocked", "pretrained"}
        if self.runtime_adapter == "quzhou_1026":
            expected_files.add("density")
        if set(self.files) != expected_files:
            raise ValueError("衢州模型包缺少必需资产")
        config = self.config
        required = {
            "RADAR_RANGE", "DISTANCE_GATES", "ANGLE_GATES", "ANGLE_MIN", "ANGLE_MAX",
            "YAW_ANGLE", "STATIONS", "TRAINING_STATION_SECTORS", "SECTOR_ANGLES",
            "FEATURE_DIM_BY_TYPE", "FEATURE_ORDER_TYPE_A", "FEATURE_ORDER_TYPE_B",
            "FEATURE_ORDER_TYPE_C", "HARDWARE_PARAMS", "MOLECULAR_LIDAR_RATIO",
        }
        if self.runtime_adapter == "quzhou_1026":
            required.update({
                "K_PM25_MIN", "K_PM25_MAX", "K_PM10_MIN", "K_PM10_MAX",
                "PM_MIN_PHYSICAL", "PM_MAX_PHYSICAL", "PM_GROWTH_FACTOR",
                "MOLECULAR_EXTINCTION_1550NM", "REF_SHARE_WINDOW",
                "ANGULAR_SMOOTH_WINDOW", "ANGULAR_SMOOTH_MARGIN_DEG", "INPUT_ANGLE_SMOOTH_WINDOW",
                "DENSITY_DEBIAS_ENABLE", "DENSITY_DEBIAS_GAMMA", "DENSITY_DEBIAS_R_PROTECT_KM",
                "DENSITY_DEBIAS_D0_KM", "DENSITY_DEBIAS_MAX_GAIN", "DENSITY_DEBIAS_MIN_GAIN",
                "DENSITY_DEBIAS_REF_BAND", "DENSITY_DEBIAS_SMOOTH_GATES", "DENSITY_DEBIAS_MIN_VALID_FRAC",
                "DENSITY_DEBIAS_ANGLE_SMOOTH_GATES", "DENSITY_DEBIAS_ANGLE_MARGIN_DEG",
                "DENSITY_RADIAL_FLATTEN_ENABLE", "DENSITY_RADIAL_FLATTEN_GAMMA",
                "DENSITY_RADIAL_FLATTEN_MAX_GAIN", "DENSITY_RADIAL_FLATTEN_MIN_GAIN",
                "DENSITY_RADIAL_FLATTEN_REF_BAND", "DENSITY_RADIAL_FLATTEN_SMOOTH_GATES",
                "RANGE_FLAT_ENABLE", "RANGE_FLAT_GAMMA", "RANGE_FLAT_NORM_BAND",
                "RANGE_FLAT_MAX_FACTOR", "RANGE_FLAT_MIN_FACTOR",
            })
        missing = required - config.keys()
        if missing:
            raise ValueError(f"衢州 config 缺失: {sorted(missing)}")
        if self.runtime_adapter == "quzhou_1026" and (config["RANGE_FLAT_ENABLE"] or config["DENSITY_RADIAL_FLATTEN_ENABLE"]):
            raise ValueError("1026 交付未启用信号层或一维径向拉平，拒绝不配套的配置")
        if config["FEATURE_DIM_BY_TYPE"] != {"A": 18, "B": 18, "C": 16}:
            raise ValueError("衢州模型特征维度必须为 A=18/B=18/C=16")
        stations = config["STATIONS"]
        if len(stations) != 5 or {v["region_code"] for v in config["TRAINING_STATION_SECTORS"].values()} != set("ABCDE"):
            raise ValueError("衢州模型必须配置五个唯一区域锚点")
        if len({v["air_sn"] for v in stations.values()}) != 5:
            raise ValueError("衢州五个参考站必须映射不同 AirSN")
        primary = {v["air_sn"] for v in stations.values()}
        legacy = [v["legacy_air_sn"] for v in stations.values() if v.get("legacy_air_sn")]
        if len(legacy) != len(set(legacy)) or primary.intersection(legacy):
            raise ValueError("衢州 AirSN 兼容别名必须唯一且不能与实际编号冲突")
        if self.legacy_weather_sn == self.weather_sn:
            raise ValueError("衢州 WeatherSN 兼容别名不能与实际编号相同")
        return self


def _finite(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise BundleError(f"{label} 必须为有限数值")


def load_quzhou_bundle(directory: str):
    root = Path(directory).resolve()
    path = root / "manifest.json"
    if not path.is_file():
        raise BundleError(f"缺少衢州模型包 manifest.json: {root}")
    try:
        raw = path.read_bytes()
        manifest = QuzhouManifest.model_validate(strict_json(raw))
        assets, paths = {}, {}
        for name, spec in manifest.files.items():
            asset = (root / spec.file).resolve()
            if asset.parent != root or not asset.is_file():
                raise BundleError(f"资产缺失或路径越界: {name}")
            if asset.stat().st_size > 256 * 1024 * 1024:
                raise BundleError(f"资产过大: {name}")
            content = asset.read_bytes()
            if hashlib.sha256(content).hexdigest() != spec.sha256:
                raise BundleError(f"资产 SHA256 不匹配: {name}")
            paths[name] = asset
            if name != "pretrained":
                if asset.suffix != ".json":
                    raise BundleError(f"{name} 必须为离线转换后的 JSON")
                assets[name] = strict_json(content)
        norm = assets["normalization"]
        _finite(norm["signal_mean"], "signal_mean")
        _finite(norm["signal_std"], "signal_std")
        if norm["signal_std"] <= 0:
            raise BundleError("signal_std 必须大于 0")
        for station_type, dimension in {"A": 18, "B": 18, "C": 16}.items():
            for key in ("feature_mean_by_type", "feature_std_by_type"):
                values = norm[key][station_type]
                if len(values) != dimension:
                    raise BundleError(f"{key}.{station_type} 维度必须为 {dimension}")
                for value in values:
                    _finite(value, f"{key}.{station_type}")
            if any(v < 0 for v in norm["feature_std_by_type"][station_type]):
                raise BundleError("特征标准差不得为负")
        calibration = assets["calibration"]
        _finite(calibration["background_noise"]["median"], "background_noise")
        _finite(calibration["afterpulse"]["final_afterpulse_probability"], "afterpulse")
        _finite(calibration["overlap_function"]["r0"], "overlap r0")
        blocked = assets["blocked"]
        if not isinstance(blocked.get("blocked_angles"), list) or not isinstance(blocked.get("occlusion_intervals_geo"), list):
            raise BundleError("遮挡文件必须包含 blocked_angles 和 occlusion_intervals_geo")
        if manifest.runtime_adapter == "quzhou_1026":
            density = assets["density"]
            distance = np.asarray(density["r_km"], dtype=float)
            if distance.ndim != 1 or len(distance) != manifest.config["DISTANCE_GATES"] or not np.isfinite(distance).all():
                raise BundleError("衢州密度因子距离轴无效")
            if not np.all(np.diff(distance) > 0) or distance[0] != 0 or distance[-1] != manifest.config["RADAR_RANGE"]:
                raise BundleError("衢州密度因子必须覆盖完整原生距离轴")
            for key in ("G_pm25", "G_pm10"):
                factor = np.asarray(density[key], dtype=float)
                if factor.shape != distance.shape or not np.isfinite(factor).all() or not np.all(factor > 0):
                    raise BundleError(f"衢州密度因子 {key} 无效")
        return manifest, assets, paths, hashlib.sha256(raw).hexdigest()
    except BundleError:
        raise
    except Exception as exc:
        raise BundleError(f"衢州模型包校验失败: {exc}") from exc


def load_quzhou_modules(config: dict, paths: dict, adapter: str = "quzhou_0920"):
    import torch

    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "lidar-matplotlib"))
    source_dir = SOURCE_DIRS[adapter]
    source_manifest = json.loads((source_dir / "source_manifest.json").read_text(encoding="utf-8"))
    for name, expected in source_manifest["sha256"].items():
        if hashlib.sha256((source_dir / name).read_bytes()).hexdigest() != expected:
            raise BundleError(f"衢州原算法源码校验失败: {name}")
    values = dict(config)
    scratch = str(Path(tempfile.gettempdir()) / "lidar-api-quzhou-runtime")
    values.update({
        "OUTPUT_DIR": scratch, "INVERSION_RESULTS_DIR": scratch,
        "TRAINING_DATA_DIR": scratch, "RADAR_DATA_DIR": scratch,
        "ATMOSPHERE_DATA_DIR": scratch, "TRAINING_STATIONS_DIR": scratch,
        "VALIDATION_STATIONS_DIR": scratch, "PROCESSED_DATA_FILE": str(Path(scratch) / "disabled.pkl"),
        "CALIBRATION_PARAMS_FILE": str(paths["calibration"]),
        "BLOCKED_ANGLES_FILE": str(paths["blocked"]),
        "PRETRAINED_MODEL_FILE": str(paths["pretrained"]),
        "VALIDATION_STATIONS": {}, "device": torch.device("cpu"), "print_config": lambda: None,
    })
    if adapter == "quzhou_1026":
        values["DENSITY_DEBIAS_FILE"] = str(paths["density"])
        values["RANGE_FLAT_PROFILE_FILE"] = str(Path(scratch) / "disabled-range-flat.json")
    cfg = ModuleType("config")
    cfg.__dict__.update(values)
    modules = []
    with _IMPORT_LOCK:
        previous = sys.modules.get("config")
        try:
            sys.modules["config"] = cfg
            for filename in ("FeatureFusion_04.py", "GridInversion_09.py"):
                name = "_quzhou_" + filename[:-3] + "_" + uuid.uuid4().hex
                spec = importlib.util.spec_from_file_location(name, source_dir / filename)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                module.print = lambda *args, **kwargs: None
                module.tqdm = lambda iterable, **kwargs: iterable
                modules.append(module)
        finally:
            if previous is None:
                sys.modules.pop("config", None)
            else:
                sys.modules["config"] = previous
    return tuple(modules)


def quzhou_input_contract(manifest: QuzhouManifest):
    entries = []
    sectors = manifest.config["TRAINING_STATION_SECTORS"]
    for name, station in manifest.config["STATIONS"].items():
        station_type = station["station_type"]
        entries.append({
            "AirSN": station["air_sn"], "role": f"region_{sectors[name]['region_code']}",
            "station_type": station_type, "required_metrics": list(AIR_REQUIRED_BY_TYPE[station_type]),
            "optional_zero_filled_metrics": list(AIR_OPTIONAL_ZERO_FILLED),
            "accepted_legacy_AirSN": [station["legacy_air_sn"]] if station.get("legacy_air_sn") else [],
        })
    return {
        "engine": "quzhou-model-test-11-compatible", "region_id": manifest.region_id,
        "selection_key": "radar.rays[*].LidarSN", "lidar_sn": manifest.lidar_sn,
        "model_id": manifest.model_id, "distance_policy": manifest.distance_policy,
        "reviewed_by_algorithm_owner": manifest.reviewed_by_algorithm_owner,
        "assumptions": manifest.assumptions, "air_quality": entries,
        "weather": [{"WeatherSN": manifest.weather_sn, "required_metrics": list(WEATHER_REQUIRED),
                     "optional_defaulted_metrics": WEATHER_OPTIONAL_DEFAULTED,
                     "accepted_legacy_WeatherSN": [manifest.legacy_weather_sn] if manifest.legacy_weather_sn else []}],
        "air_units": {key: "ug/m^3" for key in sorted({x for values in AIR_REQUIRED_BY_TYPE.values() for x in values} | set(AIR_OPTIONAL_ZERO_FILLED))},
        "weather_units": {"temperature": "degC", "relative_humidity": "%", "pressure": "source-station scale", "wind_speed": "m/s", "wind_direction": "degree"},
        "aliases": {"PM25": "PM2.5", "pm2.5": "PM2.5", "so2": "SO2", "no2": "NO2", "vocs": "VOCs", "VOCS": "VOCs", "humidity": "relative_humidity"},
        "extra_input_policy": "ignore_with_warning",
        "missing_input_policy": "reject_required_only; source_builder_defaults_with_warning_for_optional",
        "station_to_radar_distance_policy": "fixed_in_model_bundle_not_requested",
        "grid": {"angle_count": 500, "distance_count": 250},
    }


def select_quzhou_inputs(payload: InversionRequest, manifest: QuzhouManifest):
    if payload.radar.rays[0].LidarSN != manifest.lidar_sn:
        raise InputContractError("LidarSN 不匹配衢州部署模型")
    aliases = {station["legacy_air_sn"]: station["air_sn"]
               for station in manifest.config["STATIONS"].values() if station.get("legacy_air_sn")}
    air = {}
    for record in payload.air_quality:
        sn = aliases.get(record.AirSN, record.AirSN)
        if sn in air:
            raise InputContractError("同一衢州模型站点不能同时使用实际编号和兼容别名提交",
                                     [{"loc": ["air_quality", record.AirSN], "type": "duplicate_model_station",
                                       "message": f"与 {air[sn].AirSN} 指向同一站点"}])
        air[sn] = record
    weather = {}
    for record in payload.weather_records:
        sn = manifest.weather_sn if record.WeatherSN == manifest.legacy_weather_sn else record.WeatherSN
        if sn in weather:
            raise InputContractError("同一衢州气象站不能同时使用实际编号和兼容别名提交",
                                     [{"loc": ["weather", record.WeatherSN], "type": "duplicate_model_station",
                                       "message": f"与 {weather[sn].WeatherSN} 指向同一气象站"}])
        weather[sn] = record
    details, warnings, selected = [], [], {}
    expected_air = {station["air_sn"] for station in manifest.config["STATIONS"].values()}

    def missing(loc, names):
        details.append({"loc": loc, "message": "缺少当前模型必需输入: " + ", ".join(names), "type": "missing_model_input"})

    for _, station in manifest.config["STATIONS"].items():
        sn, station_type = station["air_sn"], station["station_type"]
        if sn not in air:
            missing(["air_quality", sn], ["站点记录"])
            continue
        record = air[sn]
        values = {air_name(k): v for k, v in zip(record.AirArray, record.ValueArray)}
        required = AIR_REQUIRED_BY_TYPE[station_type]
        absent = sorted(set(required) - values.keys())
        if absent:
            missing(["air_quality", sn, "AirArray"], absent)
        used = set(required) | set(AIR_OPTIONAL_ZERO_FILLED)
        selected[sn] = {AIR_INTERNAL.get(k, k): values[k] for k in used if k in values}
        for key in AIR_OPTIONAL_ZERO_FILLED:
            if key not in values:
                warnings.append(f"空气质量站 {sn} 缺少 {key}：原特征构建器使用 0；结果需算法方验收")
        extras = [k for k in record.AirArray if air_name(k) not in used]
        if extras:
            warnings.append(f"空气质量站 {sn} 的指标未参与当前模型计算: {', '.join(extras)}")
    if manifest.weather_sn not in weather:
        missing(["weather", manifest.weather_sn], ["站点记录"])
        selected_weather = {}
    else:
        record = weather[manifest.weather_sn]
        values = {weather_name(k): v for k, v in zip(record.WeatherArray, record.ValueArray)}
        absent = sorted(set(WEATHER_REQUIRED) - values.keys())
        if absent:
            missing(["weather", manifest.weather_sn, "WeatherArray"], absent)
        used_weather = set(WEATHER_REQUIRED) | set(WEATHER_OPTIONAL_DEFAULTED)
        selected_weather = {WEATHER_INTERNAL[k]: values[k] for k in used_weather if k in values}
        for key, default in WEATHER_OPTIONAL_DEFAULTED.items():
            if key not in values:
                warnings.append(f"气象站 {manifest.weather_sn} 缺少 {key}：原特征构建器使用默认值 {default}；结果需算法方验收")
        extras = [weather_name(k) for k in record.WeatherArray if weather_name(k) not in used_weather]
        if extras:
            warnings.append(f"气象站 {manifest.weather_sn} 的指标未参与当前模型计算: {', '.join(extras)}")
    for sn in sorted(air.keys() - expected_air):
        warnings.append(f"空气质量站 {sn} 未参与当前模型计算")
    for sn in sorted(weather.keys() - {manifest.weather_sn}):
        warnings.append(f"气象站 {sn} 未参与当前模型计算")
    if details:
        raise InputContractError("缺少衢州模型必需站点或监测指标，请查看 details", details)
    return selected, selected_weather, warnings, air


class QuzhouRuntime:
    def __init__(self, directory: str):
        self.manifest, self.assets, self.paths, self.bundle_sha = load_quzhou_bundle(directory)
        import torch

        threads = int(os.getenv("TORCH_NUM_THREADS", "4"))
        if not 1 <= threads <= 16:
            raise BundleError("TORCH_NUM_THREADS 必须在 1..16")
        torch.set_num_threads(threads)
        self.ff, self.grid = load_quzhou_modules(self.manifest.config, self.paths, self.manifest.runtime_adapter)
        self.model = self.grid.CombinedActor()
        state = torch.load(self.paths["pretrained"], map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) and torch.isfinite(v).all().item() for v in state.values()):
            raise BundleError("衢州权重不是有限数值 state_dict")
        try:
            self.model.load_state_dict(state, strict=True)
        except RuntimeError as exc:
            raise BundleError("衢州权重与区域感知 GridInversion_09 结构不一致") from exc
        self.model.eval()
        norm = self.assets["normalization"]
        self.normalization = {
            "signal_mean": float(norm["signal_mean"]), "signal_std": max(float(norm["signal_std"]), 1e-6),
            "feature_mean_by_type": {k: np.asarray(v, dtype=np.float64) for k, v in norm["feature_mean_by_type"].items()},
            "feature_std_by_type": {k: np.maximum(np.asarray(v, dtype=np.float64), 1e-6) for k, v in norm["feature_std_by_type"].items()},
        }
        self._corrector()

    def _corrector(self):
        calibration = self.assets["calibration"]

        class JsonCorrector(self.ff.RadarSignalCorrector):
            def _load_calibration_params(instance):
                instance.calibration_params = calibration

        corrector = JsonCorrector(strict_mode=True)
        if corrector.param_warnings:
            raise BundleError("衢州校正参数缺失，拒绝默认值回退")
        missing = set(corrector.blocked_angles_list) - set(corrector.angle_to_occl_start)
        if missing:
            fallback = self.manifest.unmapped_blocked_default_km
            if fallback is None:
                raise BundleError("衢州 blocked_angles 存在未关联遮挡区间的角度")
            # This is the supplied source's own implicit fallback, made explicit
            # in the trusted manifest so that it cannot change unnoticed.
            corrector.angle_to_occl_start.update({angle: fallback for angle in missing})
        return corrector

    def input_contract(self):
        return quzhou_input_contract(self.manifest)

    def compute(self, payload: InversionRequest, request_id: str, precision: int):
        started = perf_counter()
        selected_air, selected_weather, warnings, by_sn = select_quzhou_inputs(payload, self.manifest)
        rays = payload.radar.rays
        config = self.manifest.config
        distances = np.linspace(0, config["RADAR_RANGE"], config["DISTANCE_GATES"])
        angles = np.linspace(config["ANGLE_MIN"], config["ANGLE_MAX"], config["ANGLE_GATES"])
        signals = np.full((config["DISTANCE_GATES"], config["ANGLE_GATES"]), np.nan, dtype=np.float32)
        for ray in rays:
            index = int(np.argmin(np.abs(angles - ray.HAngle)))
            n = min(len(ray.ValueArray), config["DISTANCE_GATES"])
            signals[:n, index] = ray.ValueArray[:n]
        if not np.any(np.isfinite(signals) & (signals > 0)):
            raise InputContractError("RAW 无有效信号，无法反演")
        corrected, log = self._corrector().apply_corrections(signals, distances, apply_occlusion=True, visualize=False)
        if log is None or np.isinf(corrected).any() or not np.any(np.isfinite(corrected) & (corrected > 0)):
            raise ComputationError("衢州原算法信号校正失败")
        import pandas as pd

        when = datetime.strptime(rays[0].PeriodId[:14], "%Y%m%d%H%M%S")
        weather_row = pd.Series(selected_weather)
        extractor = self.ff.SectorSignalExtractor()
        records = {}
        for station_name, station in config["STATIONS"].items():
            sector = config["TRAINING_STATION_SECTORS"][station_name]
            air_record = by_sn[station["air_sn"]]
            station_values = dict(selected_air[station["air_sn"]])
            station_values["时间"] = air_record.Date
            builder, builder_type = self.ff.get_feature_builder(station_name)
            if builder_type == "B":
                features, feature_warnings = builder.build_features(pd.Series({**station_values, **selected_weather}), str(when))
            else:
                features, feature_warnings = builder.build_features(pd.Series(station_values), weather_row, str(when))
            expected_dimension = config["FEATURE_DIM_BY_TYPE"][builder_type]
            # Type B's supplied workbook intentionally omits SO2/NO2; the
            # delivered builder records warnings and writes zero into those two
            # trained feature positions. Preserve that exact source behavior.
            allowed_warnings = {"PM1_0", "TSP", "气压", "风速", "风向"}
            if builder_type == "B":
                allowed_warnings.update(("SO2", "NO2"))
            unexpected_warnings = set(feature_warnings) - allowed_warnings
            if unexpected_warnings or features.shape != (expected_dimension,) or not np.isfinite(features).all():
                raise ComputationError(f"{station_name} 特征构建失败: {feature_warnings}")
            sector_signal, sector_indices = extractor.extract_sector_signal(corrected, sector["sector_start"], sector["sector_end"])
            if len(sector_indices) == 0 or not np.any(np.isfinite(sector_signal) & (sector_signal > 0)):
                raise InputContractError(f"{station_name} 扇区无有效信号")
            records[station_name] = {
                "time": when, "station_name": station_name, "station_type": station["station_type"],
                "region_code": sector["region_code"], "radar_signal": corrected,
                "sector_signal": sector_signal, "sector_indices": sector_indices,
                "sector_start": sector["sector_start"], "sector_end": sector["sector_end"],
                "distances": distances, "angles": angles, "station_features": features,
                "feature_dim": len(features), "station_distance": station["distance"],
                "station_azimuth": station["azimuth"],
            }
        if len(records) != 5:
            raise ComputationError("衢州五区域记录未完整构建")
        inverter = self.grid.GridInverter(model_type="pretrain")
        inverter.normalization = self.normalization
        inverter.model = self.model
        result = inverter.run_grid_inversion(records, when)
        if result is None:
            raise ComputationError("衢州原算法未返回网格")
        response = serialize_grid(result, precision)
        valid_cells = sum(v is not None for row in response for v in row["AlphaArray"])
        if not valid_cells:
            raise ComputationError("没有可输出的有效衢州网格")
        version = "1026" if self.manifest.runtime_adapter == "quzhou_1026" else "0920"
        warnings.append(f"输出按衢州 {version} ModelTest_11 口径：原生 250×500 网格，仅 NaN 转为 null。")
        postprocessing = {}
        if self.manifest.runtime_adapter == "quzhou_1026":
            postprocessing = {"density_debiased": bool(result.get("density_debiased", False)),
                              "density_debias_mode": result.get("density_debias_mode"),
                              "alpha_policy": "physical-extinction-unchanged-by-density-debias"}
            if postprocessing["density_debiased"]:
                warnings.append("1026 浓度已按交付算法去偏；AlphaArray 保留物理消光，不能由去偏后的 PM 按原 k 值反算。")
        if not self.manifest.reviewed_by_algorithm_owner:
            warnings.append("衢州站点已按平台实际设备编号映射；模型科学结果仍待算法方验收。")
        return {
            "request_id": request_id, "period_id": rays[0].PeriodId, "lidar_sn": rays[0].LidarSN,
            "algorithm": {"engine": "quzhou-model-test-11-compatible", "runtime_adapter": self.manifest.runtime_adapter,
                          "region_id": self.manifest.region_id, "model_id": self.manifest.model_id,
                          "model_type": self.manifest.model_type, "bundle_sha256": self.bundle_sha,
                          "distance_policy": self.manifest.distance_policy,
                          "reviewed_by_algorithm_owner": self.manifest.reviewed_by_algorithm_owner,
                          "output_mask_policy": "source-nan-only-v1", **postprocessing},
            "grid": {"angle_count": len(response), "distance_count": len(response[0]["DistanceArray"]),
                     "valid_cells": valid_cells, "input_ray_count": len(rays), "distance_unit": "km",
                     "alpha_unit": "km^-1", "pm_unit": "ug/m^3", "angle_coordinate": "radar",
                     "yaw_angle": config["YAW_ANGLE"], "timezone": "UTC+08:00",
                     "pm_decimals": precision, "alpha_decimals": precision, "angle_decimals": 2,
                     "distance_decimals": precision, "output_axis_policy": "native-linspace-0-7.5km-250",
                     "calculation_distance_first_km": float(distances[0]),
                     "calculation_distance_last_km": float(distances[-1])},
            "results": response, "warnings": warnings,
            "processing_ms": round((perf_counter() - started) * 1000, 2),
        }
