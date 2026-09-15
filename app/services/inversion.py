"""HTTP-to-original-code adapter. Never train or substitute heuristics during a request."""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import MethodType, ModuleType
import uuid
from datetime import datetime
from time import perf_counter

import numpy as np
from app.schemas import InversionRequest
from app.services.bundle import BundleError, load_bundle
from app.services.inputs import InputContractError, input_contract, select_inputs

SOURCE_DIR = Path(__file__).resolve().parents[2] / "vendor" / "original"
# app/services/inversion.py -> project root is parents[2].
_IMPORT_LOCK = threading.Lock()


class ComputationError(RuntimeError):
    pass


def load_original_modules(config: dict, paths: dict):
    """Inject validated values, not an executable config.py from an HTTP caller."""
    import torch
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "lidar-matplotlib"))
    expected = json.loads((SOURCE_DIR.parent / "source_manifest.json").read_text(encoding="utf-8"))
    for name, fingerprint in expected["sha256"].items():
        if hashlib.sha256((SOURCE_DIR / name).read_bytes()).hexdigest() != fingerprint:
            raise BundleError(f"原算法源码校验失败: {name}")
    values = dict(config)
    scratch = str(Path(tempfile.gettempdir()) / "lidar-api-runtime")
    values.update({
        "OUTPUT_DIR": scratch, "RADAR_DATA_DIR": scratch, "ATMOSPHERE_DATA_DIR": scratch,
        "PROCESSED_DATA_FILE": str(Path(scratch) / "disabled.pkl"),
        "CALIBRATION_PARAMS_FILE": str(paths["calibration"]),
        "BLOCKED_ANGLES_FILE": str(paths["blocked"]),
        "PRETRAINED_MODEL_FILE": str(paths.get("pretrained", Path(scratch) / "disabled.pth")),
        "MODEL_A_FILE": str(paths.get("model_a", Path(scratch) / "disabled-a.pth")),
        "MODEL_B_FILE": str(paths.get("model_b", Path(scratch) / "disabled-b.pth")),
        "VALIDATION_STATIONS": {}, "METEOROLOGY_STATION": {},
        "device": torch.device("cpu"), "print_config": lambda: None,
    })
    cfg = ModuleType("config")
    cfg.__dict__.update(values)
    modules = []
    with _IMPORT_LOCK:
        previous = sys.modules.get("config")
        try:
            sys.modules["config"] = cfg
            for filename in ("FeatureFusion_04.py", "GridInversion_09.py"):
                name = "_lidar_" + filename[:-3] + "_" + uuid.uuid4().hex
                spec = importlib.util.spec_from_file_location(name, SOURCE_DIR / filename)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                # Silence batch progress only; numerical functions remain the original functions.
                module.print = lambda *args, **kwargs: None
                module.tqdm = lambda iterable, **kwargs: iterable
                modules.append(module)
        finally:
            if previous is None:
                sys.modules.pop("config", None)
            else:
                sys.modules["config"] = previous
    return tuple(modules)


class OriginalRuntime:
    def __init__(self, directory: str):
        self.manifest, self.assets, self.paths, self.bundle_sha = load_bundle(directory)
        import torch
        threads = int(os.getenv("TORCH_NUM_THREADS", "2"))
        if not 1 <= threads <= 16:
            raise BundleError("TORCH_NUM_THREADS 必须在 1..16")
        torch.set_num_threads(threads)
        self.ff, self.grid = load_original_modules(self.manifest.config.model_dump(), self.paths)
        self.models = {}
        names = ["pretrained"] if self.manifest.model_type == "pretrain" else ["model_a", "model_b"]
        for name in names:
            model = self.grid.CombinedActor()
            state = torch.load(self.paths[name], map_location="cpu", weights_only=True)
            if not isinstance(state, dict):
                raise BundleError(f"{name} 不是原算法 state_dict")
            if any(k.startswith("actor_head.") or k.startswith("mu_layer.") for k in state):
                raise BundleError("07 的 actor_head/mu_layer 结构与 09 不兼容；请算法方提供 09 可严格加载的权重，禁止 strict=False")
            if not all(isinstance(t, torch.Tensor) and torch.isfinite(t).all().item() for t in state.values()):
                raise BundleError(f"{name} 权重含无效值")
            try:
                model.load_state_dict(state, strict=True)
            except RuntimeError as exc:
                raise BundleError(f"{name} 与 GridInversion_09 网络结构不一致") from exc
            self.models[name] = model.eval()
        self.normalization = {
            key: np.asarray(value, dtype=np.float32) if isinstance(value, list) else value
            for key, value in self.assets["normalization"].items()
        }
        self._corrector()  # Check missing calibration/mask fields before reporting ready.

    def _corrector(self):
        calibration = self.assets["calibration"]

        class JsonCorrector(self.ff.RadarSignalCorrector):
            def _load_calibration_params(instance):
                instance.calibration_params = calibration

        corrector = JsonCorrector(strict_mode=True)
        if corrector.param_warnings:
            raise BundleError("校正参数缺失，拒绝原脚本的默认值回退")
        missing = set(corrector.blocked_angles_list) - set(corrector.angle_to_occl_start)
        if missing:
            fallback = self.manifest.unmapped_blocked_default_km
            if fallback is None:
                raise BundleError("部分 blocked_angles 未关联遮挡区间；必须补齐标定或在 manifest 显式登记回退距离")
            # Make the delivered source's implicit 0.3 km fallback explicit and auditable.
            corrector.angle_to_occl_start.update({angle: fallback for angle in missing})
        return corrector

    def input_contract(self):
        return input_contract(self.manifest)

    def compute(self, payload: InversionRequest, request_id: str, precision: int) -> dict:
        started = perf_counter()
        manifest = self.manifest
        rays = payload.radar.rays
        selected_air, selected_weather, input_warnings = select_inputs(payload, manifest)
        by_sn = {record.AirSN: record for record in payload.air_quality}
        # Mirrors 01 Date ordering and 04 first-250 + integer rounding; no new range interpolation.
        ordered = sorted(rays, key=lambda r: r.Date)
        distances = np.asarray(ordered[0].DistanceArray[:250], dtype=np.float32)
        native = np.linspace(0, manifest.config.RADAR_RANGE, 250)
        aligned = np.allclose(distances, native, atol=5e-5, rtol=0)
        if manifest.distance_policy == "require_native_grid" and not aligned:
            raise InputContractError("前 250 距离门不等于模型原生 linspace(0,7.5,250)；禁止静默重采样，请算法方确认距离口径")
        raw = np.asarray([r.ValueArray[:250] for r in ordered], dtype=np.float32).T
        if not np.any(raw > 0):
            raise InputContractError("RAW 全零，无法反演，不以默认边界值生成伪结果")
        loader = self.ff.RadarDataLoader("")
        signals = loader._interpolate_angles_only(
            distances, np.asarray([r.HAngle for r in ordered]), np.round(raw).astype(np.int32)
        )
        if signals.shape != (250, 500) or not np.any(signals > 0):
            raise ComputationError("原算法角度插值失败或有效信号为空")
        corrector = self._corrector()
        corrected, log = corrector.apply_corrections(signals, distances, apply_occlusion=True, visualize=False)
        if log is None:
            raise ComputationError("原算法校正失败，拒绝返回未校正 RAW")
        if not np.any(np.isfinite(corrected) & (corrected > 0)) or np.isinf(corrected).any():
            raise InputContractError("校正后无有效信号或数值溢出")
        import pandas as pd
        weather = pd.Series(selected_weather)
        builder = self.ff.StationFeatureBuilder(strict_mode=True)
        extractor = self.ff.SectorSignalExtractor()
        inverter = self.grid.GridInverter(model_type=manifest.model_type)
        inverter.normalization = self.normalization
        inverter.model_pretrain = self.models.get("pretrained")
        inverter.model_a = self.models.get("model_a")
        inverter.model_b = self.models.get("model_b")
        for tag, name in (("A", "东阳环保大楼"), ("B", "广厦学院")):
            station = manifest.config.STATIONS[name]
            air = by_sn[station.air_sn]
            d = dict(selected_air[station.air_sn])
            d["时间"] = air.Date
            features, warnings = builder.build_features(pd.Series(d), weather, str(air.Date))
            if warnings or features.shape != (19,) or not np.isfinite(features).all():
                raise ComputationError("原算法特征构建失败，禁止用零填充缺失特征")
            sector = extractor.extract_sector_signal(corrected, station.azimuth, sector_width=15.0)
            if sector.shape[1] < 4 or not np.any(np.isfinite(sector) & (sector > 0)):
                raise InputContractError(f"{name} 扇区无有效信号")
            center, _ = inverter.extract_single_angle_signal_for_refine(sector, station.azimuth)
            if np.count_nonzero(np.isfinite(center) & (center > 0)) < 20:
                raise InputContractError(f"{name} 中心射线有效信号不足 20 门")
            setattr(inverter, f"station_features_{tag}", features)
            setattr(inverter, f"sector_signal_{tag}", sector)
            # Offline FeatureFusion stores these targets from its float32
            # feature vector. Preserve scalar dtype as well as numeric value
            # so NumPy promotion during boundary refinement matches that path.
            setattr(inverter, f"station_pm25_{tag}", np.float32(d["PM2.5"]))
            setattr(inverter, f"station_pm10_{tag}", np.float32(d["PM10"]))
        # Replace only the offline pkl lookup. A fresh inverter prevents cross-request station caches.
        inverter.load_station_data_for_time = MethodType(lambda instance, time: True, inverter)
        when = datetime.strptime(rays[0].PeriodId[:14], "%Y%m%d%H%M%S")
        # The delivered offline grid_inversion_pretrain.pkl proves that 09 used
        # the first 250 RAW coordinates (-0.24..7.23 km for this device) during
        # the physical inversion.  Its later JSON export labels the 250 values
        # with the canonical 0..RADAR_RANGE grid. Preserve both historical
        # behaviours explicitly: source coordinates for calculation, canonical
        # coordinates for the public result.
        result = inverter.run_grid_inversion({"radar_signal": corrected, "distances": distances}, when)
        if result is None:
            raise ComputationError("原算法未返回网格")
        # The delivered reference JSON converts invalid values from the three
        # model grids. It does not reapply FeatureFusion's larger correction
        # mask after GridInversion has produced a value.  One exception is a
        # physically unobservable ray: if every corrected gate is non-finite,
        # the source implementation's NaN-to-small-value preprocessing must
        # not turn that ray into a fabricated finite concentration.  The
        # reference grids consistently keep those all-NaN rays as null.  Keep
        # partial-occlusion handling in the original source (rather than
        # guessing a mask from the supplied fixtures).
        invalid = np.zeros_like(corrected, dtype=bool)
        all_nan_rays = ~np.isfinite(corrected).any(axis=0)
        if np.any(all_nan_rays):
            invalid[:, all_nan_rays] = True
        response = serialize_grid(result, invalid, precision, output_distances=native)
        valid_cells = sum(v is not None for row in response for v in row["AlphaArray"])
        if not valid_cells:
            raise ComputationError("没有可输出的有效网格")
        warnings = [*input_warnings,
            "模型结果中的非有限值、负值及整列反演失败位置输出 null；null 不是零浓度。",
            "本接口执行提供的原算法，结果精度仍须由算法方以配对真实样本验收。",
        ]
        if np.any(all_nan_rays):
            warnings.append(f"检测到 {int(all_nan_rays.sum())} 条整列无有效校正信号，已按不可观测射线输出 null。")
        if not manifest.reviewed_by_algorithm_owner:
            warnings.append("当前部署已通过源码、资产和运行兼容性验证，但 manifest 中登记的算法口径假设尚未由算法方逐项签字确认。")
        if not aligned:
            warnings.append("已显式启用历史混合距离口径：原脚本站点精调使用均匀轴，其他分支使用输入前250门；不得据此宣称统一0-7.5km网格。")
        return {
            "request_id": request_id, "period_id": rays[0].PeriodId, "lidar_sn": rays[0].LidarSN,
            "algorithm": {"engine": "original-04-09", "model_id": manifest.model_id,
                          "model_type": manifest.model_type, "bundle_sha256": self.bundle_sha,
                          "distance_policy": manifest.distance_policy,
                          "reviewed_by_algorithm_owner": manifest.reviewed_by_algorithm_owner,
                          "output_mask_policy": "model-grid-invalid-v1"},
            "grid": {"angle_count": len(response), "distance_count": len(response[0]["DistanceArray"]), "valid_cells": valid_cells,
                     "input_ray_count": len(rays), "distance_unit": "km", "alpha_unit": "km^-1",
                     "pm_unit": "ug/m^3", "angle_coordinate": "radar",
                     "yaw_angle": manifest.config.YAW_ANGLE, "timezone": "UTC+08:00",
                     "pm_decimals": precision, "alpha_decimals": precision,
                     "angle_decimals": 2, "distance_decimals": precision,
                     "output_axis_policy": "legacy-reference-json-labels",
                     "calculation_distance_first_km": float(distances[0]),
                     "calculation_distance_last_km": float(distances[-1])},
            "results": response, "warnings": warnings,
            "processing_ms": round((perf_counter()-started)*1000, 2),
        }


def serialize_grid(result, invalid, precision, output_distances=None):
    grids = [np.asarray(result[key], dtype=float).copy() for key in ("alpha_grid", "pm25_grid", "pm10_grid")]
    shape = grids[0].shape
    if len(shape) != 2 or min(shape) < 1 or any(g.shape != shape for g in grids):
        raise ComputationError("三个输出矩阵必须为相同尺寸的非空二维网格")
    mask = np.asarray(invalid, dtype=bool).copy()
    if mask.shape != shape:
        raise ComputationError("输出掩码与网格尺寸不一致")
    for g in grids:
        mask |= ~np.isfinite(g) | (g < 0)
    # 09 explicitly uses all-zero columns to represent failed non-station inversions.
    failed_columns = np.all(np.logical_and.reduce([g == 0 for g in grids]), axis=0)
    mask[:, failed_columns] = True
    arrays = []
    for i, g in enumerate(grids):
        rounded = np.round(g, precision).astype(object)
        rounded[mask] = None
        arrays.append(rounded)
    source_distances = result["distances"] if output_distances is None else output_distances
    distance = np.round(np.asarray(source_distances, dtype=float), precision).tolist()
    angles = np.asarray(result["angles"], dtype=float)
    if (np.ndim(distance) != 1 or angles.ndim != 1 or len(distance) != shape[0] or len(angles) != shape[1]
            or not np.isfinite(distance).all() or not np.isfinite(angles).all()):
        raise ComputationError("输出坐标无效")
    return [
        {"Date": result["time"].strftime("%Y-%m-%d %H:%M:%S"),
         "HAngle": round(float(angle), 2), "DistanceArray": distance,
         "AlphaArray": arrays[0][:, j].tolist(),
         "PM25Array": arrays[1][:, j].tolist(), "PM10Array": arrays[2][:, j].tolist()}
        for j, angle in enumerate(angles)
    ]
