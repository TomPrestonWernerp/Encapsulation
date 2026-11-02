"""Compare the API adapter with the owner's unmodified ModelTest_11 entry point.

The delivery has no RAW/station workbook directory. Historical real requests are
replayed through both paths; this does not assert that other precomputed frames
in the delivery have paired observations available locally.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType

import pandas as pd
import torch

from app.schemas import InversionRequest, air_name, weather_name
from app.services.quzhou import QuzhouRuntime
from scripts.compare_quzhou_reference import compare
from scripts.prepare_quzhou_1026 import read_config


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def original_tester(source, scratch):
    code, assets = source / "2代码", source / "3中间结果"
    cfg = ModuleType("config")
    cfg.__dict__.update(read_config(code / "config.py"))
    for key in ("OUTPUT_DIR", "TEST_RESULTS_DIR", "INVERSION_RESULTS_DIR", "RADAR_DATA_DIR",
                "TESTING_DATA_DIR", "TRAINING_DATA_DIR", "TRAINING_STATIONS_DIR",
                "VALIDATION_STATIONS_DIR", "ATMOSPHERE_DATA_DIR"):
        setattr(cfg, key, str(scratch))
    for key, name in (("PROCESSED_DATA_FILE", "processed_data.pkl"),
                      ("PRETRAINED_MODEL_FILE", "pretrained_combined.pth"),
                      ("CALIBRATION_PARAMS_FILE", "calibration_params.pkl"),
                      ("BLOCKED_ANGLES_FILE", "blocked_angles.json"),
                      ("DENSITY_DEBIAS_FILE", "density_radial_profile.json")):
        setattr(cfg, key, str(assets / name))
    cfg.RANGE_FLAT_PROFILE_FILE = str(scratch / "disabled-range-flat.json")
    cfg.VALIDATION_STATIONS = {}
    cfg.device, cfg.print_config = torch.device("cpu"), lambda: None
    torch.set_num_threads(4)
    names = ("config", "FeatureFusion_04", "GridInversion_09", "ModelTest_11")
    previous = {name: sys.modules.get(name) for name in names}
    try:
        sys.modules["config"] = cfg
        for name in names[1:]:
            spec = importlib.util.spec_from_file_location(name, code / (name + ".py"))
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
        tester = sys.modules["ModelTest_11"].ModelTester()
        if not tester.load_normalization() or not tester.load_models():
            raise RuntimeError("Original ModelTester could not load training assets")
        return tester, cfg
    finally:
        for name, old in previous.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


def original_result(tester, config, payload, manifest, scratch):
    when = datetime.strptime(payload.radar.rays[0].PeriodId[:14], "%Y%m%d%H%M%S")
    minute = when.replace(second=0)
    weather_names = {"temperature": "温度", "relative_humidity": "湿度", "pressure": "气压",
                     "wind_speed": "风速", "wind_direction": "风向"}
    weather_ids = {manifest.weather_sn, manifest.legacy_weather_sn}
    weather = next(x for x in payload.weather_records if x.WeatherSN in weather_ids)
    meteo = {weather_names[weather_name(k)]: v for k, v in zip(weather.WeatherArray, weather.ValueArray)
             if weather_name(k) in weather_names}
    tester.meteorology_rows = {minute: pd.Series(meteo)}
    tester.station_rows = {}
    for name, station in manifest.config["STATIONS"].items():
        ids = {station["air_sn"], station.get("legacy_air_sn")}
        record = next(x for x in payload.air_quality if x.AirSN in ids)
        # Match the original workbook columns, including Type B's absence of SO2/NO2.
        metrics = {air_name(k): v for k, v in zip(record.AirArray, record.ValueArray)}
        used = {"PM2.5", "PM10", "VOCs", "PM1_0", "TSP"}
        if station["station_type"] == "A":
            used.update(("SO2", "NO2"))
        values = {"PM25" if k == "PM2.5" else k: v for k, v in metrics.items() if k in used}
        if station["station_type"] == "B":
            values.update(meteo)
        tester.station_rows[name] = {minute: pd.Series(values)}
    raw = scratch / (payload.radar.rays[0].PeriodId + "_PPI.json")
    raw.write_text(json.dumps([r.model_dump(mode="json") for r in payload.radar.rays]), encoding="utf-8")
    result = tester.process_one_frame(str(raw))
    if result is None:
        raise RuntimeError("Original ModelTester returned no grid")
    saved = Path(tester.save_frame_json(result, when))
    return json.loads(saved.read_text(encoding="utf-8")), result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--request", type=Path, action="append", required=True)
    parser.add_argument("--bundle", type=Path, default=Path("model_bundles/quzhou"))
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--i-trust-these-files", action="store_true", required=True)
    args = parser.parse_args()
    runtime = QuzhouRuntime(str(args.bundle))
    cases = []
    with tempfile.TemporaryDirectory(prefix="qz1026-reference-") as temp:
        scratch = Path(temp)
        log = io.StringIO()
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            tester, config = original_tester(args.source_root, scratch)
            for path in args.request:
                payload = InversionRequest.model_validate_json(path.read_bytes())
                expected, native = original_result(tester, config, payload, runtime.manifest, scratch)
                actual = runtime.compute(payload, "1026-reference-acceptance", 4)
                case = compare(expected, actual["results"], 0.0001)
                case.update(request_file=path.name, request_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            period_id=actual["period_id"], result_sha256=digest(actual["results"]),
                            density_debias_mode=native.get("density_debias_mode"),
                            processing_ms=actual["processing_ms"])
                cases.append(case)
        args.report.with_suffix(".log").write_text(log.getvalue(), encoding="utf-8")
    report = {"passed": all(x["passed"] for x in cases), "case_count": len(cases),
              "distinct_periods": len({x["period_id"] for x in cases}),
              "reference_path": "unmodified supplied ModelTester.process_one_frame + save_frame_json",
              "input_evidence": "historical real request plus explicitly named compatibility variants",
              "limitation": "1026 delivery contains no RAW/station workbooks; no claim of multi-period paired delivered-data acceptance",
              "cases": cases}
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
