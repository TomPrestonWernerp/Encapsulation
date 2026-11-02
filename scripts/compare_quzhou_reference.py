"""Build one Quzhou API request from the delivered test package and compare output."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

import pandas as pd

from app.schemas import InversionRequest
from app.services.registry import ModelRuntimeRegistry

STATIONS = [
    ("14", "02260800014", "B"),
    ("12", "02260800012", "A"),
    ("03", "02260800003", "A"),
    ("20", "02260800020", "C"),
    ("16", "02260800016", "C"),
]


def _row(path: Path, target: pd.Timestamp):
    frame = pd.read_excel(path, engine="openpyxl")
    rows = frame.loc[pd.to_datetime(frame.iloc[:, 0], errors="coerce") == target]
    if len(rows) != 1:
        raise RuntimeError(f"{path.name} expected one row at {target}, found {len(rows)}")
    return rows.iloc[0]


def build_request(source: Path, period: str):
    raw_files = list((source / "1数据" / "1雷达数据" / "3测试数据").rglob(f"{period}*_PPI.json"))
    if len(raw_files) != 1:
        raise RuntimeError(f"expected one RAW file for {period}, found {len(raw_files)}")
    rays = json.loads(raw_files[0].read_text(encoding="utf-8"))
    period_id = rays[0]["PeriodId"]
    when = datetime.strptime(period_id[:14], "%Y%m%d%H%M%S")
    target = pd.Timestamp(when.replace(second=0))
    station_files = {path.name[:2]: path for path in (source / "1数据" / "2微站数据" / "训练站点").glob("*.xlsx")}
    rows = {prefix: _row(station_files[prefix], target) for prefix, _, _ in STATIONS}
    air_quality = []
    for prefix, station_id, station_type in STATIONS:
        row = rows[prefix]
        if station_type == "A":
            names = ["PM10", "PM25", "SO2", "NO2", "VOCs", "PM1_0", "TSP"]
            values = [row.iloc[index] for index in range(1, 8)]
        elif station_type == "B":
            names = ["PM10", "PM25", "VOCs", "PM1_0", "TSP"]
            values = [row.iloc[index] for index in (1, 2, 8, 9, 10)]
        else:
            names = ["PM10", "PM25", "VOCs", "PM1_0", "TSP"]
            values = [row.iloc[index] for index in range(1, 6)]
        air_quality.append({
            "AirSN": station_id, "PeriodId": period_id, "Date": when.isoformat(),
            "AirArray": names, "ValueArray": [float(value) for value in values],
        })
    weather_row = rows["14"]
    weather = [{
        "WeatherSN": "02260800014", "PeriodId": period_id, "Date": when.isoformat(),
        "WeatherArray": ["temperature", "relative_humidity", "pressure", "wind_speed", "wind_direction"],
        "ValueArray": [float(weather_row.iloc[index]) for index in range(3, 8)],
    }]
    return {
        "radar": {"complete": True, "expected_ray_count": len(rays), "rays": rays},
        "air_quality": air_quality, "weather": weather,
    }, when


def compare(expected, actual, tolerance: float):
    fields = ("HAngle", "DistanceArray", "AlphaArray", "PM25Array", "PM10Array")
    if len(expected) != len(actual) or any(
        field not in left or field not in right or
        isinstance(left[field], list) != isinstance(right[field], list) or
        (isinstance(left[field], list) and len(left[field]) != len(right[field]))
        for left, right in zip(expected, actual) for field in fields
    ):
        return {"passed": False, "reason": "output shape/field mismatch",
                "expected_rows": len(expected), "actual_rows": len(actual),
                "exact_mismatches": 0, "outside_tolerance": 1, "null_mask_mismatches": 0,
                "max_absolute_error": 0.0, "tolerance": tolerance, "fields": {}}
    report = {}
    exact_total = tolerance_total = null_mismatch = 0
    max_abs = 0.0
    for field in fields:
        exact = within = nulls = 0
        field_max = 0.0
        for expected_row, actual_row in zip(expected, actual):
            left = expected_row[field] if isinstance(expected_row[field], list) else [expected_row[field]]
            right = actual_row[field] if isinstance(actual_row[field], list) else [actual_row[field]]
            for a, b in zip(left, right):
                if (a is None) != (b is None):
                    nulls += 1
                elif a is not None:
                    delta = abs(float(a) - float(b))
                    if delta != 0:
                        exact += 1
                    if delta > tolerance + 1e-12:
                        within += 1
                    field_max = max(field_max, delta)
        report[field] = {"exact_mismatches": exact, "outside_tolerance": within,
                         "null_mask_mismatches": nulls, "max_absolute_error": field_max}
        exact_total += exact
        tolerance_total += within
        null_mismatch += nulls
        max_abs = max(max_abs, field_max)
    return {
        "passed": len(expected) == len(actual) and tolerance_total == 0 and null_mismatch == 0,
        "expected_rows": len(expected), "actual_rows": len(actual),
        "exact_mismatches": exact_total, "outside_tolerance": tolerance_total,
        "null_mask_mismatches": null_mismatch, "max_absolute_error": max_abs,
        "tolerance": tolerance, "fields": report,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--bundle-root", type=Path, default=Path("model_bundles"))
    parser.add_argument("--period", action="append",
                        help="14-digit period prefix; repeat to compare multiple cases")
    parser.add_argument("--tolerance", type=float, default=0.0001)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    periods = args.period or ["20260827000808"]
    registry = ModelRuntimeRegistry(str(args.bundle_root))
    cases = []
    for period in periods:
        payload, when = build_request(args.source_root, period)
        response = registry.compute(InversionRequest.model_validate(payload), "offline-reference-comparison", 4)
        reference = args.source_root / "4测试结果" / "模型测试" / when.strftime("%Y%m%d") / f"{when:%Y%m%d%H%M%S}_inversion.json"
        expected = json.loads(reference.read_text(encoding="utf-8"))
        case = compare(expected, response["results"], args.tolerance)
        case.update({"period_id": payload["radar"]["rays"][0]["PeriodId"],
                     "model_id": response["algorithm"]["model_id"], "reference": str(reference)})
        cases.append(case)
    report = {
        "passed": all(case["passed"] for case in cases), "case_count": len(cases),
        "tolerance": args.tolerance,
        "total_exact_mismatches": sum(case["exact_mismatches"] for case in cases),
        "total_outside_tolerance": sum(case["outside_tolerance"] for case in cases),
        "total_null_mask_mismatches": sum(case["null_mask_mismatches"] for case in cases),
        "max_absolute_error": max(case["max_absolute_error"] for case in cases),
        "cases": cases,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
