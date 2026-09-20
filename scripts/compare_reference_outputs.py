"""Compare API results with the delivered reference inversion JSON files.

This is an offline acceptance utility.  It reads the supplied hourly Excel
observations, wraps matching PPI RAW files with the v2 contract, calls the
running service, and reports shape, null-mask, and numeric differences.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


AIR_FIELDS = ("SO2", "NO2", "CO*10", "O3", "PM25", "PM10")
AIR_IDENTIFIERS = {
    "东阳环保大楼": "AIR_DONGYANG_ENV_BUILDING",
    "广厦学院": "AIR_GUANGSHA_COLLEGE",
}
WEATHER_FIELDS = (
    ("temperature", "温度"),
    ("relative_humidity", "相对湿度"),
    ("wind_speed", "风速"),
    ("wind_direction", "风向角度"),
)
WEATHER_IDENTIFIER = "WEATHER_DONGYANG"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--api-base", default="http://127.0.0.1:14541")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--period", action="append", default=[])
    parser.add_argument("--max-cases", type=int, default=30)
    parser.add_argument(
        "--deduplicate", choices=("none", "keep-first", "keep-last"), default="none",
        help="0917 ModelTest preserves duplicate HAngle records; use keep-first/keep-last only for legacy experiments.",
    )
    parser.add_argument(
        "--emulate-original-air-loader",
        action="store_true",
        help=(
            "Forensics only: reproduce FeatureFusion_04's station-file loader, which keeps the "
            "last row for an hour without filtering the station name."
        ),
    )
    parser.add_argument(
        "--emulate-missing-weather",
        action="store_true",
        help="Forensics only: use FeatureFusion_04's default Temp/RH/WS/WD values.",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--actual-output-dir",
        type=Path,
        help="Optional forensic directory for saving each API response.",
    )
    return parser.parse_args()


def read_api_key(env_file: Path) -> str:
    value = os.getenv("API_KEY", "")
    if value:
        return value
    if env_file.is_file():
        for raw_line in env_file.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if line.startswith("API_KEY="):
                value = line.split("=", 1)[1].strip()
                break
    if not value:
        raise RuntimeError("API_KEY is not set and was not found in --env-file")
    return value


def normalize_dataset_root(path: Path) -> tuple[Path, Path]:
    path = path.resolve()
    if (path / "1输入数据").is_dir() and (path / "2输出数据").is_dir():
        return path / "1输入数据", path / "2输出数据"
    nested = path / "输入输出数据"
    if (nested / "1输入数据").is_dir() and (nested / "2输出数据").is_dir():
        return nested / "1输入数据", nested / "2输出数据"
    test_input = path / "1数据" / "3测试数据"
    frame_output = path / "4测试结果" / "逐帧反演结果"
    if test_input.is_dir() and frame_output.is_dir():
        return test_input, frame_output
    raise FileNotFoundError(
        f"Cannot find either the legacy input/output layout or the 0917 test layout below {path}"
    )


def workbook_rows(path: Path) -> tuple[list[str], list[tuple[Any, ...]]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        sheet = workbook.active
        iterator = sheet.iter_rows(values_only=True)
        header = [str(value).strip() if value is not None else "" for value in next(iterator)]
        return header, list(iterator)
    finally:
        workbook.close()


def finite_number(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def load_air(path: Path) -> tuple[dict[tuple[str, str], list[float] | None], dict[str, Any]]:
    header, rows = workbook_rows(path)
    positions = {name: header.index(name) for name in ("名称", "时间", *AIR_FIELDS)}
    data: dict[tuple[str, str], list[float] | None] = {}
    duplicate_keys = 0
    missing_values = 0
    pm_inversions = 0
    for row in rows:
        name = str(row[positions["名称"]]).strip()
        hour = str(row[positions["时间"]]).strip()
        key = (name, hour)
        if key in data:
            duplicate_keys += 1
        values = [finite_number(row[positions[field]]) for field in AIR_FIELDS]
        if any(value is None for value in values):
            missing_values += sum(value is None for value in values)
            data[key] = None
            continue
        numeric = [float(value) for value in values if value is not None]
        if numeric[4] > numeric[5]:
            pm_inversions += 1
        data[key] = numeric
    return data, {
        "workbook": str(path),
        "rows": len(rows),
        "duplicate_station_hours": duplicate_keys,
        "missing_measurements": missing_values,
        "pm25_gt_pm10_rows": pm_inversions,
    }


def load_weather(path: Path) -> tuple[dict[str, list[float] | None], dict[str, Any]]:
    header, rows = workbook_rows(path)
    required = ("时间", *(source for _, source in WEATHER_FIELDS))
    positions = {name: header.index(name) for name in required}
    data: dict[str, list[float] | None] = {}
    duplicate_hours = 0
    missing_values = 0
    for row in rows:
        hour = str(row[positions["时间"]]).strip()
        if hour in data:
            duplicate_hours += 1
        values = [finite_number(row[positions[source]]) for _, source in WEATHER_FIELDS]
        if any(value is None for value in values):
            missing_values += sum(value is None for value in values)
            data[hour] = None
        else:
            data[hour] = [float(value) for value in values if value is not None]
    return data, {
        "workbook": str(path),
        "rows": len(rows),
        "duplicate_hours": duplicate_hours,
        "missing_measurements": missing_values,
    }


def period_key(path: Path, suffix: str) -> str:
    if not path.stem.endswith(suffix):
        raise ValueError(path)
    return path.stem[: -len(suffix)]


def discover_pairs(input_root: Path, output_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    raw_dir = input_root / "1雷达数据"
    raw = {period_key(path, "_84_PPI"): path for path in raw_dir.rglob("*_84_PPI.json")}
    expected = {period_key(path, "_inversion"): path for path in output_dir.rglob("*_inversion.json")}
    return raw, expected


def hour_key(period: str) -> str:
    return f"{period[:4]}-{period[4:6]}-{period[6:8]} {period[8:10]}"


def period_minute_iso(period: str) -> str:
    return f"{period[:4]}-{period[4:6]}-{period[6:8]}T{period[8:10]}:{period[10:12]}:00+08:00"


def eligible_period(period: str, air: dict[tuple[str, str], list[float] | None],
                    weather: dict[str, list[float] | None]) -> bool:
    hour = hour_key(period)
    station_values = [air.get((station, hour)) for station in AIR_IDENTIFIERS]
    if any(values is None for values in station_values) or weather.get(hour) is None:
        return False
    return all(values[4] <= values[5] for values in station_values if values is not None)


def evenly_spaced(items: list[str], count: int) -> list[str]:
    if count <= 0 or len(items) <= count:
        return items
    if count == 1:
        return [items[len(items) // 2]]
    positions = [round(index * (len(items) - 1) / (count - 1)) for index in range(count)]
    return [items[index] for index in dict.fromkeys(positions)]


def deduplicate_rays(rays: list[dict[str, Any]], policy: str) -> tuple[list[dict[str, Any]], int]:
    if policy == "none":
        return rays, 0
    if policy == "keep-first":
        seen: set[float] = set()
        output = []
        for ray in rays:
            angle = float(ray["HAngle"])
            if angle not in seen:
                output.append(ray)
                seen.add(angle)
    else:
        by_angle: dict[float, dict[str, Any]] = {}
        order: list[float] = []
        for ray in rays:
            angle = float(ray["HAngle"])
            if angle not in by_angle:
                order.append(angle)
            by_angle[angle] = ray
        output = [by_angle[angle] for angle in order]
    return output, len(rays) - len(output)


def build_request(period: str, rays: list[dict[str, Any]],
                  air: dict[tuple[str, str], list[float] | None],
                  weather: dict[str, list[float] | None],
                  emulate_original_air_loader: bool = False,
                  emulate_missing_weather: bool = False) -> dict[str, Any]:
    hour = hour_key(period)
    date = period_minute_iso(period)
    air_records = []
    for station, identifier in AIR_IDENTIFIERS.items():
        # Both delivered station workbooks contain all stations, ordered with
        # 东阳环保大楼 last. FeatureFusion_04 indexes only by hour, so its
        # original offline loader silently assigns that last row to both
        # configured stations. This switch exists only to diagnose reference
        # files produced by that path; normal API acceptance uses each AirSN's
        # own values.
        source_station = "东阳环保大楼" if emulate_original_air_loader else station
        values = air[(source_station, hour)]
        if values is None:
            raise ValueError(f"Missing air data for {station} at {hour}")
        air_records.append({
            "AirSN": identifier,
            "PeriodId": f"{period}_84",
            "Date": date,
            "AirArray": list(AIR_FIELDS),
            "ValueArray": values,
        })
    weather_values = [20.0, 60.0, 2.0, 180.0] if emulate_missing_weather else weather[hour]
    if weather_values is None:
        raise ValueError(f"Missing weather data at {hour}")
    return {
        "radar": {"complete": True, "expected_ray_count": len(rays), "rays": rays},
        "air_quality": air_records,
        "weather": [{
            "WeatherSN": WEATHER_IDENTIFIER,
            "PeriodId": f"{period}_84",
            "Date": date,
            "WeatherArray": [name for name, _ in WEATHER_FIELDS],
            "ValueArray": weather_values,
        }],
    }


def post_json(url: str, api_key: str, payload: dict[str, Any]) -> tuple[dict[str, Any], float, int, int]:
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": "application/json", "X-API-Key": api_key},
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            response_body = response.read()
    except urllib.error.HTTPError as error:
        response_body = error.read()
        raise RuntimeError(f"HTTP {error.code}: {response_body[:1000].decode('utf-8', 'replace')}") from error
    elapsed = time.perf_counter() - started
    return json.loads(response_body), elapsed, len(body), len(response_body)


@dataclass
class MetricComparison:
    values_compared: int = 0
    expected_nulls: int = 0
    actual_nulls: int = 0
    mask_mismatches: int = 0
    sum_abs_error: float = 0.0
    sum_squared_error: float = 0.0
    max_abs_error: float = 0.0
    outside_tolerance: int = 0

    def add(self, expected: Any, actual: Any, tolerance: float) -> None:
        expected_value = finite_number(expected)
        actual_value = finite_number(actual)
        if expected_value is None:
            self.expected_nulls += 1
        if actual_value is None:
            self.actual_nulls += 1
        if (expected_value is None) != (actual_value is None):
            self.mask_mismatches += 1
            return
        if expected_value is None:
            return
        difference = abs(expected_value - actual_value)
        self.values_compared += 1
        self.sum_abs_error += difference
        self.sum_squared_error += difference * difference
        self.max_abs_error = max(self.max_abs_error, difference)
        if difference > tolerance:
            self.outside_tolerance += 1

    def result(self) -> dict[str, Any]:
        count = self.values_compared
        return {
            "values_compared": count,
            "expected_nulls": self.expected_nulls,
            "actual_nulls": self.actual_nulls,
            "mask_mismatches": self.mask_mismatches,
            "mae": self.sum_abs_error / count if count else None,
            "rmse": math.sqrt(self.sum_squared_error / count) if count else None,
            "max_abs_error": self.max_abs_error if count else None,
            "outside_tolerance": self.outside_tolerance,
        }


@dataclass
class Aggregate:
    cases: int = 0
    exact_cases: int = 0
    failed_cases: list[dict[str, str]] = field(default_factory=list)
    api_seconds: list[float] = field(default_factory=list)
    processing_ms: list[float] = field(default_factory=list)
    request_bytes: list[int] = field(default_factory=list)
    response_bytes: list[int] = field(default_factory=list)
    metrics: dict[str, MetricComparison] = field(default_factory=lambda: {
        "AlphaArray": MetricComparison(),
        "PM25Array": MetricComparison(),
        "PM10Array": MetricComparison(),
    })
    angle_max_error: float = 0.0
    distance_max_error: float = 0.0
    row_shape_mismatches: int = 0
    value_shape_mismatches: int = 0
    duplicate_rays_removed: int = 0


def compare_case(expected: list[dict[str, Any]], actual: dict[str, Any], aggregate: Aggregate) -> bool:
    results = actual.get("results")
    if not isinstance(results, list) or len(results) != len(expected):
        aggregate.row_shape_mismatches += 1
        return False
    alpha_tolerance = 0.5 * 10 ** (-int(actual["grid"]["alpha_decimals"])) + 1e-12
    pm_tolerance = 0.5 * 10 ** (-int(actual["grid"]["pm_decimals"])) + 1e-12
    case_equal = True
    for expected_row, actual_row in zip(expected, results):
        angle_error = abs(float(expected_row["HAngle"]) - float(actual_row["HAngle"]))
        aggregate.angle_max_error = max(aggregate.angle_max_error, angle_error)
        if angle_error > 1e-9:
            case_equal = False
        expected_distance = expected_row["DistanceArray"]
        actual_distance = actual_row["DistanceArray"]
        if len(expected_distance) != len(actual_distance):
            aggregate.value_shape_mismatches += 1
            case_equal = False
            continue
        for expected_value, actual_value in zip(expected_distance, actual_distance):
            error = abs(float(expected_value) - float(actual_value))
            aggregate.distance_max_error = max(aggregate.distance_max_error, error)
            if error > 5e-7:
                case_equal = False
        for metric in aggregate.metrics:
            expected_values = expected_row[metric]
            actual_values = actual_row[metric]
            if len(expected_values) != len(actual_values):
                aggregate.value_shape_mismatches += 1
                case_equal = False
                continue
            comparison = aggregate.metrics[metric]
            before_mask = comparison.mask_mismatches
            before_outside = comparison.outside_tolerance
            tolerance = alpha_tolerance if metric == "AlphaArray" else pm_tolerance
            for expected_value, actual_value in zip(expected_values, actual_values):
                comparison.add(expected_value, actual_value, tolerance)
            if comparison.mask_mismatches != before_mask or comparison.outside_tolerance != before_outside:
                case_equal = False
    return case_equal


def distribution(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "median": None, "p95": None, "max": None}
    ordered = sorted(values)
    p95_index = math.ceil(0.95 * len(ordered)) - 1
    return {
        "min": ordered[0],
        "median": ordered[len(ordered) // 2],
        "p95": ordered[p95_index],
        "max": ordered[-1],
    }


def main() -> int:
    args = parse_args()
    input_root, output_dir = normalize_dataset_root(args.dataset_root)
    api_key = read_api_key(args.env_file)
    air_files = sorted((input_root / "2空气质量数据").glob("*.xlsx"))
    weather_files = sorted((input_root / "3气象数据").glob("*.xlsx"))
    if not air_files or not weather_files:
        raise FileNotFoundError("Air-quality or weather workbook is missing")
    air, air_profile = {}, []
    for air_file in air_files:
        values, profile = load_air(air_file)
        air.update(values)
        air_profile.append(profile)
    weather, weather_profile = load_weather(weather_files[0])
    raw, expected = discover_pairs(input_root, output_dir)
    paired = sorted(raw.keys() & expected.keys())
    eligible = [period for period in paired if eligible_period(period, air, weather)]
    if args.period:
        selected = args.period
        unavailable = [period for period in selected if period not in paired]
        invalid = [period for period in selected if period in paired and period not in eligible]
        if unavailable or invalid:
            raise ValueError(f"Unavailable periods={unavailable}; periods failing required input rules={invalid}")
    else:
        selected = evenly_spaced(eligible, args.max_cases)

    aggregate = Aggregate()
    case_results = []
    for index, period in enumerate(selected, start=1):
        print(f"[{index}/{len(selected)}] {period}", flush=True)
        try:
            rays = json.loads(raw[period].read_text(encoding="utf-8"))
            unique_rays, removed = deduplicate_rays(rays, args.deduplicate)
            aggregate.duplicate_rays_removed += removed
            payload = build_request(
                period,
                unique_rays,
                air,
                weather,
                emulate_original_air_loader=args.emulate_original_air_loader,
                emulate_missing_weather=args.emulate_missing_weather,
            )
            actual, elapsed, request_bytes, response_bytes = post_json(
                args.api_base.rstrip("/") + "/api/v2/inversions", api_key, payload
            )
            if args.actual_output_dir:
                args.actual_output_dir.mkdir(parents=True, exist_ok=True)
                (args.actual_output_dir / f"{period}_service.json").write_text(
                    json.dumps(actual, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
            reference = json.loads(expected[period].read_text(encoding="utf-8"))
            case_equal = compare_case(reference, actual, aggregate)
            aggregate.cases += 1
            aggregate.exact_cases += int(case_equal)
            aggregate.api_seconds.append(elapsed)
            aggregate.processing_ms.append(float(actual.get("processing_ms", 0)))
            aggregate.request_bytes.append(request_bytes)
            aggregate.response_bytes.append(response_bytes)
            case_results.append({
                "period": period,
                "matches_within_serialization_tolerance": case_equal,
                "raw_rays": len(rays),
                "submitted_rays": len(unique_rays),
                "duplicate_rays_removed": removed,
                "api_seconds": elapsed,
                "processing_ms": actual.get("processing_ms"),
                "valid_cells": actual.get("grid", {}).get("valid_cells"),
                "reference_axis": {
                    "angle_first": reference[0]["HAngle"],
                    "angle_last": reference[-1]["HAngle"],
                    "distance_first": reference[0]["DistanceArray"][0],
                    "distance_last": reference[0]["DistanceArray"][-1],
                },
                "service_axis": {
                    "angle_first": actual["results"][0]["HAngle"],
                    "angle_last": actual["results"][-1]["HAngle"],
                    "distance_first": actual["results"][0]["DistanceArray"][0],
                    "distance_last": actual["results"][0]["DistanceArray"][-1],
                },
            })
        except Exception as error:  # noqa: BLE001 - acceptance report must retain all case failures
            aggregate.failed_cases.append({"period": period, "error": str(error)})

    report = {
        "input_root": str(input_root),
        "output_root": str(output_dir),
        "source_profile": {
            "raw_files": len(raw),
            "reference_output_files": len(expected),
            "paired_periods": len(paired),
            "raw_without_reference_output": len(raw.keys() - expected.keys()),
            "reference_without_raw": len(expected.keys() - raw.keys()),
            "eligible_paired_periods": len(eligible),
            "air": air_profile,
            "weather": weather_profile,
        },
        "selection": {
            "method": "explicit" if args.period else "evenly-spaced-over-eligible-periods",
            "requested_cases": len(selected),
            "deduplicate_policy": args.deduplicate,
            "emulate_original_air_loader": args.emulate_original_air_loader,
            "emulate_missing_weather": args.emulate_missing_weather,
        },
        "comparison": {
            "completed_cases": aggregate.cases,
            "matches_within_serialization_tolerance": aggregate.exact_cases,
            "failed_cases": aggregate.failed_cases,
            "duplicate_rays_removed": aggregate.duplicate_rays_removed,
            "row_shape_mismatches": aggregate.row_shape_mismatches,
            "value_shape_mismatches": aggregate.value_shape_mismatches,
            "angle_max_abs_error": aggregate.angle_max_error,
            "distance_max_abs_error": aggregate.distance_max_error,
            "metrics": {name: values.result() for name, values in aggregate.metrics.items()},
        },
        "performance": {
            "api_seconds": distribution(aggregate.api_seconds),
            "server_processing_ms": distribution(aggregate.processing_ms),
            "request_bytes": distribution([float(value) for value in aggregate.request_bytes]),
            "response_bytes": distribution([float(value) for value in aggregate.response_bytes]),
        },
        "cases": case_results,
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if aggregate.cases == len(selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
