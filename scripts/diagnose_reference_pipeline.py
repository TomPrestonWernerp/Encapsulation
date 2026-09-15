"""Replay the delivered local PKL inputs through the unchanged 09 source.

Only run on the owner's trusted offline artifacts: pickle is executable input.
This diagnostic never trains, changes weights, or replaces API results.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
from types import MethodType
import pickle
import numpy as np

from app.services.inversion import OriginalRuntime
from app.schemas import InversionRequest
from scripts.compare_reference_outputs import (
    normalize_dataset_root, load_air, load_weather, discover_pairs,
    deduplicate_rays, build_request,
)


def difference(expected, actual):
    a, b = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    if a.shape != b.shape:
        return {"shape_equal": False, "expected": list(a.shape), "actual": list(b.shape)}
    valid = np.isfinite(a) & np.isfinite(b)
    delta = np.abs(a[valid] - b[valid])
    return {"shape_equal": True, "shape": list(a.shape),
            "equal_including_nan": bool(np.array_equal(a, b, equal_nan=True)),
            "expected_invalid": int((~np.isfinite(a)).sum()),
            "actual_invalid": int((~np.isfinite(b)).sum()),
            "mask_differences": int((np.isfinite(a) != np.isfinite(b)).sum()),
            "compared_values": int(valid.sum()),
            "mae": float(delta.mean()) if delta.size else None,
            "max_absolute_error": float(delta.max()) if delta.size else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(".."))
    parser.add_argument("--period", default="20251101000544")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    offline = root / "代码输出" / "代码输出"
    period = args.period
    stamp = f"{period[:4]}-{period[4:6]}-{period[6:8]} {period[8:10]}:{period[10:12]}:{period[12:14]}"
    print("Loading delivered processed records", flush=True)
    with (offline / "processed_data.pkl").open("rb") as f:
        stored = pickle.load(f)
    records = [r for r in stored["data"] if str(r["time"]) == stamp]
    normalization = stored["normalization"]
    del stored
    gc.collect()
    if len(records) != 2:
        raise ValueError(f"Expected two records; found {len(records)}")
    print("Loading delivered reference grid", flush=True)
    with (offline / "grid_inversion_pretrain.pkl").open("rb") as f:
        stored = pickle.load(f)
    reference = next(r for r in stored["results"] if str(r["time"]) == stamp)
    del stored
    gc.collect()
    runtime = OriginalRuntime(str(root / "Encapsulation" / "model_bundle"))

    def replay():
        inv = runtime.grid.GridInverter(model_type="pretrain")
        inv.normalization = runtime.normalization
        inv.model_pretrain = runtime.models["pretrained"]
        for rec in records:
            tag = "A" if rec["station_name"] == "东阳环保大楼" else "B"
            for attr, key in [("station_features", "station_features"),
                              ("sector_signal", "sector_signal"),
                              ("station_pm25", "PM25"), ("station_pm10", "PM10")]:
                setattr(inv, f"{attr}_{tag}", rec[key])
        inv.load_station_data_for_time = MethodType(lambda self, when: True, inv)
        return inv.run_grid_inversion(records[0], records[0]["time"])

    print("Replaying original source twice without training", flush=True)
    first, second = replay(), replay()
    fields = ["alpha_grid", "pm25_grid", "pm10_grid", "S_grid", "k_pm25_grid", "k_pm10_grid"]
    dataset = normalize_dataset_root(root / "输入输出数据")
    raw, outputs = discover_pairs(dataset)
    rays = json.loads(raw[period].read_text(encoding="utf-8"))
    unique, removed = deduplicate_rays(rays, "keep-first")
    air_file = sorted((dataset / "1输入数据" / "2空气质量数据").glob("*.xlsx"))[0]
    weather_file = sorted((dataset / "1输入数据" / "3气象数据").glob("*.xlsx"))[0]
    air, _ = load_air(air_file)
    weather, _ = load_weather(weather_file)
    payload = InversionRequest.model_validate(build_request(period, unique, air, weather))
    captured = {}
    original_run = runtime.grid.GridInverter.run_grid_inversion

    def capture(instance, radar_data, when):
        captured["signals"] = radar_data["radar_signal"].copy()
        captured["features_a"] = instance.station_features_A.copy()
        captured["features_b"] = instance.station_features_B.copy()
        result = original_run(instance, radar_data, when)
        captured["grid"] = result
        return result

    runtime.grid.GridInverter.run_grid_inversion = capture
    print("Replaying API adapter with matched raw and workbook inputs", flush=True)
    try:
        actual = runtime.compute(payload, "diagnostic", 4)
    finally:
        runtime.grid.GridInverter.run_grid_inversion = original_run
    ref_json = json.loads(outputs[period].read_text(encoding="utf-8"))
    export_compare = {}
    for field, key in [("alpha_grid", "AlphaArray"), ("pm25_grid", "PM25Array"), ("pm10_grid", "PM10Array")]:
        exported = np.asarray([row[key] for row in ref_json], dtype=float).T
        export_compare[key] = difference(np.round(reference[field], 4), exported)
    report = {
        "period": period, "no_training": True, "duplicate_rays_removed": removed,
        "model_sha256": hashlib.sha256(runtime.paths["pretrained"].read_bytes()).hexdigest(),
        "normalization": {k: difference(normalization[k], runtime.normalization[k]) for k in normalization},
        "corrected_signal_vs_offline": difference(records[0]["radar_signal"], captured["signals"]),
        "station_features": {r["station_name"]: difference(r["station_features"], captured["features_a" if r["station_name"] == "东阳环保大楼" else "features_b"]) for r in records},
        "repeat_original_source": {k: difference(first[k], second[k]) for k in fields},
        "adapter_vs_original_source": {k: difference(first[k], captured["grid"][k]) for k in fields},
        "original_source_vs_delivered_pkl": {k: difference(reference[k], first[k]) for k in fields},
        "reference_json_vs_delivered_pkl_rounded": export_compare,
        "keys_only_in_reference": sorted(set(reference) - set(first)),
        "keys_only_in_current_source": sorted(set(first) - set(reference)),
        "source_distance_endpoints": [float(reference["distances"][0]), float(reference["distances"][-1])],
        "json_distance_endpoints": [ref_json[0]["DistanceArray"][0], ref_json[0]["DistanceArray"][-1]],
        "api_model_id": actual["algorithm"]["model_id"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
