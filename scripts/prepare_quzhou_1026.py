"""Offline import of the trusted 1026 delivery; never import its executable config."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import operator
from pathlib import Path
import pickle
import shutil

from scripts.export_statistics import safe_values


def constant(node, values):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [constant(x, values) for x in node.elts]
    if isinstance(node, ast.Dict):
        return {constant(k, values): constant(v, values) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -constant(node.operand, values)
    if isinstance(node, ast.BinOp):
        operation = {ast.Add: operator.add, ast.Sub: operator.sub,
                     ast.Mult: operator.mul, ast.Div: operator.truediv}[type(node.op)]
        return operation(constant(node.left, values), constant(node.right, values))
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "math" and node.attr == "pi":
        return math.pi
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "int" and len(node.args) == 1 and not node.keywords:
        return int(constant(node.args[0], values))
    raise ValueError("Not a static constant")


def read_config(path):
    values = {}
    for node in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                values[node.targets[0].id] = constant(node.value, values)
            except (ValueError, KeyError, TypeError):
                pass  # Paths, imports, calls, comprehensions and side effects are never executed.
    values["STATIONS"] = {k: v for k, v in values["MICROSTATIONS"].items() if v["type"] == "train"}
    return values


def write_json(path, value):
    path.write_text(json.dumps(safe_values(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def prepare(source, target, source_target, previous_manifest):
    target.mkdir(parents=True, exist_ok=False)
    source_target.mkdir(parents=True, exist_ok=False)
    code, intermediate = source / "2代码", source / "3中间结果"
    hashes = {}
    for path in sorted(code.iterdir()):
        if path.is_file() and path.suffix in {".py", ".md", ".txt"}:
            shutil.copyfile(path, source_target / path.name)
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    write_json(source_target / "source_manifest.json", {"delivery": "quzhou-1026", "sha256": hashes})
    old = json.loads(previous_manifest.read_text(encoding="utf-8"))
    config = read_config(code / "config.py")
    for name, station in config["STATIONS"].items():
        for key in ("air_sn", "legacy_air_sn"):
            station[key] = old["config"]["STATIONS"][name][key]
    # The owner supplied this local training metadata; explicit CLI opt-in is required.
    with (intermediate / "processed_data.pkl").open("rb") as stream:
        normalization = pickle.load(stream)["metadata"]["normalization"]
    norm = {k: normalization[k] for k in ("signal_mean", "signal_std")}
    for output, key in (("feature_mean_by_type", "mean"), ("feature_std_by_type", "std")):
        norm[output] = {kind: data[key] for kind, data in normalization["feature_by_type"].items()}
    write_json(target / "normalization.json", norm)
    for src, dest in (("calibration_params.json", "calibration.json"),
                      ("blocked_angles.json", "blocked_angles.json"),
                      ("density_radial_profile.json", "density_radial_profile.json"),
                      ("pretrained_combined.pth", "pretrained_combined.pth")):
        if src.endswith(".json"):
            write_json(target / dest, json.loads((intermediate / src).read_text(encoding="utf-8")))
        else:
            shutil.copyfile(intermediate / src, target / dest)
    files = {}
    for name, filename in (("normalization", "normalization.json"), ("calibration", "calibration.json"),
                           ("blocked", "blocked_angles.json"), ("density", "density_radial_profile.json"),
                           ("pretrained", "pretrained_combined.pth")):
        files[name] = {"file": filename, "sha256": hashlib.sha256((target / filename).read_bytes()).hexdigest()}
    old.update(runtime_adapter="quzhou_1026", model_id="quzhou-pretrain-20261026", config=config, files=files)
    old["assumptions"].extend([
        "1026 交付启用二维逐帧浓度径向去偏；无足够数据的角度因子取1。AlphaArray 保留物理消光，不随 PM 去偏重算。",
        "使用 1026 配套权重、训练 metadata.normalization、标定、遮挡和密度资产；未重新训练或重新拟合。",
    ])
    write_json(target / "manifest.json", old)
    write_json(target / "provenance.json", {
        "delivery": "quzhou-1026", "config_policy": "static AST constants only; no config execution",
        "normalization_source": "3中间结果/processed_data.pkl:metadata.normalization",
        "source_assets_sha256": {name: hashlib.sha256((intermediate / name).read_bytes()).hexdigest()
                                  for name in ("processed_data.pkl", "calibration_params.json", "blocked_angles.json",
                                               "density_radial_profile.json", "pretrained_combined.pth")},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-output-dir", type=Path, required=True)
    parser.add_argument("--previous-manifest", type=Path, required=True)
    parser.add_argument("--i-trust-these-files", action="store_true", required=True)
    args = parser.parse_args()
    prepare(args.source_root, args.output_dir, args.source_output_dir, args.previous_manifest)
    print("Imported 1026 sources and training assets; no training or config execution.")


if __name__ == "__main__":
    main()
