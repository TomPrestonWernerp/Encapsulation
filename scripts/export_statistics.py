"""Offline converter for algorithm-owner supplied, trusted pickle assets. NEVER expose as an API."""
import argparse
import json
import math
from pathlib import Path
import pickle
import numpy as np


def safe_values(value):
    if isinstance(value, np.ndarray):
        return safe_values(value.tolist())
    if isinstance(value, np.generic):
        return safe_values(value.item())
    if isinstance(value, dict):
        return {str(k): safe_values(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe_values(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"不支持转换 {type(value).__name__}")


def main():
    p = argparse.ArgumentParser(description="仅处理你信任的算法方本地文件；pickle 可能执行代码")
    p.add_argument("--processed-pkl", required=True)
    p.add_argument("--calibration-pkl", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--i-trust-these-files", action="store_true", required=True)
    args = p.parse_args()
    # This explicit, offline opt-in must not be replaced with a public upload endpoint.
    with Path(args.processed_pkl).open("rb") as f:
        processed = pickle.load(f)
    with Path(args.calibration_pkl).open("rb") as f:
        calibration = pickle.load(f)
    normalization = processed["normalization"]
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=False)
    for name, data in (("normalization", normalization), ("calibration", calibration)):
        with (root / (name + ".json")).open("x", encoding="utf-8") as f:
            json.dump(safe_values(data), f, ensure_ascii=False, indent=2, allow_nan=False)
    print("已导出训练统计量和标定 JSON；未生成模型、未重新拟合统计量。请运行 check_bundle 验证。")


if __name__ == "__main__":
    main()
