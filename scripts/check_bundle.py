"""python -m scripts.check_bundle [--directory model_bundle]"""
import argparse
import json
import os
from app.services.inversion import OriginalRuntime


def main():
    parser = argparse.ArgumentParser(description="严格检查模型配置、资产散列和权重结构；不做模型精度验收")
    parser.add_argument("--directory", default=os.getenv("MODEL_BUNDLE_DIR", "model_bundle"))
    args = parser.parse_args()
    try:
        runtime = OriginalRuntime(args.directory)
    except Exception as exc:
        print(json.dumps({"ready": False, "reason": str(exc)}, ensure_ascii=False, indent=2))
        return 1
    print(json.dumps({"ready": True, "model_id": runtime.manifest.model_id,
                      "bundle_sha256": runtime.bundle_sha}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
