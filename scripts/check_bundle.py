"""python -m scripts.check_bundle [--directory model_bundles]"""
import argparse
import json
import os
from app.services.registry import ModelRuntimeRegistry


def main():
    parser = argparse.ArgumentParser(description="严格检查模型配置、资产散列和权重结构；不做模型精度验收")
    parser.add_argument("--directory", default=os.getenv("MODEL_BUNDLE_DIR", "model_bundles"))
    args = parser.parse_args()
    try:
        registry = ModelRuntimeRegistry(args.directory)
    except Exception as exc:
        print(json.dumps({"ready": False, "reason": str(exc)}, ensure_ascii=False, indent=2))
        return 1
    models = [{"lidar_sn": runtime.manifest.lidar_sn,
               "region_id": runtime.manifest.region_id,
               "model_id": runtime.manifest.model_id,
               "runtime_adapter": runtime.manifest.runtime_adapter,
               "bundle_sha256": runtime.bundle_sha}
              for _, runtime in sorted(registry.runtimes.items())]
    print(json.dumps({"ready": True, "model_count": len(models), "models": models},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
