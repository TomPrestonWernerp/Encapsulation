"""Local model registry. Requests are routed by the already-required LidarSN."""
from __future__ import annotations

from pathlib import Path

from app.schemas import InversionRequest
from app.services.bundle import BundleError, strict_json
from app.services.inputs import InputContractError
from app.services.inversion import OriginalRuntime
from app.services.quzhou import QuzhouRuntime

RUNTIME_FACTORIES = {
    "dongyang_0917": OriginalRuntime,
    "quzhou_0920": QuzhouRuntime,
    "quzhou_1026": QuzhouRuntime,
}


class ModelRuntimeRegistry:
    def __init__(self, directory: str):
        root = Path(directory).resolve()
        if (root / "manifest.json").is_file():
            bundle_dirs = [root]
        elif root.is_dir():
            bundle_dirs = sorted(path for path in root.iterdir() if path.is_dir() and (path / "manifest.json").is_file())
        else:
            bundle_dirs = []
        if not bundle_dirs:
            raise BundleError(f"未在 {root} 发现模型包 manifest.json")

        self.runtimes = {}
        for bundle_dir in bundle_dirs:
            try:
                header = strict_json((bundle_dir / "manifest.json").read_bytes())
                adapter = header.get("runtime_adapter", "dongyang_0917")
                factory = RUNTIME_FACTORIES[adapter]
            except KeyError as exc:
                raise BundleError(f"不支持的 runtime_adapter: {header.get('runtime_adapter')}") from exc
            runtime = factory(str(bundle_dir))
            lidar_sn = runtime.manifest.lidar_sn
            if lidar_sn in self.runtimes:
                raise BundleError(f"多个模型包声明了相同 LidarSN: {lidar_sn}")
            self.runtimes[lidar_sn] = runtime

    def for_payload(self, payload: InversionRequest):
        lidar_sn = payload.radar.rays[0].LidarSN
        runtime = self.runtimes.get(lidar_sn)
        if runtime is None:
            raise InputContractError(
                f"未找到 LidarSN={lidar_sn} 对应的部署模型；请勿使用区域名猜测模型",
                [{"loc": ["radar", "rays", 0, "LidarSN"],
                  "message": "已部署 LidarSN: " + ", ".join(sorted(self.runtimes)),
                  "type": "unknown_lidar_model"}],
            )
        return runtime

    def compute(self, payload: InversionRequest, request_id: str, precision: int):
        return self.for_payload(payload).compute(payload, request_id, precision)

    def input_contracts(self):
        return [self.runtimes[key].input_contract() for key in sorted(self.runtimes)]

    def model_statuses(self):
        return [{
            "ready": True, "lidar_sn": runtime.manifest.lidar_sn,
            "region_id": runtime.manifest.region_id,
            "model_id": runtime.manifest.model_id,
            "runtime_adapter": runtime.manifest.runtime_adapter,
            "reviewed_by_algorithm_owner": runtime.manifest.reviewed_by_algorithm_owner,
            "assumptions": runtime.manifest.assumptions,
            "input_contract": runtime.input_contract(),
        } for _, runtime in sorted(self.runtimes.items())]
