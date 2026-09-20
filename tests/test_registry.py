from types import SimpleNamespace
import hashlib
import json
from pathlib import Path

import pytest

from app.schemas import InversionRequest
from app.services.inputs import InputContractError
from app.services.registry import ModelRuntimeRegistry
from app.services.quzhou import QuzhouManifest, SOURCE_DIR
from tests.test_inversion import sample_payload


def fake_registry():
    registry = ModelRuntimeRegistry.__new__(ModelRuntimeRegistry)
    registry.runtimes = {
        "TEST-LIDAR": SimpleNamespace(
            manifest=SimpleNamespace(model_id="test-model"),
            input_contract=lambda: {"lidar_sn": "TEST-LIDAR"},
        )
    }
    return registry


def test_existing_lidar_sn_selects_model_without_region_field():
    payload = InversionRequest.model_validate(sample_payload())
    assert set(payload.model_dump()) == {"radar", "air_quality", "weather"}
    assert fake_registry().for_payload(payload).manifest.model_id == "test-model"


def test_unknown_lidar_sn_is_rejected_with_deployed_ids():
    raw = sample_payload()
    for ray in raw["radar"]["rays"]:
        ray["LidarSN"] = "UNKNOWN-LIDAR"
    payload = InversionRequest.model_validate(raw)
    with pytest.raises(InputContractError, match="UNKNOWN-LIDAR") as error:
        fake_registry().for_payload(payload)
    assert error.value.details[0]["type"] == "unknown_lidar_model"
    assert "TEST-LIDAR" in error.value.details[0]["message"]


def test_quzhou_sources_and_manifest_are_pinned():
    source_manifest = json.loads((SOURCE_DIR / "source_manifest.json").read_text(encoding="utf-8"))
    assert len(source_manifest["sha256"]) == 19
    for name, expected in source_manifest["sha256"].items():
        assert hashlib.sha256((SOURCE_DIR / name).read_bytes()).hexdigest() == expected
    root = Path(__file__).resolve().parents[1]
    manifest = QuzhouManifest.model_validate_json((root / "model_bundles" / "quzhou" / "manifest.json").read_bytes())
    assert manifest.lidar_sn == "ZJQZKC_330803_06_01"
    assert manifest.config["FEATURE_DIM_BY_TYPE"] == {"A": 18, "B": 18, "C": 16}
