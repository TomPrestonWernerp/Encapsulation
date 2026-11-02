"""Reject incomplete/mixed releases and preserve the supplied density behavior."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from app.services.bundle import BundleError
from app.services.quzhou import QuzhouManifest, QuzhouRuntime, load_quzhou_bundle, SOURCE_DIR_1026
from scripts.compare_quzhou_reference import compare

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def runtime():
    return QuzhouRuntime(str(ROOT / "model_bundles/quzhou"))


def test_supplied_sources_are_byte_identical_and_new_bundle_is_versioned():
    source = json.loads((SOURCE_DIR_1026 / "source_manifest.json").read_text(encoding="utf-8"))
    for name, sha in source["sha256"].items():
        assert hashlib.sha256((SOURCE_DIR_1026 / name).read_bytes()).hexdigest() == sha
    manifest, _, _, _ = load_quzhou_bundle(str(ROOT / "model_bundles/quzhou"))
    assert manifest.runtime_adapter == "quzhou_1026"
    assert manifest.config["K_PM25_MAX"] == 9
    assert manifest.config["MOLECULAR_EXTINCTION_1550NM"] == 3.6e-4


def test_old_adapter_does_not_accept_new_density_assets():
    raw = json.loads((ROOT / "model_bundles/quzhou/manifest.json").read_text(encoding="utf-8"))
    raw["runtime_adapter"] = "quzhou_0920"
    with pytest.raises(ValueError, match="资产"):
        QuzhouManifest.model_validate(raw)


@pytest.mark.parametrize("broken", ["missing", "hash", "nonfinite", "axis"])
def test_invalid_density_asset_prevents_readiness(tmp_path, broken):
    bundle = tmp_path / "quzhou"
    shutil.copytree(ROOT / "model_bundles/quzhou", bundle)
    path = bundle / "density_radial_profile.json"
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    if broken == "missing":
        path.unlink()
    elif broken == "hash":
        path.write_text("{}", encoding="utf-8")
    else:
        data = json.loads(path.read_text(encoding="utf-8"))
        if broken == "nonfinite":
            data["G_pm25"][0] = None
        else:
            data["r_km"][1] = data["r_km"][0]
        path.write_text(json.dumps(data), encoding="utf-8")
        manifest["files"]["density"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(BundleError):
        load_quzhou_bundle(str(bundle))


def test_sparse_frame_uses_unity_for_unsupported_angles_and_preserves_nulls(runtime):
    inverter = runtime.grid.GridInverter(model_type="pretrain")
    values = np.full((250, 500), np.nan)
    values[:, 100] = 10
    before = values.copy()
    pm25, pm10, mode = inverter._apply_frame_density_debias(values.copy(), values.copy(), inverter.distances)
    # 1026's 2D builder always returns an array, even at low coverage. The
    # comment describing a coverage-triggered static fallback is out of date.
    assert mode == "frame2d"
    np.testing.assert_array_equal(np.isnan(pm25), np.isnan(before))
    np.testing.assert_array_equal(np.isnan(pm10), np.isnan(before))
    np.testing.assert_allclose(pm25[:, 100], 10)
    np.testing.assert_allclose(pm10[:, 100], 10)
    factor = inverter._build_flat_factor_2d(before, inverter.distances)
    np.testing.assert_array_equal(factor[:, 400], 1)


def test_full_frame_factors_leave_training_anchor_cells_unchanged(runtime):
    inverter = runtime.grid.GridInverter(model_type="pretrain")
    values = np.repeat(np.linspace(5, 50, 250)[:, None], 500, axis=1)
    pm25, pm10, mode = inverter._apply_frame_density_debias(values.copy(), values.copy(), inverter.distances)
    assert mode == "frame2d"
    for name, station in runtime.manifest.config["STATIONS"].items():
        sector = runtime.manifest.config["TRAINING_STATION_SECTORS"][name]
        r = np.abs(inverter.distances - station["distance"]) <= 0.15
        a = (inverter.angles >= sector["sector_start"]) & (inverter.angles <= sector["sector_end"])
        np.testing.assert_array_equal(pm25[np.ix_(r, a)], values[np.ix_(r, a)])
        np.testing.assert_array_equal(pm10[np.ix_(r, a)], values[np.ix_(r, a)])


def test_reference_comparison_rejects_truncated_arrays():
    row = {"HAngle": 0, "DistanceArray": [0, 1], "AlphaArray": [1, 2],
           "PM25Array": [3, 4], "PM10Array": [5, 6]}
    truncated = deepcopy(row)
    truncated["PM25Array"].pop()
    assert not compare([row], [truncated], 0.0001)["passed"]
