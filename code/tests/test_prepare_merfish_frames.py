"""Synthetic provider bindings verify frame reconstruction and evaluation isolation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from prepare_merfish_frames import prepare_frames
from verify_merfish_density_frame import expected_axes, reconstruct_density


@pytest.fixture
def frame_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    package, resources, prepared = (tmp_path / name for name in ("code", "providers", "new_run"))
    (package / "code/configs").mkdir(parents=True)
    (package / "code/scripts").mkdir()
    (package / "code/scripts/verify_merfish_density_frame.py").write_text(
        "formula", encoding="utf-8"
    )
    admission = prepared / "runs/quality/merfish_expression_acquisition_001"
    (admission / "validated_inputs").mkdir(parents=True)
    (admission / "input_admission_status.json").write_text(
        json.dumps({"counts_and_coordinate_views": "PASS"}), encoding="utf-8"
    )
    roles, pins, outputs = [], [], {}
    for side in ("source", "target"):
        sample = side + "_fixture"
        path = admission / "validated_inputs" / (sample + "_rows.npz")
        np.savez_compressed(path, coordinates=np.array([[1000.0, 1000.0], [7000.0, 5000.0]]))
        outputs[path.relative_to(prepared).as_posix()] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        folder = "runs/quality/biological_reference_admission_001/reference_quarantine"
        frame = f"{folder}/{side}_density_frame.npz"
        roles.append({"side": side, "sample": sample, "frame_path": frame})
        relative = frame.replace("_density_frame.npz", "_structural_landmarks.npy")
        reference = resources / relative
        reference.parent.mkdir(parents=True, exist_ok=True)
        # Intentionally not a decodable NPY. Preparation must copy/hash inert bytes;
        # only the separate post-fit evaluator may decode coordinate values.
        reference.write_bytes(b"opaque fake reference fixture")
        pins.append(
            {
                "path": relative,
                "bytes": reference.stat().st_size,
                "sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
            }
        )
    (admission / "input_admission_summary.json").write_text(
        json.dumps([{"outputs": outputs}]), encoding="utf-8"
    )
    (package / "code/configs/merfish_expression_input_roles_v1.json").write_text(
        json.dumps({"table_roles": roles}), encoding="utf-8"
    )
    (package / "code/configs/merfish_frame_sources.json").write_text(
        json.dumps(
            {
                "files": pins,
                "raster": {"dx": 15.0, "expand": 1.1, "blur": 1.5},
                "pairing_basis": "synthetic test schema",
            }
        ),
        encoding="utf-8",
    )
    return package, resources, prepared


def test_frames_conserve_count_without_decoding_evaluation_coordinates(
    frame_inputs: tuple[Path, Path, Path]
) -> None:
    package, resources, prepared = frame_inputs
    result = prepare_frames(package, resources, prepared, native_source="reconstruct")
    assert result["reference_coordinates_decoded"] is False
    for row in result["frames"]:
        assert row["cells"] == 2
        assert row["total_cell_weight"] == pytest.approx(2, abs=1e-13)
        with np.load(prepared / row["path"], allow_pickle=False) as data:
            assert data["I"].shape == (1, len(data["y"]), len(data["x"]))
    with pytest.raises(FileExistsError):
        prepare_frames(package, resources, prepared, native_source="reconstruct")


def test_changed_count_coordinate_view_stops_before_writing_density(
    frame_inputs: tuple[Path, Path, Path]
) -> None:
    package, resources, prepared = frame_inputs
    rows = (
        prepared
        / "runs/quality/merfish_expression_acquisition_001/validated_inputs/source_fixture_rows.npz"
    )
    rows.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        prepare_frames(package, resources, prepared, native_source="reconstruct")
    assert not (prepared / "runs/quality/biological_reference_admission_001").exists()


def test_changed_public_reference_is_rejected_before_preparation(
    frame_inputs: tuple[Path, Path, Path]
) -> None:
    package, resources, prepared = frame_inputs
    ref = next(resources.rglob("*.npy"))
    ref.write_bytes(b"changed")
    with pytest.raises(ValueError, match="identity differs"):
        prepare_frames(package, resources, prepared, native_source="reconstruct")
    assert not (prepared / "runs/quality/biological_reference_admission_001").exists()


def test_default_provider_mode_preserves_exact_native_npz_bytes(
    frame_inputs: tuple[Path, Path, Path]
) -> None:
    package, resources, prepared = frame_inputs
    config_path = package / "code/configs/merfish_frame_sources.json"
    pins = json.loads(config_path.read_text("utf-8"))
    pins["raster"].update(axis_atol=1e-8, pixel_atol=1e-10, relative_l2_atol=1e-10)
    pins["density_files"] = []
    coordinates = np.array([[1000.0, 1000.0], [7000.0, 5000.0]])
    x, y = expected_axes(coordinates, 15, 1.1)
    image = reconstruct_density(coordinates, x, y, 15, 1.5) * (1 + np.finfo(float).eps)
    for side in ("source", "target"):
        relative = (
            "runs/quality/biological_reference_admission_001/reference_quarantine/"
            + side
            + "_density_frame.npz"
        )
        path = resources / relative
        np.savez_compressed(path, x=x, y=y, I=image[None])
        pins["density_files"].append(
            {
                "side": side,
                "path": relative,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    config_path.write_text(json.dumps(pins), encoding="utf-8")
    result = prepare_frames(package, resources, prepared)
    assert result["native_density_mode"] == "provider"
    for pin in pins["density_files"]:
        assert (prepared / pin["path"]).read_bytes() == (resources / pin["path"]).read_bytes()
    assert all(row["centroid_bridge"]["status"] == "PASS" for row in result["frames"])
