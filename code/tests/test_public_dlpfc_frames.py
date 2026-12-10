"""Independent coordinate, identity-join and no-overwrite checks for public native frames."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from prepare_dlpfc_frames import bind_frame, prepare_frames, read_positions


def test_duplicate_native_barcodes_rejected(tmp_path: Path) -> None:
    path = tmp_path / "positions.csv"
    path.write_text("A,1,1,2,10,20\nA,1,3,4,30,40\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unique native barcodes"):
        read_positions(path)


def _small_frame(tmp_path: Path) -> tuple[dict[str, Path], Any]:
    h5py = pytest.importorskip("h5py", reason="public HDF5 frame fixture needs input profile")
    positions = tmp_path / "tissue_positions_list.txt"
    positions.write_text("B,1,3,4,30,40\nA,1,1,2,10,20\n", encoding="utf-8")
    scale = tmp_path / "scalefactors_json.json"
    scale.write_text(json.dumps({"tissue_hires_scalef": 0.5, "tissue_lowres_scalef": 0.25}))
    image = tmp_path / "151673_tissue_hires_image.png"
    Image.new("RGB", (80, 80)).save(image)
    h5 = tmp_path / "151673_preprocessed.h5"
    with h5py.File(h5, "w") as handle:
        obs = handle.create_group("obs")
        obs["_index"] = np.asarray([b"A.8", b"B.8"])
        obs["array_row"], obs["array_col"] = [1, 3], [2, 4]
        obs["in_tissue"], obs["discard"] = [1, 1], [0, 0]
        handle.create_group("obsm")["spatial"] = [[5.0, 2.5], [10.0, 7.5]]
    return {path.name: path for path in [positions, scale, image, h5]}, h5py


def test_public_frames_join_by_barcode_not_csv_order(tmp_path: Path) -> None:
    paths, h5py = _small_frame(tmp_path)
    result = bind_frame("151673", paths, tmp_path, h5py)
    with np.load(tmp_path / "151673_native_frame.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["h5_rows"], [0, 1])
        np.testing.assert_array_equal(arrays["barcode"], ["A", "B"])
        np.testing.assert_array_equal(arrays["xy_hires"], [[10, 5], [20, 15]])
    assert result["h5_vs_documented_lowres_pixel_max_difference"] == 0
    with pytest.raises(FileExistsError):
        bind_frame("151673", paths, tmp_path, h5py)


def test_lattice_mismatch_rejected(tmp_path: Path) -> None:
    paths, h5py = _small_frame(tmp_path)
    positions = paths["tissue_positions_list.txt"]
    positions.write_text("B,1,3,4,30,40\nA,1,9,2,10,20\n", encoding="utf-8")
    with pytest.raises(ValueError, match="array or tissue flag mismatch"):
        bind_frame("151673", paths, tmp_path, h5py)
    assert not (tmp_path / "151673_native_frame.npz").exists()


def test_frame_output_refuses_existing_directory_before_input_reads(tmp_path: Path) -> None:
    with pytest.raises(FileExistsError, match="already exists"):
        prepare_frames(tmp_path / "absent_inputs", tmp_path)
