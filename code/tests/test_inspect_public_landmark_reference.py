"""Trusted toy serialization fixtures; inspection never loads a pickle."""

import hashlib
import struct
from pathlib import Path

import numpy as np
import pytest

from inspect_public_landmark_reference import inspect_frame, inspect_pair, inspect_reference


def _write_payload(path: Path, payload: bytes) -> None:
    header = repr({"descr": "|O", "fortran_order": False, "shape": ()}).encode("ascii") + b"\n"
    path.write_bytes(b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + payload)


def test_trusted_two_point_dictionary_reports_counts_without_coordinates(tmp_path: Path) -> None:
    source, target = tmp_path / "source.npy", tmp_path / "target.npy"
    points = {"all": [(np.float64(0.125), np.float64(0.375)), (np.float64(2.25), np.float64(7.5))]}
    # np.save serializes this trusted in-test object; no np.load/unpickle is used.
    np.save(source, points)
    np.save(target, points)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    result = inspect_pair(source, target)
    assert result["status"] == "PASS"
    assert result["source"]["groups"] == {"all": 2}
    assert result["point_count_alignment"]
    assert result["semantic_correspondence"] == "NOT_VERIFIED_BY_STRUCTURE"
    assert "0.125" not in str(result) and "7.5" not in str(result)
    assert result["source"]["sha256"] == before == hashlib.sha256(source.read_bytes()).hexdigest()


def test_nonfinite_or_non_two_scalar_points_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "invalid.npy"
    np.save(path, {"all": [(np.float64(np.inf), np.float64(1.0))]})
    with pytest.raises(ValueError, match="nonfinite"):
        inspect_reference(path)
    np.save(path, {"all": [(np.float64(1.0), np.float64(2.0), np.float64(3.0))]})
    with pytest.raises(ValueError, match="two-scalar"):
        inspect_reference(path)


def test_untrusted_global_is_rejected_without_running_its_reduce(tmp_path: Path) -> None:
    path, marker = tmp_path / "untrusted.npy", tmp_path / "must_not_exist.txt"
    command = ('echo unsafe > "' + str(marker) + '"').encode("utf-8")
    payload = b"\x80\x03cos\nsystem\nX" + struct.pack("<I", len(command)) + command + b"\x85R."
    _write_payload(path, payload)
    with pytest.raises(ValueError, match="Unsupported GLOBAL"):
        inspect_reference(path)
    assert not marker.exists()


def test_unsupported_header_shapes_and_resource_limits_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "unsupported.npy"
    np.save(path, np.array([{"all": []}], dtype=object))
    with pytest.raises(ValueError, match="scalar object-array"):
        inspect_reference(path)
    path.write_bytes(b"\x93NUMPY\x02\x00" + b"x" * 20)
    with pytest.raises(ValueError, match="version 1.0"):
        inspect_reference(path)
    path.write_bytes(b"x" * (64 * 1024 + 1))
    with pytest.raises(ValueError, match="64 KiB"):
        inspect_reference(path)
    _write_payload(path, b"\x80\x03" + b"K\x00" * 4096 + b".")
    with pytest.raises(ValueError, match="operation limit"):
        inspect_reference(path)


def test_numeric_frame_reports_axis_metadata_and_inside_counts_without_coordinates(
    tmp_path: Path,
) -> None:
    reference, frame = tmp_path / "reference.npy", tmp_path / "frame.npz"
    np.save(reference, {"all": [(np.float64(0), np.float64(0)), (np.float64(2), np.float64(1))]})
    np.savez(frame, x=np.arange(3.0), y=np.arange(2.0), I=np.zeros((1, 2, 3)))
    result = inspect_frame(reference, frame)
    assert result["status"] == "PASS"
    assert result["axes"]["x"]["length"] == 3
    assert result["axes"]["y"]["step"] == 1
    assert result["image_shape"] == [1, 2, 3]
    assert result["landmarks_inside_extent"] == 2
    assert result["landmarks_outside_extent"] == 0
    assert result["coordinates_reported"] is False
    assert result["image_values_loaded"] is False
    assert result["actual_unit"] == "pending_from_provider"


def test_frame_outside_point_is_retained_as_warning_not_transformed(tmp_path: Path) -> None:
    reference, frame = tmp_path / "reference.npy", tmp_path / "frame.npz"
    np.save(reference, {"all": [(np.float64(-1), np.float64(0)), (np.float64(1), np.float64(1))]})
    np.savez(frame, x=np.arange(3.0), y=np.arange(2.0), I=np.zeros((2, 3)))
    result = inspect_frame(reference, frame)
    assert result["status"] == "WARNING"
    assert result["landmarks_inside_extent"] == result["landmarks_outside_extent"] == 1
    assert result["semantic_correspondence"] == "NOT_VERIFIED_BY_FRAME_CHECK"


def test_frame_object_dtype_shape_and_axis_limits_are_rejected(tmp_path: Path) -> None:
    reference, frame = tmp_path / "reference.npy", tmp_path / "frame.npz"
    np.save(reference, {"all": [(np.float64(0), np.float64(0))]})
    np.savez(frame, x=np.array([{}, {}], dtype=object), y=np.arange(2.0), I=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="Object"):
        inspect_frame(reference, frame)
    np.savez(
        frame, x=np.arange(2.0), y=np.arange(2.0), I=np.array([[{}, {}], [{}, {}]], dtype=object)
    )
    with pytest.raises(ValueError, match="Object"):
        inspect_frame(reference, frame)
    np.savez(frame, x=np.arange(3.0), y=np.arange(2.0), I=np.zeros((1, 2, 4)))
    with pytest.raises(ValueError, match="I shape"):
        inspect_frame(reference, frame)
    np.savez(frame, x=np.arange(4097.0), y=np.arange(2.0), I=np.zeros((2, 4097)))
    with pytest.raises(ValueError, match="4096"):
        inspect_frame(reference, frame)
