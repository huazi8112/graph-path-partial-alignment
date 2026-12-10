"""Synthetic admission checks; no published cells or landmark values are embedded."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from prepare_xenium_inputs import coordinate_digest, materialize_originals, prepare


def test_coordinate_digest_uses_canonical_float64_row_order() -> None:
    points = np.array([[1, 2], [3, 4]], dtype=">f8")
    expected = hashlib.sha256(struct.pack("<dddd", 1.0, 2.0, 3.0, 4.0)).hexdigest()
    assert coordinate_digest(points) == expected


def test_coordinate_digest_rejects_order_or_last_bit_change() -> None:
    points = np.array([[1.0, 2.0], [3.0, 4.0]])
    changed = points.copy()
    changed[0, 0] = np.nextafter(changed[0, 0], np.inf)
    assert coordinate_digest(points) != coordinate_digest(points[::-1])
    assert coordinate_digest(points) != coordinate_digest(changed)


def test_missing_input_binding_stops_before_creating_outputs(tmp_path: Path) -> None:
    manifest = tmp_path / "inputs.json"
    manifest.write_text('{"files": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="five distinct"):
        prepare(tmp_path, manifest)
    assert not (tmp_path / "geometry_input").exists()
    assert not (tmp_path / "reference_quarantine").exists()


def _records(original: Path) -> list[dict[str, str | int]]:
    names = [
        "sandbox.zarr.zip",
        *(f"Xenium_Breast_Cancer_{sample}_points.npy" for sample in ("Rep1", "Rep2")),
        *(f"Xenium_FFPE_Human_Breast_Cancer_{sample}_cells.csv.gz" for sample in ("Rep1", "Rep2")),
    ]
    original.mkdir()
    payload = b"invented fixture; not a real archive or observation"
    records: list[dict[str, str | int]] = []
    for name in names:
        (original / name).write_bytes(payload)
        records.append(
            {
                "path": "data/raw/" + name,
                "family": "xenium",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return records


def test_duplicate_binding_does_not_substitute_for_missing_file(tmp_path: Path) -> None:
    records = _records(tmp_path / "original")
    records[-1] = records[-2]
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps({"files": records}), encoding="utf-8")
    with pytest.raises(ValueError, match="five distinct"):
        prepare(tmp_path, manifest)


def test_corrupted_bytes_are_rejected_before_archive_decode(tmp_path: Path) -> None:
    records = _records(tmp_path / "original")
    (tmp_path / "original/sandbox.zarr.zip").write_bytes(b"modified fixture")
    manifest = tmp_path / "inputs.json"
    manifest.write_text(json.dumps({"files": records}), encoding="utf-8")
    with pytest.raises(ValueError, match="Broken intake identity"):
        prepare(tmp_path, manifest)
    assert not (tmp_path / "geometry_input").exists()


def test_materialized_provider_inputs_are_exact_and_reused_without_overwrite(
    tmp_path: Path,
) -> None:
    provider = tmp_path / "provider"
    provider.mkdir()
    source = provider / "example.bin"
    source.write_bytes(b"synthetic provider container")
    original = tmp_path / "intake/original"
    materialize_originals({source.name: source}, original)
    copied = original / source.name
    assert copied.read_bytes() == source.read_bytes()
    materialize_originals({source.name: source}, original)
    copied.write_bytes(b"changed local bytes")
    with pytest.raises(ValueError, match="differs"):
        materialize_originals({source.name: source}, original)
    assert copied.read_bytes() == b"changed local bytes"
    assert source.read_bytes() == b"synthetic provider container"
    with pytest.raises(ValueError, match="plain file names"):
        materialize_originals({"../escape.bin": source}, original)
    assert not (original.parent / "escape.bin").exists()
