"""Receiver fractions distinguish selected identity mass from all received mass."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from paper2_alignment import endpoint_figure_inputs as inputs
from paper2_alignment.endpoint_figure_inputs import receiver_values


def test_fraction_uses_identity_join_and_receiver_specific_denominator() -> None:
    plan = np.asarray([[0.1, 0.2, 0.0], [0.3, 0.4, 0.0]])
    covered, fraction, identity = receiver_values(
        plan, np.asarray([10, 20]), np.asarray([20, 10, 30])
    )
    np.testing.assert_array_equal(covered, [True, True, False])
    np.testing.assert_allclose(fraction, [0.75, 1 / 3, np.nan], equal_nan=True)
    assert identity == 0.5


def test_external_provider_keeps_raw_h5_outside_scientific_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two sections and seven methods retain every receiver array with separate roots."""
    resource, provider = tmp_path / "results", tmp_path / "provider"
    run = resource / "runs/research/endpoint_full_baselines_001"
    run.mkdir(parents=True)
    sections = ["151674", "151670"]
    methods = ["method_" + str(i) for i in range(7)]
    (run / "config.json").write_text(json.dumps({"sections": sections, "methods": methods}))
    columns = np.arange(1000, dtype=np.float64) * 2
    rows = np.arange(1000, dtype=np.float64) % 9
    native = np.column_stack((columns / 2, rows * (np.sqrt(3) / 2)))
    ids = np.arange(768, dtype=np.int64)
    plan = np.zeros((768, 768), dtype=np.float64)
    plan[np.arange(576), np.arange(576)] = 1 / 768
    seals: dict[str, dict[str, str]] = {"input": {}, "reference": {}, "prediction": {}}
    manifest = []
    for section in sections:
        relative = f"data/raw/{section}_preprocessed.h5"
        raw = provider / relative
        raw.parent.mkdir(parents=True, exist_ok=True)
        raw.write_bytes(section.encode("ascii"))
        manifest.append({"path": relative, "sha256": inputs.file_digest(raw)})
        for kind, content in [
            ("inputs", {"source_xy": native[ids], "target_xy": native[ids]}),
            ("reference", {"source_ids": ids, "target_ids": ids}),
        ]:
            path = run / kind / (section + "_768.npz")
            path.parent.mkdir(exist_ok=True)
            np.savez_compressed(path, **content)
            key = "input" if kind == "inputs" else kind
            seals[key][path.relative_to(run).as_posix()] = inputs.file_digest(path)
        for method in methods:
            path = run / f"cases/{section}_768_{method}/plans.npz"
            path.parent.mkdir(parents=True)
            np.savez_compressed(path, selected=plan)
            seals["prediction"][path.relative_to(run).as_posix()] = inputs.file_digest(path)
    for kind, values in seals.items():
        (run / (kind + "_seal.json")).write_text(json.dumps(values))
    with (run / "comparison.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case", "method", "identity_mass"])
        writer.writeheader()
        writer.writerows(
            {"case": section + "_768", "method": method, "identity_mass": "1"}
            for section in sections
            for method in methods
        )
    public_sources = tmp_path / "sources.json"
    public_sources.write_text(json.dumps({"files": manifest}))
    opened = []

    class ReadOnlyH5:
        def __init__(self, path: Path, mode: str) -> None:
            assert mode == "r"
            assert path.is_relative_to(provider)
            assert path.exists()
            opened.append(path)

        def __enter__(self) -> dict[str, Any]:
            return {
                "obs/in_tissue": np.ones(1000, dtype=np.int32),
                "obs/discard": np.zeros(1000, dtype=np.int32),
                "obs/array_col": columns,
                "obs/array_row": rows,
                "obs/__categories/layer_guess_reordered": np.asarray([b"Layer1"]),
                "obs/layer_guess_reordered": np.zeros(1000, dtype=np.int32),
            }

        def __exit__(self, *exception: object) -> None:
            pass

    def reader(name: str) -> SimpleNamespace:
        assert name == "h5py"
        return SimpleNamespace(File=ReadOnlyH5)

    monkeypatch.setattr(inputs, "importlib", SimpleNamespace(import_module=reader))
    maps, context, scores, sources = inputs.load_endpoint_inputs(resource, public_sources, provider)
    assert len(maps) == 42 and len(scores) == 14 and len(context) == 6
    assert len(opened) == 2 and all(path in sources for path in opened)
    assert not (resource / "data").exists()
    for section in sections:
        for method in methods:
            prefix = section + "_768__" + method + "__"
            np.testing.assert_array_equal(maps[prefix + "xy"], native[ids])
            np.testing.assert_array_equal(maps[prefix + "covered"], np.arange(768) < 576)
            np.testing.assert_array_equal(maps[prefix + "fraction"][:576], 1)
            assert np.isnan(maps[prefix + "fraction"][576:]).all()
