"""Public endpoint preparation accepts pinned raw bytes without acquisition receipts."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]

pytestmark = pytest.mark.paste2


def preparation_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, list[str], ModuleType]:
    """Create a tiny sealed geometry and separate synthetic provider byte fixture."""
    endpoint = importlib.import_module("run_endpoint_full_baselines")
    package, provider = tmp_path / "package", tmp_path / "provider"
    prior = package / "runs/research/endpoint_scale_002"
    for folder in ("reference", "case_inputs"):
        (prior / folder).mkdir(parents=True, exist_ok=True)
    raw_relative = "data/raw/dlpfc/tiny/151674_preprocessed.h5"
    raw = provider / raw_relative
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"synthetic-count-container")
    lattice = np.asarray([[0, 0], [0, 2], [2, 0], [2, 2]])
    native = endpoint.array_coordinates(lattice)
    order = np.asarray([2, 0, 3, 1])
    xy = native[order]
    graph = csr_matrix(cdist(xy, xy))
    graph_path = package / "runs/quality/bioinformatics_phase1_001/sealed_graphs/151674.npz"
    graph_path.parent.mkdir(parents=True)
    np.savez_compressed(
        graph_path, xy=xy, weights=graph.data, indices=graph.indices, indptr=graph.indptr
    )
    (prior / "config.json").write_text(
        json.dumps({"sections": {"151674": {"sha256": endpoint.sha256(graph_path)}}})
    )
    np.savez_compressed(
        prior / "reference/151674_4.npz",
        source_rows=np.arange(4),
        target_rows=np.asarray([3, 2, 1, 0]),
    )
    distances = cdist(xy, xy)
    np.savez_compressed(prior / "case_inputs/151674_4.npz", source_e=distances)
    for seal, files in [
        ("input_seal.json", [prior / "config.json", prior / "case_inputs/151674_4.npz"]),
        ("reference_seal.json", [prior / "reference/151674_4.npz"]),
    ]:
        (prior / seal).write_text(
            json.dumps({p.relative_to(package).as_posix(): endpoint.sha256(p) for p in files})
        )
    config = package / "code/configs/endpoint_full_baselines_v1.json"
    config.parent.mkdir(parents=True)
    config.write_text(
        json.dumps(
            {
                "input_run": prior.relative_to(package).as_posix(),
                "sections": {
                    "151674": {"raw_directory": "data/raw/dlpfc/tiny", "donor": "synthetic"}
                },
                "nodes_per_side": 4,
                "genes": 3,
            }
        )
    )
    (config.parent / "data_sources.json").write_text(
        json.dumps(
            {
                "files": [
                    {
                        "family": "dlpfc",
                        "path": raw_relative,
                        "bytes": raw.stat().st_size,
                        "sha256": endpoint.sha256(raw),
                    }
                ]
            }
        )
    )
    source_names = [
        "code/scripts/run_endpoint_full_baselines.py",
        "code/scripts/public_input_provenance.py",
        "code/scripts/run_mosta_path_diagnostic.py",
        "code/src/paper2_alignment/weighted_baseline_transport.py",
        "code/src/paper2_alignment/native_paste2_pipeline.py",
        "code/src/paper2_alignment/p11_baselines.py",
        "code/src/paper2_alignment/dlpfc_inputs.py",
        "code/src/paper2_alignment/natural_pair_inputs.py",
        "code/src/paper2_alignment/p07_gw_budget.py",
    ]
    for relative in source_names:
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Synthetic source identity fixture.\n")
    calls: list[str] = []
    counts = csr_matrix(np.asarray([[5, 1, 2], [3, 7, 1], [1, 4, 8], [7, 1, 6]]))

    def metadata(path: Path, section: str) -> SimpleNamespace:
        assert path == raw and not (path.parent / "source_manifest.json").exists()
        calls.append(section)
        return SimpleNamespace(
            array_coordinates=lattice,
            eligible=np.ones(4, dtype=bool),
            gene_ids=("gene_a", "gene_b", "gene_c"),
        )

    monkeypatch.setattr(endpoint, "ROOT", package)
    monkeypatch.setattr(endpoint, "CONFIG", config)
    monkeypatch.setattr(endpoint, "__file__", str(package / source_names[0]))
    monkeypatch.setattr(endpoint, "read_metadata", metadata)
    monkeypatch.setattr(endpoint, "selected_counts", lambda _meta, rows: counts[rows])
    run = package / "runs/research/endpoint_baselines_001"
    run.mkdir(parents=True)
    return run, provider, calls, endpoint


def test_prepare_accepts_public_provider_without_private_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, provider, calls, endpoint = preparation_fixture(tmp_path, monkeypatch)
    endpoint.prepare(run, provider)
    assert calls == ["151674"] and not (endpoint.ROOT / "data").exists()
    bindings = json.loads((run / "input_binding.json").read_text())
    assert bindings["151674_4"]["coordinate_join_exact"] is True
    with np.load(run / "inputs/151674_4.npz") as stored:
        assert stored["source_counts"].shape == (4, 3)
        assert np.isfinite(stored["expression"]).all()
    sources = json.loads((run / "source_binding.json").read_text())
    assert "code/configs/data_sources.json" in sources
    assert "code/scripts/public_input_provenance.py" in sources


def test_prepare_rejects_same_size_raw_change_before_count_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run, provider, calls, endpoint = preparation_fixture(tmp_path, monkeypatch)
    raw = provider / "data/raw/dlpfc/tiny/151674_preprocessed.h5"
    raw.write_bytes(b"x" * raw.stat().st_size)
    with pytest.raises(ValueError, match="Public input identity differs"):
        endpoint.prepare(run, provider)
    assert calls == []


def frozen_configuration_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[ModuleType, Path, bytes]:
    """Use the real adapter's forced configuration mapping with an empty tiny panel set."""
    producer = importlib.import_module("frozen.dlpfc_endpoint_scale.run_endpoint_scale")
    runtime = importlib.import_module("frozen_runtime")
    package = tmp_path / "frozen_package"
    (package / "code/src").mkdir(parents=True)
    (package / "pyproject.toml").write_text("", encoding="utf-8")
    config = package / "code/configs/frozen/dlpfc_endpoint_scale/config.json"
    config.parent.mkdir(parents=True)
    payload = b'{\r\n  "sections": {},\r\n  "transport_mass": 0.75\r\n}\r\n'
    config.write_bytes(payload)
    source = package / "code/scripts/frozen/dlpfc_endpoint_scale/run_endpoint_scale.py"
    source.parent.mkdir(parents=True)
    source.write_text("# Synthetic source identity fixture.\n", encoding="utf-8")
    helper = package / "code/scripts/frozen_runtime.py"
    helper.write_text("# Synthetic adapter location fixture.\n", encoding="utf-8")
    run = package / "runs/research/dlpfc_endpoint_scale_002"
    run.mkdir(parents=True)
    (run / "protocol.md").write_text("Public synthetic execution plan.\n", encoding="utf-8")
    monkeypatch.setattr(runtime, "__file__", str(helper))
    monkeypatch.setattr(producer, "__file__", str(source))
    monkeypatch.setattr(producer, "ROOT", package)
    monkeypatch.setattr(producer, "RUN", run)
    for name in (
        "PAPER_OUTPUT_ROOT",
        "PAPER_RESOURCE_ROOT",
        "PAPER_FROZEN_CONFIG",
        "PAPER_FROZEN_TASK",
    ):
        monkeypatch.delenv(name, raising=False)
    assert producer._frozen_input(run / "config.json") == config
    return producer, run, payload


def test_fresh_frozen_config_is_physically_readable_by_direct_downstream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    producer, run, payload = frozen_configuration_fixture(tmp_path, monkeypatch)
    producer.prepare(json.loads(payload))
    assert (run / "config.json").read_bytes() == payload
    # The direct downstream uses these physical paths, without adapter resolution.
    for name in ("input_seal.json", "reference_seal.json"):
        for relative, expected in json.loads((run / name).read_text()).items():
            assert producer.sha256(producer.ROOT / relative) == expected


def test_frozen_config_refuses_existing_different_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    producer, run, payload = frozen_configuration_fixture(tmp_path, monkeypatch)
    existing = b'{"sections":{},"transport_mass":0.75}\n'
    (run / "config.json").write_bytes(existing)
    with pytest.raises(ValueError, match="refusing overwrite"):
        producer.prepare(json.loads(payload))
    assert (run / "config.json").read_bytes() == existing
    assert not (run / "case_inputs").exists()
