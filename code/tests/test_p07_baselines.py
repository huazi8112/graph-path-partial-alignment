"""Small independent scoring, worker boundaries and sealed-fixture integration contracts."""

from __future__ import annotations

import ast
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]

from paper2_alignment.p07_baselines import execute_arm, geometry_files, json_value, load_graph
from paper2_alignment.p07_contracts import PredictionPair, PredictionView, load_prediction
from paper2_alignment.p07_prediction import require_feasible
from run_p07_baselines import induced_paths, make_fixture, verify_bundle

ROOT = Path(__file__).resolve().parents[2]


def tiny_pair() -> PredictionPair:
    """Independent nonuniform-valued expression matrices; five versus four anonymous rows."""
    xf = np.asarray([[1.0, 2.0], [2.0, 5.0], [5.0, 1.0], [3.0, 3.0], [6.0, 2.0]])
    yf = np.asarray([[2.0, 4.0], [4.0, 2.0], [2.0, 2.0], [1.0, 3.0]])
    return PredictionPair(
        PredictionView(xf, np.c_[np.arange(5), np.arange(5) ** 2], np.full(5, 0.2), np.arange(5)),
        PredictionView(yf, np.c_[np.arange(4), -np.arange(4) ** 2], np.full(4, 0.2), np.arange(4)),
        ("gene_a", "gene_b"),
        0.4,
        1.0,
    )


def test_observable_module_has_no_private_imports() -> None:
    path = ROOT / "code/src/paper2_alignment/p07_baselines.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imports = [node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any("evaluation" in name or "inputs" in name for name in imports)


def test_b0_saved_plan_and_independent_lp_score(tmp_path: Path) -> None:
    pair = tiny_pair()
    result = execute_arm(pair, "B0", tmp_path / "b0", ROOT)
    p = np.load(tmp_path / "b0/plan.npy", allow_pickle=False)
    require_feasible(p, pair.source.capacities, pair.target.capacities, pair.mass)
    fx, fy = pair.source.features + 0.01, pair.target.features + 0.01
    fx, fy = fx / fx.sum(1)[:, None], fy / fy.sum(1)[:, None]
    score = sum(
        float(p[i, j]) * sum(float(fx[i, g] * np.log(fx[i, g] / fy[j, g])) for g in range(2))
        for i in range(5)
        for j in range(4)
    )
    assert score == pytest.approx(result["native_log"]["partial_w_dist"], abs=1e-12)
    assert result["effective_parameters"]["G0_supplied"] is False


def test_b3_saved_costs_plan_and_scalar_gw_score(tmp_path: Path) -> None:
    pair = tiny_pair()
    result = execute_arm(pair, "B3", tmp_path / "b3", ROOT)
    p = np.load(tmp_path / "b3/plan.npy", allow_pickle=False)
    cx = cdist(pair.source.coordinates, pair.source.coordinates) ** 2
    cy = cdist(pair.target.coordinates, pair.target.coordinates) ** 2
    value = (
        sum(
            (cx[i, k] - cy[j, l]) ** 2 * p[i, j] * p[k, l]
            for i, k, j, l in itertools.product(range(5), range(5), range(4), range(4))
        )
        / pair.mass**2
    )
    assert value == pytest.approx(result["objective"], rel=1e-10, abs=1e-10)
    np.testing.assert_array_equal(cx, np.load(tmp_path / "b3/C1.npy", allow_pickle=False))
    with pytest.raises(FileExistsError):
        execute_arm(pair, "B3", tmp_path / "b3", ROOT)


def test_saved_graph_roundtrip_and_all_nodes(tmp_path: Path) -> None:
    n = 15
    view = PredictionView(
        np.c_[np.arange(n), np.arange(n) ** 2].astype(float),
        np.c_[np.arange(n), np.zeros(n)],
        np.full(n, 1 / 16),
        np.arange(n),
    )
    pair = PredictionPair(view, view, ("g1", "g2"), 0.5, 1.0)
    record = geometry_files(pair, "ambient", tmp_path / "geometry")
    graph = load_graph(tmp_path / "geometry/source_edges.npz")
    assert record["graphs"]["source"]["nodes"] == graph.node_count == n
    d = np.load(tmp_path / "geometry/source_distance.npy", allow_pickle=False)
    np.testing.assert_allclose(d, np.abs(np.arange(n)[:, None] - np.arange(n)))


def test_log_serialization_does_not_hide_nonfinite() -> None:
    assert json_value({"x": np.asarray([np.nan, np.inf]), "i": np.int64(4)}) == {
        "x": ["nan", "inf"],
        "i": 4,
    }


def test_fixture_creation_does_not_open_real_data(tmp_path: Path) -> None:
    # Creation itself is independent of the real project, even for a pytest temporary path.
    bundle = make_fixture(tmp_path)
    assert json.loads((bundle / "seal_manifest.json").read_text())["kind"] == "synthetic_fixture"
    pair = load_prediction(bundle / "public/partial.npz")
    assert (len(pair.source.node_index), len(pair.target.node_index)) == (41, 42)
    with pytest.raises(ValueError, match="outside"):
        verify_bundle(bundle, fixture=True)


def test_invalid_native_plan_is_retained_before_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import ot  # type: ignore[import-untyped]

    def bad_solver(*args: object, **kwargs: object) -> tuple[np.ndarray, dict[str, float]]:
        return np.zeros((5, 4)), {"partial_gw_dist": 0.0}

    monkeypatch.setattr(ot.gromov, "partial_gromov_wasserstein", bad_solver)
    with pytest.raises(ValueError, match="feasibility"):
        execute_arm(tiny_pair(), "B3", tmp_path / "bad", ROOT)
    assert (tmp_path / "bad/native_returned_plan.npy").is_file()
    assert not (tmp_path / "bad/plan.npy").exists()


def test_induced_disconnection_stays_infinite(tmp_path: Path) -> None:
    path = tmp_path / "graph.npz"
    np.savez(
        path, first=np.array([0, 1]), second=np.array([2, 2]), weights=np.array([0.0, 1.0]), nodes=3
    )
    values = induced_paths(path, np.array([0, 1]))
    assert np.isinf(values[0, 1]) and np.all(np.diag(values) == 0)
    full = induced_paths(path, np.array([0, 1, 2]))
    assert full[0, 2] == 0 and full[0, 1] == 1


def test_ordinary_worker_rejects_private_path_before_opening() -> None:
    parent = ROOT / "runs/research/p07_unopened_guard_fixture"
    assert not parent.exists()
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "code/scripts/run_p07_baselines.py"),
            "--worker",
            "solve",
            "--arm",
            "B0",
            "--input",
            str(parent / "private/partial.json"),
            "--output",
            str(parent / "output"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        stdin=subprocess.DEVNULL,
        timeout=30,
    )
    assert result.returncode != 0 and "only public" in result.stderr
    assert not parent.exists()
