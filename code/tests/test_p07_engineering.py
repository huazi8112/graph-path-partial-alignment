"""Frozen-protocol engineering fixtures; never load the real mother or a reserved set."""

from __future__ import annotations

import ast
import itertools
import json
import subprocess
import sys
import warnings
from dataclasses import fields
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]

from paper2_alignment.p07_contracts import (
    PredictionPair,
    PredictionView,
    load_prediction,
    save_prediction,
)
from paper2_alignment.p07_evaluation import (
    evaluate_plan,
    grouped_ap,
    induced_distances,
    path_diagnostic,
    quantize_scores,
    save_evaluation,
)
from paper2_alignment.p07_inputs import (
    RawSlice,
    anonymous_order,
    log_expression,
    make_fixture_pair,
    source_gene_order,
)
from paper2_alignment.p07_prediction import (
    ObservedGraph,
    build_graph,
    feasible_initial,
    graph_distances,
    gw_score,
    kl_expression,
    require_feasible,
    solve_expression,
    solve_geometry,
    validate_distances,
)

ROOT = Path(__file__).resolve().parents[2]


def mother_fixture() -> RawSlice:
    """55 spots on a non-square grid; removing one left-only row makes sizes unequal."""
    rows, columns = np.indices((7, 8))
    columns, rows = columns.ravel()[1:], rows.ravel()[1:]
    ids = np.arange(len(rows))
    counts = np.c_[1 + ids % 5, 1 + (2 * ids) % 7, 2 + ids % 3, 1 + ids % 11]
    return RawSlice(
        csr_matrix(counts),
        ("gene_z", "gene_a", "gene_c", "gene_d"),
        ("duplicate", "duplicate", "c", "d"),
        tuple(f"fixture_{i}" for i in ids),
        np.c_[3.0 * columns, 3.0 * rows],
        columns,
        np.ones(len(ids), dtype=np.int64),
        "fixture",
        {},
    )


def tiny_pair() -> PredictionPair:
    """Five versus four nodes, equal 0.2 capacities, known mass 0.4; no shared labels."""
    xf = np.array(
        [[1.0, 3.0, 2.0], [2.0, 1.0, 4.0], [4.0, 3.0, 1.0], [1.0, 1.0, 5.0], [3.0, 5.0, 2.0]]
    )
    yf = np.array([[2.0, 4.0, 1.0], [1.0, 2.0, 5.0], [5.0, 1.0, 2.0], [3.0, 2.0, 4.0]])
    xz = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [2.0, 3.0], [3.0, 1.0]])
    yz = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 3.0], [3.0, 4.0]])
    return PredictionPair(
        PredictionView(xf, xz, np.full(5, 0.2), np.arange(5)),
        PredictionView(yf, yz, np.full(4, 0.2), np.arange(4)),
        ("g1", "g2", "g3"),
        0.4,
        1.0,
    )


def test_sparse_raw_counts_not_mutated_by_preprocessing() -> None:
    raw = mother_fixture()
    before = raw.counts.copy()
    values = log_expression(raw.counts)
    totals = np.asarray(before.sum(1)).ravel()
    expected = np.log1p(before.toarray() * (10000 / totals[:, None]))
    np.testing.assert_allclose(values.toarray(), expected, atol=1e-14)
    assert (before != raw.counts).nnz == 0
    assert np.issubdtype(raw.counts.dtype, np.integer)


@pytest.mark.parametrize("complete", [False, True])
def test_frozen_generator_and_private_reference(complete: bool) -> None:
    raw = mother_fixture()
    pair, private = make_fixture_pair(raw, complete=complete)
    source = np.asarray(private.source_parent_rows)
    target = np.asarray(private.target_parent_rows)
    assert set(source) == set(np.flatnonzero(raw.array_columns <= 5))
    assert set(target) == (set(source) if complete else set(np.flatnonzero(raw.array_columns >= 2)))
    assert pair.mass == pytest.approx(len(private.true_pairs()) / max(len(source), len(target)))
    assert pair.common_spacing_pixels == 3.0
    np.testing.assert_allclose(
        pair.target.coordinates,
        raw.coordinates[target] @ np.array([[0.0, 1.0], [-1.0, 0.0]]) / 3.0
        + np.array([10.0, -7.0]),
    )
    for i, j in private.true_pairs():
        np.testing.assert_array_equal(pair.source.features[i], pair.target.features[j])
    plan = np.zeros((len(source), len(target)))
    for i, j in private.true_pairs():
        plan[i, j] = pair.source.capacities[i]
    result = evaluate_plan(plan, pair, private)
    assert result["identity_mass"] == pytest.approx(1.0)
    assert result["displacement_spacing"] == 0.0
    assert result["support_ap"] == (None if complete else pytest.approx(1.0))


def test_predictor_serialization_rejects_oracle_fields(tmp_path: Path) -> None:
    pair, private = make_fixture_pair(mother_fixture())
    public, hidden = tmp_path / "public.npz", tmp_path / "private.json"
    save_prediction(pair, public)
    save_evaluation(private, hidden)
    restored = load_prediction(public)
    np.testing.assert_array_equal(pair.source.features, restored.source.features)
    assert "source_barcodes" in json.loads(hidden.read_text())
    with np.load(public, allow_pickle=False) as values:
        data = dict(values)
    assert not any("barcode" in k or "support" in k or "parent" in k for k in data)
    data["true_support"] = np.ones(len(pair.source.capacities))
    tampered = tmp_path / "tampered.npz"
    np.savez(tampered, **data)
    with pytest.raises(ValueError, match="unapproved"):
        load_prediction(tampered)


def test_predictor_import_boundary_and_dataclass_whitelist() -> None:
    names = {x.name for x in fields(PredictionView)}
    assert names == {"features", "coordinates", "capacities", "node_index"}
    source = ROOT / "code/src/paper2_alignment/p07_prediction.py"
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.ImportFrom):
            assert node.module not in {"p07_inputs", "p07_evaluation"}


def test_anonymous_order_is_identity_stable_not_original_row_order() -> None:
    ids = tuple(f"id_{i}" for i in range(31))
    x = anonymous_order(ids, "sample", "source")
    y = anonymous_order(ids, "sample", "target")
    assert not np.array_equal(x, y)
    permuted = tuple(reversed(ids))
    order = anonymous_order(permuted, "sample", "source")
    assert tuple(ids[i] for i in x) == tuple(permuted[i] for i in order)


def test_custom_capacities_nonunit_totals_and_feasible_initial() -> None:
    a, b, mass = np.array([0.13, 0.21, 0.18]), np.array([0.19, 0.16]), 0.28
    initial = feasible_initial(a, b, mass)
    assert initial.sum() == pytest.approx(mass)
    np.testing.assert_allclose(initial.sum(1), mass * a / a.sum())
    require_feasible(initial, a, b, mass)
    with pytest.raises(ValueError):
        require_feasible(np.outer(a, b), a, b, mass)
    with pytest.raises(ValueError):
        feasible_initial(a, b, 1.0)


def test_full_k12_tie_shell_and_rigid_permutation_invariance() -> None:
    # Every distinct node is at equal distance: the complete shell is larger than k.
    values = np.eye(15)
    view = PredictionView(
        values, np.c_[np.arange(15), np.zeros(15)], np.full(15, 1 / 15), np.arange(15)
    )
    graph = build_graph(view, "feature_knn")
    assert len(graph.first) == 15 * 14 // 2
    pair, _ = make_fixture_pair(mother_fixture())
    view = pair.source
    graph = build_graph(view, "ambient")
    permutation = np.arange(len(view.node_index))[::-1]
    moved = PredictionView(
        view.features[permutation],
        view.coordinates[permutation] @ np.array([[0.0, 1.0], [-1.0, 0.0]]) + [8.0, -4.0],
        view.capacities[permutation],
        view.node_index,
    )
    other = build_graph(moved, "ambient")
    expected = {tuple(sorted((int(a), int(b)))) for a, b in zip(graph.first, graph.second)}
    actual = {
        tuple(sorted((int(permutation[a]), int(permutation[b]))))
        for a, b in zip(other.first, other.second)
    }
    assert actual == expected


def test_zero_weight_edges_survive_sparse_shortest_paths() -> None:
    graph = ObservedGraph(3, np.array([0, 1]), np.array([1, 2]), np.array([0.0, 2.0]))
    distance = graph_distances(graph)
    assert distance[0, 1] == 0.0
    assert distance[0, 2] == 2.0
    with pytest.raises(ValueError, match="Disconnected"):
        graph_distances(ObservedGraph(3, np.array([0]), np.array([1]), np.array([0.0])))


def test_oracle_deletes_private_nodes_without_rebuilding_graph() -> None:
    graph = ObservedGraph(
        4, np.array([0, 1, 0, 2]), np.array([1, 3, 2, 3]), np.array([5.0, 5.0, 1.0, 1.0])
    )
    full = graph_distances(graph)
    shared = induced_distances(graph, np.array([0, 1, 3]))
    assert full[0, 3] == 2.0
    assert shared[0, 2] == 10.0
    with pytest.raises(ValueError):
        induced_distances(graph, np.array([0, 0]))


def test_h1b_uses_two_side_asymmetry_not_single_side_change() -> None:
    shared = np.array([[0.0, 100.0], [100.0, 0.0]])
    short = np.array([[0.0, 4.0], [4.0, 0.0]])
    symmetric = path_diagnostic(short, shared, short, shared)
    assert symmetric["A_K"] == 0.0
    assert symmetric["harmful"] is False
    one_sided = path_diagnostic(short, shared, shared, shared)
    assert one_sided["A_K"] == 96.0
    assert one_sided["harmful"] is True
    disconnected = path_diagnostic(short, np.full((2, 2), np.inf), shared, shared)
    assert disconnected["pairs"] == 0
    assert disconnected["harmful"] is None


@pytest.mark.parametrize(
    "bad",
    [
        np.array([[0.0, np.inf], [np.inf, 0.0]]),
        np.array([[0.0, 1.0], [2.0, 0.0]]),
        np.array([[1.0, 0.0], [0.0, 0.0]]),
    ],
)
def test_distance_validation_fails_instead_of_repairing(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        validate_distances(bad)


def test_matrix_objective_matches_independent_scalar_sum_with_partial_marginals() -> None:
    pair = tiny_pair()
    cx = cdist(pair.source.coordinates, pair.source.coordinates) ** 2
    cy = cdist(pair.target.coordinates, pair.target.coordinates) ** 2
    plan = feasible_initial(pair.source.capacities, pair.target.capacities, pair.mass)
    expected = sum(
        (cx[i, k] - cy[j, l]) ** 2 * plan[i, j] * plan[k, l]
        for i, k, j, l in itertools.product(range(5), range(5), range(4), range(4))
    )
    assert gw_score(cx, cy, plan, pair.mass) == pytest.approx(expected / pair.mass**2, abs=1e-10)


def test_kl_against_scalar_probability_definition() -> None:
    pair = tiny_pair()
    x, y = pair.source.features + 0.01, pair.target.features + 0.01
    x, y = x / x.sum(1)[:, None], y / y.sum(1)[:, None]
    expected = np.array([[sum(p * np.log(p / q)) for q in y] for p in x])
    np.testing.assert_allclose(
        kl_expression(pair.source.features, pair.target.features), expected, atol=1e-14
    )


def test_real_pot_fixture_interfaces_and_unresolved_termination() -> None:
    pair = tiny_pair()
    for record in [
        solve_expression(pair),
        solve_geometry(
            cdist(pair.source.coordinates, pair.source.coordinates) ** 2,
            cdist(pair.target.coordinates, pair.target.coordinates) ** 2,
            pair,
        ),
    ]:
        require_feasible(record["plan"], pair.source.capacities, pair.target.capacities, pair.mass)
        assert not record["global_optimum_certified"]
        assert record["status"] in {"LP_RETURNED_NO_WARNING", "RETURNED_FEASIBLE_STOP_UNRESOLVED"}


def test_grouped_ap_no_label_tie_breaking_and_half_grid() -> None:
    assert grouped_ap(np.ones(4), np.array([1, 0, 1, 0], dtype=bool), 4) == 0.5
    assert grouped_ap(np.ones(4), np.ones(4, dtype=bool), 4) is None
    # N need not be a real dataset size here: construct an exactly representable tau=1/64.
    n = 15624990000  # (1/64 - 1e-8) * 1e12
    assert Fraction(1, 10**8) + Fraction(n, 10**12) == Fraction(1, 64)
    assert quantize_scores(np.array([1 / 128, -1 / 128, 3 / 128]), n) == (1, 0, 2)


@pytest.mark.parametrize("task", ["fixture-io", "fixture-official"])
@pytest.mark.paste2
def test_existing_baseline_environment_worker(task: str, tmp_path: Path) -> None:
    command = [
        sys.executable,
        "-B",
        str(ROOT / "code/scripts/p07_engineering_worker.py"),
        "--task",
        task,
        "--output",
        str(tmp_path / task),
        "--fixture-output-root",
        str(tmp_path),
    ]
    result = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=90, check=False
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((tmp_path / task / "result.json").read_text())
    assert report["status"] == "PASS"


def test_source_variance_ties_use_gene_ids_and_exclude_constants() -> None:
    features = csr_matrix(
        np.array([[1.0, 1.0, 4.0, 0.0], [2.0, 2.0, 4.0, 0.0], [3.0, 3.0, 4.0, 0.0]])
    )
    chosen = source_gene_order(features, ("z", "a", "constant", "zero"))
    np.testing.assert_array_equal(chosen, [1, 0])


def test_graph_builder_keeps_zero_edges() -> None:
    view = PredictionView(
        np.ones((13, 2)), np.c_[np.arange(13), np.zeros(13)], np.full(13, 1 / 13), np.arange(13)
    )
    built = build_graph(view)
    assert len(built.weights) == 78 and np.all(built.weights == 0)
    assert np.all(graph_distances(built) == 0)


def test_solver_warning_budget_and_invalid_output_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    import ot  # type: ignore[import-untyped]

    pair = tiny_pair()
    cx = cdist(pair.source.coordinates, pair.source.coordinates) ** 2
    cy = cdist(pair.target.coordinates, pair.target.coordinates) ** 2
    observed: dict[str, Any] = {}

    def fake_gw(*args: Any, **kwargs: Any) -> Any:
        observed.update(kwargs)
        warnings.warn("fixture numerical warning", RuntimeWarning)
        initial = kwargs["G0"]
        value = pair.mass**2 * gw_score(args[0], args[1], initial, pair.mass)
        return initial, {"partial_gw_dist": value, "loss": [value] * 1001}

    monkeypatch.setattr(ot.gromov, "partial_gromov_wasserstein", fake_gw)
    record = solve_geometry(cx, cy, pair)
    assert observed["numItermax"] == 1000 and observed["tol"] == 1e-9
    assert observed["m"] == pair.mass and observed["nb_dummies"] == 1
    assert record["status"] == "ITERATION_LIMIT_OR_UNRESOLVED"
    assert record["warnings"] == ["fixture numerical warning"]

    def bad_gw(*args: Any, **kwargs: Any) -> Any:
        return np.zeros((5, 4)), {"partial_gw_dist": 0.0, "loss": [0.0]}

    monkeypatch.setattr(ot.gromov, "partial_gromov_wasserstein", bad_gw)
    with pytest.raises(ValueError, match="feasibility"):
        solve_geometry(cx, cy, pair)


def test_b0_does_not_receive_initial_plan(monkeypatch: pytest.MonkeyPatch) -> None:
    import ot

    pair = tiny_pair()
    seen: dict[str, Any] = {}

    def fake_lp(*args: Any, **kwargs: Any) -> Any:
        seen.update(kwargs)
        return feasible_initial(args[0], args[1], kwargs["m"]), {"warning": None, "result_code": 1}

    monkeypatch.setattr(ot.partial, "partial_wasserstein", fake_lp)
    solve_expression(pair)
    assert seen["numItermax"] == 100000 and "G0" not in seen and "G_init" not in seen


def test_config_matches_frozen_engineering_constants() -> None:
    config = json.loads((ROOT / "code/configs/p07_mouse_engineering_v1.json").read_text())
    assert (config["source_crop_upper"], config["target_crop_lower"], config["graph_k"]) == (
        0.75,
        0.25,
        12,
    )
    assert config["relative_scale"] == 1.0 and config["alpha"] == 0.1
    assert config["gw_iterations"] == 1000 and config["gw_tolerance"] == 1e-9
