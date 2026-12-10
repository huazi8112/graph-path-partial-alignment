"""Independently audit the screen's outputs with connected-component counting."""

from __future__ import annotations

# Relocated source uses explicit package/resource/output roots.
import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))

from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

from bind_assets import ROOT, RUN, dump, sha256  # noqa: E402

# isort: split
import numpy as np  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse.csgraph import floyd_warshall  # noqa: E402
from screen_paths import compare  # noqa: E402


def rows(path: Path) -> list[dict[str, str]]:
    """Read the saved CSV without altering input order."""
    with _frozen_input(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def fixture() -> None:
    """Hand-check drop, original disconnect, new disconnect and strict increase."""
    graph = np.zeros((7, 7))
    for i, j, w in ((0, 1, 1), (1, 2, 1), (0, 3, 2), (3, 2, 2), (1, 4, 1), (0, 6, 1)):
        graph[i, j] = graph[j, i] = w
    sparse = csr_matrix(graph)
    lattice = np.asarray([(0, 2 * i) for i in range(7)], dtype=np.int64)
    nominal = np.asarray([0, 2, 4, 5, 6], dtype=np.int64)
    allowed = np.asarray([0, 2, 3, 4, 5], dtype=np.int64)
    core = np.isin(np.arange(7), [0, 2, 4, 5])
    all_pairs, common = compare(sparse, lattice, floyd_warshall(sparse), nominal, core, allowed)
    assert [
        all_pairs[k]
        for k in (
            "dropped_endpoint_pairs",
            "already_unreachable",
            "newly_disconnected",
            "longer",
            "lengthening_max_pitch",
            "max_finite_ratio",
        )
    ] == [4, 3, 2, 1, 2.0, 2.0]
    assert common["dropped_endpoint_pairs"] == 0 and common["longer"] == 1


def pair_count(labels: list[int]) -> int:
    """Count unordered pairs within each same-component set."""
    return sum(n * (n - 1) // 2 for n in Counter(labels).values())


def verify() -> None:
    """Reconstruct window masks and audit connectivity without re-solving real paths."""
    fixture()
    all_results = rows(RUN / "path_exposure_results.csv")
    sections = rows(RUN / "sample_split_manifest.csv")
    expected_ids = {r["section_id"] for r in sections if r["path_screen"] == "yes"}
    assert len(expected_ids) == 8 and len(all_results) == 192
    for section in sorted(expected_ids):
        graph_file = RUN / "sealed_graphs" / f"{section}.npz"
        with np.load(_frozen_input(graph_file), allow_pickle=False) as item:
            n = len(item["xy"])
            xy = item["xy"]
            graph = csr_matrix((item["weights"], item["indices"], item["indptr"]), shape=(n, n))
        assert graph.nnz > 0 and (graph != graph.T).nnz == 0
        assert (graph.data > 0).all() and (graph.diagonal() == 0).all()
        graph_hash = sha256(_frozen_input(graph_file))
        _, full_components = connected_components(graph, directed=False)
        local_rows = [r for r in all_results if r["section"] == section]
        key_fields = ("axis", "quantile", "variant", "cohort")
        assert len(local_rows) == 24
        assert len({tuple(r[k] for k in key_fields) for r in local_rows}) == 24
        groups: dict[tuple[str, str], dict[str, dict[str, str]]] = defaultdict(dict)
        for record in local_rows:
            assert record["graph_sha256"] == graph_hash
            axis = 0 if record["axis"] == "x" else 1
            q = float(record["quantile"])
            ordered = np.sort(xy[:, axis])
            position = (len(ordered) - 1) * q
            left, right = int(np.floor(position)), int(np.ceil(position))
            cut = ordered[left] + (position - left) * (ordered[right] - ordered[left])
            shift = {"strict": -1, "nominal": 0, "permissive": 1}[record["variant"]]
            saved = float(record["nominal_threshold_pitch"])
            # Verify the interpolated number independently, then respect inclusion at exact ties.
            assert np.isclose(cut, saved, atol=1e-12, rtol=0)
            allowed = np.flatnonzero(xy[:, axis] <= saved + shift)
            endpoints = np.flatnonzero(xy[:, axis] <= saved - (record["cohort"] == "common_core"))
            retained = np.intersect1d(endpoints, allowed)
            total = len(endpoints) * (len(endpoints) - 1) // 2
            assert int(record["domain_points"]) == len(allowed)
            assert int(record["endpoints_total"]) == len(endpoints)
            assert int(record["endpoints_retained"]) == len(retained)
            assert int(record["endpoints_dropped"]) == len(endpoints) - len(retained)
            assert int(record["total_pairs"]) == total
            reachable = pair_count(full_components[retained].tolist())
            _, sub_components = connected_components(graph[allowed][:, allowed], directed=False)
            comparable = pair_count(sub_components[np.searchsorted(allowed, retained)].tolist())
            assert int(record["ambient_reachable_among_retained"]) == reachable
            assert int(record["newly_disconnected"]) == reachable - comparable
            assert int(record["incomparable_pairs"]) == total - comparable
            assert int(record["finite_comparable"]) == comparable
            assert int(record["x_dominant_longer"]) + int(record["y_dominant_longer"]) == int(
                record["longer"]
            )
            if record["cohort"] == "common_core":
                groups[record["axis"], record["quantile"]][record["variant"]] = record
        for variants in groups.values():
            order = [variants[v] for v in ("strict", "nominal", "permissive")]
            assert len({v["total_pairs"] for v in order}) == 1
            # For fixed support, bad outcomes lost OR longer can only shrink as paths are added.
            bad = [int(v["longer"]) + int(v["newly_disconnected"]) for v in order]
            assert bad[0] >= bad[1] >= bad[2]
    frozen = json.loads((_frozen_input(RUN / "input_freeze.json")).read_text())
    for group in (
        "baseline_sha256",
        "prepared_input_sha256",
        "original_assets_and_history_sha256",
        "existing_code_and_config_sha256",
    ):
        for file, fingerprint in frozen[group].items():
            assert sha256(_frozen_input(ROOT / file)) == fingerprint, file
    for file, fingerprint in frozen["new_screen_source_sha256"].items():
        assert sha256(_frozen_input(RUN / file)) == fingerprint, file
    donors = {r["donor_id"] for r in sections if r["platform"] == "10x Visium human DLPFC"}
    assert len(donors) == 3
    dump(
        RUN / "independent_verification.json",
        dict(
            status="PASS",
            analytical_fixture="distance growth, endpoint removal and disconnect categories",
            independently_checked_rows=len(all_results),
            real_data_rerun="no real section shortest-path rerun; component counts only",
            validated_frozen_inputs=True,
            result_sha256=hashlib.sha256(
                (_frozen_input(RUN / "path_exposure_results.csv")).read_bytes()
            ).hexdigest(),
        ),
    )
    print("PASS: shortest-path fixture, 192 output partitions and post-run freeze.")


if __name__ == "__main__":
    verify()
