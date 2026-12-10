"""Evaluate fixed coordinate windows using induced subgraphs of the same KNN graph."""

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
import json  # noqa: E402
import platform  # noqa: E402
from pathlib import Path  # noqa: E402
from time import perf_counter  # noqa: E402
from typing import Any, TypeAlias  # noqa: E402

from bind_assets import ROOT, RUN, dump, relative, sha256  # noqa: E402

# Import the numeric backend after bind_assets configures the local runtime.
# isort: split
import numpy as np  # noqa: E402
import scipy  # type: ignore[import-untyped]  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # type: ignore[import-untyped]  # noqa: E402

IntArray: TypeAlias = NDArray[np.int64]
FloatArray: TypeAlias = NDArray[np.float64]
BoolArray: TypeAlias = NDArray[np.bool_]
ABSOLUTE_TOLERANCE = 1e-10
RELATIVE_TOLERANCE = 1e-9
BATCH = 128


def graph_from_array(lattice: IntArray) -> tuple[Any, FloatArray]:
    """Make the undirected KNN5 union in array-pitch units, with exact lattice ties."""
    n = len(lattice)
    if n <= 5 or lattice.shape != (n, 2) or len(set(lattice.sum(axis=1) % 2)) != 1:
        raise ValueError("Invalid Visium lattice")
    neighbors = np.empty((n, 5), dtype=np.int64)
    index = np.arange(n, dtype=np.int64)
    for i, location in enumerate(lattice):
        delta = lattice - location
        squared = 3 * delta[:, 0] ** 2 + delta[:, 1] ** 2
        squared[i] = np.iinfo(np.int64).max
        threshold = np.partition(squared, 4)[4]
        candidates = index[squared <= threshold]
        order = np.lexsort((candidates, squared[candidates]))
        neighbors[i] = candidates[order[:5]]
    src, dst = np.repeat(index, 5), neighbors.ravel()
    delta = lattice[src] - lattice[dst]
    weight = np.sqrt(3 * delta[:, 0] ** 2 + delta[:, 1] ** 2) / 2
    if np.any(weight <= 0):
        raise ValueError("Duplicate coordinates or self-edge")
    directed = csr_matrix((weight, (src, dst)), shape=(n, n))
    graph = directed.maximum(directed.T).tocsr()
    graph.sort_indices()
    xy = np.column_stack((lattice[:, 1] / 2, lattice[:, 0] * (np.sqrt(3) / 2)))
    return graph, xy


def choose2(n: int) -> int:
    """Number of unordered distinct pairs in a cohort."""
    return n * (n - 1) // 2


def empty_counts() -> dict[str, Any]:
    """Sufficient statistics for the exposure counts and changes in distance."""
    return dict(
        retained_pairs=0,
        already_unreachable=0,
        newly_disconnected=0,
        finite_comparable=0,
        longer=0,
        finite_unchanged=0,
        lengthening_sum_pitch=0.0,
        lengthening_max_pitch=0.0,
        max_finite_ratio=None,
    )


def add_counts(
    counts: dict[str, Any], mask: BoolArray, full: FloatArray, restricted: FloatArray
) -> None:
    """Accumulate one block of unordered pairs, handling infinities without subtraction."""
    ambient = full[mask]
    limited = restricted[mask]
    ambient_finite, limited_finite = np.isfinite(ambient), np.isfinite(limited)
    if np.any(limited_finite & ~ambient_finite):
        raise ValueError("Deleting vertices reconnected a pair.")
    both = ambient_finite & limited_finite
    base, comparison = ambient[both], limited[both]
    limit = ABSOLUTE_TOLERANCE + RELATIVE_TOLERANCE * base
    delta = comparison - base
    if np.any(base <= 0) or np.any(delta < -limit):
        raise ValueError("A retained distinct pair has nonpositive distance or became shorter.")
    positive = delta > limit
    growth = delta[positive]
    counts["retained_pairs"] += len(ambient)
    counts["already_unreachable"] += int((~ambient_finite).sum())
    counts["newly_disconnected"] += int((ambient_finite & ~limited_finite).sum())
    counts["finite_comparable"] += int(both.sum())
    counts["longer"] += len(growth)
    counts["finite_unchanged"] += len(delta) - len(growth)
    counts["lengthening_sum_pitch"] += float(growth.sum())
    if growth.size:
        counts["lengthening_max_pitch"] = max(counts["lengthening_max_pitch"], float(growth.max()))
    if base.size:
        ratio = float((comparison / base).max())
        counts["max_finite_ratio"] = max(ratio, counts["max_finite_ratio"] or 0.0)


def summary(counts: dict[str, Any], n: int, retained: int) -> dict[str, Any]:
    """Finalize counts with aligned denominators and endpoint drop accounting."""
    total, kept = choose2(n), choose2(retained)
    if kept != counts["retained_pairs"]:
        raise ValueError("Pair count disagrees with the endpoint cohort.")
    if (
        kept
        != counts["already_unreachable"]
        + counts["newly_disconnected"]
        + counts["finite_comparable"]
    ):
        raise ValueError("Retained pairs have not been partitioned exhaustively.")
    if counts["longer"] + counts["finite_unchanged"] != counts["finite_comparable"]:
        raise ValueError("Finite pairs have not been partitioned exhaustively.")
    longer, comparable = counts["longer"], counts["finite_comparable"]
    reachable = comparable + counts["newly_disconnected"]
    return dict(
        endpoints_total=n,
        endpoints_retained=retained,
        endpoints_dropped=n - retained,
        total_pairs=total,
        dropped_endpoint_pairs=total - kept,
        incomparable_pairs=total - comparable,
        ambient_reachable_among_retained=reachable,
        pct_longer_of_all=100 * longer / total if total else None,
        pct_longer_of_ambient_reachable_retained=100 * longer / reachable if reachable else None,
        pct_longer_of_comparable=100 * longer / comparable if comparable else None,
        lengthening_mean_pitch=counts["lengthening_sum_pitch"] / longer if longer else None,
        **counts,
    )


def compare(
    graph: Any,
    lattice: IntArray,
    full: FloatArray,
    nominal: IntArray,
    core: BoolArray,
    allowed: IntArray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run a single restricted graph and score it on nominal and common-core endpoints."""
    retained = nominal[np.isin(nominal, allowed)]
    positions = np.asarray(np.searchsorted(allowed, retained), dtype=np.int64)
    is_core = core[retained]
    local_graph = graph[allowed][:, allowed]
    counters = [
        (empty_counts(), empty_counts()),
        (empty_counts(), empty_counts()),
    ]
    target_locations = lattice[retained]
    target_indices = np.arange(len(retained))
    common_size = int(core.sum())
    for low in range(0, len(retained), BATCH):
        high = min(low + BATCH, len(retained))
        source = retained[low:high]
        restricted = dijkstra(local_graph, directed=True, indices=positions[low:high])[:, positions]
        ambient = full[np.ix_(source, retained)]
        upper = np.arange(low, high)[:, None] < target_indices
        offsets = lattice[source, None, :] - target_locations
        x_dominant = offsets[..., 1] ** 2 >= 3 * offsets[..., 0] ** 2
        core_pairs = is_core[low:high, None] & is_core[None, :]
        for totals, cohort_mask in zip(counters, (upper, upper & core_pairs), strict=True):
            for counts, direction_mask in zip(totals, (x_dominant, ~x_dominant), strict=True):
                add_counts(counts, cohort_mask & direction_mask, ambient, restricted)
    result = []
    for (x, y), (n, kept) in zip(
        counters,
        ((len(nominal), len(retained)), (common_size, int(is_core.sum()))),
        strict=True,
    ):
        counts = {
            key: x[key] + y[key]
            for key in x
            if key not in {"lengthening_max_pitch", "max_finite_ratio"}
        }
        counts["lengthening_max_pitch"] = max(
            x["lengthening_max_pitch"], y["lengthening_max_pitch"]
        )
        ratios = [v["max_finite_ratio"] for v in (x, y) if v["max_finite_ratio"] is not None]
        counts["max_finite_ratio"] = max(ratios) if ratios else None
        result.append(
            dict(
                **summary(counts, n, kept),
                x_dominant_pairs=x["retained_pairs"],
                x_dominant_longer=x["longer"],
                x_dominant_comparable=x["finite_comparable"],
                x_dominant_newly_disconnected=x["newly_disconnected"],
                y_dominant_pairs=y["retained_pairs"],
                y_dominant_longer=y["longer"],
                y_dominant_comparable=y["finite_comparable"],
                y_dominant_newly_disconnected=y["newly_disconnected"],
            )
        )
    return result[0], result[1]


def screen(section: dict[str, str], graph_folder: Path) -> list[dict[str, Any]]:
    """Screen the four preregistered crops for one section and save the graph."""
    with np.load(
        _frozen_input(ROOT / section["spot_cell_coordinates"]), allow_pickle=False
    ) as source:
        lattice = source["array_row_col"]
    graph, xy = graph_from_array(lattice)
    start = perf_counter()
    full = dijkstra(graph, directed=True)
    if not np.allclose(full, full.T, atol=ABSOLUTE_TOLERANCE, rtol=RELATIVE_TOLERANCE):
        raise ValueError("Full graph distance table is asymmetric.")
    section_id = section["section_id"]
    path = graph_folder / f"{section_id}.npz"
    with path.open("xb") as output:
        np.savez_compressed(
            output,
            xy=xy,
            indices=graph.indices,
            indptr=graph.indptr,
            weights=graph.data,
        )
    rows: list[dict[str, Any]] = []
    for axis, axis_name in enumerate(("x", "y")):
        for fraction in (0.5, 0.75):
            threshold = float(np.quantile(xy[:, axis], fraction, method="linear"))
            nominal = np.flatnonzero(xy[:, axis] <= threshold)
            core = xy[:, axis] <= threshold - 1
            for version, shift in (("strict", -1), ("nominal", 0), ("permissive", 1)):
                boundary = threshold + shift
                allowed = np.flatnonzero(xy[:, axis] <= boundary)
                metrics = compare(graph, lattice, full, nominal, core, allowed)
                for cohort, result in zip(
                    ("nominal_endpoints", "common_core"), metrics, strict=True
                ):
                    rows.append(
                        dict(
                            section=section_id,
                            donor=section["donor_id"],
                            axis=axis_name,
                            quantile=fraction,
                            variant=version,
                            cohort=cohort,
                            nominal_threshold_pitch=threshold,
                            variant_threshold_pitch=boundary,
                            parent_points=len(xy),
                            domain_points=len(allowed),
                            parent_undirected_edges=graph.nnz // 2,
                            graph_sha256=sha256(_frozen_input(path)),
                            **result,
                        )
                    )
    print(section_id, f"{len(lattice)} points", f"{perf_counter()-start:.1f}s", flush=True)
    return rows


def main() -> None:
    """Verify the pre-execution seal, then screen all eligible sections once."""
    seal = json.loads((_frozen_input(RUN / "input_freeze.json")).read_text(encoding="utf-8"))
    for expected in ("prepared_input_sha256", "existing_code_and_config_sha256"):
        for name, fingerprint in seal[expected].items():
            if sha256(_frozen_input(ROOT / name)) != fingerprint:
                raise ValueError(f"Pre-execution fingerprint changed: {name}")
    for name, fingerprint in seal["new_screen_source_sha256"].items():
        if sha256(_frozen_input(RUN / name)) != fingerprint:
            raise ValueError(f"Screen or protocol changed: {name}")
    with (_frozen_input(RUN / "sample_split_manifest.csv")).open(
        encoding="utf-8", newline=""
    ) as stream:
        sections = [r for r in csv.DictReader(stream) if r["path_screen"] == "yes"]
    graph_folder = RUN / "sealed_graphs"
    graph_folder.mkdir()
    rows = []
    for section in sections:
        rows.extend(screen(section, graph_folder))
    if len(rows) != 192:
        raise ValueError("Unexpected number of window, variant and endpoint-cohort rows.")
    with (RUN / "path_exposure_results.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump(
        RUN / "screen_environment.json",
        dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            raw_results=relative(RUN / "path_exposure_results.csv"),
            windows=32,
            variants=96,
            rows=192,
            ot_runs=0,
        ),
    )


if __name__ == "__main__":
    main()
