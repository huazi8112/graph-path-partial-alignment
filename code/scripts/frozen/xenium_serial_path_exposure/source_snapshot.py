"""Measure path-domain exposure on the Xenium pair without reading scoring landmarks."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))
from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_glob as _frozen_glob  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, TypeAlias  # noqa: E402

from project_runtime import prepare_runtime, sha256  # noqa: E402

ROOT = _FROZEN.output_root
prepare_runtime(ROOT)

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.anatomical_path_exposure import (  # noqa: E402
    distance_rows,
    finite_cohort,
    inside_ring,
)
from run_mosta_path_diagnostic import knn_graph, symmetric_metric  # noqa: E402

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
EROSION_UM = 30.0
SOURCE_BLOCK = 8


def distance_to_boundary(xy: FloatArray, ring: FloatArray) -> FloatArray:
    """Return distance in native micrometers to the closest closed line segment."""
    length = np.full(len(xy), np.inf)
    for start, end in zip(ring, np.roll(ring, -1, axis=0), strict=True):
        edge = end - start
        offset = xy - start
        fraction = np.clip((offset @ edge) / (edge @ edge), 0.0, 1.0)
        length = np.minimum(length, np.linalg.norm(offset - fraction[:, None] * edge, axis=1))
    return length


def metric(graph: Any, points: IntArray) -> FloatArray:
    """Slice fixed endpoints from bounded-memory Dijkstra blocks."""
    rows = [
        distance_rows(graph, points[i : i + SOURCE_BLOCK])[:, points]
        for i in range(0, len(points), SOURCE_BLOCK)
    ]
    return symmetric_metric(np.concatenate(rows))


def reachable_count(graph: Any, endpoints: IntArray) -> int:
    """Count all unordered connected endpoint pairs from component sizes."""
    _, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels[endpoints]).astype(np.int64)
    return int(np.sum(sizes * (sizes - 1) // 2))


def audit_side(
    sample: str, geometry: Path, ring: FloatArray, config: dict[str, Any], output: Path
) -> dict[str, Any]:
    """Reuse the frozen graph and endpoint rules, with one planned boundary shift."""
    start = time.perf_counter()
    with np.load(_frozen_input(geometry / f"{sample}_native.npz"), allow_pickle=False) as f:
        xy = f["xy_um"]
        cells = f["cell_ids"]
    selected = inside_ring(xy, ring)
    inset = selected & (distance_to_boundary(xy, ring) >= EROSION_UM)
    native_graph = knn_graph(xy, config["neighbors"])
    nominal_idx = np.flatnonzero(selected)
    common_idx = np.flatnonzero(inset)
    nominal_graph = native_graph[nominal_idx][:, nominal_idx]
    inset_graph = native_graph[common_idx][:, common_idx]
    _, keep = np.unique(cells, return_index=True)
    if len(keep) != len(xy):
        raise ValueError("Nonunique native cell keys.")
    local, sizes = finite_cohort(
        inset_graph, common_idx, cells, config["endpoints_per_side"], config["seed"], sample
    )
    if len(local) != config["endpoints_per_side"]:
        raise ValueError("No full connected cohort in the fixed inward domain.")
    panel = common_idx[local]
    print(sample, "graph vertices", len(xy), "panel", len(panel), flush=True)
    ambient = metric(native_graph, panel)
    restricted = metric(nominal_graph, np.searchsorted(nominal_idx, panel))
    inward = metric(inset_graph, local)
    tri = np.triu_indices(len(panel), k=1)
    eps = config["path_change_tolerance"] * float(np.median(ambient[tri]))
    nominal_delta = (restricted - ambient)[tri]
    inward_delta = (inward - ambient)[tri]
    if np.any(nominal_delta < -eps) or np.any(inward_delta < nominal_delta - eps):
        raise ValueError("The nested paths failed monotonicity on retained endpoints.")
    first = nominal_delta > eps
    second = inward_delta > eps
    if np.any(first & ~second):
        raise ValueError("The fixed change classifications are not nested.")
    np.savez_compressed(
        output / f"{sample}_distances.npz",
        cell_ids=cells[panel],
        xy_um=xy[panel],
        native_row_index=panel,
        ambient_um=ambient,
        restricted_um=restricted,
        inward_um=inward,
    )
    all_pairs = len(common_idx) * (len(common_idx) - 1) // 2
    ambient_reachable = reachable_count(native_graph, common_idx)
    nominal_reachable = reachable_count(nominal_graph, np.searchsorted(nominal_idx, common_idx))
    inward_reachable = reachable_count(inset_graph, np.arange(len(common_idx)))
    if not 0 <= inward_reachable <= nominal_reachable <= ambient_reachable <= all_pairs:
        raise ValueError("The nested path domains failed connectivity monotonicity.")
    return {
        "native_cells": len(cells),
        "nominal_cells": int(selected.sum()),
        "inward_cells": int(inset.sum()),
        "inward_largest_component": sizes[0],
        "whole_common_endpoints": {
            "pairs": all_pairs,
            "ambient_unreachable": all_pairs - ambient_reachable,
            "nominal_newly_disconnected": ambient_reachable - nominal_reachable,
            "inward_newly_disconnected": ambient_reachable - inward_reachable,
        },
        "panel": {
            "endpoint_count": len(panel),
            "pairs": len(first),
            "tolerance_um": eps,
            "nominal_longer": int(first.sum()),
            "inward_longer": int(second.sum()),
            "longer_under_both_boundaries": int((first & second).sum()),
            "nominal_max_increase_um": float(nominal_delta.max()),
            "inward_max_increase_um": float(inward_delta.max()),
            "nominal_max_ratio": float((restricted[tri] / ambient[tri]).max()),
            "inward_max_ratio": float((inward[tri] / ambient[tri]).max()),
            "nominal_positive_median_um": (
                float(np.median(nominal_delta[first])) if first.any() else None
            ),
        },
        "seconds": time.perf_counter() - start,
    }


def write_json(path: Path, value: Any) -> None:
    """Write a fresh record with strict JSON numbers."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main() -> None:
    """Freeze the limited geometry scope before opening native coordinates."""
    geometry = ROOT / "runs/quality/xenium_serial_input_intake_001/geometry_input"
    donor = "one breast-cancer block, two Xenium slices"
    config_file = ROOT / "code/configs/mosta_path_diagnostic_v1.json"
    config = json.loads(_frozen_input(config_file).read_text(encoding="utf-8"))
    run = _FROZEN.run_directory()
    shutil.copyfile(__file__, run / "source_snapshot.py")
    write_json(
        run / "effective_config.json",
        {
            "scope": donor,
            "input_sha256": {
                f.name: sha256(_frozen_input(f))
                for f in sorted(_frozen_glob(geometry))
                if f.is_file()
            },
            "base_config_sha256": sha256(_frozen_input(config_file)),
            "normalization": "native micrometers, path tolerance times ambient median",
            "path_boundary_inset_native_um": EROSION_UM,
            "endpoints_per_side": config["endpoints_per_side"],
            "path_change_tolerance": config["path_change_tolerance"],
            "nn": config["neighbors"],
            "seed": config["seed"],
            "full_domain": "all observed original cells",
            "restricted_domain": "externally published overlapping ROI candidate",
            "landmarks_used": False,
        },
    )
    domains = json.loads((_frozen_input(geometry / "domain.json")).read_text(encoding="utf-8"))[
        "rings"
    ]
    outputs = {}
    for sample, ring in domains.items():
        outputs[sample] = audit_side(sample, geometry, np.asarray(ring), config, run)
        print(sample, json.dumps(outputs[sample]), flush=True)
    write_json(run / "geometry_results.json", {"status": "complete", "sections": outputs})
    print(run.relative_to(ROOT).as_posix(), flush=True)


if __name__ == "__main__":
    main()
