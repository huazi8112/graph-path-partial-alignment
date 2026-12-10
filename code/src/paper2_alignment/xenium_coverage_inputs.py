"""Native common-box landmark/path exposure for the adopted Xenium coverage count figure.

Only the common-box domain used by S11 is evaluated here. ROI-specific scientific
experiments retain their separate producers and are not fabricated by this input step.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from paper2_alignment.anatomical_path_exposure import distance_rows, inside_ring

Array: TypeAlias = NDArray[np.float64]
FloatArray: TypeAlias = NDArray[np.float64]
Rows: TypeAlias = NDArray[np.int64]
RADIUS = 30.0
SECTIONS = ("Rep1", "Rep2")


def compare_paths(full: Array, limited: Array, eps: float) -> tuple[int, int]:
    """Return counts of finite path increases and newly disconnected partners."""
    first, second = np.isfinite(full), np.isfinite(limited)
    if np.any(second & ~first):
        raise ValueError("Path restriction made an initially unreachable vertex reachable.")
    change = limited[second] - full[second]
    if np.any(change < -eps):
        raise ValueError("Path restriction shortened a distance beyond the frozen tolerance.")
    return int(np.count_nonzero(change > eps)), int(np.count_nonzero(first & ~second))


def landmark_distances(xy: Array, reference: Array) -> Array:
    """Return Euclidean native-micrometer distances of three landmarks to a cell pool."""
    delta = reference[:, None, :] - xy[None, :, :]
    return np.hypot(delta[..., 0], delta[..., 1])


def trace(
    graph: csr_matrix,
    nominal: Rows,
    inward: Rows,
    nearby: Rows,
    eps: float,
) -> dict[int, tuple[int, int, int, int]]:
    """Compare each nearby anchor to all eligible inward endpoints in three graphs."""
    result: dict[int, tuple[int, int, int, int]] = {}
    if not len(nearby):
        return result
    g_nominal, g_inward = graph[nominal][:, nominal], graph[inward][:, inward]
    targets = np.searchsorted(nominal, inward)
    for i in nearby:
        a = distance_rows(graph, np.array([i], dtype=np.int64))[0, inward]
        n = distance_rows(g_nominal, np.searchsorted(nominal, [i]))[0, targets]
        s = distance_rows(g_inward, np.searchsorted(inward, [i]))[0, :]
        result[int(i)] = (*compare_paths(a, n, eps), *compare_paths(a, s, eps))
        compare_paths(n, s, eps)
    return result


def side_rows(
    sample: str,
    name: str,
    ring: Array,
    xy: Array,
    graph: csr_matrix,
    markers: Array,
    config: dict[str, Any],
    inset_rule: Any,
    expected: dict[str, Any],
    panel_file: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Bind a frozen domain and enumerate every eligible local candidate."""
    nominal_mask = inside_ring(xy, ring)
    nominal = np.flatnonzero(nominal_mask)
    inward = np.flatnonzero(
        nominal_mask & (inset_rule(xy, ring) >= config["path_boundary_inset_native_um"])
    )
    if len(nominal) != expected["nominal_cells"] or len(inward) != expected["inward_cells"]:
        raise ValueError(f"Cannot reproduce original domain: {sample} {name}")
    with np.load(panel_file, allow_pickle=False) as saved:
        panel = saved["xy_um" if name == "common_box" else "native_xys_um"]
        ambient = saved["ambient_um"]
        if len(panel) != config["endpoints_per_side"] or ambient.shape != (192, 192):
            raise ValueError("Unexpected frozen panel size.")
    eps = config["path_change_tolerance"] * float(np.median(ambient[np.triu_indices(192, 1)]))
    pool_distances = landmark_distances(xy[inward], markers)
    nearby = pool_distances <= RADIUS
    path_changes = trace(graph, nominal, inward, inward[nearby.any(axis=0)], eps)
    inside = inside_ring(markers, ring)
    panel_nearest = landmark_distances(panel, markers).min(axis=1)
    observed_nearest = landmark_distances(xy, markers).min(axis=1)
    summary, anchors = [], []
    for key, mask in enumerate(nearby):
        hits = inward[mask]
        counts = [path_changes[int(i)] for i in hits]
        summary.append(
            {
                "sample": sample,
                "domain": name,
                "pair_key": key,
                "inside_nominal": bool(inside[key]),
                "inward_pool_size": len(inward),
                "nearest_observed_um": float(observed_nearest[key]),
                "nearest_panel_um": float(panel_nearest[key]),
                "nearest_inward_um": float(pool_distances[key].min()),
                "local_native_count": len(hits),
                "nominal_exposed_anchors": sum(c[0] > 0 for c in counts),
                "inset_exposed_anchors": sum(c[2] > 0 for c in counts),
                "nominal_disconnect_anchors": sum(c[1] > 0 for c in counts),
                "inset_disconnect_anchors": sum(c[3] > 0 for c in counts),
                "tolerance_um": eps,
            }
        )
        for idx, distance, (n, dn, s, ds) in zip(
            hits, pool_distances[key, mask], counts, strict=True
        ):
            anchors.append(
                dict(
                    sample=sample,
                    domain=name,
                    pair_key=key,
                    native_row=int(idx),
                    distance_um=float(distance),
                    nominal_longer=n,
                    nominal_disconnect=dn,
                    inset_longer=s,
                    inset_disconnect=ds,
                )
            )
    return summary, anchors


def paired(sides: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Combine matching landmark keys, keeping no-coverage cases in the denominator."""
    by_key = {(r["sample"], r["domain"], r["pair_key"]): r for r in sides}
    result = []
    for domain in dict.fromkeys(r["domain"] for r in sides):
        for key in range(3):
            pair = [by_key[side, domain, key] for side in SECTIONS]
            inside = all(r["inside_nominal"] for r in pair)
            native = inside and all(r["local_native_count"] > 0 for r in pair)
            row = dict(
                domain=domain,
                pair_key=key,
                paired_inside_nominal=inside,
                bilateral_native_geometry=native,
                bilateral_panel_geometry=inside
                and all(r["nearest_panel_um"] <= RADIUS for r in pair),
            )
            for arm in ("nominal", "inset"):
                exposure = [r[f"{arm}_exposed_anchors"] > 0 for r in pair]
                row[f"{arm}_any_side_exposed"] = native and any(exposure)
                row[f"{arm}_both_sides_exposed"] = native and all(exposure)
            result.append(row)
    return result


def knn_graph(xy: Array, k: int) -> Any:
    """Return a sparse symmetric union of directed Euclidean k-NN graphs."""
    if xy.ndim != 2 or len(xy) <= k or k < 1 or not np.isfinite(xy).all():
        raise ValueError("Invalid coordinates or neighbor count.")
    tree = cKDTree(xy)
    radii = tree.query(xy, k=k + 1)[0][:, -1]
    neighborhoods = tree.query_ball_point(xy, np.nextafter(radii, np.inf))
    neighbors = np.empty((len(xy), k), dtype=np.int64)
    for i, index in enumerate(neighborhoods):
        ids = np.asarray(index, dtype=np.int64)
        ids = ids[ids != i]
        squared = ((xy[ids] - xy[i]) ** 2).sum(axis=1)
        if len(ids) < k or np.any(squared == 0):
            raise ValueError("Missing neighbors or duplicate spatial coordinates.")
        neighbors[i] = ids[np.lexsort((ids, squared))[:k]]
    rows, cols = np.repeat(np.arange(len(xy)), k), neighbors.ravel()
    distances = np.linalg.norm(xy[rows] - xy[cols], axis=1)
    graph = csr_matrix((distances, (rows, cols)), shape=(len(xy), len(xy)))
    return graph.maximum(graph.T).tocsr()


def distance_to_boundary(xy: FloatArray, ring: FloatArray) -> FloatArray:
    """Return distance in native micrometers to the closest closed line segment."""
    length = np.full(len(xy), np.inf)
    for start, end in zip(ring, np.roll(ring, -1, axis=0), strict=True):
        edge = end - start
        offset = xy - start
        fraction = np.clip((offset @ edge) / (edge @ edge), 0.0, 1.0)
        length = np.minimum(length, np.linalg.norm(offset - fraction[:, None] * edge, axis=1))
    return length
