"""Sparse float-weight graphs and observable angular region distances."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components, dijkstra  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from .arc_domains import Region
from .observation_model import Array, SliceObservation

Ints: TypeAlias = np.typing.NDArray[np.int64]


@dataclass(frozen=True)
class MetricGraph:
    """Undirected edges reference the public observation rows; weights are positive."""

    first: Ints
    second: Ints
    weights: Array


def neighbor_edges(values: Array, k: int = 12) -> tuple[Ints, Ints]:
    """Symmetric union kNN, lexicographic edge ordering, no dense all-pairs matrix."""
    if values.ndim != 2 or not np.isfinite(values).all() or not 1 <= k < len(values):
        raise ValueError("Invalid nearest-neighbor inputs.")
    _, indices = cKDTree(values).query(values, k=k + 1, workers=1)
    pairs = {
        (min(i, int(j)), max(i, int(j)))
        for i, row in enumerate(indices)
        for j in row
        if i != int(j)
    }
    a, b = np.asarray(sorted(pairs), dtype=np.int64).T
    if len(pairs) > 2000000 or len(values) > 50000:
        raise ValueError("Graph resource limit exceeded.")
    return a, b


def weighted_graph(
    observation: SliceObservation, mode: str, metric: Array | None = None
) -> MetricGraph:
    """Build own observable graph: ambient, feature-spatial, feature-knn or learned.

    Learned weights use endpoint-average tensors in observed coordinate units.
    This edge surrogate is not a continuous curve-length certificate.
    """
    observation.validate()
    xy, features = observation.coordinates, observation.features
    search = features if mode == "feature_knn" else xy
    a, b = neighbor_edges(search)
    dx = xy[b] - xy[a]
    if mode == "learned":
        if metric is None or metric.shape != (len(xy), 2, 2):
            raise ValueError("Expected one observed-coordinate metric per row.")
        if not np.isfinite(metric).all() or np.any(np.linalg.eigvalsh(metric) <= 0):
            raise ValueError("Nonfinite or rank-deficient raw metric; no jitter.")
        quadratic = np.einsum("ni,nij,nj->n", dx, (metric[a] + metric[b]) / 2, dx)
        weights = np.sqrt(quadratic)
    elif mode == "ambient":
        weights = np.linalg.norm(dx, axis=1)
    elif mode in ("feature_spatial", "feature_knn"):
        weights = np.linalg.norm(features[b] - features[a], axis=1)
    else:
        raise ValueError("Unknown graph weight mode.")
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Nonpositive or nonfinite graph edges.")
    return MetricGraph(a, b, weights)


def angular_regions(observation: SliceObservation, k: int = 4) -> list[Region]:
    """Every k-consecutive marked angular band, using only own xy and known center."""
    xy = observation.coordinates - np.asarray(observation.center)
    theta = np.mod(np.arctan2(xy[:, 1], xy[:, 0]), 2 * np.pi)
    angles = theta[list(observation.markers)]
    if np.any(np.diff(np.sort(angles)) <= 1e-12):
        raise ValueError("Angular marker ambiguity.")
    order = tuple(int(i) for i in np.argsort(angles))
    n = len(order)
    if not 2 <= k <= n:
        raise ValueError("Invalid region size.")
    if n == k:
        return [Region(order, True)]
    return sorted(
        [Region(tuple(order[(i + j) % n] for j in range(k))) for i in range(n)],
        key=lambda region: region.support,
    )


def region_distances(
    observation: SliceObservation, graph: MetricGraph, region: Region | None = None
) -> tuple[Array, tuple[int, ...], dict[str, int]]:
    """Filter parent graph by whole short-angle edges; sparse marker-source SSSP.

    Keep every geometry row inside the band; they carry no transport mass.
    Disconnected bands fail explicitly. No new kNN edges are introduced.
    """
    n = len(observation.coordinates)
    a, b, weights = graph.first, graph.second, graph.weights
    nodes, edges = np.ones(n, dtype=bool), np.ones(len(a), dtype=bool)
    support = tuple(range(len(observation.markers)))
    if region is not None:
        support = region.support
        if not region.full:
            xy = observation.coordinates - np.asarray(observation.center)
            theta = np.mod(np.arctan2(xy[:, 1], xy[:, 0]), 2 * np.pi)
            start, end = [
                theta[observation.markers[i]] for i in (region.order[0], region.order[-1])
            ]
            span = (end - start) % (2 * np.pi)
            u = (theta - start) % (2 * np.pi)
            u = np.where(u > 2 * np.pi - 1e-12, 0, u)
            nodes = u <= span + 1e-12
            lift = (theta[b] - theta[a] + np.pi) % (2 * np.pi) - np.pi
            edges = nodes[a] & nodes[b] & (abs(u[b] - u[a] - lift) <= 1e-10)
    aa, bb, ww = a[edges], b[edges], weights[edges]
    adjacency = csr_matrix((np.r_[ww, ww], (np.r_[aa, bb], np.r_[bb, aa])), shape=(n, n))
    components = int(connected_components(adjacency[nodes][:, nodes], directed=False)[0])
    if components != 1:
        raise ValueError(f"Disconnected observed graph/band: {components} components.")
    markers = [observation.markers[i] for i in support]
    if not nodes[markers].all():
        raise ValueError("Marker outside requested region.")
    distance = np.asarray(dijkstra(adjacency, directed=False, indices=markers)[:, markers])
    if not np.isfinite(distance).all() or not np.allclose(distance, distance.T, atol=1e-10):
        raise ValueError("Unreachable or asymmetric marked distances.")
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0)
    return (
        distance,
        support,
        {"nodes": int(nodes.sum()), "edges": len(aa), "components": components},
    )
