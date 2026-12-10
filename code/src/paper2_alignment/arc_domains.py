"""Unknown arc-domain candidates on observed annular graphs; no truth inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components, dijkstra  # type: ignore[import-untyped]

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
BoolArray: TypeAlias = NDArray[np.bool_]
Bounds: TypeAlias = tuple[list[list[int]], list[list[int]]]
TAU = 2 * np.pi


@dataclass(frozen=True)
class Observation:
    """Own-side coordinates, marked indices and encoded edges; no shared labels."""

    coords: FloatArray
    markers: tuple[int, ...]
    first: IntArray
    second: IntArray
    norm2: tuple[int, ...]
    denominator: int

    def validate(self) -> None:
        """Reject malformed observations or geometry exceeding frozen resource caps."""
        n = len(self.coords)
        if self.coords.shape != (n, 2) or n > 50000 or not np.isfinite(self.coords).all():
            raise ValueError("Invalid coordinates or node limit.")
        if np.any(np.linalg.norm(self.coords, axis=1) <= 0):
            raise ValueError("Known-center annular chart meets origin.")
        if len(self.norm2) > 2000000 or self.denominator <= 0:
            raise ValueError("Edge resource/unit error.")
        if len(self.first) != len(self.second) or len(self.first) != len(self.norm2):
            raise ValueError("Edge arrays differ in size.")
        if np.any(self.first < 0) or np.any(self.second >= n) or np.any(self.first >= self.second):
            raise ValueError("Edges must be unique undirected i<j pairs inside the graph.")
        if len(set(self.markers)) != len(self.markers):
            raise ValueError("Duplicate marked vertices.")
        if any(i < 0 or i >= n for i in self.markers) or any(v <= 0 for v in self.norm2):
            raise ValueError("Invalid marker or nonpositive edge.")

    @property
    def angles(self) -> FloatArray:
        """Independent local chart derived only from observed ambient coordinates."""
        return np.mod(np.arctan2(self.coords[:, 1], self.coords[:, 0]), TAU)


@dataclass(frozen=True)
class Region:
    """Clockwise marker-endpoint band, or complete-domain control."""

    order: tuple[int, ...]
    full: bool = False

    @property
    def support(self) -> tuple[int, ...]:
        """Canonical transportation IDs; all intermediate geometry points remain."""
        return tuple(sorted(self.order))

    def record(self) -> dict[str, Any]:
        """JSON boundary description; endpoints are observed marked IDs, not truth."""
        return {"order": self.order, "full": self.full, "support": self.support}


def candidates(observation: Observation, k: int) -> list[Region]:
    """Generate every physical k-consecutive arc, deduplicating reversed descriptions."""
    observation.validate()
    n = len(observation.markers)
    if not 2 <= k <= n:
        raise ValueError("Expected 2<=k<=number of marked observations.")
    angles = observation.angles[list(observation.markers)]
    if np.any(np.diff(np.sort(angles)) < 1e-12):
        raise ValueError("Marked angular endpoints are not distinct.")
    order = tuple(int(i) for i in np.argsort(angles))
    if k == n:
        return [Region(order, True)]
    result = [Region(tuple(order[(j + t) % n] for t in range(k))) for j in range(n)]
    if len({r.support for r in result}) != n:
        raise ValueError("Physical arc deduplication failed.")
    return sorted(result, key=lambda r: r.support)


def masks(observation: Observation, region: Region) -> tuple[BoolArray, BoolArray]:
    """Keep nodes in a band and only whole legal short-lift edge curves."""
    if region.full:
        return np.ones(len(observation.coords), dtype=bool), np.ones(
            len(observation.first), dtype=bool
        )
    theta = observation.angles
    start, end = (theta[observation.markers[i]] for i in (region.order[0], region.order[-1]))
    span = float((end - start) % TAU)
    if span <= 0:
        raise ValueError("Empty or ambiguous arc.")
    u = (theta - start) % TAU
    u = np.where(u > TAU - 1e-12, 0, u)
    nodes = u <= span + 1e-12
    a, b = observation.first, observation.second
    short = (theta[b] - theta[a] + np.pi) % TAU - np.pi
    if np.any(abs(abs(short) - np.pi) <= 1e-12):
        raise ValueError("Antipodal edge has no unique short lift.")
    edges = nodes[a] & nodes[b] & (abs(u[b] - u[a] - short) <= 1e-10)
    return nodes, edges


def propose_paths(
    observation: Observation, region: Region, source_ids: tuple[int, ...]
) -> tuple[FloatArray, IntArray, BoolArray, BoolArray]:
    """Sparse marked-source Dijkstra only; return all potentials/predecessors for audit."""
    nodes, edges = masks(observation, region)
    a, b = observation.first[edges], observation.second[edges]
    lengths = np.sqrt(np.asarray(observation.norm2, dtype=np.float64)[edges])
    lengths /= observation.denominator
    graph = csr_matrix(
        (np.r_[lengths, lengths], (np.r_[a, b], np.r_[b, a])),
        shape=(len(nodes), len(nodes)),
    )
    if (
        graph.nnz != 2 * len(a)
        or connected_components(graph[nodes][:, nodes], directed=False)[0] != 1
    ):
        raise ValueError("Duplicate edges or disconnected candidate.")
    indices = [observation.markers[i] for i in source_ids]
    if not all(nodes[i] for i in indices):
        raise ValueError("Requested source outside candidate.")
    values, pred = dijkstra(graph, directed=False, indices=indices, return_predecessors=True)
    if not np.isfinite(values[:, nodes]).all():
        raise ValueError("Candidate has unreachable geometry.")
    return np.asarray(values, dtype=np.float64), np.asarray(pred, dtype=np.int64), nodes, edges


def chain_bounds(
    region: Region, segments: dict[tuple[int, int], tuple[int, int]], n: int
) -> Bounds:
    """Combine certified consecutive-segment bounds as a path or complete-domain cycle."""
    lo, hi = [[0] * n for _ in range(n)], [[0] * n for _ in range(n)]
    order = region.order
    links = [(order[i], order[i + 1]) for i in range(len(order) - 1)]
    if region.full:
        links.append((order[-1], order[0]))
    for i in range(len(order)):
        for j in range(i + 1, len(order)):
            path = links[i:j]
            lower = sum(segments[e][0] for e in path)
            h = sum(segments[e][1] for e in path)
            if region.full:
                other = links[j:] + links[:i]
                lower = min(lower, sum(segments[e][0] for e in other))
                h = min(h, sum(segments[e][1] for e in other))
            a, b = order[i], order[j]
            lo[a][b] = lo[b][a] = lower
            hi[a][b] = hi[b][a] = h
    return lo, hi
