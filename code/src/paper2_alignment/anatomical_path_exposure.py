"""Measure shortest-path exposure in native-pixel anatomical domains."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Literal, TypeAlias

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components, dijkstra  # type: ignore[import-untyped]

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]
BoolArray: TypeAlias = NDArray[np.bool_]
AnnotationLayer = Literal["permissive_tissue", "candidate_shared_anatomy"]
PIXEL_TOLERANCE = 1e-8
COORDINATE_FRAME = "native hires pixels, x column and y row; upper-left origin"


@dataclass(frozen=True)
class Compartment:
    """A validated native-pixel ring with its submitted anatomical name."""

    name: str
    vertices: FloatArray


@dataclass(frozen=True)
class SectionDomain:
    """The union of allowed rings less the union of exclusion rings for one section."""

    included: tuple[Compartment, ...]
    excluded: tuple[Compartment, ...]

    def contains(self, xy: FloatArray) -> BoolArray:
        """Return membership for (n, 2) native [column, row] pixel centers."""
        in_allowed = np.logical_or.reduce(
            [inside_ring(xy, ring.vertices) for ring in self.included]
        )
        for ring in self.excluded:
            in_allowed &= ~inside_ring(xy, ring.vertices)
        return in_allowed


def orientation(a: FloatArray, b: FloatArray, c: FloatArray) -> float:
    """Return a signed determinant in square native pixels."""
    dx, dy = b - a
    ux, uy = c - a
    return float(dx * uy - dy * ux)


def segment_contact(a: FloatArray, b: FloatArray, c: FloatArray, d: FloatArray) -> bool:
    """Detect intersection or touch between two closed native-pixel segments."""
    if np.any(np.maximum(a, b) < np.minimum(c, d) - PIXEL_TOLERANCE) or np.any(
        np.maximum(c, d) < np.minimum(a, b) - PIXEL_TOLERANCE
    ):
        return False
    u, v = orientation(a, b, c), orientation(a, b, d)
    x, y = orientation(c, d, a), orientation(c, d, b)
    return (
        min(u, v) <= PIXEL_TOLERANCE
        and max(u, v) >= -PIXEL_TOLERANCE
        and min(x, y) <= PIXEL_TOLERANCE
        and max(x, y) >= -PIXEL_TOLERANCE
    )


def valid_ring(value: Any, width: int, height: int) -> FloatArray:
    """Validate a simple polygon of finite native (x, y) vertices within the PNG."""
    ring = np.asarray(value, dtype=np.float64)
    if ring.ndim != 2 or ring.shape[1] != 2 or not np.isfinite(ring).all():
        raise ValueError("Polygon vertices must be a finite list of (x, y) pixels.")
    if len(ring) > 1 and np.array_equal(ring[0], ring[-1]):
        ring = ring[:-1]
    if len(ring) < 3 or len(np.unique(ring, axis=0)) != len(ring):
        raise ValueError("A polygon needs at least three distinct vertices and no repeated vertex.")
    if np.any(ring < 0) or np.any(ring > np.array([width - 1, height - 1])):
        raise ValueError("Polygon vertices fall outside their native PNG frame.")
    successor = np.roll(ring, -1, axis=0)
    if abs(np.sum(ring[:, 0] * successor[:, 1] - ring[:, 1] * successor[:, 0])) <= PIXEL_TOLERANCE:
        raise ValueError("A polygon must enclose a nonzero area.")
    for i, a in enumerate(ring):
        b = successor[i]
        for j in range(i + 2, len(ring)):
            if i == 0 and j == len(ring) - 1:
                continue
            if segment_contact(a, b, ring[j], successor[j]):
                raise ValueError("Polygon edges self-intersect.")
    return ring


def inside_ring(xy: FloatArray, ring: FloatArray) -> BoolArray:
    """Use parity membership with the polygon boundary included at native-pixel tolerance."""
    x, y = xy.T
    inside = np.zeros(len(x), dtype=bool)
    boundary = np.zeros_like(inside)
    for (ax, ay), (bx, by) in zip(ring, np.roll(ring, -1, axis=0), strict=True):
        dx, dy = bx - ax, by - ay
        cross = dx * (y - ay) - dy * (x - ax)
        dot = (x - ax) * dx + (y - ay) * dy
        boundary |= (
            (np.abs(cross) <= PIXEL_TOLERANCE * np.hypot(dx, dy))
            & (dot >= -PIXEL_TOLERANCE)
            & (dot <= dx * dx + dy * dy + PIXEL_TOLERANCE)
        )
        if dy != 0:
            inside ^= ((ay > y) != (by > y)) & (x < ax + dx * (y - ay) / dy)
    return inside | boundary


def admit_domains(
    annotation: Mapping[str, Any],
    images: list[dict[str, Any]],
    frames: Mapping[str, dict[str, Any]],
    *,
    layer: AnnotationLayer | None = None,
) -> dict[str, SectionDomain]:
    """Bind one annotation layer to the two registered native PNGs."""
    if (
        not isinstance(annotation.get("annotator_code"), str)
        or not annotation["annotator_code"].strip()
    ):
        raise ValueError("The reader code is missing from the returned region annotation.")
    if annotation.get("coordinates") != COORDINATE_FRAME:
        raise ValueError("The region annotation must declare the native image coordinate frame.")
    if layer is not None and (
        annotation.get("annotation_layer") != layer
        or annotation.get("image_sha256")
        != {sample: frame["raw_image_sha256"] for sample, frame in frames.items()}
    ):
        raise ValueError(f"Expected a {layer} submission bound to the sealed PNG hashes.")
    permissive = layer == "permissive_tissue"
    rows = annotation.get("path_permissive_domains" if permissive else "path_domains")
    if (
        not isinstance(rows, list)
        or len(rows) != 2
        or len(images) != 2
        or len(frames) != 2
        or not all(isinstance(row, dict) for row in rows + images)
    ):
        raise ValueError("Supply exactly one image manifest row and annotation row per section.")
    domains: dict[str, SectionDomain] = {}
    for image in images:
        sample = image["slice_id"]
        if sample in domains or sample not in frames:
            raise ValueError("Unexpected or duplicate section identity in the image manifest.")
        frame = frames[sample]
        width, height = frame["native_image_size_wh"]
        if [image["width"], image["height"]] != [width, height] or (
            image["image_sha256"] != frame["raw_image_sha256"]
        ):
            raise ValueError(f"Reader image frame differs from the sealed source: {sample}")
        if image["native_png"] != frame["raw_image"].rsplit("/", 1)[-1]:
            raise ValueError(f"Reader image name differs from the sealed source: {sample}")
        matches = [row for row in rows if row.get("slice_id") == sample]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one domain record for {sample}.")
        record = matches[0]
        groups: list[tuple[Compartment, ...]] = []
        for field in ("include_polygons", "exclude_polygons"):
            polygons = record.get(field)
            if not isinstance(polygons, list):
                raise ValueError(f"Expected a polygon list for {field}.")
            rings = []
            for polygon in polygons:
                if not isinstance(polygon, dict):
                    raise ValueError("Each polygon must record its structure and vertex list.")
                name = polygon.get("structure")
                if not isinstance(name, str) or not name.strip():
                    raise ValueError("Each included or excluded polygon needs a structure name.")
                rings.append(
                    Compartment(name.strip(), valid_ring(polygon["vertices"], width, height))
                )
            groups.append(tuple(rings))
        if not groups[0]:
            raise ValueError("The returned template contains no included anatomical area.")
        domains[sample] = SectionDomain(groups[0], groups[1])
    names = [{ring.name for ring in domain.included} for domain in domains.values()]
    if not permissive and names[0] != names[1]:
        raise ValueError("The two sections do not declare the same names for included anatomy.")
    return domains


def finite_cohort(
    graph: Any, allowed: IntArray, h5_rows: IntArray, quota: int, seed: int, sample: str
) -> tuple[IntArray, list[int]]:
    """Choose fixed-size endpoints inside the largest induced component, without distances."""
    if not len(allowed):
        return np.empty(0, dtype=np.int64), []
    _, groups = connected_components(graph, directed=False)
    sizes = np.bincount(groups)
    largest: np.integer[Any] = np.max(sizes)
    candidates = np.flatnonzero(sizes[groups] == largest)
    first = candidates[np.argmin(h5_rows[allowed[candidates]])]
    pool = np.flatnonzero(groups == groups[first])

    def rank(local: int) -> bytes:
        return sha256(f"{seed}|{sample}|{h5_rows[allowed[local]]}".encode("ascii")).digest()

    selected = np.array(sorted(sorted(pool.tolist(), key=rank)[:quota]), dtype=np.int64)
    return selected, sorted(sizes.tolist(), reverse=True)


def distance_rows(graph: Any, sources: IntArray) -> FloatArray:
    """Compute weighted distances from the supplied rows with unreachable entries retained."""
    return np.atleast_2d(dijkstra(graph, directed=False, indices=sources))


def exposure(
    graph: Any,
    membership: BoolArray,
    h5_rows: IntArray,
    quota: int,
    seed: int,
    sample: str,
    tolerance: float,
    block: int,
    *,
    permissive: BoolArray | None = None,
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Audit every unordered retained pair and preserve matrices for the fixed finite cohort.

    Distances and absolute differences use native pixels. The relative-change
    threshold is tolerance times the median positive ambient cohort distance.
    Both graphs share original edge weights. A permissive mask restricts the
    baseline to the induced graph on P. The comparison holds endpoints in S
    fixed and requires S to be a subset of P on the observed vertices.
    """
    if (
        graph.shape != (len(h5_rows), len(h5_rows))
        or membership.shape != h5_rows.shape
        or len(np.unique(h5_rows)) != len(h5_rows)
        or quota < 2
        or tolerance <= 0
        or block < 1
    ):
        raise ValueError("Inconsistent geometry, native row identity, or exposure parameters.")
    observed_vertices = len(h5_rows)
    full: Any = csr_matrix(graph)
    if permissive is not None:
        if permissive.shape != membership.shape or permissive.dtype != np.dtype(bool):
            raise ValueError("The permissive mask must be boolean and match the native rows.")
        outside = membership & ~permissive
        if np.any(outside):
            raise ValueError(
                f"Candidate shared domain has {int(np.sum(outside))} spots outside "
                "the permissive tissue domain."
            )
        baseline = np.flatnonzero(permissive)
        full = full[baseline, :][:, baseline]
        h5_rows = h5_rows[baseline]
        membership = membership[baseline]
    allowed = np.flatnonzero(membership)
    masked = full[allowed, :][:, allowed]
    cohort, sizes = finite_cohort(masked, allowed, h5_rows, quota, seed, sample)
    ia = allowed[cohort]
    matrices: dict[str, NDArray[Any]] = {
        "eligible_h5_rows": h5_rows[allowed],
        "cohort_h5_rows": h5_rows[ia],
    }
    scale = None
    if len(cohort) >= 2:
        a = distance_rows(full, ia)[:, ia]
        r = distance_rows(masked, cohort)[:, cohort]
        for table in (a, r):
            if not np.isfinite(table).all() or not np.allclose(
                table, table.T, rtol=1e-12, atol=1e-12
            ):
                raise ValueError(
                    "The fixed finite cohort produced disconnected or asymmetric tables."
                )
        a, r = np.minimum(a, a.T), np.minimum(r, r.T)
        scale = float(np.median(a[np.triu_indices(len(ia), 1)]))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("A nontrivial finite cohort needs a positive ambient scale.")
        matrices.update(cohort_ambient_pixels=a, cohort_restricted_pixels=r)
    eps = tolerance * scale if scale is not None else None
    counts = dict(
        initially_unreachable=0, newly_disconnected=0, finite_unchanged=0, finite_longer=0
    )
    largest_absolute, largest_ratio = None, None
    example = None
    for start in range(0, len(allowed), block):
        rows = np.arange(start, min(start + block, len(allowed)), dtype=np.int64)
        a = distance_rows(full, allowed[rows])[:, allowed]
        r = distance_rows(masked, rows)
        in_upper = rows[:, None] < np.arange(len(allowed))
        reachable_a, reachable_r = np.isfinite(a), np.isfinite(r)
        if np.any(reachable_r & ~reachable_a):
            raise ValueError("Inducing a graph made an initially unreachable pair reachable.")
        counts["initially_unreachable"] += int(np.sum(in_upper & ~reachable_a))
        counts["newly_disconnected"] += int(np.sum(in_upper & reachable_a & ~reachable_r))
        both = in_upper & reachable_r
        if not np.any(both):
            continue
        if eps is None:
            raise ValueError("Reachable pairs need an ambient scale.")
        left, restricted = a[both], r[both]
        if np.any(left <= 0) or np.any(restricted < left - eps):
            raise ValueError(
                "Inducing a graph shortened an originally reachable endpoint distance."
            )
        difference = restricted - left
        longer = difference > eps
        counts["finite_longer"] += int(np.sum(longer))
        counts["finite_unchanged"] += int(np.sum(~longer))
        if np.any(longer):
            ratios = np.where(longer, restricted / left, 1.0)
            j = int(np.argmax(ratios))
            current_absolute = float(difference.max())
            largest_absolute = max(largest_absolute or 0.0, current_absolute)
            if largest_ratio is None or ratios[j] > largest_ratio:
                largest_ratio = float(ratios[j])
                y, x = np.nonzero(both)
                example = (int(rows[y[j]]), int(x[j]))
    expected = len(allowed) * (len(allowed) - 1) // 2
    if sum(counts.values()) != expected:
        raise ValueError("Exposure classes do not partition the retained unordered endpoint pairs.")
    report: dict[str, Any] = {
        "observed_vertices": observed_vertices,
        "path_vertices": len(allowed),
        "unordered_pairs": expected,
        "originally_reachable_pairs": expected - counts["initially_unreachable"],
        "counts": counts,
        "components": sizes,
        "cohort_count": len(cohort),
        "cohort_ready": len(cohort) == quota,
        "ambient_cohort_scale_pixels": scale,
        "maximum_finite_lengthening_pixels": largest_absolute,
        "maximum_finite_ratio": largest_ratio,
        "largest_ratio_h5_rows": h5_rows[allowed[list(example)]].tolist() if example else None,
    }
    if permissive is not None:
        report["baseline_path_vertices"] = len(h5_rows)
    if scale is not None:
        upper = np.triu_indices(len(ia), 1)
        report["cohort_longer_pairs"] = int(
            np.sum(
                (
                    matrices["cohort_restricted_pixels"][upper]
                    - matrices["cohort_ambient_pixels"][upper]
                )
                > tolerance * scale
            )
        )
    return report, matrices
