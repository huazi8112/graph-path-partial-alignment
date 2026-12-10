"""Exact certificates on uniform partial-transport polytopes for paired path domains."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import numpy as np
from numpy.typing import NDArray

from paper2_alignment.workflow_certificate_primitives import (
    BATCH_SIZE,
    audit,
    hard_losses,
    kernel_integers,
)


def certify_domain(
    source: NDArray[np.float64],
    target: NDArray[np.float64],
    vertices: NDArray[np.int64],
    reference: list[int],
) -> dict[str, Any]:
    """Certify an unregularized squared-loss uniform partial-GW reference.

    ``vertices`` must enumerate every feasible hard matching of the declared
    cardinality. Edge IDs use source-row-major order. The integer-flow polytope
    is the convex hull of these vertices. Every bilinear squared-loss term is
    nonnegative, so a unique zero-loss hard vertex is also the unique soft
    optimum. Positive-loss references use the existing exact cross-term audit
    with its unchanged fallback budget; inconclusive outcomes remain explicit.
    """
    if (
        source.ndim != 2
        or source.shape[0] != source.shape[1]
        or target.shape != source.shape
        or not np.isfinite(source).all()
        or not np.isfinite(target).all()
        or vertices.ndim != 2
        or vertices.shape[1] != len(reference)
        or not len(vertices)
    ):
        raise ValueError("Expected matching finite square distances and nonempty hard vertices.")
    reference_array = np.asarray(reference, dtype=np.int64)
    matches = np.flatnonzero(np.all(vertices == reference_array, axis=1))
    if len(matches) != 1:
        raise ValueError("Reference must occur exactly once in the complete vertex enumeration.")
    kernel, scale = kernel_integers(source, target)
    divisor = scale * vertices.shape[1] ** 2
    losses = np.empty(len(vertices), dtype=object)
    for offset in range(0, len(vertices), BATCH_SIZE):
        block = vertices[offset : offset + BATCH_SIZE]
        losses[offset : offset + len(block)] = kernel[block[:, :, None], block[:, None, :]].sum(
            axis=(1, 2)
        )
    if source.shape == (8, 8) and vertices.shape[1] == 4:
        independent, independent_divisor = hard_losses(source, target, vertices)
        if not np.array_equal(losses * independent_divisor, independent * divisor):
            raise ValueError("Kernel scores differ from the independent hard-pair calculation.")
    reference_value = int(losses[matches[0]])
    if reference_value == 0:
        if any(int(value) < 0 for value in losses):
            raise ValueError("A squared-loss hard objective cannot be negative.")
        ties = int(np.count_nonzero(losses == 0))
        other = np.arange(len(vertices)) != matches[0]
        minimum_other = int(min(losses[other]))
        return {
            "status": "certified_unique_soft" if ties == 1 else "certified_nonunique_soft",
            "proof": "complete hard enumeration plus nonnegative squared-loss bilinear terms",
            "vertices": len(vertices),
            "reference_exact": "0",
            "hard_reference_ties": ties,
            "hard_other_min_gap_exact": str(Fraction(minimum_other, divisor)),
            "exact_fallbacks": 0,
        }
    result = audit(kernel, scale, vertices, reference, len(source))
    result["proof"] = "existing exact hard-diagonal and cross-term sufficient certificate"
    return result
