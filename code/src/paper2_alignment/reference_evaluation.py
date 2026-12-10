"""Published region-reference transport metrics; no identity or support truth claims."""

from __future__ import annotations

from math import fsum
from typing import Any

import numpy as np


def region_table(
    plan: np.ndarray, source: tuple[str, ...], target: tuple[str, ...], classes: tuple[str, ...]
) -> np.ndarray:
    """Accumulate all signed floating transport entries, preserving source/target order."""
    if plan.shape != (len(source), len(target)) or not np.isfinite(plan).all():
        raise ValueError("Invalid plan shape or values")
    lookup = {name: k for k, name in enumerate(classes)}
    left = np.asarray([lookup.get(value, -1) for value in source])
    right = np.asarray([lookup.get(value, -1) for value in target])
    i, j = np.nonzero(plan)
    valid = (left[i] >= 0) & (right[j] >= 0)
    result = np.zeros((len(classes), len(classes)), dtype=np.float64)
    np.add.at(result, (left[i[valid]], right[j[valid]]), plan[i[valid], j[valid]])
    return result


def table_metrics(table: np.ndarray, mass: float) -> dict[str, Any]:
    """Fixed-class bidirectional macro; a missing denominator makes primary N/A."""
    rows, columns = table.sum(1), table.sum(0)
    diagonal = np.diag(table)
    source = [float(x / y) if y > 0 else None for x, y in zip(diagonal, rows)]
    target = [float(x / y) if y > 0 else None for x, y in zip(diagonal, columns)]
    values = source + target
    coverage = float(table.sum())
    return {
        "primary_macro": (
            fsum(x for x in values if x is not None) / len(values)
            if all(x is not None for x in values)
            else None
        ),
        "source_per_class": source,
        "target_per_class": target,
        "source_class_mass": rows.tolist(),
        "target_class_mass": columns.tolist(),
        "evaluable_mass": coverage,
        "evaluable_mass_fraction": coverage / mass,
        "same_class_fraction_conditional": (
            float(diagonal.sum()) / coverage if coverage > 0 else None
        ),
        "same_class_mass_fraction": float(diagonal.sum()) / mass,
        "transport_table": table.tolist(),
    }


def evaluate_reference(
    plan: np.ndarray,
    source: tuple[str, ...],
    target: tuple[str, ...],
    classes: tuple[str, ...],
    heldout_source: np.ndarray,
    heldout_target: np.ndarray,
    mass: float,
) -> dict[str, Any]:
    """Compute region agreement and heldout disagreement, with independent scalar checks."""
    table = region_table(plan, source, target, classes)
    result = table_metrics(table, mass)
    independent = np.asarray(
        [
            [
                fsum(
                    float(plan[i, j])
                    for i, j in zip(*np.nonzero(plan))
                    if source[i] == a and target[j] == b
                )
                for b in classes
            ]
            for a in classes
        ]
    )
    table_difference = float(np.max(np.abs(table - independent)))
    if table_difference > 1e-12:
        raise ValueError("Independent region accumulation differs")
    scalar_primary = table_metrics(independent, mass)["primary_macro"]
    if (scalar_primary is None) != (result["primary_macro"] is None):
        raise ValueError("Independent missing-class handling differs")
    if scalar_primary is not None and abs(scalar_primary - result["primary_macro"]) > 1e-12:
        raise ValueError("Independent primary metric differs")
    product = np.outer(plan.sum(1), plan.sum(0)) / plan.sum()
    reference = table_metrics(region_table(product, source, target, classes), mass)
    result["product_reference_macro"] = reference["primary_macro"]
    result["macro_excess_over_product"] = (
        result["primary_macro"] - reference["primary_macro"]
        if result["primary_macro"] is not None and reference["primary_macro"] is not None
        else None
    )
    left = np.linalg.norm(heldout_source, axis=1)
    right = np.linalg.norm(heldout_target, axis=1)
    norms = left[:, None] * right[None, :]
    valid = norms > 0
    cosine = np.zeros(plan.shape, dtype=np.float64)
    np.divide(heldout_source @ heldout_target.T, norms, out=cosine, where=valid)
    costs = 1 - cosine
    valid_mass = float(plan[valid].sum())
    total = float(np.sum(plan[valid] * costs[valid]))
    complete = not bool(np.any((plan > 0) & ~valid))
    scalar_total = fsum(
        float(plan[i, j])
        * (1 - float(np.dot(heldout_source[i], heldout_target[j])) / (left[i] * right[j]))
        for i, j in zip(*np.nonzero(plan))
        if valid[i, j]
    )
    difference = abs(total - scalar_total)
    if difference > 1e-12 * max(1.0, abs(total), abs(scalar_total)):
        raise ValueError("Independent heldout metric differs")
    result.update(
        heldout_disagreement=total / mass if complete else None,
        heldout_valid_conditional=total / valid_mass if valid_mass > 0 else None,
        heldout_valid_mass_fraction=valid_mass / mass,
        independent_table_max_abs=table_difference,
        independent_heldout_sum_difference=difference,
        independent_metrics="PASS",
    )
    return result
