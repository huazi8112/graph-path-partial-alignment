"""Pure-array development queries of coarse transport plans at reference locations.

A nearest-source-atom conditional barycenter is a piecewise-constant regional
query, not a cell identity or a continuous registration map. This evaluator has
no file interface, solver, model selection, mass estimation or reference access.
"""

from __future__ import annotations

from typing import TypeAlias, TypedDict

import numpy as np
from numpy.typing import NDArray

Array: TypeAlias = NDArray[np.float64]
LandmarkRow: TypeAlias = dict[str, int | float | str | bool | list[float] | None]
LandmarkSummary: TypeAlias = dict[str, int | float | str | None]


class LandmarkEvaluation(TypedDict):
    """JSON-compatible individual queries and fixed-denominator summaries."""

    rows: list[LandmarkRow]
    summary: LandmarkSummary


def _points(values: Array, name: str) -> Array:
    points = np.asarray(values, dtype=np.float64)
    if (
        points.ndim != 2
        or points.shape[1:] != (2,)
        or len(points) == 0
        or not np.isfinite(points).all()
    ):
        raise ValueError(f"{name} must be a finite nonempty (rows,2) coordinate array.")
    return points


def _distances(points: Array, reference: Array) -> Array:
    with np.errstate(over="ignore", invalid="ignore"):
        offsets = points - reference
        distances = np.hypot(offsets[:, 0], offsets[:, 1])
    if not np.isfinite(distances).all():
        raise ValueError("Coordinate differences overflowed nearest-atom distances.")
    return distances


def evaluate_landmarks(
    source_atoms: Array,
    target_atoms: Array,
    source_capacity: Array,
    plan: Array,
    source_reference: Array,
    target_reference: Array,
    target_diagonal: float,
    row_mass_atol: float = 1e-12,
) -> LandmarkEvaluation:
    """Query one frozen coarse transport plan at K paired structural locations.

    source_atoms/target_atoms are finite (n,2)/(m,2) coordinates in their own
    stored frames. source_capacity is finite positive (n,); plan is finite
    nonnegative (n,m). The caller separately certifies capacity constraints,
    total mass and numerical optimization. This function does not clip plans,
    normalize total mass or require capacities to sum to one.

    source_reference/target_reference are finite paired (K,2), K>=1, used only
    after all plans have been frozen by the calling workflow. Each source query
    uses its nearest source atom, with exact computed-distance ties resolved by
    lowest atom index. Its row is covered only if its mass is strictly greater
    than row_mass_atol. Otherwise prediction/error/spread are None and the query
    is an explicit abstention. Covered predictions are conditional row means of
    target-atom coordinates; trace and RMS spread describe that row's target
    covariance, without statistical uncertainty interpretation.

    Distances and RMS spreads use their corresponding stored-frame units;
    covariance trace uses squared target-frame units. Target errors are divided
    by the externally supplied positive native-frame target_diagonal. Nearest
    atom distances describe representation only: they are not error floors or
    landmark/Wasserstein bounds. Conditional barycenters may lie between atoms.

    The all-reference mean assigns fixed loss 1.0 to every abstention and keeps
    denominator K. It is a prespecified descriptive score, not an upper bound:
    valid normalized errors and their mean can exceed one. It does not establish
    point identity, continuous-map recovery, biological replication or overlap.
    Invalid shapes, nonfinite/negative inputs or nonfinite derived values raise
    ValueError. No actual reference data or files are accessed by this module.
    """
    sx, ty = _points(source_atoms, "source_atoms"), _points(target_atoms, "target_atoms")
    sr = _points(source_reference, "source_reference")
    tr = _points(target_reference, "target_reference")
    capacity = np.asarray(source_capacity, dtype=np.float64)
    transport = np.asarray(plan, dtype=np.float64)
    if (
        len(sr) != len(tr)
        or capacity.shape != (len(sx),)
        or not np.isfinite(capacity).all()
        or np.any(capacity <= 0)
        or transport.shape != (len(sx), len(ty))
        or not np.isfinite(transport).all()
        or np.any(transport < 0)
        or not np.isfinite(target_diagonal)
        or target_diagonal <= 0
        or not np.isfinite(row_mass_atol)
        or row_mass_atol < 0
    ):
        raise ValueError(
            "Invalid paired-reference shapes, plan, capacities, diagonal or tolerance."
        )
    with np.errstate(over="ignore", invalid="ignore"):
        row_mass = transport.sum(axis=1)
        fractions = row_mass / capacity
    if not np.isfinite(row_mass).all() or not np.isfinite(fractions).all():
        raise ValueError("Row mass or capacity fraction overflowed.")
    rows: list[LandmarkRow] = []
    errors: list[float] = []
    traces: list[float] = []
    spreads: list[float] = []
    queried_fractions: list[float] = []
    for index, (source_point, target_point) in enumerate(zip(sr, tr)):
        source_distance = _distances(sx, source_point)
        target_distance = _distances(ty, target_point)
        source_index, target_index = int(np.argmin(source_distance)), int(
            np.argmin(target_distance)
        )
        mass = float(row_mass[source_index])
        fraction = float(fractions[source_index])
        nearest_target_normalized = float(target_distance[target_index]) / target_diagonal
        if not np.isfinite(nearest_target_normalized):
            raise ValueError("Normalized nearest-target distance is nonfinite.")
        queried_fractions.append(fraction)
        row: LandmarkRow = {
            "reference_index": index,
            "source_atom_index": source_index,
            "nearest_source_atom_distance": float(source_distance[source_index]),
            "nearest_target_atom_index": target_index,
            "nearest_target_atom_distance": float(target_distance[target_index]),
            "nearest_target_atom_distance_target_diagonal": nearest_target_normalized,
            "source_capacity": float(capacity[source_index]),
            "row_mass": mass,
            "row_mass_fraction": fraction,
            "covered": mass > row_mass_atol,
            "prediction": None,
            "conditional_covariance_trace": None,
            "conditional_rms_spread": None,
            "conditional_rms_spread_target_diagonal": None,
            "error_target_units": None,
            "error_target_diagonal": None,
            "all_reference_loss": 1.0,
        }
        if mass > row_mass_atol:
            weights = transport[source_index] / mass
            with np.errstate(over="ignore", invalid="ignore"):
                prediction = weights @ ty
                offsets = ty - prediction
                trace = float(np.sum(weights * np.einsum("ij,ij->i", offsets, offsets)))
                spread = float(np.sqrt(trace))
                error = float(np.hypot(*(prediction - target_point)))
                normalized = error / target_diagonal
                normalized_spread = spread / target_diagonal
            if (
                not np.isfinite(prediction).all()
                or not np.isfinite([trace, spread, error, normalized, normalized_spread]).all()
            ):
                raise ValueError("Conditional prediction, spread or normalized error is nonfinite.")
            row.update(
                prediction=prediction.tolist(),
                conditional_covariance_trace=trace,
                conditional_rms_spread=spread,
                conditional_rms_spread_target_diagonal=normalized_spread,
                error_target_units=error,
                error_target_diagonal=normalized,
                all_reference_loss=normalized,
            )
            errors.append(normalized)
            traces.append(trace)
            spreads.append(spread)
        rows.append(row)
    covered, total = len(errors), len(rows)
    summary: LandmarkSummary = {
        "reference_count": total,
        "covered_reference_count": covered,
        "abstained_reference_count": total - covered,
        "reference_coverage": covered / total,
        "covered_mean_error_target_diagonal": float(np.mean(errors)) if covered else None,
        "covered_median_error_target_diagonal": float(np.median(errors)) if covered else None,
        "covered_maximum_error_target_diagonal": max(errors) if covered else None,
        "all_reference_mean_unit_abstention_loss": (sum(errors) + total - covered) / total,
        "queried_row_mass_fraction_minimum": min(queried_fractions),
        "queried_row_mass_fraction_maximum": max(queried_fractions),
        "queried_row_mass_fraction_range": max(queried_fractions) - min(queried_fractions),
        "covered_mean_conditional_covariance_trace": float(np.mean(traces)) if covered else None,
        "covered_mean_conditional_rms_spread": float(np.mean(spreads)) if covered else None,
        "covered_mean_conditional_rms_spread_target_diagonal": (
            float(np.mean(spreads)) / target_diagonal if covered else None
        ),
        "row_mass_atol": float(row_mass_atol),
        "unit_abstention_loss": 1.0,
        "target_diagonal": float(target_diagonal),
        "scope": (
            "Nearest-atom conditional regional queries; no point identity or overlap inference."
        ),
        "nearest_atom_distance_scope": "Representation diagnostics, not error floors or W2 bounds.",
        "unit_abstention_loss_scope": "Fixed descriptive loss; not a universal error upper bound.",
    }
    if any(isinstance(value, float) and not np.isfinite(value) for value in summary.values()):
        raise ValueError("A reference-query summary overflowed.")
    return {"rows": rows, "summary": summary}
