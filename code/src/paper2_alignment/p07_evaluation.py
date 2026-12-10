"""Private P07 evaluation records; predictors never import or receive this module."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from .p07_contracts import FloatArray, PredictionPair


def induced_distances(graph: object, support: np.ndarray) -> FloatArray:
    """Evaluator-only deletion from the saved graph, with no kNN reconstruction."""
    from .p07_prediction import ObservedGraph, graph_distances

    if not isinstance(graph, ObservedGraph):
        raise TypeError("Expected the saved observable graph.")
    if (
        support.ndim != 1
        or len(support) < 2
        or len(set(support.tolist())) != len(support)
        or np.any(support < 0)
        or np.any(support >= graph.node_count)
    ):
        raise ValueError("Invalid private oracle support.")
    inverse = np.full(graph.node_count, -1, dtype=np.int64)
    inverse[support] = np.arange(len(support))
    keep = (inverse[graph.first] >= 0) & (inverse[graph.second] >= 0)
    first, second = inverse[graph.first[keep]], inverse[graph.second[keep]]
    filtered = ObservedGraph(
        len(support),
        np.minimum(first, second),
        np.maximum(first, second),
        graph.weights[keep].copy(),
    )
    return graph_distances(filtered)


def path_diagnostic(
    xf: FloatArray, xs: FloatArray, yf: FloatArray, ys: FloatArray
) -> dict[str, object]:
    """Private evaluator H1b after identity alignment; costs here are D^2, lambda=1.

    Shared costs may contain inf from disconnection; only the common finite
    upper-triangle subset is summarized and its coverage is reported.
    """
    if any(x.shape != xf.shape for x in (xs, yf, ys)) or xf.ndim != 2 or xf.shape[0] != xf.shape[1]:
        raise ValueError("Identity-aligned square cost matrices required.")
    upper = np.triu(np.ones(xf.shape, dtype=bool), 1)
    mask = upper & np.isfinite(xf) & np.isfinite(xs) & np.isfinite(yf) & np.isfinite(ys)
    count, total = int(mask.sum()), int(upper.sum())
    if not count:
        return {"pairs": 0, "total_pairs": total, "coverage": 0.0, "harmful": None}
    xfull, xshared, yfull, yshared = (x[mask] for x in (xf, xs, yf, ys))
    rf, rs = xfull - yfull, xshared - yshared
    delta = (xshared - xfull) - (yshared - yfull)
    errors = [1e-9 * max(1.0, float(np.max(np.abs(x)))) for x in (xfull, xshared, yfull, yshared)]
    exf, exs, eyf, eys = errors
    tau_f, tau_s, tau_k = exf + eyf, exs + eys, sum(errors)
    if np.max(np.abs(rf - rs + delta)) > tau_f + tau_s + tau_k:
        raise ValueError("Path-cost identity failed.")
    ef, es, ak = (float(np.sqrt(np.mean(x * x))) for x in (rf, rs, delta))
    return {
        "pairs": count,
        "total_pairs": total,
        "coverage": count / total,
        "A_K": ak,
        "E_F": ef,
        "E_S": es,
        "tau_rF": tau_f,
        "tau_rS": tau_s,
        "tau_DeltaK": tau_k,
        "harmful": ak > tau_k and ef - es > tau_f + tau_s,
        "unit": "squared_feature_length",
    }


@dataclass(frozen=True)
class EvaluationMap:
    """Private rows aligned to each anonymous view, in original full-res pixel units."""

    source_barcodes: tuple[str, ...]
    target_barcodes: tuple[str, ...]
    source_parent_xy: FloatArray
    target_parent_xy: FloatArray
    source_parent_rows: tuple[int, ...]
    target_parent_rows: tuple[int, ...]

    def true_pairs(self) -> tuple[tuple[int, int], ...]:
        """Construct reference pairs here only, not in method initialization."""
        target = {value: i for i, value in enumerate(self.target_barcodes)}
        return tuple((i, target[x]) for i, x in enumerate(self.source_barcodes) if x in target)


def save_evaluation(mapping: EvaluationMap, path: Path) -> None:
    """Save a private evaluation file separately from the public prediction bundle."""
    value = asdict(mapping)
    value["source_parent_xy"] = mapping.source_parent_xy.tolist()
    value["target_parent_xy"] = mapping.target_parent_xy.tolist()
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def quantize_scores(scores: FloatArray, nodes_max: int) -> tuple[int, ...]:
    """Exact rational half-up grid of stored float64 scores; no clipping."""
    if nodes_max < 1 or scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Finite one-dimensional scores and positive N required.")
    step = Fraction(1, 10**8) + Fraction(nodes_max, 10**12)
    return tuple(int((Fraction.from_float(float(x)) / step + Fraction(1, 2)) // 1) for x in scores)


def grouped_ap(scores: FloatArray, labels: np.ndarray, nodes_max: int) -> float | None:
    """Whole threshold-group AP; all-positive/zero-positive endpoints are undefined."""
    if labels.shape != scores.shape or not np.isin(labels, [False, True]).all():
        raise ValueError("Boolean support labels must follow the score order.")
    positives = int(labels.sum())
    if positives == 0 or positives == len(labels):
        return None
    groups: dict[int, list[int]] = {}
    for i, key in enumerate(quantize_scores(scores, nodes_max)):
        groups.setdefault(key, []).append(i)
    cumulative_n = cumulative_t = 0
    result = 0.0
    for key in sorted(groups, reverse=True):
        members = groups[key]
        true_count = int(labels[members].sum())
        cumulative_n += len(members)
        cumulative_t += true_count
        result += true_count / positives * cumulative_t / cumulative_n
    return result


def evaluate_plan(
    plan: FloatArray, pair: PredictionPair, mapping: EvaluationMap
) -> dict[str, float | None]:
    """Evaluate feasible saved plans with hidden identity and raw-space positions."""
    from .p07_prediction import require_feasible

    pair.validate()
    require_feasible(plan, pair.source.capacities, pair.target.capacities, pair.mass)
    if (len(mapping.source_barcodes), len(mapping.target_barcodes)) != plan.shape:
        raise ValueError("Private map dimensions do not follow the saved plan.")
    truth = mapping.true_pairs()
    source_support = np.zeros(plan.shape[0], dtype=bool)
    target_support = np.zeros(plan.shape[1], dtype=bool)
    for i, j in truth:
        source_support[i] = target_support[j] = True
    maximum = max(plan.shape)
    apx = grouped_ap(plan.sum(1) / pair.source.capacities, source_support, maximum)
    apy = grouped_ap(plan.sum(0) / pair.target.capacities, target_support, maximum)
    identity = sum(float(plan[i, j]) for i, j in truth) / pair.mass
    displacement = 0.0
    for i, xy in enumerate(mapping.source_parent_xy):
        distance = np.linalg.norm(mapping.target_parent_xy - xy, axis=1)
        displacement += float(plan[i] @ distance)
    return {
        "support_ap": None if apx is None or apy is None else (apx + apy) / 2,
        "source_ap": apx,
        "target_ap": apy,
        "identity_mass": identity,
        "displacement_spacing": displacement / (pair.mass * pair.common_spacing_pixels),
    }
