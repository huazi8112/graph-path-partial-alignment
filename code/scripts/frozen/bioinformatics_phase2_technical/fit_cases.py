"""Fit sealed technical inputs without reading the reference identity directory."""

from __future__ import annotations

# Relocated source uses explicit package/resource/output roots.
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
import sys  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from fractions import Fraction  # noqa: E402
from typing import Any  # noqa: E402

from prepare_cases import ROOT, RUN, sha256, write_json  # noqa: E402

# isort: split
import numpy as np  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.native_paste2_pipeline import (  # noqa: E402
    fit_native_paste2,
    prepare_native_representation,
)
from paper2_alignment.observed_pgw import hard_plans, plan_matrix  # noqa: E402
from paper2_alignment.p11_baselines import fit_pot  # noqa: E402

K = 4
CFG = {
    "baseline_iteration_limit": 1000,
    "inner_emd_iteration_limit": 200000,
    "baseline_tolerance": 1e-10,
    "feasibility_tolerance": 1e-8,
}
ARMS = ("A", "B", "C", "D", "E", "F", "G", "H")


def integerize(matrices: list[Any]) -> tuple[list[Any], int]:
    """Encode floating matrices jointly over a common power-of-two denominator."""
    proportions = [[float(item).as_integer_ratio() for item in a.flat] for a in matrices]
    denominator = max(d for array in proportions for _, d in array)
    arrays = [
        np.asarray([n * (denominator // d) for n, d in ratios], dtype=object).reshape(a.shape)
        for a, ratios in zip(matrices, proportions, strict=True)
    ]
    return arrays, denominator


def hard_losses(
    x: Any,
    y: Any,
    m: Any,
    candidates: Any,
    arm: str,
) -> tuple[Any, int]:
    """Exact objectives for squared distortion, row signatures and the linear/fused costs."""
    a, b = candidates[:, :, 0], candidates[:, :, 1]
    if arm == "G":
        (cost,), d = integerize([m])
        return cost[a, b].sum(1), d * K
    (dist_x, dist_y), d = integerize([x, y])
    left, right = dist_x[a[:, :, None], a[:, None, :]], dist_y[b[:, :, None], b[:, None, :]]
    if arm == "F":
        left, right = np.sort(left, axis=2), np.sort(right, axis=2)
    scores = ((left - right) ** 2).sum((1, 2))
    denominator = d * d * K * K
    if arm == "H":
        (cost,), e = integerize([m])
        return scores * (K * e) + cost[a, b].sum(1) * denominator, 2 * denominator * K * e
    return scores, denominator


def decode(plan: Any, candidates: Any) -> list[int]:
    """Exactly recover every tied maximum-weight hard decoding of a soft plan."""
    (weights,), _ = integerize([plan])
    scores = weights[candidates[:, :, 0], candidates[:, :, 1]].sum(1)
    return np.flatnonzero(scores == max(scores)).tolist()


def initials(n: int) -> dict[str, Any]:
    """Common feasible product and two deterministic hard starts."""
    plain = tuple(range(K))
    a = tuple(zip(plain, tuple(range(n - 1, n - K - 1, -1)), strict=True))
    b = tuple(zip(tuple(range(n - K, n)), tuple(range(1, K + 1)), strict=True))
    return {
        "product": np.full((n, n), K / n**3),
        "fixed_first": plan_matrix(a, n, n, 1 / n),
        "fixed_second": plan_matrix(b, n, n, 1 / n),
    }


def fit_ablation(inputs: dict[str, Any], case: str) -> dict[str, Any]:
    """Fit the shared eight-arm matrix, reusing analytically identical objectives."""
    x, r, y = (inputs[key] for key in ("ambient_x", "restricted_x", "target"))
    ex, ey = inputs["euclidean_x"], inputs["euclidean_y"]
    expr = inputs.get("expression")
    candidates = np.asarray(hard_plans(6, 6, K), dtype=int)
    starts = initials(6)
    geometry = {
        "A": (x, y),
        "B": (r, y),
        "E": (ex, ey),
        "F": (r, y),
        "G": (ex, ey),
        "H": (ex, ey),
    }
    results: dict[str, dict[str, Any]] = {}
    for arm, (dx, dy) in geometry.items():
        if arm in ("G", "H") and expr is None:
            results[arm] = {"status": "missing_expression"}
            continue
        if arm == "B" and np.array_equal(x, r):
            results[arm] = {"status": "exact_duplicate", "reuses": "A"}
            continue
        losses, den = hard_losses(dx, dy, expr, candidates, arm)
        minimum = min(losses)
        tie_indices = np.flatnonzero(losses == minimum).tolist()
        results[arm] = dict(
            status="completed",
            hard_minimum_exact=str(Fraction(minimum, den)),
            hard_winner_indices=tie_indices,
            enumerated_count=len(candidates),
        )
        if arm in ("G", "F"):
            continue
        cost, alpha = (expr, 0.5) if arm == "H" else (np.zeros((6, 6)), 1)
        try:
            result = fit_pot(alpha, cost, dx, dy, K, starts, CFG, ROOT)
        except (ValueError, RuntimeError, FloatingPointError, AssertionError):
            results[arm]["soft_failure"] = traceback.format_exc()
            continue
        soft = result.pop("plan")
        results[arm]["soft"] = dict(
            **result,
            plan=soft.tolist(),
            decoded_indices=decode(soft, candidates),
        )
    for arm, source in (("C", "A"), ("D", "B")):
        results[arm] = {"status": "exact_duplicate", "reuses": source}
    assert set(results) == set(ARMS)
    print(case, flush=True)
    return results


def fit_curve(inputs: dict[str, Any], case: str) -> dict[str, Any]:
    """Numerically fit each frozen one-sided x-quantile, with exact-input duplicates reused."""
    y = inputs["target"]
    starts = initials(8)
    records: dict[str, Any] = {}
    past: dict[str, Any] = {}
    for step in ("0.5", "0.625", "0.75", "1.0"):
        dx = inputs[f"curve_{step}"]
        same = next((k for k, v in past.items() if np.array_equal(v, dx)), None)
        if same is not None:
            records[step] = {"status": "exact_duplicate", "reuses": same}
            continue
        past[step] = dx
        try:
            result = fit_pot(1.0, np.zeros(y.shape), dx, y, K, starts, CFG, ROOT)
        except (ValueError, RuntimeError, FloatingPointError, AssertionError):
            records[step] = {"status": "soft_failure", "reason": traceback.format_exc()}
            continue
        soft = result.pop("plan")
        records[step] = dict(status="completed", soft=dict(**result, plan=soft.tolist()))
    print(case, flush=True)
    return records


def fit_native(inputs: dict[str, Any], case: str) -> dict[str, Any]:
    """Test native PASTE2 eligibility on two panels declared before any outcomes."""
    if "counts_x" not in inputs:
        return {"status": "missing_expression"}
    genes = tuple(map(str, inputs["gene_ids"]))
    a = np.full(6, 1 / 6)
    config = {"glmpca_seed": 1112302, "feasibility_tolerance": 1e-8}
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            prep = prepare_native_representation(
                csr_matrix(inputs["counts_x"]),
                csr_matrix(inputs["counts_y"]),
                inputs["xy_x"],
                inputs["xy_y"],
                genes,
                ROOT,
                config,
                a=a,
                b=a,
            )
            result = fit_native_paste2(
                prep["M"],
                prep["Dx"],
                prep["Dy"],
                a,
                a,
                K / 6,
                initials(6),
                ROOT,
                config,
            )
        except (
            ImportError,
            OSError,
            ValueError,
            RuntimeError,
            AttributeError,
            TypeError,
            FloatingPointError,
            np.linalg.LinAlgError,
            AssertionError,
        ):
            return {
                "status": "native_failure",
                "reason": traceback.format_exc(),
                "warnings": [str(w.message) for w in captured],
            }
    soft = result["plan"]
    with (RUN / "native_predictions" / f"{case}.npz").open("xb") as output:
        np.savez_compressed(
            output,
            plan=soft,
            matrix=prep["M"],
            dx=prep["Dx"],
            dy=prep["Dy"],
            deviance_trace=prep["deviance_trace"],
        )
    return dict(
        status=result["status"],
        optimization_status=result["optimization_status"],
        successes=result["native_success_count"],
        residual=result["residual"],
        fw_gap=result["fw_gap"],
        preprocessing=prep["metadata"],
        warnings=[str(w.message) for w in captured],
    )


def main(mode: str) -> None:
    """Run one sealed prediction stage and write the prediction fingerprints."""
    sealed = json.loads((_frozen_input(RUN / "input_seal.json")).read_text())
    # Reference digests were recorded by preparation. Prediction only verifies its own inputs.
    for path, fingerprint in sealed.items():
        if not path.startswith("reference/") and sha256(_frozen_input(RUN / path)) != fingerprint:
            raise ValueError(f"Prediction input changed: {path}")
    path = RUN / ("native_predictions" if mode == "native" else "predictions")
    path.mkdir()
    records = json.loads((_frozen_input(RUN / "inputs.json")).read_text())
    for record in records:
        case = record["case"]
        if mode == "native" and case not in {"151673_x50", "section_1_x50"}:
            continue
        if record["status"] != "finite":
            result = {"status": record["status"]}
        else:
            with np.load(
                _frozen_input(RUN / "case_inputs" / f"{case}.npz"), allow_pickle=False
            ) as data:
                inputs = {key: data[key] for key in data.files}
            solver = (
                fit_native
                if mode == "native"
                else fit_ablation if record["kind"] == "ablation" else fit_curve
            )
            result = solver(inputs, case)
        write_json(path / f"{case}.json", result)
    write_json(
        RUN / f"{mode}_seal.json",
        {
            p.relative_to(RUN).as_posix(): sha256(_frozen_input(p))
            for p in sorted(_frozen_glob(path))
        },
    )


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in {"core", "native"}:
        raise ValueError("Specify core or native.")
    main(sys.argv[1])
