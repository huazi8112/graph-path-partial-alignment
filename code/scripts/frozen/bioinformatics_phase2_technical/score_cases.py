"""Score sealed predictions against separate identities, then audit their objectives."""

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


import csv  # noqa: E402
import json  # noqa: E402
from fractions import Fraction  # noqa: E402
from itertools import product  # noqa: E402
from typing import Any  # noqa: E402

from fit_cases import ARMS, RUN, K, decode, hard_plans, sha256, write_json  # noqa: E402

# isort: split
import numpy as np  # noqa: E402


def load(name: str) -> Any:
    """Read one frozen UTF-8 JSON product."""
    return json.loads((_frozen_input(RUN / name)).read_text(encoding="utf-8"))


def expand(results: dict[str, Any], arm: str) -> dict[str, Any]:
    """Follow an explicitly recorded objective reuse."""
    result = results[arm]
    while "reuses" in result:
        result = results[result["reuses"]]
    return result


def exact(x: Any, y: Any, m: Any, pairs: Any, arm: str) -> Fraction:
    """Direct Fraction objective used to independently rescore references and winners."""
    features = None
    if arm in ("G", "H"):
        features = sum((Fraction.from_float(float(m[i, j])) for i, j in pairs), Fraction()) / K
        if arm == "G":
            return features
    if arm == "F":
        x_lattice = [[Fraction.from_float(float(x[i, k])) for k, _ in pairs] for i, _ in pairs]
        y_lattice = [[Fraction.from_float(float(y[j, l])) for _, l in pairs] for _, j in pairs]
        dx, dy = [list(map(sorted, a)) for a in (x_lattice, y_lattice)]
        structure = (
            sum(((a - b) ** 2 for ax, by in zip(dx, dy) for a, b in zip(ax, by)), Fraction()) / K**2
        )
    else:
        structure = (
            sum(
                (
                    (Fraction.from_float(float(x[i, k])) - Fraction.from_float(float(y[j, l]))) ** 2
                    for (i, j), (k, l) in product(pairs, repeat=2)
                ),
                Fraction(),
            )
            / K**2
        )
    return (structure + features) / 2 if features is not None else structure


def scores(candidates: Any, winners: list[int], reference: Any) -> tuple[float, float]:
    """Worst pooled support and point-pair F1 among listed tied hard plans."""
    r = set(map(tuple, reference))
    rx, ry = map(set, zip(*r))
    sf, pf = [], []
    for i in winners:
        plan = set(candidates[i])
        a, b = map(set, zip(*plan))
        sf.append((len(a & rx) + len(b & ry)) / (2 * K))
        pf.append(len(plan & r) / K)
    return min(sf), min(pf)


def compare_plan(plan: Any, x: Any, y: Any, m: Any, arm: str, expected: float) -> float:
    """Verify normalized mass, capacities and objective from the stored soft plan."""
    p = np.asarray(plan, dtype=float)
    n = len(p)
    mass = K / n
    violation = max(abs(p.sum() - mass), -p.min(), p.sum(0).max() - 1 / n, p.sum(1).max() - 1 / n)
    normalized = p / mass
    residual = (x[:, None, :, None] - y[None, :, None, :]) ** 2
    structure = float(np.sum(residual * normalized[:, :, None, None] * normalized[None, None]))
    selected = (structure + float(np.sum(m * normalized))) / 2 if arm == "H" else structure
    if violation > 1e-8 or abs(selected - expected) > 1e-8:
        raise ValueError("Saved numerical plan failed independent capacity or objective check.")
    return float(selected)


def ablation(row: dict[str, Any], z: dict[str, Any], reference: Any) -> list[dict[str, Any]]:
    """Score exact hard winners, soft output, and the theorem-relevant margin."""
    case = row["case"]
    prediction = load(f"predictions/{case}.json")
    x, r, y = (z[k] for k in ("ambient_x", "restricted_x", "target"))
    ex, ey = z["euclidean_x"], z["euclidean_y"]
    expr = z.get("expression")
    methods = {
        "A": (x, y),
        "B": (r, y),
        "C": (x, y),
        "D": (r, y),
        "E": (ex, ey),
        "F": (r, y),
        "G": (ex, ey),
        "H": (ex, ey),
    }
    candidates = hard_plans(6, 6, K)
    if len(candidates) != 5400 or len(set(candidates)) != 5400:
        raise ValueError("Invalid hard candidate domain.")
    output = []
    for arm in ARMS:
        dx, dy = methods[arm]
        result = expand(prediction, arm)
        if result["status"] != "completed":
            output.append(dict(case=case, method=arm, status=result["status"]))
            continue
        minimum = Fraction(result["hard_minimum_exact"])
        truth = exact(dx, dy, expr, reference, arm)
        winners = result["hard_winner_indices"]
        # All ties are rescored directly using independent rational arithmetic.
        if any(exact(dx, dy, expr, candidates[i], arm) != minimum for i in winners):
            raise ValueError("Stored hard optima failed independent exact rescoring.")
        if truth < minimum:
            raise ValueError("Reference is feasible and cannot beat the hard optimum.")
        support, pairing = scores(candidates, winners, reference)
        metric = dict(
            case=case,
            method=arm,
            status="completed",
            reuses=prediction[arm].get("reuses", ""),
            hard_worst_support_f1=support,
            hard_worst_pair_f1=pairing,
            hard_minimum_exact=str(minimum),
            hard_ties=len(winners),
            reference_exact=str(truth),
            witness_gain_exact=str(truth - minimum),
            witness_gain=float(truth - minimum),
            witness_hard_plan=(candidates[winners[0]]),
            ref_is_unique_soft_zero=(
                arm in "ABCDE"
                and truth == 0
                and len(winners) == 1
                and pairing == 1
                and (dx[~np.eye(len(dx), dtype=bool)] > 0).all()
                and (dy[~np.eye(len(dy), dtype=bool)] > 0).all()
            ),
            reference_excluded_by_hard_witness=bool(truth > minimum),
            changed_distance_pairs=int(np.count_nonzero(np.triu(np.abs(x - r) > 1e-10, 1))),
            feature_range=float(np.ptp(expr)) if expr is not None else None,
        )
        if "soft" in result:
            soft = result["soft"]
            value = compare_plan(soft["plan"], dx, dy, expr, arm, soft["objective"])
            sf, pf = scores(candidates, soft["decoded_indices"], reference)
            metric.update(
                numerical_loss=value,
                numerical_support_f1=sf,
                numerical_pair_f1=pf,
                numerical_fw_gap=soft["fw_gap"],
                numerical_start=soft["start"],
                numerical_decode_ties=len(soft["decoded_indices"]),
            )
        elif "soft_failure" in result:
            metric["numerical_status"] = "solver_failure"
        output.append(metric)
    return output


def curves(row: dict[str, Any], z: dict[str, Any], refs: dict[str, Any]) -> list[dict[str, Any]]:
    """Record exact prespecified R/Q comparisons and numerical displacement by threshold."""
    case = row["case"]
    prediction = load(f"predictions/{case}.json")
    y, base = z["target"], z["curve_0.5"]
    output = []
    initial = None
    for q, step in prediction.items():
        x = z[f"curve_{q}"]
        r = exact(x, y, None, refs["reference"], "A")
        private = exact(x, y, None, refs["private_competitor"], "A")
        result = expand(prediction, q)
        metric = dict(
            case=case,
            quantile=q,
            status=result["status"],
            reuses=step.get("reuses", ""),
            reference_exact=str(r),
            private_exact=str(private),
            reference_loss=float(r),
            private_loss=float(private),
            reference_minus_private=float(r - private),
            ordering="R" if r < private else "Q" if private < r else "tie",
            changed_distance_pairs=int(np.count_nonzero(np.triu(np.abs(x - base) > 1e-10, 1))),
        )
        if "soft" in result:
            soft = result["soft"]
            p = np.asarray(soft["plan"])
            objective = compare_plan(p, x, y, None, "A", soft["objective"])
            if q == "0.5":
                initial = p
            metric.update(
                numerical_loss=objective,
                numerical_fw_gap=soft["fw_gap"],
                normalised_joint_tv_from_x50=(
                    float(np.abs(p - initial).sum() / (2 * K / len(p)))
                    if initial is not None
                    else None
                ),
                normalised_source_support_mass_tv_from_x50=(
                    float(np.abs(p.sum(1) - initial.sum(1)).sum() / (2 * K / len(p)))
                    if initial is not None
                    else None
                ),
                normalised_target_support_mass_tv_from_x50=(
                    float(np.abs(p.sum(0) - initial.sum(0)).sum() / (2 * K / len(p)))
                    if initial is not None
                    else None
                ),
            )
        output.append(metric)
    return output


def table(name: str, rows: list[dict[str, Any]]) -> None:
    """Write evaluation table with all encountered columns."""
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (RUN / name).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Independently verify frozen inputs/outputs before opening scoring identities."""
    for seal in ("input_seal.json", "core_seal.json", "native_seal.json"):
        for path, fingerprint in load(seal).items():
            assert sha256(_frozen_input(RUN / path)) == fingerprint, path
    ablations: list[dict[str, Any]] = []
    curve: list[dict[str, Any]] = []
    native: list[dict[str, Any]] = []
    for row in load("inputs.json"):
        case = row["case"]
        if row["status"] != "finite":
            stub = dict(case=case, status=row["status"])
            if row["kind"] == "ablation":
                ablations.extend(dict(**stub, method=arm) for arm in ARMS)
            else:
                curve.extend(dict(**stub, quantile=q) for q in ("0.5", "0.625", "0.75", "1.0"))
            continue
        refs = load(f"reference/{case}.json")
        ix, iy = refs["source_graph_rows"], refs["target_graph_rows"]
        truth = refs["reference"]
        assert sorted(map(tuple, truth)) == [
            (i, j) for i in range(len(ix)) for j in range(len(iy)) if ix[i] == iy[j]
        ]
        with np.load(
            _frozen_input(RUN / "case_inputs" / f"{case}.npz"), allow_pickle=False
        ) as package:
            z = {key: package[key] for key in package.files}
        if row["kind"] == "ablation":
            ablations.extend(ablation(row, z, truth))
        else:
            assert len(refs["private_competitor"]) == 4
            assert all(ix[i] not in iy and iy[j] not in ix for i, j in refs["private_competitor"])
            curve.extend(curves(row, z, refs))
    candidates = hard_plans(6, 6, K)
    for outcome in sorted(_frozen_glob(RUN / "native_predictions", "*.json")):
        case = outcome.stem
        record = json.loads(_frozen_input(outcome).read_text())
        entry = dict(case=case, status=record.get("status"))
        path = outcome.with_suffix(".npz")
        if path.is_file():
            with np.load(_frozen_input(path), allow_pickle=False) as z:
                plan = z["plan"]
            indices = decode(plan, np.asarray(candidates, dtype=int))
            sf, pf = scores(candidates, indices, load(f"reference/{case}.json")["reference"])
            entry.update(
                support_f1=sf,
                pair_f1=pf,
                successes=record["successes"],
                optimization_status=record["optimization_status"],
            )
        native.append(entry)
    assert len(ablations) == 256 and len(curve) == 32 and len(native) == 2
    table("ablation_scores.csv", ablations)
    table("curve_scores.csv", curve)
    table("native_eligibility.csv", native)
    write_json(
        RUN / "scoring_audit.json",
        dict(
            checked_input_and_prediction_seals=True,
            identities_rebuilt_from_graph_rows=True,
            hard_winners_independently_rescored=True,
            soft_plan_capacity_and_objectives_rechecked=True,
            rows={"ablation": len(ablations), "curve": len(curve), "native": len(native)},
        ),
    )


if __name__ == "__main__":
    main()
