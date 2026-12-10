"""Run and score exposure-stratified panels with immutable Phase 2A adapters."""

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
from collections import Counter  # noqa: E402
from fractions import Fraction  # noqa: E402
from typing import Any  # noqa: E402

import fit_cases as fit  # noqa: E402
import numpy as np  # noqa: E402
import score_cases as scoring  # noqa: E402
from prepare_cases import sha256, write_json  # noqa: E402
from prepare_panels import CONTROL, NATIVE_CONTROL, RUN, audit_binding, rows  # noqa: E402


def json_read(name: str) -> Any:
    """Load a UTF-8 run record."""
    return json.loads((_frozen_input(RUN / name)).read_text(encoding="utf-8"))


def validate_seal(name: str, *, allow_reference: bool) -> None:
    """Verify an immutable recipe or prediction set."""
    for file, fingerprint in json_read(name).items():
        if not allow_reference and file.startswith("reference/"):
            continue
        if sha256(_frozen_input(RUN / file)) != fingerprint:
            raise ValueError(f"Hash drift in {file}")


def panel_arrays(case: str) -> dict[str, Any]:
    """Read only the prediction-facing arrays."""
    with np.load(_frozen_input(RUN / "case_inputs" / f"{case}.npz"), allow_pickle=False) as source:
        return {name: source[name] for name in source.files}


def predict(mode: str, inputs: list[dict[str, Any]]) -> None:
    """Commit one prediction stage without opening scoring identities."""
    validate_seal("input_seal.json", allow_reference=False)
    name = "predictions" if mode == "core" else "native_predictions"
    out = RUN / name
    out.mkdir()
    fit.RUN = RUN
    for input_row in inputs:
        if mode == "native" and input_row["kind"] != "ablation":
            continue
        case = input_row["case"]
        if input_row["status"] != "finite":
            solution = {"status": input_row["status"]}
        else:
            data = panel_arrays(case)
            if mode == "native":
                solution = fit.fit_native(data, case)
            elif input_row["kind"] == "ablation":
                solution = fit.fit_ablation(data, case)
            else:
                solution = fit.fit_curve(data, case)
        write_json(out / f"{case}.json", solution)
    write_json(
        RUN / f"{mode}_seal.json",
        {
            p.relative_to(RUN).as_posix(): sha256(_frozen_input(p))
            for p in sorted(_frozen_glob(out))
        },
    )


def original_reference(refs: dict[str, Any]) -> None:
    """Independently reconstruct shared pairs from repeated source row identities."""
    x, y = refs["source_graph_rows"], refs["target_graph_rows"]
    recovered = [(i, j) for i, a in enumerate(x) for j, b in enumerate(y) if a == b]
    assert len(recovered) == 4 and recovered == sorted(map(tuple, refs["reference"]))
    assert set(refs["anchor_graph_rows"]).issubset(set(x) & set(y))


def native_score(case: str, refs: dict[str, Any]) -> dict[str, Any]:
    """Check the native plan's constraints and score its exact maximum-weight decode."""
    native = json_read(f"native_predictions/{case}.json")
    result = dict(case=case, method="I", status=native["status"])
    if native.get("successes"):
        with np.load(
            _frozen_input(RUN / "native_predictions" / f"{case}.npz"), allow_pickle=False
        ) as raw:
            plan = raw["plan"]
        residual = max(
            abs(plan.sum() - 4 / 6),
            -plan.min(),
            plan.sum(0).max() - 1 / 6,
            plan.sum(1).max() - 1 / 6,
        )
        if residual > 1e-8:
            raise ValueError("Infeasible native plan.")
        candidates = fit.hard_plans(6, 6, 4)
        tied = fit.decode(plan, np.asarray(candidates, dtype=np.int64))
        support, pairs = scoring.scores(candidates, tied, refs["reference"])
        result.update(
            numerical_support_f1=support,
            numerical_pair_f1=pairs,
            numerical_fw_gap=native["fw_gap"],
            numerical_residual=float(residual),
            numerical_decode_ties=len(tied),
            successful_starts=native["successes"],
        )
    return result


def matched_controls(
    inputs: list[dict[str, Any]],
    exposed: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Join the old zero-exposure controls only after new predictions have been sealed."""
    positives = {r["case"]: r for r in inputs if r["kind"] == "ablation"}
    control = rows(CONTROL / "ablation_scores.csv")
    native = json.loads(
        (_frozen_input(NATIVE_CONTROL / "native_all_windows_scores.json")).read_text()
    )
    native_rows = [
        dict(
            case=r["case"],
            method="I",
            status=r["status"],
            numerical_support_f1=r.get("support_f1"),
            numerical_pair_f1=r.get("pair_f1"),
        )
        for r in native
    ]
    result = []
    for old in [*control, *native_rows]:
        r = positives[old["case"]]
        result.append(
            dict(
                **old,
                stratum="phase2a_zero_exposure",
                paired_positive_status=r["status"],
                section=r["section"],
                donor=r["donor"],
                axis=r["axis"],
                quantile=r["quantile"],
            )
        )
    for new in exposed:
        r = positives[new["case"]]
        result.append(
            dict(
                **new,
                stratum="phase2b_geometry_exposure",
                paired_positive_status=r["status"],
                section=r["section"],
                donor=r["donor"],
                axis=r["axis"],
                quantile=r["quantile"],
            )
        )
    return result


def score(inputs: list[dict[str, Any]]) -> None:
    """Audit new outcomes and open references only after prediction hashes have passed."""
    hashes = audit_binding()
    if hashes != json_read("pre_selection_seal.json"):
        raise ValueError("Preregistration, code or prior run changed.")
    for name in ("input_seal.json", "core_seal.json", "native_seal.json"):
        validate_seal(name, allow_reference=True)
    scoring.RUN = RUN
    exposure: list[dict[str, Any]] = []
    curve: list[dict[str, Any]] = []
    eligibility = []
    for row in inputs:
        case = row["case"]
        eligibility.append(
            {
                **row,
                "nominal_crop": f"{row['axis']}{int(row['quantile'] * 100)}",
            }
        )
        if row["status"] != "finite":
            if row["kind"] == "ablation":
                exposure.extend(
                    dict(case=case, status=row["status"], method=k) for k in (*fit.ARMS, "I")
                )
            else:
                curve.extend(
                    dict(case=case, status=row["status"], quantile=q)
                    for q in ("0.5", "0.625", "0.75", "1.0")
                )
            continue
        refs = json_read(f"reference/{case}.json")
        original_reference(refs)
        data = panel_arrays(case)
        if row["kind"] == "ablation":
            results = scoring.ablation(row, data, refs["reference"])
            a = next(r for r in results if r["method"] == "A")
            b = next(r for r in results if r["method"] == "B")
            if Fraction(a["reference_exact"]) <= 0 or Fraction(b["reference_exact"]) != 0:
                raise ValueError(f"Prespecified positive structural perturbation failed in {case}.")
            exposure.extend(results)
            exposure.append(native_score(case, refs))
        else:
            assert len(refs["private_competitor"]) == 4
            curve.extend(scoring.curves(row, data, refs))
    assert len(exposure) == 288 and len(curve) == 32 and len(eligibility) == 40
    joined = matched_controls(inputs, exposure)
    scoring.table("eligibility.csv", eligibility)
    scoring.table("matched_strata_scores.csv", joined)
    scoring.table("curve_scores.csv", curve)
    write_json(
        RUN / "audit.json",
        {
            "input_and_prediction_seals_verified": True,
            "hard_minima_winners_independently_rescored": True,
            "numerical_soft_objectives_and_capacity_rechecked": True,
            "hard_A_reference_positive_hard_B_reference_zero": True,
            "all_40_candidate_opportunities_reported": True,
            "ablation_exposure_counts": dict(
                Counter(r["status"] for r in inputs if r["kind"] == "ablation")
            ),
            "score_rows_both_strata": len(joined),
            "curve_rows": len(curve),
        },
    )


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in {"core", "native", "score"}:
        raise ValueError("Specify core, native or score.")
    records = json_read("inputs.json")
    if sys.argv[1] == "score":
        score(records)
    else:
        predict(sys.argv[1], records)
