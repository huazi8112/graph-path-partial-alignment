"""Reconstruct baseline availability and solver workloads from sealed prediction records."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

from project_runtime import prepare_runtime, project_root
from supplement_audit_io import SealedResources, finish, new_output, read_json, write_csv

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from paper2_alignment.observed_pgw import hard_plans  # noqa: E402

FIXED = "bioinformatics_phase2_technical_001"
EXPOSED = "bioinformatics_phase2_exposure_001"
NATIVE = "bioinformatics_phase2_native_001"
STRATA = {"phase2a_zero_exposure": FIXED, "phase2b_geometry_exposure": EXPOSED}
METHODS = {
    "A": "Ambient graph GW",
    "B": "Restricted graph GW",
    "E": "Euclidean GW",
    "F": "Sorted-distance signature",
    "G": "Expression-only partial OT",
    "H": "Partial FGW",
    "I": "Native PASTE2",
}
POT = {"A", "B", "E", "H"}


def _pot_stats(record: dict[str, Any], planned: bool) -> dict[str, Any]:
    duplicate = record["status"] == "exact_duplicate"
    soft = record.get("soft")
    starts = soft["starts"] if soft else []
    if bool(starts) != (planned and not duplicate):
        raise ValueError("Core start availability differs from the intended fit or reuse")
    if soft is not None:
        assert starts and soft["solver_called"] and len(starts) == 3
        for start in starts:
            assert start["iterations"] == len(start["objective_trace_native_units"]) - 1
            assert len(start["inner_lp_certificates"]) == start["iterations"]
            assert start["outer_iteration_limit"] == 1000
            assert start["inner_emd_iteration_limit"] == 200000
    return {
        "hard_candidates_evaluated": record.get("enumerated_count", 0),
        "identical_objective_reuse": duplicate,
        "earlier_native_eligibility_reuse": False,
        "completed_starts": len(starts),
        "outer_iterations_all_starts": (
            sum(start["iterations"] for start in starts) if starts else None
        ),
        "iteration_cap_hits": (
            sum(bool(start["hit_iteration_cap"]) for start in starts) if starts else None
        ),
        "start_failures": 0 if planned and not duplicate else None,
    }


def decode_exact(plan: NDArray[np.float64], candidates: NDArray[np.int64]) -> list[int]:
    """Use exact dyadic integer weights to recover all maximum-weight four-pair decodes."""
    ratios = [float(value).as_integer_ratio() for value in plan.flat]
    denominator = max(d for _, d in ratios)
    weights = np.asarray([n * (denominator // d) for n, d in ratios], dtype=object).reshape(
        plan.shape
    )
    values = weights[candidates[:, :, 0], candidates[:, :, 1]].sum(axis=1)
    return np.flatnonzero(values == max(values)).tolist()


def pair_f1(candidates: NDArray[np.int64], winners: list[int], reference: Any) -> float:
    """Worst exact pair overlap over tied size-four hard decodes, denominator four."""
    truth = set(map(tuple, reference))
    if len(truth) != 4 or not winners:
        raise ValueError("Expected a four-pair reference and at least one winner.")
    return min(len(set(map(tuple, candidates[i])) & truth) / 4 for i in winners)


def expand(records: dict[str, Any], arm: str) -> dict[str, Any]:
    """Follow recorded objective identity reuse; reject cycles or unresolved records."""
    seen: set[str] = set()
    while arm not in seen:
        seen.add(arm)
        result = records[arm]
        if "reuses" not in result:
            return dict(result)
        arm = result["reuses"]
    raise ValueError("Cyclic objective reuse is not a solver output.")


def native_record(
    inputs: SealedResources,
    case: str,
    folder: str,
    candidates: NDArray[np.int64],
    reference: Any,
) -> tuple[dict[str, Any], str]:
    """Resolve actual eligibility reuse by available sealed prediction membership."""
    technical = f"runs/quality/{FIXED}"
    if folder == FIXED:
        manifest = read_json_seal(inputs, technical)
        reuse = f"native_predictions/{case}.json" in manifest
        run = technical if reuse else f"runs/quality/{NATIVE}"
    else:
        reuse, run = False, f"runs/quality/{EXPOSED}"
    record = read_json(inputs.member(run, f"native_predictions/{case}.json", "SHA256_manifest.txt"))
    if record["status"] != "PASS" or not 0 < record["successes"] <= 3:
        raise ValueError("The admitted native method has no successful saved output.")
    with np.load(
        inputs.member(run, f"native_predictions/{case}.npz", "SHA256_manifest.txt"),
        allow_pickle=False,
    ) as data:
        plan = data["plan"]
    if (
        plan.shape != (6, 6)
        or not np.isfinite(plan).all()
        or max(
            abs(plan.sum() - 4 / 6),
            -plan.min(),
            plan.sum(0).max() - 1 / 6,
            plan.sum(1).max() - 1 / 6,
        )
        > 1e-8
    ):
        raise ValueError("The saved native plan violates the fixed capacities/mass.")
    score = str(pair_f1(candidates, decode_exact(plan, candidates), reference))
    return {
        "hard_candidates_evaluated": 0,
        "identical_objective_reuse": False,
        "earlier_native_eligibility_reuse": reuse,
        "completed_starts": record["successes"],
        "outer_iterations_all_starts": None,
        "iteration_cap_hits": None,
        "start_failures": 3 - record["successes"],
    }, score


def read_json_seal(inputs: SealedResources, run: str) -> dict[str, str]:
    """Read sealed-run membership only to resolve explicitly reused eligibility predictions."""
    from public_input_provenance import checked_path, file_sha256

    path = checked_path(inputs.root, run + "/SHA256_manifest.txt")
    inputs.hashes[run + "/SHA256_manifest.txt"] = file_sha256(path)
    return {
        line.split(maxsplit=1)[1].strip(): line.split(maxsplit=1)[0]
        for line in path.read_text("utf-8-sig").splitlines()
        if line.strip()
    }


def collect(
    resources: Path,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    SealedResources,
]:
    """Reconstruct all 64 qualifications and 364 readouts without any old score CSV/JSON."""
    inputs = SealedResources(resources)
    candidates = np.asarray(hard_plans(6, 6, 4), dtype=np.int64)
    selected: dict[tuple[str, str], str] = {}
    readouts: list[dict[str, Any]] = []
    caps: list[dict[str, Any]] = []
    for stratum, folder in STRATA.items():
        run = f"runs/quality/{folder}"
        definitions = read_json(inputs.member(run, "inputs.json", "SHA256_manifest.txt"))
        for definition in definitions:
            if definition["kind"] != "ablation":
                continue
            case = definition["case"]
            status = "completed" if definition["status"] == "finite" else definition["status"]
            selected[stratum, case] = status
            if status != "completed":
                continue
            reference = read_json(
                inputs.member(run, f"reference/{case}.json", "SHA256_manifest.txt")
            )
            records = read_json(
                inputs.member(run, f"predictions/{case}.json", "SHA256_manifest.txt")
            )
            for arm, method in METHODS.items():
                hard, numerical = "", ""
                if arm == "I":
                    workload, numerical = native_record(
                        inputs, case, folder, candidates, reference["reference"]
                    )
                else:
                    frozen = records[arm]
                    workload = _pot_stats(frozen, arm in POT)
                    expanded = expand(records, arm)
                    if expanded["status"] != "completed":
                        raise ValueError("An admitted core baseline has no saved hard output.")
                    hard = str(
                        pair_f1(candidates, expanded["hard_winner_indices"], reference["reference"])
                    )
                    soft = expanded.get("soft")
                    if soft is not None:
                        numerical = str(
                            pair_f1(candidates, soft["decoded_indices"], reference["reference"])
                        )
                    if workload["iteration_cap_hits"]:
                        for start in frozen["soft"]["starts"]:
                            if start["hit_iteration_cap"]:
                                caps.append(
                                    {
                                        "stratum": stratum,
                                        "case": case,
                                        "method": method,
                                        "start": start["start"],
                                        "is_selected": start["start"]
                                        == frozen["soft"]["chosenstart"],
                                        "iterations": start["iterations"],
                                        "fw_gap": start["fw_gap"],
                                        "residual": start["residual"],
                                        "objective": start["objective"],
                                        "archived_hard_minimum": frozen["hard_minimum_exact"],
                                    }
                                )
                readouts.append(
                    {
                        "stratum": stratum,
                        "case": case,
                        "section": definition["section"],
                        "method": method,
                        "hard_pair_f1": hard,
                        "numerical_pair_f1": numerical,
                        **workload,
                        "runtime_seconds": None,
                    }
                )
    census = Counter((name, status) for (name, _), status in selected.items())
    expected = {
        ("phase2a_zero_exposure", "completed"): 32,
        ("phase2b_geometry_exposure", "completed"): 20,
        ("phase2b_geometry_exposure", "no_finite_change"): 11,
        ("phase2b_geometry_exposure", "disconnection_only"): 1,
    }
    if census != expected or len(readouts) != 52 * 7:
        raise ValueError("The full frozen panel/method domain is incomplete.")
    summary = []
    for stratum in STRATA:
        for method in METHODS.values():
            group = [r for r in readouts if r["stratum"] == stratum and r["method"] == method]
            iterations = [
                r["outer_iterations_all_starts"]
                for r in group
                if r["outer_iterations_all_starts"] is not None
            ]
            summary.append(
                {
                    "stratum": stratum,
                    "method": method,
                    "admitted_panels": len(group),
                    "hard_scored_panels": sum(bool(r["hard_pair_f1"]) for r in group),
                    "numerical_scored_panels": sum(bool(r["numerical_pair_f1"]) for r in group),
                    "independent_method_output_panels": sum(
                        r["completed_starts"] > 0 for r in group
                    ),
                    "identical_objective_reuse_panels": sum(
                        r["identical_objective_reuse"] for r in group
                    ),
                    "earlier_native_eligibility_reuse_panels": sum(
                        r["earlier_native_eligibility_reuse"] for r in group
                    ),
                    "completed_starts": sum(r["completed_starts"] for r in group),
                    "recorded_start_failures": sum(r["start_failures"] or 0 for r in group),
                    "median_summed_outer_iterations_per_actual_pot_fit": (
                        median(iterations) if iterations else None
                    ),
                    "recorded_pot_cap_hits": (
                        sum(r["iteration_cap_hits"] or 0 for r in group) if iterations else None
                    ),
                    "measured_runtime_panels": 0,
                }
            )
    admissions = [{"stratum": s, "case": c, "status": v} for (s, c), v in selected.items()]
    return readouts, summary, caps, admissions, inputs


def main() -> int:
    """Write genuine saved-plan scores and workload counts without executing a solver."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    readouts, summary, caps, admissions, inputs = collect(args.resource_root)
    output = new_output(args.output)
    for name, rows in [
        ("per_panel_solver_records.csv", readouts),
        ("workload_summary.csv", summary),
        ("iteration_cap_records.csv", caps),
        ("panel_admission.csv", admissions),
    ]:
        write_csv(output / name, rows)
    finish(
        output,
        inputs,
        Path(__file__),
        {
            "status": "PASS",
            "admitted_panels": 52,
            "unadmitted_panels": 12,
            "method_panel_rows": len(readouts),
            "timing": "No supported per-method per-panel trace or duration",
            "old_score_summaries_read": False,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
