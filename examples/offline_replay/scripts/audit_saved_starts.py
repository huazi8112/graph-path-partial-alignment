"""Compare returned POT starts with frozen same-objective witnesses."""

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median
from typing import Any

PORTION = {
    "phase2a_zero_exposure": "bioinformatics_phase2_technical_001",
    "phase2b_geometry_exposure": "bioinformatics_phase2_exposure_001",
}
ARMS = {
    "Ambient graph GW": "A",
    "Restricted graph GW": "B",
    "Euclidean GW": "E",
    "Partial FGW": "H",
}
MARGIN = Fraction("1e-10")
STARTS = ("product", "fixed_first", "fixed_second")


def fingerprint(path: Path) -> str:
    """Return the SHA-256 of an experiment record."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_manifest(path: Path) -> dict[str, str]:
    """Load the frozen file-to-hash mapping."""
    return {
        name: digest
        for digest, name in (
            line.split(maxsplit=1)
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        )
    }


def checked(folder: Path, name: str, manifest: dict[str, str]) -> Path:
    """Identify a source file or reject a different byte sequence."""
    path = folder / name
    if fingerprint(path) != manifest[name]:
        raise ValueError(f"Frozen file identity mismatch: {path.name}")
    return path


def csv_rows(path: Path) -> list[dict[str, str]]:
    """Read the original named columns."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))


def json_object(path: Path) -> Any:
    """Load the historical JSON at the boundary of the audit."""
    return json.loads(path.read_text(encoding="utf-8"))


def audit_fit(
    record: dict[str, str],
    saved: dict[str, Any],
    score: dict[str, str],
    ambient_certificates: dict[str, Fraction],
) -> list[dict[str, Any]]:
    """Validate selection and read each start against its same-objective value."""
    section, case, stratum = (record[key] for key in ("section", "case", "stratum"))
    method = record["method"]
    arm = ARMS[method]
    soft = saved["soft"]
    starts = soft["starts"]
    if tuple(start["start"] for start in starts) != STARTS:
        raise ValueError(f"Unexpected start order for {case} {method}")
    ordered_values = [float(start["objective"]) for start in starts]
    if not all(math.isfinite(value) for value in ordered_values):
        raise ValueError(f"Nonfinite objective for {case} {method}")
    chosen = min(range(len(starts)), key=ordered_values.__getitem__)
    score_difference = abs(Fraction(ordered_values[chosen]) - Fraction(score["numerical_loss"]))
    if (
        soft["chosenstart"] != STARTS[chosen]
        or score["numerical_start"] != STARTS[chosen]
        or ordered_values[chosen] != float(soft["objective"])
        or score_difference > MARGIN
        or int(record["completed_starts"]) != len(starts)
        or int(record["outer_iterations_all_starts"]) != sum(row["iterations"] for row in starts)
        or int(record["iteration_cap_hits"]) != sum(row["hit_iteration_cap"] for row in starts)
    ):
        raise ValueError(f"Frozen start selection or counts mismatch for {case} {method}")
    hard = Fraction(saved["hard_minimum_exact"])
    if Fraction(score["hard_minimum_exact"]) != hard:
        raise ValueError(f"Hard witness mismatch for {case} {method}")
    witness = "feasible_hard_fused"
    if arm != "H":
        explicitly_certified = score["ref_is_unique_soft_zero"] == "True" and hard == 0
        ambient_certified = arm == "A" and (
            stratum == "phase2b_geometry_exposure" and ambient_certificates.get(case) == hard
        )
        if not (explicitly_certified or ambient_certified):
            raise ValueError(f"Missing soft certificate for {case} {method}")
        witness = "certified_ambient" if ambient_certified else "certified_zero"
    numerical_spread = Fraction(max(ordered_values)) - Fraction(min(ordered_values))
    rows = []
    for index, (value, start) in enumerate(zip(ordered_values, starts, strict=True)):
        gap = Fraction(value) - hard
        if arm != "H" and gap < -MARGIN:
            raise ValueError(f"Returned objective below certificate for {case} {method}")
        rows.append(
            {
                "stratum": stratum,
                "case": case,
                "section": section,
                "method": method,
                "start": start["start"],
                "is_selected": index == chosen,
                "witness_type": witness,
                "hard_witness_exact": str(hard),
                "objective": value,
                "gap_to_witness": float(gap),
                "above_witness": gap > MARGIN,
                "within_margin": abs(gap) <= MARGIN,
                "iterations": int(start["iterations"]),
                "hit_iteration_cap": bool(start["hit_iteration_cap"]),
                "first_order_gap": float(start["fw_gap"]),
                "within_fit_spread": float(numerical_spread),
                "selected_readout_difference": float(score_difference),
            }
        )
    return rows


def summarize(cases: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Count technical panels and use the fixed margin for within-fit comparisons."""
    grouped: dict[tuple[str, str], list[list[dict[str, Any]]]] = defaultdict(list)
    for rows in cases:
        first = rows[0]
        key = (first["stratum"], first["method"])
        grouped[key].append(rows)
    output = []
    for (stratum, method), fits in sorted(grouped.items()):
        product = [rows[0] for rows in fits]
        selected = [next(row for row in rows if row["is_selected"]) for rows in fits]
        spread = [row["within_fit_spread"] for row in product]
        output.append(
            {
                "stratum": stratum,
                "method": method,
                "fit_count": len(fits),
                "comparison": "feasible_hard_witness" if ARMS[method] == "H" else "certified_soft",
                "product_above": sum(row["above_witness"] for row in product),
                "selected_above": sum(row["above_witness"] for row in selected),
                "all_within": sum(all(row["within_margin"] for row in rows) for rows in fits),
                "product_within": sum(row["within_margin"] for row in product),
                "selected_within": sum(row["within_margin"] for row in selected),
                "rescued_from_above": sum(
                    a["above_witness"] and not b["above_witness"]
                    for a, b in zip(product, selected, strict=True)
                ),
                "objective_improved_over_product": sum(
                    Fraction(a["objective"]) - Fraction(b["objective"]) > MARGIN
                    for a, b in zip(product, selected, strict=True)
                ),
                "median_own_objective_spread": median(spread),
                "max_own_objective_spread": max(spread),
            }
        )
    return output


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write deterministic CSVs for independent review."""
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(quality: Path, target: Path) -> None:
    """Verify frozen inputs, then save a start-level table and panel-weighted counts."""
    exposure = quality / PORTION["phase2b_geometry_exposure"]
    exposure_manifest = read_manifest(exposure / "SHA256_manifest.txt")
    accounting = quality / "bioinformatics_solver_accounting_001"
    workloads = csv_rows(
        checked(
            accounting, "per_panel_solver_records.csv", read_manifest(accounting / "SHA256SUMS.txt")
        )
    )
    matched = csv_rows(checked(exposure, "matched_strata_scores.csv", exposure_manifest))
    scores = {(row["stratum"], row["case"], row["method"]): row for row in matched}
    if len(scores) != len(matched):
        raise ValueError("Repeated matched score identities")
    verification = json_object(
        checked(exposure, "bilinear_independent_verification.json", exposure_manifest)
    )
    verified = {
        row["case"]
        for row in verification
        if row["verified_candidate_count"] == 5400
        and Fraction(row["min_other_cross_term_lower_gap"]) > 0
    }
    certificates = {
        row["case"]: Fraction(row["hard_reference_loss"])
        for row in csv_rows(checked(exposure, "bilinear_audit.csv", exposure_manifest))
        if row["certificate_status"] == "certified_unique_global" and row["case"] in verified
    }
    cases = []
    inputs = {}
    for stratum, folder_name in PORTION.items():
        folder = quality / folder_name
        manifest = read_manifest(folder / "SHA256_manifest.txt")
        seal = json_object(checked(folder, "core_seal.json", manifest))
        for row in workloads:
            method = row["method"]
            if row["stratum"] != stratum or method not in ARMS or row["completed_starts"] == "0":
                continue
            case = row["case"]
            source = f"predictions/{case}.json"
            path = checked(folder, source, manifest)
            if seal[source] != manifest[source]:
                raise ValueError(f"Core seal differs from manifest for {case}")
            inputs[f"{folder_name}/{source}"] = seal[source]
            prediction = json_object(path)[ARMS[method]]
            cases.append(
                audit_fit(row, prediction, scores[stratum, case, ARMS[method]], certificates)
            )
    starts = [row for group in cases for row in group]
    if (
        len(cases) != 176
        or len(starts) != 528
        or len(inputs) != 52
        or len(certificates) != 20
        or len({(row["stratum"], row["case"], row["method"], row["start"]) for row in starts})
        != 528
    ):
        raise ValueError("Frozen coverage count mismatch")
    target.mkdir(parents=True, exist_ok=False)
    write_rows(target / "per_start.csv", starts)
    write_rows(target / "summary.csv", summarize(cases))
    (target / "input_fingerprints.json").write_text(
        json.dumps(inputs, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quality", required=True, type=Path, help="Path to the frozen quality runs"
    )
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    args = parser.parse_args()
    run(args.quality, args.output)
