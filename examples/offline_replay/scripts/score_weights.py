"""Explain saved FGW hard exclusions without fitting a new objective."""

import argparse
import ast
import csv
import hashlib
import json
from collections import Counter
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
from numpy.typing import NDArray

Plan = tuple[tuple[int, int], ...]
Costs = tuple[Fraction, Fraction]
STRATA = {
    "phase2a_zero_exposure": "bioinformatics_phase2_technical_001",
    "phase2b_geometry_exposure": "bioinformatics_phase2_exposure_001",
}
ARRAYS = ("euclidean_x", "euclidean_y", "expression")
SAVED_WEIGHT = Fraction(1, 2)


def fingerprint(path: Path) -> str:
    """Identify a frozen source without modifying it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_manifest(folder: Path) -> dict[str, str]:
    """Read a phase's frozen file identities."""
    rows = (folder / "SHA256_manifest.txt").read_text(encoding="utf-8-sig").splitlines()
    return {name: digest for digest, name in (row.split(maxsplit=1) for row in rows if row.strip())}


def checked(folder: Path, name: str, manifest: dict[str, str]) -> Path:
    """Reject a source whose byte identity differs from the accepted record."""
    path = folder / name
    if fingerprint(path) != manifest[name]:
        raise ValueError(f"Frozen identity does not match: {path.name}")
    return path


def as_matching(raw: Any) -> Plan:
    """Validate that four unit edges satisfy the 6-by-6 transport capacities."""
    pairs: Plan = tuple(sorted((int(i), int(j)) for i, j in raw))
    if len(pairs) != 4 or any(not (0 <= i < 6 and 0 <= j < 6) for i, j in pairs):
        raise ValueError("Stored plan is not a size-four matching on a 6-by-6 grid")
    if len({i for i, _ in pairs}) != 4 or len({j for _, j in pairs}) != 4:
        raise ValueError("Stored plan exceeds a row or column capacity")
    return pairs


def loss_parts(
    plan: Plan,
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    expression: NDArray[np.float64],
) -> Costs:
    """Return structure and linear costs on the exact mass-normalized hard plan."""
    structure = (
        sum(
            (
                (Fraction(float(left[i, k])) - Fraction(float(right[j, l]))) ** 2
                for (i, j), (k, l) in product(plan, repeat=2)
            ),
            Fraction(),
        )
        / len(plan) ** 2
    )
    linear = sum((Fraction(float(expression[i, j])) for i, j in plan), Fraction()) / len(plan)
    return structure, linear


def weighted(weight: Fraction, parts: Costs) -> Fraction:
    """Combine the recorded structure and expression components."""
    structure, linear = parts
    return weight * structure + (1 - weight) * linear


def assess_pair(
    row: dict[str, str],
    baseline: dict[str, str],
    reference: Plan,
    witness: Plan,
    ref_parts: Costs,
    witness_parts: Costs,
) -> dict[str, Any]:
    """Confirm archived objectives and derive the crossover for the two fixed plans."""
    case = row["case"]
    archived_reference = Fraction(row["reference_exact"])
    archived_witness = Fraction(row["hard_minimum_exact"])
    saved_gap = archived_reference - archived_witness
    if (
        baseline["ref_is_unique_soft_zero"] != "True"
        or Fraction(baseline["reference_exact"]) != ref_parts[0]
        or ref_parts[0] != 0
        or weighted(SAVED_WEIGHT, ref_parts) != archived_reference
        or weighted(SAVED_WEIGHT, witness_parts) != archived_witness
        or saved_gap != Fraction(row["witness_gain_exact"])
        or saved_gap < 0
        or (saved_gap > 0) != (row["reference_excluded_by_hard_witness"] == "True")
    ):
        raise ValueError(f"Frozen costs or certificate differ: {case}")
    delta = (witness_parts[0] - ref_parts[0], witness_parts[1] - ref_parts[1])
    if (witness == reference) != (delta[0] == 0):
        raise ValueError(f"Unexpected tie in pure Euclidean geometry: {case}")
    critical = None
    if delta[0] > 0 and delta[1] < 0:
        critical = -delta[1] / (delta[0] - delta[1])
        if not (
            0 < critical < 1
            and weighted(critical, delta) == 0
            and weighted(critical / 2, delta) < 0
            and weighted((critical + 1) / 2, delta) > 0
            and (critical > SAVED_WEIGHT) == (saved_gap > 0)
        ):
            raise ValueError(f"Unexpected critical-weight classification: {case}")
    support_changed = tuple(
        len({edge[side] for edge in reference} - {edge[side] for edge in witness})
        for side in (0, 1)
    )
    return {
        **{key: row[key] for key in ("stratum", "case", "section", "donor")},
        "structure_reference": str(ref_parts[0]),
        "expression_reference": str(ref_parts[1]),
        "structure_witness": str(witness_parts[0]),
        "expression_witness": str(witness_parts[1]),
        "structure_penalty": str(delta[0]),
        "expression_gain": str(-delta[1]),
        "critical_structure_weight_exact": str(critical) if critical is not None else "",
        "critical_structure_weight": float(critical) if critical is not None else "",
        "reference_excluded_at_half": saved_gap > 0,
        "same_matching": reference == witness,
        "source_reference_endpoints_omitted": support_changed[0],
        "target_reference_endpoints_omitted": support_changed[1],
        "reference_edges_retained": len(set(reference) & set(witness)),
        "decoded_fgw_improves_over_euclidean": (
            Fraction(row["numerical_pair_f1"]) > Fraction(baseline["numerical_pair_f1"])
        ),
    }


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute descriptive counts for technical panels with the original witness."""
    excludes = [row for row in rows if row["reference_excluded_at_half"]]
    thresholds = sorted(Fraction(row["critical_structure_weight_exact"]) for row in excludes)
    omitted = Counter(
        (
            row["source_reference_endpoints_omitted"] > 0,
            row["target_reference_endpoints_omitted"] > 0,
        )
        for row in excludes
    )
    return {
        "panels": len(rows),
        "strict_exclusions_at_half": len(excludes),
        "ties_by_distinct_witness_at_half": sum(
            not row["reference_excluded_at_half"] and not row["same_matching"] for row in rows
        ),
        "identical_plan": sum(row["same_matching"] for row in rows),
        "source_only_support_change_among_strict_witnesses": omitted[True, False],
        "target_only_support_change_among_strict_witnesses": omitted[False, True],
        "both_supports_change_among_strict_witnesses": omitted[True, True],
        "only_pairing_changes_among_strict_witnesses": omitted[False, False],
        "critical_weight_min_median_max": [
            float(thresholds[0]),
            float(median(thresholds)),
            float(thresholds[-1]),
        ],
        "fgw_decoded_f1_improves": sum(row["decoded_fgw_improves_over_euclidean"] for row in rows),
        "strict_exclusion_and_fgw_decoded_f1_improves": sum(
            row["decoded_fgw_improves_over_euclidean"] for row in excludes
        ),
    }


def run(quality: Path, output: Path) -> None:
    """Trace each fixed pair to its sealed inputs and write deterministic audit tables."""
    folders = {key: quality / name for key, name in STRATA.items()}
    manifests = {key: read_manifest(folder) for key, folder in folders.items()}
    exposed = "phase2b_geometry_exposure"
    score_path = checked(folders[exposed], "matched_strata_scores.csv", manifests[exposed])
    with score_path.open(encoding="utf-8-sig", newline="") as stream:
        scores = [
            row
            for row in csv.DictReader(stream)
            if row["method"] in ("E", "H") and row["status"] == "completed"
        ]
    score_index = {(row["stratum"], row["case"], row["method"]): row for row in scores}
    if len(scores) != 104 or len(score_index) != len(scores):
        raise ValueError("Unexpected baseline panel denominator")
    source_hashes = {score_path.relative_to(quality).as_posix(): fingerprint(score_path)}
    rows = []
    for stratum, folder in folders.items():
        manifest = manifests[stratum]
        seal_path = checked(folder, "input_seal.json", manifest)
        seal = json.loads(seal_path.read_text(encoding="utf-8"))
        source_hashes[seal_path.relative_to(quality).as_posix()] = fingerprint(seal_path)
        subset = [row for row in scores if row["method"] == "H" and row["stratum"] == stratum]
        for row in subset:
            case = row["case"]
            input_name = f"case_inputs/{case}.npz"
            if seal[input_name] != manifest[input_name]:
                raise ValueError(f"Conflicting input identity: {case}")
            data_path = checked(folder, input_name, manifest)
            ref_path = checked(folder, f"reference/{case}.json", manifest)
            ref = as_matching(json.loads(ref_path.read_text(encoding="utf-8"))["reference"])
            witness = as_matching(ast.literal_eval(row["witness_hard_plan"]))
            with np.load(data_path, allow_pickle=False) as data:
                left, right, expression = tuple(data[name] for name in ARRAYS)
            if any(
                a.shape != (6, 6) or not np.isfinite(a).all() for a in (left, right, expression)
            ):
                raise ValueError(f"Malformed frozen geometry or expression arrays: {case}")
            rows.append(
                assess_pair(
                    row,
                    score_index[stratum, case, "E"],
                    ref,
                    witness,
                    loss_parts(ref, left, right, expression),
                    loss_parts(witness, left, right, expression),
                )
            )
            for path in (data_path, ref_path):
                source_hashes[path.relative_to(quality).as_posix()] = fingerprint(path)
    if Counter(row["stratum"] for row in rows) != dict(zip(STRATA, (32, 20), strict=True)):
        raise ValueError("Fixed stratum counts changed")
    output.mkdir(parents=True, exist_ok=False)
    with (output / "per_panel.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    results = {key: summary([row for row in rows if row["stratum"] == key]) for key in STRATA}
    results["combined"] = summary(rows)
    for name, data in (("summary.json", results), ("source_hashes.json", source_hashes)):
        (output / name).write_text(
            json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", required=True, type=Path, help="Frozen quality runs")
    parser.add_argument("--output", required=True, type=Path, help="Uncreated output directory")
    arguments = parser.parse_args()
    run(arguments.quality, arguments.output)
