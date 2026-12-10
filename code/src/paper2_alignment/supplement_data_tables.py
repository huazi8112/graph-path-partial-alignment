"""Build supplementary data tables from scientific stage outputs, never paper text."""

from __future__ import annotations

import csv
import json
import math
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any, TypeAlias

Rows: TypeAlias = list[list[str]]
RUNS = {
    "sensitivity": "runs/research/merfish_mass_aggregation_sensitivity_002",
    "regional": "runs/research/dlpfc_cross_section_path_intervention_001",
    "expression": "runs/research/dlpfc_path_exposed_expression_audit_001",
    "displacement": "runs/quality/dlpfc_accuracy_readout_001",
    "decomposition": "runs/quality/dlpfc_expression_error_decomposition_001",
    "xenium_paths": "runs/research/xenium_serial_path_exposure_001",
    "xenium_controls": "runs/research/xenium_serial_external_validation_001",
    "xenium_features": "runs/quality/xenium_observed_feature_transfer_001",
    "xenium_displacement": "runs/quality/xenium_prediction_displacement_001",
    "controlled": "runs/research/controlled_missingness_noise_001",
}
METHODS = (
    ("expression_ot", "Expression OT"),
    ("gw", "GW"),
    ("partial_fgw_025", "FGW 0.25"),
    ("partial_fgw_050", "FGW 0.50"),
    ("partial_fgw_075", "FGW 0.75"),
    ("paste2_common", "PASTE2 common"),
    ("paste2_native", "PASTE2 native"),
)
DONORS = {"Br8100": ("151673", "151674"), "Br5595": ("151669", "151670")}


def number(value: Any, precision: int, missing: str = "---", signed: bool = False) -> str:
    """Format a finite measurement; undefined quantities retain an explicit marker."""
    if value is None or value == "":
        return missing
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("A nonfinite measurement requires an explicit missing-value record.")
    return format(parsed, f"{'+' if signed else ''}.{precision}f")


def one(rows: list[dict[str, Any]], **criteria: Any) -> dict[str, Any]:
    """Require one row of the prespecified scientific design."""
    selected = [row for row in rows if all(str(row[k]) == str(v) for k, v in criteria.items())]
    if len(selected) != 1:
        raise ValueError(f"Expected one scientific row for {criteria}; found {len(selected)}.")
    return selected[0]


class ScientificInputs:
    """Resolve declared relative scientific runs and record every file actually read."""

    def __init__(self, root: Path, overrides: dict[str, str] | None = None) -> None:
        self.root = root.resolve()
        self.runs = {**RUNS, **(overrides or {})}
        self.sources: list[Path] = []

    def path(self, run: str, name: str) -> Path:
        """Reject traversal and symlinks that leave the selected resource root."""
        relative = self.runs[run] + "/" + name
        parts = PurePosixPath(relative)
        if parts.is_absolute() or ".." in parts.parts or ":" in relative or "\\" in relative:
            raise ValueError("Scientific resources require project-relative POSIX paths.")
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Scientific input leaves the selected resource root.")
        self.sources.append(path)
        return path

    def csv(self, run: str, name: str) -> list[dict[str, Any]]:
        """Read full stored precision and retain row order."""
        with self.path(run, name).open(encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def json(self, run: str, name: str) -> Any:
        """Read a scientific producer's JSON, without interpreting paper markup."""
        return json.loads(self.path(run, name).read_text(encoding="utf-8"))


def merfish_tables(inputs: ScientificInputs) -> dict[int, Rows]:
    """Export all 63 sensitivity rows and the matched 300-atom common comparison."""
    rows = inputs.csv("sensitivity", "case_scores.csv")
    if len(rows) != 63 or any(row["execution"] != "PASS" for row in rows):
        raise ValueError("All 63 successful sensitivity configurations are required.")
    tables: dict[int, Rows] = {}
    method_keys = sorted({row["method"] for row in rows})
    names = {key: label for key, label in METHODS}
    for key in method_keys:
        if key.startswith("paste2"):
            names[key] = "PASTE2 native" if "native" in key else "PASTE2 common"
    order = [label for _, label in METHODS]
    for atoms, table in ((150, 19), (300, 20), (600, 21)):
        selected = [row for row in rows if int(row["atoms"]) == atoms]
        selected.sort(key=lambda row: (float(row["mass"]), order.index(names[row["method"]])))
        if len(selected) != 21:
            raise ValueError("Incomplete sensitivity representation.")
        tables[table] = [
            [
                names[row["method"]],
                number(row["mass"], 2),
                row["covered_forward"] + "/" + row["covered_reverse"],
                number(row["common_forward_mean"], 4),
                number(row["common_bidirectional_mean"], 4),
                number(row["forward_all_reference_loss"], 4),
            ]
            for row in selected
        ]
    selected = [row for row in rows if int(row["atoms"]) == 300 and float(row["mass"]) >= 0.75]
    selected.sort(
        key=lambda row: (
            names[row["method"]] == "PASTE2 native",
            -float(row["mass"]),
            order.index(names[row["method"]]),
        )
    )
    tables[7] = [
        [
            format(float(row["mass"]), "g"),
            names[row["method"]],
            row["covered_forward"] + "/13",
            number(row["common_forward_mean"], 6),
            number(row["common_bidirectional_mean"], 6),
            row["common_bidirectional_count"],
        ]
        for row in selected
    ]
    return tables


def dlpfc_tables(inputs: ScientificInputs, selected: set[int] | None = None) -> dict[int, Rows]:
    """Keep query/prediction directions and coverage populations distinct."""
    selected = set(range(8, 14)) if selected is None else selected
    regional = inputs.csv("regional", "selected_contrasts.csv") if 8 in selected else []
    expression = inputs.csv("expression", "paired_scores.csv") if 9 in selected else []
    movement = inputs.csv("decomposition", "movement_decomposition.csv") if 12 in selected else []
    decomposition = (
        inputs.csv("decomposition", "coverage_decomposition.csv") if 13 in selected else []
    )
    summary = inputs.csv("displacement", "summary.csv") if 10 in selected else []
    bounds = inputs.csv("displacement", "endpoint_bounds.csv") if 11 in selected else []
    tables: dict[int, Rows] = {key: [] for key in range(8, 14)}
    for donor, sections in DONORS.items():
        for direction in ("source_to_target", "target_to_source"):
            label = "S to T" if direction == "source_to_target" else "T to S"
            if 8 in selected:
                r = one(regional, donor=donor, direction=direction)
                tables[8].append(
                    [
                        donor,
                        label,
                        r["eligible_exposed_count"],
                        " / ".join(
                            number(100 * float(r[key]), 2) for key in ("same_pp", "same_ss")
                        ),
                        number(100 * (float(r["same_ss"]) - float(r["same_pp"])), 2),
                        " / ".join(
                            number(100 * float(r[key]), 2) for key in ("coverage_pp", "coverage_ss")
                        ),
                    ]
                )
            if 9 in selected:
                r = one(expression, donor=donor, direction=direction, stratum="exposed")
                common = one(expression, donor=donor, direction=direction, stratum="common_exposed")
                tables[9].append(
                    [
                        donor,
                        label,
                        r["n"],
                        r["pp_covered"] + " / " + r["ss_covered"],
                        " / ".join(
                            number(r[key], 6) for key in ("pp_transport_mae", "ss_transport_mae")
                        ),
                        number(r["delta_ss_minus_pp"], 6),
                        number(common["delta_ss_minus_pp"], 6),
                    ]
                )
            query, receiver = sections if direction == "source_to_target" else sections[::-1]
            if 10 in selected:
                r = one(
                    summary,
                    donor=donor,
                    query_section=query,
                    comparison="selected",
                    subset="exposed",
                )
                tables[10].append(
                    [
                        donor,
                        query + " to " + receiver,
                        r["common"] + " / " + r["eligible"],
                        number(r["mean_pitch"], 3),
                        "0" if float(r["median_pitch"]) == 0 else number(r["median_pitch"], 3),
                        number(r["maximum_pitch"], 3),
                    ]
                )
            if 11 in selected:
                groups = [
                    [
                        r
                        for r in bounds
                        if r["donor"] == donor
                        and r["query_section"] == query
                        and r["comparison"] == f"paired_{start}"
                        and r["exposed"] == "1"
                    ]
                    for start in range(3)
                ]
                keyed = [{r["endpoint_index"]: r for r in group} for group in groups]
                if any(set(group) != set(keyed[0]) for group in keyed):
                    raise ValueError("Matched starts have different endpoint identities.")
                common_ids = [
                    key
                    for key in keyed[0]
                    if all(
                        float(group[key]["mass_pp"]) > 1e-12
                        and float(group[key]["mass_ss"]) > 1e-12
                        for group in keyed
                    )
                ]
                tied = sum(
                    any(float(group[key]["displacement_pitch"]) <= 1e-10 for group in keyed)
                    for key in common_ids
                )
                tables[11].append(
                    [
                        donor,
                        query + " to " + receiver,
                        str(len(keyed[0])),
                        str(len(common_ids)),
                        str(tied),
                    ]
                )
    if 10 in selected:
        tables[10].append(["Br5292", "Both directions", "0 / 0", "--", "--", "--"])
    if 11 in selected:
        tables[11].append(["Br5292", "Both directions", "0", "0", "0"])
    if 12 in selected:
        for label, objective_selected, baseline in (
            ("Objective-selected, independent product", True, "same_marginal_product"),
            ("All starts, independent product", False, "same_marginal_product"),
            ("All starts, donor median", False, "source_median"),
        ):
            group = [
                r
                for r in movement
                if r["population"] == "all_exposed"
                and int(r["n"]) > 0
                and r["baseline"] == baseline
                and (not objective_selected or r["selected"] == "True")
            ]
            shares = [
                float(r["wrong_direction"]) / (float(r["wrong_direction"]) + float(r["overshoot"]))
                for r in group
            ]
            wrong_dominates = sum(float(r["wrong_direction"]) > float(r["toward"]) for r in group)
            tables[12].append(
                [
                    label,
                    f"{sum(float(r['delta_mae']) > 0 for r in group)}/{len(group)}",
                    f"{wrong_dominates}/{len(group)}",
                    f"{100 * min(shares):.1f}--{100 * max(shares):.1f}%",
                ]
            )
    # These are all same-start sign reversals, selected by a numerical criterion.
    keys = list(
        dict.fromkeys(
            (r["donor"], r["direction"], r["selection"], r["pp_start"])
            for r in decomposition
            if r["selection"] == "same_start"
        )
    )
    for donor, direction, selection, start in keys:
        group = [
            r
            for r in decomposition
            if (r["donor"], r["direction"], r["selection"], r["pp_start"])
            == (donor, direction, selection, start)
        ]
        both = one(group, subset="covered_by_both")
        if int(both["exposed"]) == 0:
            continue
        overall = math.fsum(float(r["contribution"]) for r in group)
        if overall >= 0 or float(both["contribution"]) <= 0:
            continue
        sections = DONORS[donor]
        source, target = sections if direction == "source_to_target" else sections[::-1]
        tables[13].append(
            [
                donor + ", " + source + " to " + target,
                start,
                both["n"] + "/" + both["exposed"],
                number(overall, 6, signed=True),
                number(both["contribution"], 6, signed=True),
                number(
                    math.fsum(
                        float(r["contribution"])
                        for r in group
                        if r["subset"] in {"covered_only_by_pp", "covered_only_by_ss"}
                    ),
                    6,
                    signed=True,
                ),
            ]
        )
    return tables


def controlled_diagnoses(rows: list[dict[str, Any]], records: list[dict[str, Any]]) -> Rows:
    """Classify exact witnesses once per shared geometry, retaining every case."""
    lookup = {(r["case"], r["method"]): r for r in rows}
    result = []
    for row in records:
        if float(row["delta"]) != 0.1:
            continue
        material = Fraction(row["improvement_exact"]) > Fraction(1, 10**10)
        if material != row["material_witness"]:
            raise ValueError("Exact witness classification differs.")
        status = lookup[row["case"], row["method"]]["objective_status"]
        if material and status == "REFERENCE_BEATEN":
            label = "exclusion"
        elif not material and status == "RETURN_BEATEN_BY_REFERENCE":
            label = "nonattainment"
        else:
            raise ValueError("The controlled diagnosis is incomplete or contradictory.")
        result.append([row["case"], row["method"], label])
    if len(result) != 120 or len({tuple(row[:2]) for row in result}) != 120:
        raise ValueError("Expected 120 unique geometry/objective diagnoses.")
    result.sort(key=lambda row: row[2] != "exclusion")
    return result


def xenium_tables(inputs: ScientificInputs, selected: set[int] | None = None) -> dict[int, Rows]:
    """Retain whole-common-box, ROI and reference-component scoring populations."""
    selected = set(range(14, 19)) if selected is None else selected
    geometry = (
        inputs.json("xenium_paths", "geometry_results.json")["sections"] if 14 in selected else {}
    )
    roi_geometry = (
        inputs.json("xenium_controls", "roi_exposure.json")["domains"] if 14 in selected else []
    )
    memberships = (
        inputs.json("xenium_controls", "roi_reference_coverage.json")["results"]
        if 14 in selected
        else []
    )
    structural = (
        inputs.json("xenium_controls", "independent_structural_scores.json")
        if selected & {14, 15}
        else {}
    )
    reference_n = int(structural["structures"]) if selected & {14, 15} else 0
    if selected & {14, 15} and reference_n <= 0:
        raise ValueError("The structural reference count must be positive.")
    coarse = structural.get("coarse_interpolation", {})
    components = (
        inputs.json("xenium_controls", "component_structural_scores.json") if 15 in selected else {}
    )
    component = {}
    if 15 in selected:
        owner = components["owner_component_by_section"]
        component_key = f"c{owner['Rep1']}_{owner['Rep2']}"
        component = components["by_component_pair"][component_key]
    displacement = (
        inputs.csv("xenium_displacement", "displacement_summary.csv") if 16 in selected else []
    )
    features = inputs.csv("xenium_features", "paired_mae.csv") if selected & {17, 18} else []
    tables: dict[int, Rows] = {key: [] for key in range(14, 19)}
    if 14 in selected:
        tables[14].append(
            [
                "Common area",
                *[
                    format(geometry[section]["panel"][field], ",d")
                    for field in ("nominal_longer", "inward_longer")
                    for section in ("Rep1", "Rep2")
                ],
                f"{reference_n}/{reference_n}",
            ]
        )
    for roi in range(4):
        if 14 in selected:
            panels = {
                section: one(roi_geometry, sample=section, archive_roi_index=roi)["panel"]
                for section in ("Rep1", "Rep2")
            }
            paired_n = len(one(memberships, roi=roi)["paired_ids"])
            tables[14].append(
                [
                    f"ROI {roi}",
                    *[
                        format(panels[section][field], ",d")
                        for field in ("nominal_longer", "inward_longer")
                        for section in ("Rep1", "Rep2")
                    ],
                    f"{paired_n}/{reference_n}",
                ]
            )
    if 15 in selected:
        for label, scores in (("Common area", coarse), ("ROI 2 components", component)):
            for direction in ("forward", "reverse"):
                record = (
                    scores[direction] if label == "Common area" else scores[direction]["coarse"]
                )
                tables[15].append(
                    [
                        label,
                        "Rep1 to Rep2" if direction == "forward" else "Rep2 to Rep1",
                        f"{len(record['common_landmark_ids'])}/{reference_n}",
                        *[
                            number(record["methods"][arm]["all_arm_common_mean_error_um"], 2)
                            for arm in ("ambient", "nominal", "euclidean")
                        ],
                    ]
                )
    for roi in range(4):
        if 16 in selected:
            row = [str(roi)]
            for side in (1, 2):
                r = one(
                    displacement, roi=roi, source_side=side, selection="selected", stratum="exposed"
                )
                row.extend(
                    [
                        r["common"] + "/" + r["eligible"],
                        number(r["median_um"], 1),
                        number(r["maximum_um"], 1),
                    ]
                )
            tables[16].append(row)
        for side in (1, 2):
            for feature, table in (("nucleus_area_um2", 17), ("transcripts_per_um2", 18)):
                if table not in selected:
                    continue
                r = one(
                    features,
                    roi=roi,
                    query_section=side,
                    start="selected",
                    feature=feature,
                    stratum="exposed",
                )
                tables[table].append(
                    [
                        str(roi),
                        str(side),
                        r["common"] + "/" + r["eligible"],
                        *[
                            number(r[key], 3)
                            for key in (
                                "ambient_mae",
                                "nominal_mae",
                                "inset_mae",
                                "euclidean_mae",
                                "donor_median_mae",
                            )
                        ],
                    ]
                )
    return tables


def build_natural_tables(
    resource_root: Path,
    tables: set[int],
    overrides: dict[str, str] | None = None,
    columns: dict[int, list[str]] | None = None,
) -> tuple[dict[int, Rows], list[Path]]:
    """Produce requested D7–D23 bodies; inputs are completed public scientific stages.

    This is postprocessing, not refitting. D22 deliberately retains the full stored
    machine timing columns; a fresh experiment has its own measured timings.
    """
    inputs = ScientificInputs(resource_root, overrides)
    result: dict[int, Rows] = {}
    if tables & {7, 19, 20, 21}:
        result.update(merfish_tables(inputs))
    if tables & set(range(8, 14)):
        result.update(dlpfc_tables(inputs, tables))
    if tables & set(range(14, 19)):
        result.update(xenium_tables(inputs, tables))
    if tables & {22, 23}:
        rows = inputs.csv("controlled", "comparison.csv")
        if len(rows) != 432 or len({(r["case"], r["method"]) for r in rows}) != 432:
            raise ValueError("The controlled table requires all 432 unique case/method rows.")
        header = list(rows[0]) if columns is None else columns[22]
        if any(set(row) != set(header) for row in rows):
            raise ValueError("Controlled result columns differ from the data-table schema.")
        result[22] = [[row[key] for key in header] for row in rows]
        if 23 in tables:
            records = inputs.json("controlled", "checks/exact_hard_witnesses.json")["records"]
            result[23] = controlled_diagnoses(rows, records)
    return {key: value for key, value in result.items() if key in tables}, list(
        dict.fromkeys(inputs.sources)
    )
