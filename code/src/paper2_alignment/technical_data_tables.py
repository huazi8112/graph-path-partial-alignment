"""Generate Data Tables D1-D6 from scientific scores, starts and stored plans.

No manuscript, figure asset or previously formatted data table is an input.
Timing and memory columns report the selected run's measurements; rescoring
does not remeasure them or imply comparable method speed on another machine.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from math import fsum
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from paper2_alignment.endpoint_figure_inputs import file_digest
from paper2_alignment.supplement_readouts import member
from paper2_alignment.technical_figure_inputs import technical_benchmark

Array: TypeAlias = NDArray[np.float64]
METHODS = (
    ("ambient_graph_gw", "Graph P/P"),
    ("restricted_graph_gw", "Graph S/S"),
    ("euclidean_gw", "Euclidean GW"),
    ("distance_signature_ss", "Fixed-row signature"),
    ("expression_ot", "Expression OT"),
    ("partial_fgw_050", "Partial FGW 0.50"),
    ("paste2_native", "PASTE2 native"),
)
STRATA = (("Fixed", "phase2a_zero_exposure", 32), ("Exposed", "phase2b_geometry_exposure", 20))


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _benchmark_display(value: float) -> str:
    """Round mean F1 to three decimals with the adopted decimal half-up convention."""
    return str(Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def _bound(run: Path, seal_name: str, paths: list[Path]) -> list[Path]:
    """Check selected numerical members, supporting run- and project-relative seals."""
    seal = run / seal_name
    expected = _json(seal)
    for path in paths:
        relative = path.relative_to(run).as_posix()
        matches = {
            value
            for key, value in expected.items()
            if key == relative or key.endswith("/" + relative)
        }
        if len(matches) != 1 or file_digest(path) != next(iter(matches)):
            raise ValueError("Selected scientific member failed its seal: " + relative)
    return [seal, *paths]


def _technical_summaries(path: Path) -> tuple[dict[int, list[list[str]]], list[dict[str, str]]]:
    matrix, _, rows = technical_benchmark(path)
    labels = (
        ("A", "Ambient graph partial GW"),
        ("B", "Restricted graph partial GW"),
        ("E", "Euclidean partial GW"),
        ("F", "Sorted induced-distance signature"),
        ("G", "Expression-only partial OT"),
        ("H", "Unified-cost partial FGW"),
        ("I", "Native PASTE2"),
    )
    first = [["Method", "Fixed H (n=32)", "Fixed N (n=32)", "Exposed H (n=20)", "Exposed N (n=20)"]]
    first += [
        [label, *("--" if value is None else _benchmark_display(value) for value in matrix[method])]
        for method, label in labels
    ]
    second = [
        [
            "Design",
            "Method minus comparator",
            "Mean Delta pair",
            "Mean Delta support",
            "Both higher",
            "Pair only higher",
        ]
    ]
    third = [["Paired technical readout", "Fixed (32)", "Exposed (20)"]]
    readouts: list[list[str]] = [[] for _ in range(6)]
    for label, stratum, count in STRATA:
        selected = [row for row in rows if row["stratum"] == stratum and row["numerical_pair_f1"]]
        lookup = {(row["case"], row["method"]): row for row in selected}
        if len(lookup) != len(selected):
            raise ValueError("Duplicate numerical technical case.")
        cases = sorted(case for case, method in lookup if method == "A")
        if len(cases) != count:
            raise ValueError("Incomplete fixed/exposed technical cohort.")
        for index, (method, comparator, text) in enumerate(
            (
                ("H", "A", "FGW minus graph GW"),
                ("I", "A", "PASTE2 minus graph GW"),
                ("H", "E", "FGW minus Euclidean GW"),
            )
        ):
            pair = [
                float(lookup[case, method]["numerical_pair_f1"])
                - float(lookup[case, comparator]["numerical_pair_f1"])
                for case in cases
            ]
            support = [
                float(lookup[case, method]["numerical_support_f1"])
                - float(lookup[case, comparator]["numerical_support_f1"])
                for case in cases
            ]
            second.append(
                [
                    f"{label} ({count})" if index == 0 else "",
                    text,
                    f"{fsum(pair) / count:.3f}",
                    f"{fsum(support) / count:.3f}",
                    str(sum(p > 0 and s > 0 for p, s in zip(pair, support))),
                    str(sum(p > 0 and s <= 0 for p, s in zip(pair, support))),
                ]
            )
        difference = [
            float(lookup[c, "H"]["numerical_pair_f1"]) - float(lookup[c, "E"]["numerical_pair_f1"])
            for c in cases
        ]
        readouts[0].append(
            " / ".join(
                str(sum(value(d) for d in difference))
                for value in (lambda d: d > 0, lambda d: d == 0, lambda d: d < 0)
            )
        )
        excluded = {
            m: [lookup[c, m]["reference_excluded_by_hard_witness"] == "True" for c in cases]
            for m in ("E", "H")
        }
        readouts[1].append(str(sum(excluded["E"])))
        readouts[2].append(str(sum(excluded["H"])))
        readouts[3].append(str(sum(d > 0 and x for d, x in zip(difference, excluded["H"]))))
        for index, method in ((4, "E"), (5, "H")):
            beaten = sum(
                float(lookup[c, method]["numerical_loss"])
                - float(Fraction(lookup[c, method]["hard_minimum_exact"]))
                > 1e-10
                for c in cases
            )
            readouts[index].append(str(beaten))
    descriptions = (
        "FGW higher / tied / lower decoded pair F1 than Euclidean GW",
        "Reference strictly beaten under Euclidean GW",
        "Reference strictly beaten under FGW",
        "FGW higher decoded F1 and reference strictly beaten under FGW",
        "Returned Euclidean GW objective beaten by a feasible hard plan",
        "Returned FGW objective beaten by a feasible hard plan",
    )
    third += [[description, *values] for description, values in zip(descriptions, readouts)]
    return {1: first, 2: second, 3: third}, rows


def _start_attainment(
    fixed: Path, exposed: Path, scores: list[dict[str, str]]
) -> tuple[list[list[str]], list[Path]]:
    output = [["Panels", "Objective", "Fits", "Product", "Three starts", "Lower loss"]]
    sources: list[Path] = []
    totals = [0] * 4
    for label, stratum, count in STRATA:
        cases = [
            r["case"]
            for r in scores
            if r["method"] == "A" and r["stratum"] == stratum and r["status"] == "completed"
        ]
        if len(set(cases)) != count:
            raise ValueError("Incomplete start-attainment cohort.")
        run = fixed if label == "Fixed" else exposed
        records = {}
        for case in cases:
            path = member(run, f"predictions/{case}.json")
            sources.append(path)
            records[case] = _json(path)
        for method, name in (
            ("A", "Ambient graph GW"),
            ("B", "Restricted graph GW"),
            ("E", "Euclidean GW"),
        ):
            if label == "Fixed" and method == "B":
                continue  # This exact duplicate reuses A; it is counted once.
            values = [count, 0, 0, 0]
            for case in cases:
                record = records[case][method]
                soft, certified = record["soft"], float(Fraction(record["hard_minimum_exact"]))
                starts = {s["start"]: float(s["objective"]) for s in soft["starts"]}
                if len(starts) != 3 or "product" not in starts:
                    raise ValueError("Expected original three technical starts.")
                best, product = min(starts.values()), starts["product"]
                if abs(best - float(soft["objective"])) > 1e-12:
                    raise ValueError("Stored selection is not its own-objective minimum.")
                values[1] += abs(product - certified) <= 1e-10
                values[2] += abs(best - certified) <= 1e-10
                values[3] += product - best > 1e-10
            totals = [a + b for a, b in zip(totals, values)]
            output.append([label, name, *map(str, values)])
    output.append(["Total", "", *map(str, totals)])
    return output, sources


def _scale_table(run: Path) -> tuple[list[list[str]], list[Path]]:
    config_path, panel_path = run / "config.json", run / "per_panel_results.csv"
    config, rows = _json(config_path), _csv(panel_path)
    if len(rows) != 30 or len({(r["case"], r["arm"]) for r in rows}) != 30:
        raise ValueError("Expected ten scale cases and three arms per case.")
    sources = [config_path, panel_path]
    output = [
        [
            "Donor",
            "Section",
            "Endpoints",
            "Longer source pairs",
            "Identity mass P/S",
            "Identity mass S/S",
            "Identity mass E/E",
            "Witness",
        ]
    ]
    for row in rows:
        if row["arm"] != "P/S":
            continue
        case, n = row["case"], int(row["n"])
        reference, inputs = run / f"reference/{case}.npz", run / f"case_inputs/{case}.npz"
        sources += _bound(run, "reference_seal.json", [reference])
        sources += _bound(run, "input_seal.json", [inputs, config_path])
        with np.load(reference, allow_pickle=False) as data:
            mask = np.equal.outer(data["source_rows"], data["target_rows"])
        if int(mask.sum()) != 3 * n // 4:
            raise ValueError("Known identity overlap changed.")
        with np.load(inputs, allow_pickle=False) as data:
            original = data["source_p"] * float(row["scale"])
            restricted = data["source_s"] * float(row["scale"])
        tolerance = config["path_change_atol"] + config["path_change_rtol"] * np.abs(original)
        changed = int(np.triu(restricted - original > tolerance, 1).sum())
        total = n * (n - 1) // 2
        if changed != int(row["source_pairs_lengthened"]) or total != int(
            row["source_pairs_total"]
        ):
            raise ValueError("Scale distance-change count disagrees with computed inputs.")
        identity = []
        for arm in ("P/S", "S/S", "E/E"):
            matches = [r for r in rows if r["case"] == case and r["arm"] == arm]
            if len(matches) != 1 or matches[0]["status"] != "complete":
                raise ValueError("Missing completed scale arm.")
            record = matches[0]
            folder = run / f"predictions/{case}_{arm.replace('/', '')}"
            plan_path, status_path = folder / "plans.npz", folder / "status.json"
            sources += _bound(run, "prediction_seal.json", [plan_path, status_path])
            status = _json(status_path)
            with np.load(plan_path, allow_pickle=False) as data:
                plans = data["plans"]
            if plans.shape != (3, n, n) or not np.isfinite(plans).all() or plans.min() < -1e-10:
                raise ValueError("Invalid three-start scale plans.")
            np.testing.assert_allclose(plans.sum((1, 2)), 0.75, atol=1e-12, rtol=0)
            if max(plans.sum(1).max(), plans.sum(2).max()) > 1 / n + 1e-12:
                raise ValueError("Scale plan violates endpoint capacities.")
            selected = int(np.argmin([s["loss"] for s in status["starts"]]))
            scores = plans[:, mask].sum(1) / 0.75
            if (
                selected != int(record["selected_start"])
                or abs(float(scores[selected]) - float(record["identity_mass"])) > 1e-12
            ):
                raise ValueError("Scale identity mass or own-loss selection changed.")
            identity.append(f"{scores[selected]:.4f}")
        witness = float(row["reference_loss"]) - float(row["loss"]) > config["comparison_tolerance"]
        if witness != (row["reference_disproved"] == "True"):
            raise ValueError("Scale witness flag disagrees with its recorded objective margin.")
        output.append(
            [
                row["donor"],
                row["section"],
                str(n),
                f"{changed:,} / {total:,}",
                *identity,
                "Yes" if witness else "--",
            ]
        )
    return output, sources


def common_endpoint_metrics(
    plans: Mapping[str, Array],
    source_xy: Array,
    target_xy: Array,
    source_ids: NDArray[np.int64],
    target_ids: NDArray[np.int64],
) -> dict[str, tuple[float, float, float]]:
    """Compute identity and forward/reverse errors on all-method common known sets.

    Rows of each (n,n) plan are source endpoints; columns are target endpoints.
    Coordinates use array pitches. Coverage is marginal mass >1e-12; all methods
    share the same fixed known-and-covered receiver set in each direction.
    """
    mask = np.equal.outer(source_ids, target_ids)
    source_common, target_common = mask.any(1), mask.any(0)
    for plan in plans.values():
        if plan.shape != mask.shape or not np.isfinite(plan).all() or plan.min() < 0:
            raise ValueError("Invalid endpoint plan or identity order.")
        source_common &= plan.sum(1) > 1e-12
        target_common &= plan.sum(0) > 1e-12
    if not source_common.any() or not target_common.any():
        raise ValueError("No common covered known endpoints in one direction.")
    result = {}
    for method, plan in plans.items():
        row_mass, column_mass = plan.sum(1), plan.sum(0)
        forward = (plan.T @ source_xy)[target_common] / column_mass[target_common, None]
        reverse = (plan @ target_xy)[source_common] / row_mass[source_common, None]
        result[method] = (
            float(plan[mask].sum() / plan.sum()),
            float(np.linalg.norm(forward - target_xy[target_common], axis=1).mean()),
            float(np.linalg.norm(reverse - source_xy[source_common], axis=1).mean()),
        )
    return result


def _endpoint_table(run: Path) -> tuple[list[list[str]], list[Path]]:
    config_path, comparison_path = run / "config.json", run / "comparison.csv"
    config, comparison = _json(config_path), _csv(comparison_path)
    if list(config["methods"]) != [name for name, _ in METHODS]:
        raise ValueError("Endpoint methods differ from the seven prescribed configurations.")
    sources = [config_path, comparison_path]
    output = [["Section", "Configuration", "I (%)", "e_T", "e_S", "Seconds", "MiB"]]
    for section in config["sections"]:
        case = f"{section}_{config['nodes_per_side']}"
        inputs, reference = run / f"inputs/{case}.npz", run / f"reference/{case}.npz"
        sources += _bound(run, "input_seal.json", [inputs, config_path])
        sources += _bound(run, "reference_seal.json", [reference])
        with np.load(reference, allow_pickle=False) as data:
            source_ids, target_ids = data["source_ids"], data["target_ids"]
        with np.load(inputs, allow_pickle=False) as data:
            source_xy, target_xy = data["source_xy"], data["target_xy"]
        plans = {}
        for method, _ in METHODS:
            path = run / f"cases/{case}_{method}/plans.npz"
            sources += _bound(run, "prediction_seal.json", [path])
            with np.load(path, allow_pickle=False) as data:
                plan = data["selected"].copy()
            if abs(plan.sum() - 0.75) > 1e-8 or max(plan.sum(0).max(), plan.sum(1).max()) > (
                1 / config["nodes_per_side"] + 1e-8
            ):
                raise ValueError("Selected endpoint plan violates mass or capacities.")
            plans[method] = plan
        metrics = common_endpoint_metrics(plans, source_xy, target_xy, source_ids, target_ids)
        for method, label in METHODS:
            identity, forward, reverse = metrics[method]
            (row,) = [r for r in comparison if r["case"] == case and r["method"] == method]
            if row["status"] != "RETURNED" or abs(identity - float(row["identity_mass"])) > 1e-12:
                raise ValueError("Endpoint selection/comparison identity mismatch.")
            resource_path = run / f"cases/{case}_{method}/resources.json"
            resources = _json(resource_path)
            sources.append(resource_path)
            for field in ("seconds", "peak_rss_mib"):
                if float(row[field]) != float(resources[field]):
                    raise ValueError("Resource measurements disagree with the recorded comparison.")
            output.append(
                [
                    section,
                    label,
                    f"{100 * identity:.2f}",
                    f"{forward:.3f}",
                    f"{reverse:.3f}",
                    f"{resources['seconds']:.2f}",
                    f"{resources['peak_rss_mib']:.1f}",
                ]
            )
    return output, sources


def build_technical_tables(
    resource_root: Path,
    overrides: dict[str, str] | None = None,
    selected: set[int] | None = None,
) -> tuple[dict[int, list[list[str]]], list[Path]]:
    """Build D1-D6 including headers; return every numerical input used.

    Overrides map technical_scores (exposure run), technical_fixed, endpoint_scale
    or endpoint_baselines to a run directory relative to resource_root. Paths
    cannot escape that root. ``selected`` defaults to all six table numbers;
    requesting a subset reads only its necessary scientific run resources.
    No models are fitted and no scientific files written.
    Missing, incomplete or inconsistent scientific inputs raise instead of falling
    back to manuscript values. Caller may hash returned source paths for its run.
    """
    root = resource_root.resolve()
    wanted = set(range(1, 7)) if selected is None else set(selected)
    if not wanted or not wanted <= set(range(1, 7)):
        raise ValueError("Select technical table numbers from 1 through 6.")
    directories = {
        "technical_scores": "runs/quality/bioinformatics_phase2_exposure_001",
        "technical_fixed": "runs/quality/bioinformatics_phase2_technical_001",
        "endpoint_scale": "runs/research/dlpfc_endpoint_scale_002",
        "endpoint_baselines": "runs/research/endpoint_full_baselines_001",
    }
    if overrides:
        if set(overrides) - directories.keys():
            raise ValueError("Unknown technical-table run alias.")
        directories.update(overrides)
    runs = {name: member(root, value) for name, value in directories.items()}
    tables: dict[int, list[list[str]]] = {}
    sources: list[Path] = []
    rows: list[dict[str, str]] = []
    if wanted & {1, 2, 3, 4}:
        score_path = runs["technical_scores"] / "matched_strata_scores.csv"
        sources.append(score_path)
        if wanted & {1, 2, 3}:
            tables, rows = _technical_summaries(score_path)
        else:
            rows = _csv(score_path)
    if 4 in wanted:
        tables[4], paths = _start_attainment(
            runs["technical_fixed"], runs["technical_scores"], rows
        )
        sources += paths
    if 5 in wanted:
        tables[5], paths = _scale_table(runs["endpoint_scale"])
        sources += paths
    if 6 in wanted:
        tables[6], paths = _endpoint_table(runs["endpoint_baselines"])
        sources += paths
    return {key: table for key, table in tables.items() if key in wanted}, list(
        dict.fromkeys(sources)
    )
