"""Decompose archived DLPFC prediction MAE without changing any transport plan."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))

from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import csv  # noqa: E402
import hashlib  # noqa: E402
import logging  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import NamedTuple, TypeAlias  # noqa: E402

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

RUN = _FROZEN.run_directory()
ROOT = _FROZEN.output_root
ARCHIVE = ROOT / "runs/research/dlpfc_path_exposed_expression_audit_001"
TOLERANCE = 1e-12
Floats: TypeAlias = NDArray[np.float64]
Flags: TypeAlias = NDArray[np.bool_]
Row: TypeAlias = dict[str, int | float | str | bool | None]


class Movement(NamedTuple):
    """Per-endpoint means over genes of the three movement contributions."""

    toward: Floats
    wrong_direction: Floats
    overshoot: Floats
    maximum_identity_error: float


def pieces(residual: Floats, displacement: Floats) -> Movement:
    """Decompose the signed change in absolute error for endpoints by gene."""
    if residual.shape != displacement.shape:
        raise ValueError("Residual and displacement must share the endpoint and gene axes.")
    if not (np.isfinite(residual).all() and np.isfinite(displacement).all()):
        raise ValueError("Non-finite expression difference.")
    same = ((residual > 0) & (displacement > 0)) | ((residual < 0) & (displacement < 0))
    goal = np.abs(residual)
    move = np.abs(displacement)
    toward = np.where(same, np.minimum(goal, move), 0)
    wrong_direction = np.where(same, 0, move)
    overshoot = np.where(same, np.maximum(move - goal, 0), 0)
    delta = np.abs(residual - displacement) - goal
    gap = float(np.max(np.abs(delta - (wrong_direction + overshoot - toward))))
    if gap >= TOLERANCE:
        raise ValueError(f"Absolute-error identity differs by {gap:g}.")
    return Movement(toward.mean(axis=1), wrong_direction.mean(axis=1), overshoot.mean(axis=1), gap)


def numerical_check() -> None:
    """Check exact examples for both signs and the at-truth convention."""
    residual = np.array([[4.0], [4.0], [4.0], [-4.0], [-4.0], [0.0], [4.0]])
    displacement = np.array([[2.0], [-2.0], [6.0], [-2.0], [2.0], [1.0], [0.0]])
    values = pieces(residual, displacement)
    assert np.array_equal(values.toward, [2, 0, 4, 2, 0, 0, 0])
    assert np.array_equal(values.wrong_direction, [0, 2, 0, 0, 2, 1, 0])
    assert np.array_equal(values.overshoot, [0, 0, 2, 0, 0, 0, 0])
    assert values.maximum_identity_error == 0


def require_near(value: float, target: float, label: str) -> float:
    """Check the original absolute tolerance and return the discrepancy."""
    gap = abs(value - target)
    if not gap < TOLERANCE:
        raise ValueError(f"{label} discrepancy {gap:g}.")
    return gap


def predictors(plan: Floats, source: Floats) -> tuple[Floats, Floats, Floats, Flags]:
    """Generate endpoint-by-gene predictions using the sealed coverage definition."""
    target_mass = plan.sum(axis=0)
    source_mass = plan.sum(axis=1)
    total = float(plan.sum())
    if (
        not np.isfinite(plan).all()
        or plan.min() < -1e-8
        or abs(total - 0.75) > 1e-8
        or max(target_mass.max(), source_mass.max()) > 1.0 / len(source) + 1e-8
    ):
        raise ValueError("Sealed plan failed original mass or capacity checks.")
    covered = target_mass > TOLERANCE
    median = np.broadcast_to(np.median(source, axis=0), (len(covered), source.shape[1]))
    transport = median.copy()
    product = median.copy()
    transport[covered] = (plan.T @ source)[covered] / target_mass[covered, None]
    product[covered] = (source_mass @ source) / total
    return transport, product, median, covered


def indexed_rows(path: Path, fields: tuple[str, ...]) -> dict[tuple[str, ...], dict[str, str]]:
    """Read an archived CSV with one row per specified key."""
    with _frozen_input(path).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    table = {tuple(row[field] for field in fields): row for row in rows}
    if len(table) != len(rows):
        raise ValueError(f"Duplicate frozen row key in {path.name}.")
    return table


def numerical_bindings(bindings: dict[str, str]) -> tuple[dict[str, str], dict[str, str]]:
    """Separate exact scientific bytes from known, unused execution-history identities.

    Rescoring consumes the sealed data, configurations, plans and score tables.
    The listed historical scripts/protocol/runtime are never executed or read by
    this replay. Their original identities remain descriptive, while the actual
    current scorer/decomposer sources are recorded separately in the new report.
    Any unreviewed prose/source dependency fails rather than silently bypassing it.
    """
    prefix = "runs/research/dlpfc_cross_section_path_intervention_001/"
    historical = {
        "code/scripts/run_mosta_path_diagnostic.py",
        "code/scripts/frozen/dlpfc_cross_section_path_intervention/run_path_intervention.py",
        "code/src/paper2_alignment/p07_gw_budget.py",
        prefix + "protocol.md",
        prefix + "run_path_intervention.py",
        prefix + "runtime.json",
        "runs/research/dlpfc_endpoint_scale_002/run_endpoint_scale.py",
    }
    scientific, metadata = {}, {}
    for name, expected in bindings.items():
        if name in historical:
            metadata[name] = expected
        elif Path(name).suffix in {".npz", ".json", ".h5"} and not name.startswith("code/"):
            scientific[name] = expected
        else:
            raise ValueError("Unreviewed non-numerical input binding: " + name)
    return scientific, metadata


def aggregation(movement: Movement, delta: Floats, take: Flags) -> Row:
    """Aggregate on a fixed endpoint subset, leaving undefined means empty."""
    if not take.any():
        return dict(toward=None, wrong_direction=None, overshoot=None, delta_mae=None)
    toward = float(movement.toward[take].mean())
    wrong = float(movement.wrong_direction[take].mean())
    overshoot = float(movement.overshoot[take].mean())
    observed = float(delta[take].mean())
    require_near(wrong + overshoot - toward, observed, "Aggregated movement identity")
    return dict(toward=toward, wrong_direction=wrong, overshoot=overshoot, delta_mae=observed)


def coverage_rows(pp: tuple[Floats, Flags], ss: tuple[Floats, Flags], exposed: Flags) -> list[Row]:
    """Decompose S/S minus P/P into four disjoint coverage contributions."""
    pp_error, pp_covered = pp
    ss_error, ss_covered = ss
    subsets = {
        "covered_by_both": pp_covered & ss_covered,
        "covered_only_by_pp": pp_covered & ~ss_covered,
        "covered_only_by_ss": ss_covered & ~pp_covered,
        "uncovered_by_both": ~pp_covered & ~ss_covered,
    }
    delta = ss_error - pp_error
    if np.any(delta[subsets["uncovered_by_both"]] != 0):
        raise ValueError("Commonly uncovered endpoints do not share the original fill.")
    eligible = int(exposed.sum())
    parts: list[Row] = []
    subtotal = 0.0
    count = 0
    for subset, mask in subsets.items():
        variation = delta[exposed & mask]
        count += len(variation)
        contribution = float(variation.sum()) / eligible if eligible else None
        subtotal += contribution or 0.0
        parts.append(
            dict(
                subset=subset,
                n=len(variation),
                exposed=eligible,
                subset_mean=float(variation.mean()) if len(variation) else None,
                contribution=contribution,
            )
        )
    if count != eligible:
        raise ValueError("Coverage strata do not partition the exposure mask.")
    if eligible:
        require_near(subtotal, float(delta[exposed].mean()), "Coverage partition identity")
    return parts


def independent_coverage_check(
    pp: tuple[Floats, Flags], ss: tuple[Floats, Flags], exposed: Flags, rows: list[Row]
) -> float:
    """Check every coverage contribution with scalar summation of endpoint errors.

    The four masks partition the unchanged exposure set. This separate arithmetic
    check reads no previous coverage table and leaves empty-set means undefined.
    It returns the largest absolute discrepancy and rejects missing/duplicate rows.
    """
    pp_error, pp_covered = pp
    ss_error, ss_covered = ss
    masks = {
        "covered_by_both": pp_covered & ss_covered,
        "covered_only_by_pp": pp_covered & ~ss_covered,
        "covered_only_by_ss": ss_covered & ~pp_covered,
        "uncovered_by_both": ~pp_covered & ~ss_covered,
    }
    indexed = {str(row["subset"]): row for row in rows}
    if len(rows) != 4 or set(indexed) != set(masks):
        raise ValueError("Coverage cross-check requires exactly the four disjoint subsets.")
    eligible = int(exposed.sum())
    maximum, total = 0.0, 0.0
    for name, mask in masks.items():
        chosen = exposed & mask
        row = indexed[name]
        if row["n"] != int(chosen.sum()) or row["exposed"] != eligible:
            raise ValueError("Coverage cross-check denominator or subset count differs.")
        if not eligible:
            if row["contribution"] is not None or row["subset_mean"] is not None:
                raise ValueError("Empty exposure means must remain undefined.")
            continue
        contribution = (
            math.fsum(
                float(second) - float(first)
                for first, second in zip(pp_error[chosen], ss_error[chosen], strict=True)
            )
            / eligible
        )
        recorded = row["contribution"]
        if not isinstance(recorded, float):
            raise ValueError("Nonempty exposure contribution must be numerical.")
        maximum = max(maximum, require_near(recorded, contribution, "Scalar coverage contribution"))
        total += contribution
    if eligible:
        direct = (
            math.fsum(
                float(second) - float(first)
                for first, second in zip(pp_error[exposed], ss_error[exposed], strict=True)
            )
            / eligible
        )
        maximum = max(maximum, require_near(total, direct, "Scalar coverage total"))
    return maximum


def save_csv(path: Path, rows: list[Row]) -> None:
    """Write a new CSV without modifying an existing artifact."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Read the archived scores, reconstruct their predictions and save diagnostics."""
    import h5py  # type: ignore[import-untyped]

    numerical_check()
    frozen_paths = (
        "input_hashes.json",
        "per_plan_scores.csv",
        "feature_manifest.json",
        "paired_scores.csv",
    )
    sealed = dict(
        (name, sha)
        for sha, name in (
            row.split("  ", 1)
            for row in (_frozen_input(ARCHIVE / "SHA256SUMS.txt"))
            .read_text(encoding="utf-8")
            .splitlines()
        )
    )
    for name in frozen_paths:
        actual = hashlib.sha256((_frozen_input(ARCHIVE / name)).read_bytes()).hexdigest()
        if actual != sealed[name]:
            raise ValueError(f"Archived file {name} differs from its seal.")

    from frozen.dlpfc_path_exposed_expression_audit import score_expression_transfer as archived

    bindings: dict[str, str] = archived.read(ARCHIVE / "input_hashes.json")
    scientific, execution_history = numerical_bindings(bindings)
    for relative, expected in scientific.items():
        archived.verify_input(ROOT / relative, expected)
    features: dict[str, list[str]] = archived.read(ARCHIVE / "feature_manifest.json")
    score_fields = ("donor", "direction", "arm", "start", "stratum")
    scores = indexed_rows(ARCHIVE / "per_plan_scores.csv", score_fields)
    paired_scores = indexed_rows(ARCHIVE / "paired_scores.csv", ("donor", "direction", "stratum"))
    used: set[tuple[str, ...]] = set()
    provenance: dict[str, str] = {}
    decomposition: list[Row] = []
    coverage: list[Row] = []
    max_archive_gap, max_element_gap, max_coverage_gap = 0.0, 0.0, 0.0
    selected_contrasts_checked = 0
    for subject in archived.read(archived.PARENT / "geometry.json"):
        donor: str = subject["case"]
        s, t = subject["source"], subject["target"]
        reference = archived.PARENT / "reference" / f"{donor}.npz"
        with np.load(_frozen_input(reference), allow_pickle=False) as refs:
            s_raw, s_ids = archived.raw_counts(s, (s, t), refs["source_rows"], bindings, provenance)
            t_raw, t_ids = archived.raw_counts(t, (s, t), refs["target_rows"], bindings, provenance)
            genes, s_index, t_index = np.intersect1d(s_ids, t_ids, return_indices=True)
            source_exposed, target_exposed = refs["source_exposed"], refs["target_exposed"]
        s_exp = archived.normalize(s_raw[:, s_index])
        t_exp = archived.normalize(t_raw[:, t_index])
        for forward, (source, target, exposed) in enumerate(
            ((s_exp, t_exp, target_exposed), (t_exp, s_exp, source_exposed))
        ):
            direction = ("source_to_target", "target_to_source")[forward]
            source, target, scale, chosen = archived.features(source, target, genes)
            if chosen != features[f"{donor}_{direction}"]:
                raise ValueError("Gene order differs from the frozen directional feature list.")
            paired: dict[tuple[str, int], tuple[Floats, Flags]] = {}
            selected: dict[str, int] = {}
            for arm in archived.ARMS:
                branch = archived.PARENT / "predictions" / f"{donor}_{arm.replace('/', '').lower()}"
                status = archived.read(branch / "status.json")
                starts = status["starts"]
                if status["status"] != "complete" or len(starts) != 3:
                    raise ValueError(f"Unexpected statuses in {branch.name}.")
                selected[arm] = min(range(3), key=lambda i: starts[i]["loss"])
                with np.load(_frozen_input(branch / "plans.npz"), allow_pickle=False) as saved:
                    plans = saved["plans"]
                if plans.shape != (3, len(s_exp), len(t_exp)):
                    raise ValueError(f"Unexpected plan dimensions in {branch.name}.")
                for i, plan in enumerate(plans):
                    transport, product, median, covered = predictors(
                        plan.T if forward else plan, source
                    )
                    means = {
                        "transport_mae": (np.abs(transport - target) / scale).mean(axis=1),
                        "same_marginal_product_mae": (np.abs(product - target) / scale).mean(
                            axis=1
                        ),
                        "source_median_mae": (np.abs(median - target) / scale).mean(axis=1),
                    }
                    paired[arm, i] = means["transport_mae"], covered
                    for stratum, take in (("exposed", exposed), ("all", np.ones_like(exposed))):
                        key = (donor, direction, arm, str(i), stratum)
                        record = scores[key]
                        used.add(key)
                        assert record["selected"] == str(i == selected[arm])
                        assert int(record["n"]) == int(take.sum())
                        assert int(record["covered"]) == int((take & covered).sum())
                        for name, values in means.items():
                            if take.any():
                                max_archive_gap = max(
                                    max_archive_gap,
                                    require_near(
                                        float(values[take].mean()), float(record[name]), name
                                    ),
                                )
                            else:
                                assert record[name] == ""
                    for name, baseline in (
                        ("same_marginal_product_mae", product),
                        ("source_median_mae", median),
                    ):
                        movement = pieces(
                            (target - baseline) / scale, (transport - baseline) / scale
                        )
                        delta = means["transport_mae"] - means[name]
                        max_element_gap = max(max_element_gap, movement.maximum_identity_error)
                        for population, take in (
                            ("all_exposed", exposed),
                            ("covered_exposed", exposed & covered),
                        ):
                            decomposition.append(
                                dict(
                                    donor=donor,
                                    direction=direction,
                                    arm=arm,
                                    start=i,
                                    selected=i == selected[arm],
                                    baseline=name.removesuffix("_mae"),
                                    population=population,
                                    n=int(take.sum()),
                                    covered=int((take & covered).sum()),
                                    **aggregation(movement, delta, take),
                                )
                            )
            for selection, pp_start, ss_start in (
                ("objective_selected", selected["P/P"], selected["S/S"]),
                *(("same_start", i, i) for i in range(3)),
            ):
                pp_values, ss_values = paired["P/P", pp_start], paired["S/S", ss_start]
                parts = coverage_rows(pp_values, ss_values, exposed)
                max_coverage_gap = max(
                    max_coverage_gap,
                    independent_coverage_check(pp_values, ss_values, exposed, parts),
                )
                if selection == "objective_selected":
                    recorded = paired_scores[donor, direction, "exposed"]
                    if int(recorded["n"]) != int(exposed.sum()):
                        raise ValueError("Selected contrast exposure denominator differs.")
                    if exposed.any():
                        direct = float((ss_values[0][exposed] - pp_values[0][exposed]).mean())
                        max_coverage_gap = max(
                            max_coverage_gap,
                            require_near(
                                direct,
                                float(recorded["delta_ss_minus_pp"]),
                                "Selected exposed score contrast",
                            ),
                        )
                    elif recorded["delta_ss_minus_pp"] != "":
                        raise ValueError("Empty exposure contrast must remain undefined.")
                    selected_contrasts_checked += 1
                for part in parts:
                    coverage.append(
                        dict(
                            donor=donor,
                            direction=direction,
                            selection=selection,
                            pp_start=pp_start,
                            ss_start=ss_start,
                            **part,
                        )
                    )

    if used != set(scores):
        raise ValueError("Not all archived MAE rows were verified.")
    if len(used) != 180 or len(decomposition) != 360 or len(coverage) != 96:
        raise ValueError("The prescribed all-plan directional readout cohort is incomplete.")
    save_csv(RUN / "movement_decomposition.csv", decomposition)
    save_csv(RUN / "coverage_decomposition.csv", coverage)
    archived.json_save(
        RUN / "verification.json",
        {
            "verified_input_fingerprints": len(scientific),
            "archived_score_rows_verified": len(used),
            "maximum_original_mae_discrepancy": max_archive_gap,
            "maximum_expression_entry_identity_gap": max_element_gap,
            "maximum_independent_coverage_discrepancy": max_coverage_gap,
            "movement_rows": len(decomposition),
            "coverage_rows": len(coverage),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "h5py": h5py.__version__,
            "new_fits": 0,
            "archived_files": {name: sealed[name] for name in frozen_paths},
            "replayed_hdf5_and_coordinate_inputs": provenance,
        },
    )
    archived.json_save(
        RUN / "report_crosscheck.json",
        {
            "status": "PASS",
            "scope": (
                "Recomputed current saved-plan/feature/score checks; no historical review claim"
            ),
            "all_historical_plan_count": len(used) // 4,
            "directional_plan_readouts": len(used) // 2,
            "score_rows_checked": len(used),
            "selected_exposure_contrasts_checked": selected_contrasts_checked,
            "movement_rows": len(decomposition),
            "coverage_rows": len(coverage),
            "maximum_score_discrepancy": max_archive_gap,
            "maximum_entrywise_movement_identity_error": max_element_gap,
            "maximum_independent_coverage_discrepancy": max_coverage_gap,
            "absolute_tolerance": TOLERANCE,
            "historical_coverage_table_required": False,
            "historical_report_required": False,
            "current_source_sha256": {
                Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "score_expression_transfer.py": hashlib.sha256(
                    Path(archived.__file__).read_bytes()
                ).hexdigest(),
            },
            "historical_source_hash_claimed": False,
            "unused_execution_history_sha256": execution_history,
            "verified_scientific_binding_count": len(scientific),
            "scientific_input_sha256": {name: sealed[name] for name in frozen_paths},
            "new_fits": 0,
        },
    )
    logging.info(
        "Verified %d archived rows, produced %d decompositions.", len(used), len(decomposition)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()
