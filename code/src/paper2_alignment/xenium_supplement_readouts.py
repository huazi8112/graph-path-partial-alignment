"""Recompute fixed Xenium spatial controls from sealed plans and measured features.

All coordinates are native micrometers. The four 48-endpoint donor blocks,
24 whole-block permutations, 511 within-block permutations, seeds, masks,
capacity thresholds and retrospective constant comparators retain the adopted
scientific definitions. No fitting or reference-driven endpoint selection occurs.
"""

from __future__ import annotations

import itertools
import logging
import platform
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import mean, median
from typing import Any, TypeAlias

import numpy as np
import scipy  # type: ignore[import-untyped]
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from scipy.sparse.csgraph import connected_components  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]
from scipy.stats import spearmanr  # type: ignore[import-untyped]

from paper2_alignment.anatomical_path_exposure import inside_ring
from paper2_alignment.supplement_readouts import (
    bound_files,
    digest,
    member,
    read_json,
    record_inputs,
    write_json,
    write_rows,
)
from paper2_alignment.xenium_coverage_inputs import distance_to_boundary, knn_graph
from paper2_alignment.xenium_roi_inputs import read_rois

Array: TypeAlias = NDArray[np.float64]
Rows: TypeAlias = NDArray[np.int64]
Store: TypeAlias = dict[str, NDArray[Any]]
ARMS = ("ambient", "nominal", "inset", "euclidean")
FEATURES = ("nucleus_area_um2", "transcripts_per_um2")
N = QUOTA = 192
RADIUS = 30.0
FEATURE_RUN = "runs/quality/xenium_observed_feature_transfer_001"
GEOMETRY = "runs/research/xenium_serial_external_validation_001"
INTAKE = "runs/quality/xenium_serial_input_intake_001"
PRIOR = "runs/research/xenium_serial_path_exposure_001"
SIDES = ("Rep1", "Rep2")
GROUP = ("roi", "query_section", "start", "feature")
KINDS = ("tie", "wrong_direction", "query_at_median", "helpful_move", "harmful_overshoot")
TOL = Fraction(1, 10**10)
GroupID = tuple[str, str, str, str]


def validate_plan(plan: Array) -> None:
    """Require a finite192-by192 plan with mass0.75 and original1/192 capacities."""
    if plan.shape != (N, N) or not np.isfinite(plan).all():
        raise ValueError("Invalid fixed endpoint plan shape or nonfinite plan.")
    if abs(float(plan.sum()) - 0.75) > 1e-8 or plan.min() < -1e-10:
        raise ValueError("Invalid fixed-mass plan.")
    if max(plan.sum(0).max(), plan.sum(1).max()) > 1 / N + 1e-8:
        raise ValueError("The fixed endpoint capacities were exceeded.")


def load_feature_inputs(resources: Path) -> tuple[Store, dict[str, str]]:
    """Bind native IDs/order, all stored plans and measured feature inputs before scoring."""
    checked = bound_files(resources, FEATURE_RUN, ["panel_inputs.npz"])
    names = ["roi_sealed_plans.npz", "roi_fit_diagnostics.json"]
    names += [f"rep{s}_roi_{r}_paths.npz" for r in range(4) for s in (1, 2)]
    checked.update(bound_files(resources, GEOMETRY, names))
    with np.load(member(resources, FEATURE_RUN + "/panel_inputs.npz"), allow_pickle=False) as z:
        data = {key: z[key].copy() for key in z.files}
    fits = read_json(member(resources, GEOMETRY + "/roi_fit_diagnostics.json"))
    with np.load(
        member(resources, GEOMETRY + "/roi_sealed_plans.npz"), allow_pickle=False
    ) as saved:
        for roi in range(4):
            choices = data[f"r{roi}_chosen"]
            if choices.shape != (4,):
                raise ValueError("Expected four objective-selected starts per ROI.")
            for j, arm in enumerate(ARMS):
                plans = data[f"r{roi}_{arm}"]
                np.testing.assert_array_equal(plans, saved[f"r{roi}_{arm}"])
                if (
                    plans.shape != (3, N, N)
                    or int(choices[j]) != fits["results"][str(roi)]["chosen_start"][arm]
                ):
                    raise ValueError("Feature plans differ from the stored arm/start identity.")
                for plan in plans:
                    validate_plan(plan)
            for side in (1, 2):
                key = f"r{roi}_s{side}"
                name = f"rep{side}_roi_{roi}_paths.npz"
                with np.load(member(resources, GEOMETRY + "/" + name), allow_pickle=False) as path:
                    np.testing.assert_array_equal(data[key + "_ids"], path["native_cell_ids"])
                    np.testing.assert_array_equal(
                        saved[f"r{roi}_rep{side}_xy_um"], path["native_xys_um"]
                    )
                values = data[key + "_features"]
                area, counts = data[key + "_cell_area"], data[key + "_transcript_counts"]
                if values.shape != (N, 2) or len(np.unique(data[key + "_ids"])) != N:
                    raise ValueError("Measured feature rows or native IDs are misbound.")
                if (
                    not all(np.isfinite(a).all() for a in (values, area, counts))
                    or not (area > 0).all()
                ):
                    raise ValueError("Measured values and positive cell areas are required.")
                np.testing.assert_allclose(values[:, 1], counts / area)
    return data, checked


def feature_rows(data: Store) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Predict both features and retain abstentions and conditional paired MAEs."""
    details: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    for roi in range(4):
        for side in (1, 2):
            key = f"r{roi}_s{side}"
            obs = data[key + "_features"]
            donor = data[f"r{roi}_s{3-side}_features"]
            exposed = data[key + "_exposed"]
            ids = data[key + "_ids"]
            for setting in ("0", "1", "2", "selected"):
                pred = {"donor_median": np.tile(np.median(donor, axis=0), (192, 1))}
                masses = {}
                for j, arm in enumerate(ARMS):
                    s = data[f"r{roi}_chosen"][j] if setting == "selected" else int(setting)
                    t = data[f"r{roi}_{arm}"][s]
                    p = t if side == 1 else t.T
                    m = p.sum(axis=1)
                    assert np.isclose(m.sum(), 0.75, rtol=0, atol=1e-8)
                    assert p.min() >= -1e-10 and max(m.max(), p.sum(axis=0).max()) <= 1 / 192 + 1e-8
                    val = np.full_like(obs, np.nan)
                    valid = m > 1e-12
                    val[valid] = (p[valid] @ donor) / m[valid, None]
                    np.testing.assert_allclose(
                        val[valid],
                        np.stack([np.average(donor, weights=row, axis=0) for row in p[valid]]),
                    )
                    pred[arm] = val
                    masses[arm] = m
                common = np.logical_and.reduce([m > 1e-12 for m in masses.values()])
                for f, feature in enumerate(FEATURES):
                    index = dict(roi=roi, query_section=side, start=setting, feature=feature)
                    errors = {k: np.abs(v[:, f] - obs[:, f]) for k, v in pred.items()}
                    for i, cell in enumerate(ids):
                        details.append(
                            dict(
                                **index,
                                cell_id=cell,
                                exposed=int(exposed[i]),
                                common=int(common[i]),
                                observed=obs[i, f],
                                **{k + "_mass": v[i] for k, v in masses.items()},
                                **{k + "_pred": v[i, f] for k, v in pred.items()},
                                **{k + "_ae": v[i] for k, v in errors.items()},
                            )
                        )
                    for label, mask in (("exposed", exposed), ("unexposed", ~exposed)):
                        select = common & mask
                        maes = {
                            k + "_mae": float(v[select].mean()) if select.any() else None
                            for k, v in errors.items()
                        }
                        diff = errors["nominal"][select] - errors["ambient"][select]
                        groups.append(
                            dict(
                                **index,
                                stratum=label,
                                eligible=int(mask.sum()),
                                common=int(select.sum()),
                                **{
                                    k + "_covered": int(sum(mask & (v > 1e-12)))
                                    for k, v in masses.items()
                                },
                                **maes,
                                nominal_minus_ambient=float(diff.mean()) if len(diff) else None,
                            )
                        )
    assert len(details) == 12288 and len(groups) == 128
    return details, groups


def _ordered(indices: NDArray[Any], xy: NDArray[Any], ids: NDArray[Any], axis: int) -> Rows:
    """Recursively bisect spatial ranks, alternating axes; IDs resolve coordinate ties."""
    if len(indices) == 1:
        return indices
    ordered = indices[np.lexsort((ids[indices], xy[indices, axis]))]
    return np.concatenate([_ordered(v, xy, ids, 1 - axis) for v in np.array_split(ordered, 2)])


def _controls(
    xy: NDArray[Any], ids: NDArray[Any], seed: int
) -> tuple[NDArray[np.int64], NDArray[np.int64], float, float, Array]:
    """Return24 exact whole-block and511 seeded within-block donor permutations."""
    blocks = _ordered(np.arange(N), xy, ids, 0).reshape(4, 48)
    rearranged = []
    for order in itertools.permutations(range(4)):
        mapping = np.arange(N)
        mapping[blocks] = blocks[list(order)]
        rearranged.append(mapping)
    rng = np.random.default_rng(seed)
    for _ in range(511):
        mapping = np.arange(N)
        for block in blocks:
            mapping[block] = rng.permutation(block)
        rearranged.append(mapping)
    maps = np.array(rearranged)
    assert np.array_equal(maps[0], np.arange(N))
    assert np.all(np.sort(maps, axis=1) == np.arange(N))
    labels = np.empty(N, int)
    labels[blocks] = np.arange(4)[:, None]
    assert np.all(labels[maps[24:]] == labels)
    dist = cdist(xy, xy)
    np.fill_diagonal(dist, np.inf)
    neighbors = np.argsort(dist, axis=1, kind="stable")[:, :5]
    adjacent = np.zeros((N, N), bool)
    adjacent[np.arange(N)[:, None], neighbors] = True
    retention = [adjacent[m[:, None], m[neighbors]].mean() for m in maps[1:24]]
    return maps, blocks, float(min(retention)), float(np.mean(retention)), dist.min(axis=1)


def _distribution(row: dict[str, Any], values: NDArray[Any], mask: NDArray[Any]) -> dict[str, Any]:
    """Summarize the original feature distributions on an explicit subset."""
    result = dict(row, count=int(mask.sum()))
    for col, name in enumerate((*FEATURES, "cell_area_um2", "transcript_counts")):
        for q, suffix in zip((0.25, 0.5, 0.75), ("q25", "median", "q75")):
            result[f"{name}_{suffix}"] = np.quantile(values[mask, col], q) if mask.any() else np.nan
    return result


def run_pairing(resources: Path, output: Path) -> None:
    """Read frozen Python/NumPy inputs; save a fresh directory of descriptive tables."""
    data, used = load_feature_inputs(resources)
    _, fresh_groups = feature_rows(data)
    history = {
        (r["roi"], r["query_section"], r["start"], r["stratum"], r["feature"]): r
        for r in fresh_groups
    }
    feature_run = member(resources, FEATURE_RUN)
    geometry = member(resources, GEOMETRY)
    source_seals = {Path(k).name: value for k, value in used.items()}
    scores: list[dict[str, Any]] = []
    profiles: list[dict[str, Any]] = []
    blocks_out: list[dict[str, Any]] = []
    qc: list[dict[str, Any]] = []
    with np.load(feature_run / "panel_inputs.npz", allow_pickle=False) as z:
        for roi, side in itertools.product(range(4), (1, 2)):
            other = 3 - side
            query_key, donor_key = f"r{roi}_s{side}", f"r{roi}_s{other}"
            obs, donor = z[query_key + "_features"], z[donor_key + "_features"]
            exposed = z[query_key + "_exposed"].astype(bool)
            ids = z[donor_key + "_ids"]
            name = f"rep{other}_roi_{roi}_paths.npz"
            assert digest(geometry / name) == source_seals[name]
            with np.load(geometry / name, allow_pickle=False) as paths:
                np.testing.assert_array_equal(ids, paths["native_cell_ids"])
                xy = paths["native_xys_um"]
            assert len(np.unique(ids)) == N and xy.shape == (N, 2)
            assert all(np.isfinite(a).all() for a in (xy, obs, donor))
            maps, blocks, ret_min, ret_mean, nn = _controls(xy, ids, 180100 + 10 * roi + other)
            for b, block in enumerate(blocks):
                for rank, i in enumerate(block):
                    blocks_out.append(
                        dict(
                            roi=roi,
                            section=other,
                            block=b,
                            rank=rank,
                            cell_id=ids[i],
                            x_um=xy[i, 0],
                            y_um=xy[i, 1],
                            nearest_um=nn[i],
                        )
                    )
            donor_fields = donor[maps].transpose(1, 0, 2).reshape(N, -1)
            area, counts = z[query_key + "_cell_area"], z[query_key + "_transcript_counts"]
            assert (area > 0).all()
            np.testing.assert_allclose(obs[:, 1], counts / area)
            profiles_input = np.column_stack((obs, area, counts))
            common_key = dict(roi=roi, query_section=side)
            for mask_name, mask in (("all", np.ones(N, bool)), ("exposed", exposed)):
                profiles.append(
                    _distribution(
                        dict(common_key, start="panel", subset=mask_name), profiles_input, mask
                    )
                )
            for f, feature in enumerate(FEATURES):
                qc.append(
                    dict(
                        roi=roi,
                        query_section=side,
                        donor_section=other,
                        feature=feature,
                        rho_query_area=spearmanr(obs[:, f], area).statistic,
                        rho_query_counts=spearmanr(obs[:, f], counts).statistic,
                        donor_5nn_retention_mean=ret_mean,
                        donor_5nn_retention_min=ret_min,
                        donor_nearest_median_um=np.median(nn),
                    )
                )
            for policy in ("0", "1", "2", "selected"):
                plans = {}
                for j, arm in enumerate(ARMS):
                    idx = int(z[f"r{roi}_chosen"][j]) if policy == "selected" else int(policy)
                    t = z[f"r{roi}_{arm}"][idx]
                    plans[arm] = t if side == 1 else t.T
                common = np.logical_and.reduce([p.sum(axis=1) > 1e-12 for p in plans.values()])
                for stratum, eligible in (("exposed", exposed), ("unexposed", ~exposed)):
                    keep = common & eligible
                    key = dict(common_key, start=policy, stratum=stratum)
                    profiles.append(
                        _distribution(
                            dict(common_key, start=policy, subset="common_" + stratum),
                            profiles_input,
                            keep,
                        )
                    )
                    for arm, plan in plans.items():
                        actual_start = (
                            int(z[f"r{roi}_chosen"][ARMS.index(arm)])
                            if policy == "selected"
                            else int(policy)
                        )
                        if keep.any():
                            w = plan[keep] / plan[keep].sum(axis=1, keepdims=True)
                            preds = (csr_matrix(w) @ donor_fields).reshape(keep.sum(), len(maps), 2)
                            mae = np.abs(preds - obs[keep, None, :]).mean(axis=0)
                        for f, feature in enumerate(FEATURES):
                            stored = history[(roi, side, policy, stratum, feature)]
                            assert (
                                int(stored["common"]) == keep.sum()
                                and int(stored["eligible"]) == eligible.sum()
                            )
                            row: dict[str, Any] = dict(
                                key,
                                arm=arm,
                                feature=feature,
                                actual_start=actual_start,
                                common=int(keep.sum()),
                                eligible=int(eligible.sum()),
                                arm_covered=int((eligible & (plan.sum(axis=1) > 1e-12)).sum()),
                            )
                            if keep.any():
                                y = obs[keep, f]
                                real = mae[0, f]
                                relocation, local = mae[:24, f], mae[24:, f]
                                row.update(
                                    actual_mae=real,
                                    block_mean=relocation.mean(),
                                    block_min=relocation.min(),
                                    block_max=relocation.max(),
                                    within_mean=local.mean(),
                                    within_q025=np.quantile(local, 0.025),
                                    within_q975=np.quantile(local, 0.975),
                                    within_mcse=local.std(ddof=1) / np.sqrt(len(local)),
                                    block_gain=relocation.mean() - real,
                                    within_gain=local.mean() - real,
                                )
                                for label, v in (
                                    ("donor", donor[:, f]),
                                    ("query_panel", obs[:, f]),
                                    ("oracle", y),
                                ):
                                    row[label + "_mae"] = np.abs(y - np.median(v)).mean()
                                assert abs(real - float(stored[arm + "_mae"])) <= 1e-10
                                assert (
                                    abs(row["donor_mae"] - float(stored["donor_median_mae"]))
                                    <= 1e-10
                                )
                                assert (
                                    row["oracle_mae"]
                                    <= min(row["query_panel_mae"], row["donor_mae"]) + 1e-10
                                )
                            scores.append(row)
    for name, rows in (
        ("scores", scores),
        ("distributions", profiles),
        ("block_membership", blocks_out),
        ("measurement_checks", qc),
    ):
        write_rows(output / (name + ".csv"), rows)
    units = []
    for roi, side, feature in itertools.product(range(4), (1, 2), FEATURES):
        group = [
            r
            for r in scores
            if (r["roi"], r["query_section"], r["feature"]) == (roi, side, feature)
            and r["arm"] == "nominal"
            and r["stratum"] == "exposed"
            and r["start"] != "selected"
            and "actual_mae" in r
        ]
        summary: dict[str, Any] = dict(
            roi=roi, query_section=side, feature=feature, scorable_starts=len(group)
        )
        for measure in ("actual_mae", "block_gain", "within_gain", "donor_mae", "oracle_mae"):
            summary[measure] = np.mean([r[measure] for r in group]) if group else None
        units.append(summary)
    write_rows(output / "paired_units.csv", units)
    receipt = dict(
        input_sha256=used,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        biological_specimens=1,
        scored_rows=len(scores),
        nonempty=sum("actual_mae" in r for r in scores),
    )
    write_json(output / "receipt.json", receipt)
    record_inputs(
        output,
        used,
        {
            "analysis": "fixed spatial donor reassignments",
            "blocks": 4,
            "endpoints_per_block": 48,
            "whole_block_permutations": 24,
            "within_block_permutations": 511,
            "seed_rule": "180100 + 10*roi + donor_section",
            "biological_specimens": 1,
            "scoring_mass_cutoff": 1e-12,
            "statistics": "descriptive, not anatomical significance tests",
        },
    )


def group_id(row: dict[str, str]) -> GroupID:
    """Return the original ROI, query direction, start and feature identifiers."""
    roi, section, start, feature = (row[key] for key in GROUP)
    return roi, section, start, feature


def category(observed: Fraction, baseline: Fraction, predicted: Fraction) -> tuple[str, Fraction]:
    """Classify a movement by recipient-centered loss, using the exact decimal values."""
    z, d = observed - baseline, predicted - baseline
    penalty = abs(z - d) - abs(z)
    if penalty == 0:
        return "tie", penalty
    if not z:
        assert penalty == abs(d)
        return "query_at_median", penalty
    if z * d < 0:
        assert penalty == abs(d)
        return "wrong_direction", penalty
    if penalty < 0:
        return "helpful_move", penalty
    assert z * d > 0 and abs(d) > 2 * abs(z)
    assert penalty == abs(d) - 2 * abs(z)
    return "harmful_overshoot", penalty


def run_median_errors(resources: Path, output: Path) -> None:
    """Match the historical scoring groups and aggregate their exact excess losses."""
    data, checked = load_feature_inputs(resources)
    endpoint_values, group_values = feature_rows(data)
    endpoint_rows = [{key: str(value) for key, value in row.items()} for row in endpoint_values]
    historical = {
        group_id({key: str(value) for key, value in row.items()}): {
            key: str(value) for key, value in row.items()
        }
        for row in group_values
        if row["stratum"] == "exposed"
    }
    if len(historical) != 64:
        raise ValueError(
            "Expected all four regions, two directions, four policies and two features."
        )
    native = {}
    for roi in range(4):
        for side in (1, 2):
            prefix = f"r{roi}_s{side}"
            donor = data[f"r{roi}_s{3-side}_features"]
            measured = data[f"{prefix}_features"]
            ids = data[f"{prefix}_ids"]
            exposures = data[f"{prefix}_exposed"]
            assert len(set(ids)) == len(ids) == len(donor) == len(measured) == 192
            for index, feature in enumerate(FEATURES):
                native[str(roi), str(side), feature] = (
                    float(np.median(donor[:, index])),
                    dict(zip(map(str, ids), zip(measured[:, index], exposures, strict=True))),
                )

    counts: dict[GroupID, Counter[str]] = {key: Counter() for key in historical}
    penalties = {key: dict.fromkeys(KINDS, Fraction()) for key in historical}
    donor_sum: dict[GroupID, Fraction] = {key: Fraction() for key in historical}
    nominal_sum: dict[GroupID, Fraction] = {key: Fraction() for key in historical}
    eligible: Counter[GroupID] = Counter()
    recipient_values: dict[GroupID, list[float]] = {key: [] for key in historical}
    all_cells: dict[GroupID, set[str]] = {key: set() for key in historical}
    for row in endpoint_rows:
        key = group_id(row)
        region, direction, _, feature = key
        donor_median, by_cell = native[region, direction, feature]
        cell = row["cell_id"]
        assert cell not in all_cells[key]
        all_cells[key].add(cell)
        measured, exposed = by_cell[cell]
        assert bool(exposed) == (row["exposed"] == "1")
        assert float(measured) == float(row["observed"])
        assert donor_median == float(row["donor_median_pred"])
        common = all(float(row[f"{arm}_mass"]) > 1e-12 for arm in ARMS)
        assert common == (row["common"] == "1")
        if not exposed:
            continue
        eligible[key] += 1
        if not common:
            continue
        observed, baseline, prediction = (
            Fraction(row[name]) for name in ("observed", "donor_median_pred", "nominal_pred")
        )
        recipient_values[key].append(float(observed))
        kind, amount = category(observed, baseline, prediction)
        counts[key][kind] += 1
        penalties[key][kind] += amount
        donor_sum[key] += abs(observed - baseline)
        nominal_sum[key] += abs(observed - prediction)

    groups: list[dict[str, Any]] = []
    exact: dict[GroupID, dict[str, Fraction]] = {}
    for key, design in historical.items():
        assert len(all_cells[key]) == 192
        n = sum(counts[key].values())
        assert n == int(design["common"]) and eligible[key] == int(design["eligible"])
        group_row: dict[str, Any] = dict(zip(GROUP, key, strict=True))
        group_row.update(exposed=eligible[key], common=n)
        for kind in KINDS:
            group_row[f"n_{kind}"] = counts[key][kind]
            group_row[f"mae_contribution_{kind}"] = float(penalties[key][kind] / n) if n else None
        group_row["nominal_minus_donor_mae"] = None
        if n:
            total = nominal_sum[key] - donor_sum[key]
            assert total == sum(penalties[key].values())
            for name, value in (
                ("donor_median_mae", donor_sum[key]),
                ("nominal_mae", nominal_sum[key]),
            ):
                assert abs(value / n - Fraction(design[name])) <= TOL
            group_row["nominal_minus_donor_mae"] = float(total / n)
            exact[key] = {kind: Fraction(penalties[key][kind], n) for kind in KINDS}
            exact[key]["total"] = total / n
        groups.append(group_row)

    summary: dict[str, Any] = {}
    for feature in FEATURES:
        summary[feature] = {}
        for policy in ("same_start", "selected"):
            ids = [
                key
                for key in historical
                if key[3] == feature and (key[2] == "selected") == (policy == "selected")
            ]
            scorable = [key for key in ids if key in exact]
            n_rec = [sum(counts[key].values()) for key in scorable]
            summary[feature][policy] = {
                "comparisons": len(ids),
                "scorable": len(scorable),
                "excluded": [list(key[:3]) for key in ids if key not in exact],
                "donor_median_wins": sum(exact[key]["total"] > 0 for key in scorable),
                "equal_group_mean_error_components": {
                    kind: float(mean(exact[key][kind] for key in scorable))
                    for kind in (*KINDS, "total")
                },
                "equal_group_mean_recipient_fractions": {
                    kind: float(
                        mean(
                            Fraction(counts[key][kind], n)
                            for key, n in zip(scorable, n_rec, strict=True)
                        )
                    )
                    for kind in KINDS
                },
                "median_excess_MAE": float(median(exact[key]["total"] for key in scorable)),
            }
    write_rows(output / "groups.csv", groups, newline="\n")
    record = {
        "input_hashes": checked,
        "endpoints_checked": sum(map(len, all_cells.values())),
        "results": summary,
    }
    write_json(output / "summary.json", record)
    constants: list[dict[str, Any]] = []
    for key in historical:
        region_code, section_code, policy_code, feature_code = key
        values = np.asarray(recipient_values[key], dtype=np.float64)
        column = FEATURES.index(feature_code)
        panel = data[f"r{region_code}_s{section_code}_features"][:, column]
        donor_median = native[region_code, section_code, feature_code][0]
        constant_row: dict[str, Any] = dict(zip(GROUP, key, strict=True), common=len(values))
        if len(values):
            for label, constant in (
                ("donor", donor_median),
                ("query_panel", float(np.median(panel))),
                ("retrospective_optimal", float(np.median(values))),
            ):
                constant_row[label + "_median"] = constant
                constant_row[label + "_mae"] = float(np.abs(values - constant).mean())
        constants.append(constant_row)
    write_rows(output / "constant_comparators.csv", constants)
    record_inputs(
        output,
        checked,
        {
            "analysis": "exact decimal donor-median error accounting",
            "mass_cutoff": 1e-12,
            "group_weighting": "equal nonempty ROI-direction-start groups",
            "retrospective_optimal_constant": (
                "median of the scored common exposed recipients; descriptive posthoc comparator"
            ),
        },
    )


def _predict(plan: Array, target: Array) -> tuple[Array, Array]:
    """Return barycenters in the unchanged native target frame, preserving abstentions."""
    validate_plan(plan)
    mass = plan.sum(axis=1)
    if abs(mass.sum() - 0.75) > 1e-8 or np.min(plan) < -1e-10:
        raise ValueError("Invalid fixed-mass plan")
    if max(mass.max(), plan.sum(axis=0).max()) > 1 / 192 + 1e-8:
        raise ValueError("Capacity exceeded")
    pred = np.full((len(mass), 2), np.nan)
    use = mass > 1e-12
    pred[use] = (plan[use] @ target) / mass[use, None]
    for row in np.flatnonzero(use):
        direct = np.average(target, axis=0, weights=plan[row])
        np.testing.assert_allclose(pred[row], direct, atol=1e-9, rtol=1e-13)
    return mass, pred


def run_displacement(resources: Path, output: Path) -> None:
    """Score every archived ROI, direction and start, retaining undefined quantities."""
    src = member(resources, GEOMETRY)
    inputs = ["roi_sealed_plans.npz", "roi_fit_diagnostics.json"]
    inputs += [f"rep{s}_roi_{roi}_paths.npz" for roi in range(4) for s in (1, 2)]
    checked = bound_files(resources, GEOMETRY, inputs)
    diag = read_json(src / "roi_fit_diagnostics.json")
    details: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    with np.load(src / inputs[0], allow_pickle=False) as plans:
        for roi in range(4):
            chosen = diag["results"][str(roi)]["chosen_start"]
            settings = [("matched", i, i) for i in range(3)]
            settings.append(("selected", chosen["ambient"], chosen["nominal"]))
            for side in (1, 2):
                with np.load(src / f"rep{side}_roi_{roi}_paths.npz") as paths:
                    xy = plans[f"r{roi}_rep{side}_xy_um"]
                    np.testing.assert_array_equal(xy, paths["native_xys_um"])
                    ids = paths["native_cell_ids"].astype(str)
                    full = paths["ambient_um"]
                    restricted = paths["nominal_um"]
                assert len(set(ids)) == 192 and np.isfinite([full, restricted]).all()
                scale = np.median(full[np.triu_indices(len(full), 1)])
                tol = scale * diag["config"]["path_change_tolerance"]
                longer = restricted - full > tol
                assert np.array_equal(longer, longer.T) and not longer.diagonal().any()
                exposed = longer.any(axis=1)
                target = plans[f"r{roi}_rep{3-side}_xy_um"]
                for selection, a, b in settings:
                    pa, pb = plans[f"r{roi}_ambient"][a], plans[f"r{roi}_nominal"][b]
                    ma, xa = _predict(pa if side == 1 else pa.T, target)
                    mb, xb = _predict(pb if side == 1 else pb.T, target)
                    ua, ub = ma > 1e-12, mb > 1e-12
                    distance = np.linalg.norm(xa - xb, axis=1)
                    assert np.array_equal(np.isfinite(distance), ua & ub)
                    key = dict(
                        roi=roi,
                        source_side=side,
                        selection=selection,
                        ambient_start=a,
                        nominal_start=b,
                    )
                    for i, cell in enumerate(ids):
                        details.append(
                            dict(
                                **key,
                                endpoint_index=i,
                                native_id=cell,
                                exposed=int(exposed[i]),
                                ambient_mass=ma[i],
                                nominal_mass=mb[i],
                                ambient_x=xa[i, 0],
                                ambient_y=xa[i, 1],
                                nominal_x=xb[i, 0],
                                nominal_y=xb[i, 1],
                                displacement_um=distance[i],
                            )
                        )
                    for label, mask in (("exposed", exposed), ("unexposed", ~exposed)):
                        values = distance[mask & ua & ub]
                        groups.append(
                            dict(
                                **key,
                                stratum=label,
                                eligible=int(mask.sum()),
                                common=len(values),
                                ambient_only=int(sum(mask & ua & ~ub)),
                                nominal_only=int(sum(mask & ub & ~ua)),
                                neither=int(sum(mask & ~ua & ~ub)),
                                median_um=np.median(values) if len(values) else None,
                                maximum_um=values.max() if len(values) else None,
                            )
                        )
    assert len(details) == 6144 and len(groups) == 64
    write_rows(output / "paired_predictions.csv", details)
    write_rows(output / "displacement_summary.csv", groups)
    record_inputs(
        output,
        checked,
        {
            "analysis": "native-frame ambient/nominal prediction displacement",
            "matched_starts": [0, 1, 2],
            "selected_starts": "each arm original own-objective selection",
            "mass_cutoff": 1e-12,
            "cohort": "common covered exposed and unexposed, per start",
            "units": "micrometers",
        },
    )


def farthest_points(xy: Array, count: int) -> Rows:
    """Return an ordered farthest-point traversal, with input order breaking ties."""
    if not 0 < count <= len(xy):
        raise ValueError("The fixed quota must fit the eligible spatial component.")
    chosen = np.empty(count, dtype=np.int64)
    nearest = np.full(len(xy), np.inf)
    current = 0
    for j in range(count):
        chosen[j] = current
        delta = xy - xy[current]
        nearest = np.minimum(nearest, (delta * delta).sum(axis=1))
        current = int(np.argmax(nearest))
    return chosen


def separated_walk(xy: Array, radius: float) -> Rows:
    """Pick the first point outside previously occupied disks, in the supplied order."""
    tree = cKDTree(xy)
    retired = np.zeros(len(xy), dtype=np.bool_)
    selected = []
    for i, point in enumerate(xy):
        if not retired[i]:
            selected.append(i)
            retired[tree.query_ball_point(point, radius)] = True
    if not retired.all():
        raise ValueError("The disk walk failed to visit an eligible cell.")
    return np.asarray(selected, dtype=np.int64)


def coverage(query: Array, representatives: Array) -> tuple[int, float]:
    """Return the number within the original radius and the maximum nearest distance."""
    nearest, _ = cKDTree(representatives).query(query)
    return int(np.count_nonzero(nearest <= RADIUS)), float(nearest.max())


def largest_component(graph: csr_matrix, inward: Rows, ids: Rows) -> Rows:
    """Find the same largest inward component as the original panel preparation."""
    _, groups = connected_components(graph[inward][:, inward], directed=False)
    sizes = np.bincount(groups)
    eligible = np.flatnonzero(sizes[groups] == sizes.max())
    lead = eligible[np.argmin(ids[inward[eligible]])]
    rows = inward[groups == groups[lead]]
    return rows[np.argsort(ids[rows], kind="stable")]


def geometry_side(
    output: Path,
    side: str,
    task: str,
    ring: Array,
    xy: Array,
    ids: Rows,
    graph: csr_matrix,
    inset_rule: Any,
    expected: dict[str, Any],
    panel: Path,
    boundary_inset: float,
) -> dict[str, Any]:
    """Validate the original panel, compare spatial coverage, and save witnesses."""
    nominal = inside_ring(xy, ring)
    inward = np.flatnonzero(nominal & (inset_rule(xy, ring) >= boundary_inset))
    component = largest_component(graph, inward, ids)
    observed = int(nominal.sum()), len(inward), len(component)
    frozen = tuple(
        expected[key] for key in ("nominal_cells", "inward_cells", "inward_largest_component")
    )
    if observed != frozen:
        raise ValueError(f"Native domain or component differs: {side} {task}")
    with np.load(panel, allow_pickle=False) as data:
        panel_ids = data["cell_ids" if task == "common_box" else "native_cell_ids"]
        panel_xy = data["xy_um" if task == "common_box" else "native_xys_um"]
    indexes = np.searchsorted(ids[component], panel_ids)
    if (
        len(panel_ids) != QUOTA
        or len(np.unique(panel_ids)) != QUOTA
        or np.any(indexes >= len(component))
        or not np.array_equal(ids[component[indexes]], panel_ids)
        or not np.array_equal(xy[component[indexes]], panel_xy)
    ):
        raise ValueError("Frozen panel members or native coordinates are inconsistent.")
    pool = xy[component]
    spread = farthest_points(pool, QUOTA)
    lower = separated_walk(pool, np.nextafter(2 * RADIUS, np.inf))
    upper = separated_walk(pool, np.nextafter(RADIUS, 0.0))
    lower_distances, _ = cKDTree(pool[lower]).query(pool[lower], k=2)
    min_gap = float(lower_distances[:, 1].min())
    upper_covered, upper_radius = coverage(pool, pool[upper])
    if min_gap <= 2 * RADIUS or upper_covered != len(pool) or len(lower) > len(upper):
        raise ValueError("A full-cover witness failed direct distance verification.")
    payload = output / f"{side.lower()}_{task}_ids.npz"
    np.savez_compressed(
        payload,
        component_cell_ids=ids[component],
        fixed_cell_ids=panel_ids,
        spread_cell_ids=ids[component[spread]],
        packing_cell_ids=ids[component[lower]],
        covering_cell_ids=ids[component[upper]],
    )
    baseline_all, _ = coverage(xy[inward], panel_xy)
    spread_all, _ = coverage(xy[inward], pool[spread])
    baseline_component, baseline_radius = coverage(pool, panel_xy)
    spread_component, spread_radius = coverage(pool, pool[spread])
    return dict(
        section=side,
        domain=task,
        all_inward=len(inward),
        component=len(component),
        baseline_all=baseline_all,
        spread_all=spread_all,
        baseline_component=baseline_component,
        spread_component=spread_component,
        baseline_component_max_distance_um=baseline_radius,
        spread_component_max_distance_um=spread_radius,
        full_cover_size_lower=len(lower),
        full_cover_size_upper=len(upper),
        packing_min_separation_um=min_gap,
        covering_max_distance_um=upper_radius,
    )


def run_sampling(resources: Path, output: Path) -> None:
    """Compare the ten fixed pools with no reference or transport files in the inputs."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    intake = member(resources, INTAKE)
    prior = member(resources, PRIOR)
    control = member(resources, GEOMETRY)
    hashes = bound_files(
        resources,
        INTAKE,
        [
            "geometry_input/domain.json",
            "geometry_input/Rep1_native.npz",
            "geometry_input/Rep2_native.npz",
            "original/sandbox.zarr.zip",
        ],
    )
    hashes.update(
        bound_files(
            resources,
            PRIOR,
            [
                "effective_config.json",
                "geometry_results.json",
                "Rep1_distances.npz",
                "Rep2_distances.npz",
            ],
        )
    )
    hashes.update(
        bound_files(
            resources,
            GEOMETRY,
            [
                "roi_exposure.json",
                *(f"{side.lower()}_roi_{roi}_paths.npz" for side in SIDES for roi in range(4)),
            ],
        )
    )
    config = read_json(prior / "effective_config.json")
    if config["endpoints_per_side"] != QUOTA:
        raise ValueError("The baseline panel quota has changed.")
    domains = read_json(intake / "geometry_input/domain.json")
    original = read_json(prior / "geometry_results.json")["sections"]
    small = {
        (r["sample"], r["archive_roi_index"]): r
        for r in read_json(control / "roi_exposure.json")["domains"]
    }
    ref = domains["rep2_to_rep1_domain_anchor_fit"]
    inverse, shift = np.linalg.inv(np.asarray(ref["linear"])), np.asarray(ref["shift"])
    rule = distance_to_boundary
    roi_archive = intake / "original/sandbox.zarr.zip"
    rois = read_rois(roi_archive, hashes[roi_archive.relative_to(resources.resolve()).as_posix()])
    rows = []
    for side in SIDES:
        with np.load(intake / f"geometry_input/{side}_native.npz", allow_pickle=False) as native:
            xy, ids = native["xy_um"], native["cell_ids"]
        graph = knn_graph(xy, config["nn"])
        tasks = [
            (
                "common_box",
                np.asarray(domains["rings"][side]),
                original[side],
                prior / f"{side}_distances.npz",
            )
        ]
        for index, ring in rois:
            native_ring = 0.2125 * (ring if side == "Rep1" else (ring - shift) @ inverse)
            tasks.append(
                (
                    f"roi_{index}",
                    native_ring,
                    small[side, index],
                    control / f"{side.lower()}_roi_{index}_paths.npz",
                )
            )
        for task, ring, record, panel in tasks:
            outcome = geometry_side(
                output,
                side,
                task,
                ring,
                xy,
                ids,
                graph,
                rule,
                record,
                panel,
                config["path_boundary_inset_native_um"],
            )
            rows.append(outcome)
            logging.info(
                "%s %s: %s–%s cells for full coverage",
                side,
                task,
                outcome["full_cover_size_lower"],
                outcome["full_cover_size_upper"],
            )
    write_rows(output / "coverage_by_section.csv", rows)
    record_inputs(
        output,
        hashes,
        {
            "analysis": "landmark-blind fixed-budget geometric reach",
            "radius_um": RADIUS,
            "endpoint_quota": QUOTA,
            "fps_first_index": 0,
            "fps_ties": "original ID-sorted component order",
            "packing_radius": "nextafter(2*30,+inf)",
            "cover_radius": "nextafter(30,0)",
            "domains": "common area and all four original ROIs on both sections",
            "not_transport_coverage": True,
        },
    )
