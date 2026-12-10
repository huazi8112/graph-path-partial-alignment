"""Recompute literal MOSTA projection and regional mass from sealed couplings.

Published annotations are evaluation inputs. The original votes, confidence and
capacity thresholds, selected starts and literal region names remain unchanged.
The same-marginal independent comparator is descriptive and does not fit a model.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from paper2_alignment.supplement_readouts import (
    bound_files,
    member,
    read_json,
    record_inputs,
    write_rows,
)

Array: TypeAlias = NDArray[np.float64]
BRANCHES = ("ambient", "restricted", "euclidean")


def validate_plan(plan: Array, n: int, mass: float) -> None:
    """Require the frozen finite square coupling, total mass and original capacities."""
    if plan.shape != (n, n) or not np.isfinite(plan).all():
        raise ValueError("MOSTA plan shape or finiteness differs from the fixed endpoints.")
    if abs(float(plan.sum()) - mass) > 1e-8 or plan.min() < -1e-10:
        raise ValueError("MOSTA plan mass or nonnegativity differs.")
    if max(plan.sum(0).max(), plan.sum(1).max()) > 1 / n + 1e-8:
        raise ValueError("MOSTA endpoint capacities were exceeded.")


def project_labels(
    plan: Array, donor: NDArray[np.str_], config: dict[str, Any]
) -> dict[str, NDArray[Any]]:
    """Project literal annotations through a plan with donor rows and recipient columns."""
    names = np.unique(donor)
    votes = plan.T @ (donor[:, None] == names[None, :])
    mass = plan.sum(axis=0)
    winner = votes.argmax(axis=1)
    top = votes[np.arange(len(mass)), winner]
    confidence = np.divide(top, mass, out=np.zeros_like(top), where=mass > 0)
    coverage = mass * plan.shape[1]
    accepted = (coverage >= config["recipient_capacity_threshold"]) & (
        confidence >= config["label_vote_threshold"]
    )
    return {
        "predicted_labels": names[winner],
        "probability": confidence,
        "coverage": coverage,
        "accepted": accepted,
        "top_label_tied": (votes == top[:, None]).sum(axis=1) > 1,
    }


def projection_tables(
    folder: Path, output: Path, config: dict[str, Any], fits: dict[str, Any]
) -> None:
    """Reconstruct all starts, common sets, majority baselines and literal regional counts."""
    summaries: list[dict[str, Any]] = []
    tissues: list[dict[str, Any]] = []
    for axis in config["axes"]:
        with (
            np.load(folder / f"{axis}_predictions.npz", allow_pickle=False) as archived,
            np.load(folder / f"{axis}_annotation_projection.npz", allow_pickle=False) as labels,
        ):
            assert np.array_equal(archived["ambient_plans"], archived["restricted_plans"])
            for direction in ("forward", "backward"):
                donor, truth = labels["source_reference"], labels["target_reference"]
                if direction == "backward":
                    donor, truth = truth, donor
                names, counts = np.unique(donor, return_counts=True)
                mode = names[counts.argmax()]
                available = np.isin(truth, names)
                projected = {}
                for start in ("0", "1", "2", "selected"):
                    methods = {}
                    for branch in BRANCHES:
                        index = (
                            fits[axis]["branches"][branch]["selected_start"]
                            if start == "selected"
                            else int(start)
                        )
                        plan = archived[f"{branch}_plans"][index]
                        vote = project_labels(
                            plan if direction == "forward" else plan.T, donor, config
                        )
                        methods[branch] = (vote["predicted_labels"], vote["accepted"])
                        if start == "selected":
                            for field in ("predicted_labels", "accepted"):
                                assert np.array_equal(
                                    vote[field], labels[f"{direction}_{branch}_{field}"]
                                )
                    mask = np.logical_and.reduce([entry[1] for entry in methods.values()])
                    methods["donor_majority"] = (
                        np.full_like(truth, mode, dtype=names.dtype),
                        np.ones(len(truth), bool),
                    )
                    projected[start] = (methods, mask)
                fixed = np.logical_and.reduce([projected[str(i)][1] for i in range(3)])
                for start, (methods, mask) in projected.items():
                    for scope, cohort in (("common", mask), ("all_starts", fixed)):
                        for method, (pred, accepted) in methods.items():
                            correct = pred == truth
                            groups = np.unique(truth[cohort])
                            macro = (
                                float(
                                    np.mean([correct[cohort & (truth == g)].mean() for g in groups])
                                )
                                if len(groups)
                                else ""
                            )
                            summaries.append(
                                dict(
                                    axis=axis,
                                    direction=direction,
                                    start=start,
                                    scope=scope,
                                    method=method,
                                    recipient_n=len(truth),
                                    covered=int(cohort.sum()),
                                    correct=int(correct[cohort].sum()),
                                    agreement=float(correct[cohort].mean()) if cohort.any() else "",
                                    macro_recall=macro,
                                    scored_labels=len(groups),
                                    donor_mode=mode,
                                    unavailable_full=int((~available).sum()),
                                    possible_common=int(available[cohort].sum()),
                                )
                            )
                            if start != "selected" or scope != "common":
                                continue
                            for g in np.unique(truth):
                                subset = truth == g
                                tissues.append(
                                    dict(
                                        axis=axis,
                                        direction=direction,
                                        method=method,
                                        recipient_label=g,
                                        donor_n=int((donor == g).sum()),
                                        recipient_n=int(subset.sum()),
                                        method_abstained=int((subset & ~accepted).sum()),
                                        common=int((cohort & subset).sum()),
                                        correct=int((cohort & subset & correct).sum()),
                                    )
                                )
    write_rows(output / "region_scores.csv", tissues)
    write_rows(output / "start_scores.csv", summaries)


def mass_tables(folder: Path, output: Path, fits: dict[str, Any]) -> None:
    """Retain complete region mass, observed-marginal baseline and capacity denominators."""
    summary, regions = [], []
    for axis in "xy":
        with (
            np.load(folder / f"{axis}_predictions.npz", allow_pickle=False) as pred,
            np.load(folder / f"{axis}_annotation_projection.npz", allow_pickle=False) as annot,
        ):
            x: NDArray[np.str_] = annot["source_reference"]
            y: NDArray[np.str_] = annot["target_reference"]
            labels = np.union1d(x, y)
            left = np.asarray(np.searchsorted(labels, x), dtype=np.int64)
            right = np.asarray(np.searchsorted(labels, y), dtype=np.int64)
            cap_x = np.bincount(left, minlength=len(labels)) / len(x)
            cap_y = np.bincount(right, minlength=len(labels)) / len(y)
            assert np.array_equal(pred["ambient_plans"], pred["restricted_plans"])
            for arm in ("ambient", "restricted", "euclidean"):
                for start, plan in enumerate(pred[arm + "_plans"]):
                    meta = dict(
                        window=axis,
                        geometry=arm,
                        start=start,
                        objective_selected=start == fits[axis]["branches"][arm]["selected_start"],
                    )
                    mass = plan.sum()
                    assert abs(mass - 0.75) < 1e-8 and plan.min() >= -1e-10
                    matrix = np.zeros((len(labels), len(labels)))
                    np.add.at(matrix, (left[:, None], right[None, :]), plan)
                    r, c, h = matrix.sum(axis=1), matrix.sum(axis=0), matrix.diagonal()
                    assert np.all(r <= cap_x + 1e-8) and np.all(c <= cap_y + 1e-8)
                    concordance = h.sum() / mass
                    assert abs(concordance - plan[x[:, None] == y[None, :]].sum() / mass) < 1e-10
                    assert np.allclose(
                        r,
                        np.bincount(left, weights=plan.sum(axis=1), minlength=len(labels)),
                        atol=1e-10,
                        rtol=0,
                    )
                    assert np.allclose(
                        c,
                        np.bincount(right, weights=plan.sum(axis=0), minlength=len(labels)),
                        atol=1e-10,
                        rtol=0,
                    )
                    summary.append(
                        dict(
                            **meta,
                            mass=mass,
                            same_region=concordance,
                            independent_at_observed_margins=(r @ c) / mass**2,
                            maximum_at_observed_margins=np.minimum(r, c).sum() / mass,
                        )
                    )
                    for i, label in enumerate(labels):
                        for side, cap, used in (
                            ("source", cap_x[i], r[i]),
                            ("target", cap_y[i], c[i]),
                        ):
                            regions.append(
                                dict(
                                    **meta,
                                    side=side,
                                    region=label,
                                    capacity=cap,
                                    transported=used,
                                    same_region_mass=h[i],
                                    retention=used / cap if cap else None,
                                    same_region_per_capacity=h[i] / cap if cap else None,
                                )
                            )
    write_rows(output / "plan_summary.csv", summary)
    write_rows(output / "region_coverage.csv", regions)


def run_regions(resources: Path, output: Path, mosta_run: str) -> None:
    """Score every saved start; verify identities, feasibility and selected projection bindings."""
    names = ["effective_config.json", "fit_diagnostics.json"] + [
        f"{axis}_{suffix}.npz"
        for axis in "xy"
        for suffix in ("predictions", "annotation_projection")
    ]
    checked = bound_files(resources, mosta_run, names)
    folder = member(resources, mosta_run)
    config = read_json(folder / "effective_config.json")
    fits = read_json(folder / "fit_diagnostics.json")
    n, mass = config["endpoints_per_side"], config["transport_mass"]
    for axis in config["axes"]:
        with np.load(folder / f"{axis}_predictions.npz", allow_pickle=False) as predictions:
            with np.load(
                folder / f"{axis}_annotation_projection.npz", allow_pickle=False
            ) as labels:
                if len(labels["source_reference"]) != n or len(labels["target_reference"]) != n:
                    raise ValueError("MOSTA annotation order has the wrong number of endpoints.")
            for branch in BRANCHES:
                plans = predictions[branch + "_plans"]
                selected = fits[axis]["branches"][branch]["selected_start"]
                if plans.shape != (3, n, n) or selected not in (0, 1, 2):
                    raise ValueError("The original three-start ensemble is required.")
                for plan in plans:
                    validate_plan(plan, n, mass)
    projection_tables(folder, output, config, fits)
    mass_tables(folder, output, fits)
    record_inputs(
        output,
        checked,
        {
            "analysis": "all frozen MOSTA projection and regional-mass readouts",
            "windows": config["axes"],
            "starts": [0, 1, 2, "selected"],
            "mass": mass,
            "capacity_per_endpoint": 1 / n,
            "recipient_capacity_threshold": config["recipient_capacity_threshold"],
            "label_vote_threshold": config["label_vote_threshold"],
            "same_region": "trace(region mass matrix) / transported mass",
            "independent_at_observed_margins": "dot(region row mass, region column mass) / mass**2",
            "maximum_at_observed_margins": "sum(min(region row mass, region column mass)) / mass",
            "evaluation_labels_only": True,
        },
    )
