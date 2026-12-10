"""Score sealed P11-1 real plans using region references and unsupervised diagnostics."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402

from paper2_alignment.local_geometry_ot import Array  # noqa: E402
from score_region_ceiling import CLASSES, _score  # noqa: E402

INPUTS = {
    "dlpfc": (
        "runs/research/p08_dlpfc_reference_001/inputs/public/prediction.npz",
        "224db81f5a7c63f457c1686b8e78bafa07e5ac3acab7af6cfd15a5ad0f8efd79",
    ),
    "mouse": (
        "runs/research/p08_natural_pair_inputs_001/public/prediction.npz",
        "ff90ec8224b4927b851cc57dcd60ac1fa8941b03eab19fff13ee3d848074c939",
    ),
}
LABELS = (
    "runs/research/p08_dlpfc_reference_001/inputs/private/evaluation.npz",
    "8dbf822cc74985a34d9caf3608c0be950db1a5e443a59b05f452394c8965b69b",
)


def _bound(record: tuple[str, str]) -> Path:
    path = ROOT / record[0]
    if sha256(path) != record[1]:
        raise ValueError(f"Input hash changed: {record[0]}")
    return path


def regional_score(
    plan: Array, source: np.ndarray, target: np.ndarray, a: Array, b: Array
) -> dict[str, Any]:
    """Use the archived regional score, with its analytic empty-plan extension.

    The historical feasibility validator excludes zero mass. At the exact zero
    plan every transported class quantity and its ceiling is zero; capacities
    remain untransported. This extension does not relax positive-plan checks.
    """
    mass = float(plan.sum())
    if mass > 0:
        return _score(plan, source, target, a, b, mass)
    if plan.shape != (len(a), len(b)) or not np.all(plan == 0):
        raise ValueError("A zero-mass regional score requires an exactly zero plan.")
    cs, ct = source.T @ a, target.T @ b
    layers = {}
    for i, label in enumerate(CLASSES):
        layers[label] = {
            "source_capacity": float(cs[i]),
            "target_capacity": float(ct[i]),
            "source_retained": 0.0,
            "target_retained": 0.0,
            "source_untransported": float(cs[i]),
            "target_untransported": float(ct[i]),
            "source_excess_over_same_layer_ceiling": 0.0,
            "target_excess_over_same_layer_ceiling": 0.0,
            "same_layer": 0.0,
            "same_layer_ceiling": 0.0,
            "pairing_gap_mass": 0.0,
            "u": 0.0,
            "u_ceiling": 0.0,
            "u_gap": 0.0,
        }
    return {
        "mass": 0.0,
        "u": 0.0,
        "u_ceiling": 0.0,
        "u_gap": 0.0,
        "t": 0.0,
        "t_ceiling": 0.0,
        "t_gap": 0.0,
        "class_table": np.zeros((len(CLASSES), len(CLASSES))).tolist(),
        "ceiling_witness": np.zeros((len(CLASSES), len(CLASSES))).tolist(),
        "class": layers,
    }


def _neighbors(points: Array) -> tuple[np.ndarray, float]:
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    members = np.argsort(distances, axis=1, kind="stable")[:, :5]
    scale = float(np.median(np.take_along_axis(distances, members, axis=1)))
    return members, scale


def directional_diagnostics(plan: Array, source: Array, target: Array) -> dict[str, Any]:
    """Describe a nonnegative coupling, using original coordinates and fixed directed 5NN.

    All coordinates are (spots, 2), plan rows/columns follow their original order.
    Diagnostics are dimensionless. Empty-plan conditional statistics return None.
    """
    if (
        plan.shape != (len(source), len(target))
        or min(len(source), len(target)) < 6
        or not np.isfinite(plan).all()
        or np.any(plan < 0)
        or not np.isfinite(source).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Require a finite nonnegative plan and at least six points per slice.")
    mass = float(plan.sum())
    row = plan.sum(axis=1)
    active = row > 1e-8
    neighbors, _ = _neighbors(source)
    _, scale = _neighbors(target)
    edges = active[:, None] & active[neighbors]
    centers = np.divide(
        plan @ target, row[:, None], out=np.zeros_like(source), where=row[:, None] > 0
    )
    normalized = np.divide(plan, row[:, None], out=np.zeros_like(plan), where=row[:, None] > 0)
    terms = np.zeros_like(normalized)
    positive = normalized > 0
    terms[positive] = -normalized[positive] * np.log(normalized[positive])
    entropy = float(row @ terms.sum(axis=1) / mass / np.log(len(target))) if mass > 0 else None
    continuity = spread = None
    if scale > 0 and np.isfinite(scale):
        if edges.any():
            lengths = np.sum((centers[:, None] - centers[neighbors]) ** 2, axis=-1)
            continuity = float(lengths[edges].mean() / scale**2)
        if mass > 0:
            squared = np.sum((target[None] - centers[:, None]) ** 2, axis=-1)
            spread = float(np.sum(plan * squared) / mass / scale**2)
    return {
        "transported_root_fraction": float(active.mean()),
        "evaluated_root_fraction": float(edges.any(axis=1).mean()),
        "evaluated_edge_fraction": float(edges.mean()),
        "target_5nn_length_median": scale,
        "barycentric_continuity": continuity,
        "weighted_spatial_spread": spread,
        "normalized_conditional_entropy": entropy,
    }


def normalized_plan_change(first: Array, second: Array) -> dict[str, float | None]:
    """Return unit-mass total variations, undefined if either actual mass is zero."""
    a, b = float(first.sum()), float(second.sum())
    result: dict[str, float | None] = {
        "first_mass": a,
        "second_mass": b,
        "joint_tv": None,
        "source_tv": None,
        "target_tv": None,
    }
    if a > 0 and b > 0:
        delta = first / a - second / b
        result.update(
            joint_tv=float(np.abs(delta).sum() / 2),
            source_tv=float(np.abs(delta.sum(axis=1)).sum() / 2),
            target_tv=float(np.abs(delta.sum(axis=0)).sum() / 2),
        )
    return result


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    """Read only saved case plans after the predictor has sealed all cases."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run = (ROOT / args.run).resolve()
    if not run.is_relative_to(ROOT) or not run.is_dir():
        raise ValueError("Run must be a directory within the selected project.")
    effective = run / "effective_case_index.json"
    index_path = effective if effective.is_file() else run / "case_index.json"
    cases = json.loads(index_path.read_text(encoding="utf-8"))
    labels_path = _bound(LABELS)
    with np.load(labels_path, allow_pickle=False) as labels:
        indicators = [
            labels[k][:, None] == np.asarray(CLASSES) for k in ("source_labels", "target_labels")
        ]
    if any(np.any(a.sum(axis=1) != 1) for a in indicators):
        raise ValueError("DLPFC reference labels incomplete.")
    rows, layers, changes = [], [], []
    detailed: list[dict[str, Any]] = []
    plans: dict[tuple[str, str], list[tuple[str, Array]]] = {}
    binding = {
        LABELS[0]: LABELS[1],
        index_path.relative_to(ROOT).as_posix(): sha256(index_path),
    }
    for case in cases:
        dataset, method, track = case["dataset"], case["method"], case["track"]
        path = (run / case["path"]).resolve()
        if not path.is_relative_to(run):
            raise ValueError("Case path escaped run directory.")
        plan = np.load(path / "plan.npy", allow_pickle=False)
        public = _bound(INPUTS[dataset])
        binding[INPUTS[dataset][0]] = INPUTS[dataset][1]
        binding[(path / "plan.npy").relative_to(ROOT).as_posix()] = sha256(path / "plan.npy")
        with np.load(public, allow_pickle=False) as arrays:
            source, target, a, b = (arrays[k] for k in ("xz", "yz", "a", "b"))
        actual = float(plan.sum())
        record: dict[str, Any] = {
            "dataset": dataset,
            "track": track,
            "method": method,
            "mass": actual,
        }
        full = dict(record)
        if dataset == "dlpfc":
            score = regional_score(plan, indicators[0], indicators[1], a, b)
            record.update(
                T=score["t"],
                U=score["u"],
                U_ceiling=score["u_ceiling"],
                U_gap=score["u_gap"],
                conditional_agreement=score["t"] / actual if actual > 0 else None,
            )
            full["regional"] = score
            for name, values in score["class"].items():
                layers.append(
                    {"dataset": dataset, "track": track, "method": method, "region": name, **values}
                )
        else:
            for name, p, x, y in (
                ("forward", plan, source, target),
                ("reverse", plan.T, target, source),
            ):
                values = directional_diagnostics(p, x, y)
                record.update({name + "_" + k: v for k, v in values.items()})
                full[name] = values
        plans.setdefault((dataset, method), []).append((track, plan))
        rows.append(record)
        detailed.append(full)
    for (dataset, method), saved in plans.items():
        for (ta, pa), (tb, pb) in itertools.combinations(saved, 2):
            changes.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "first_track": ta,
                    "second_track": tb,
                    **normalized_plan_change(pa, pb),
                }
            )
    _write_csv(run / "real_evaluation.csv", rows)
    _write_csv(run / "region_layers.csv", layers)
    _write_csv(run / "track_stability.csv", changes)
    with (run / "real_evaluation.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(
            {"cases": detailed, "evidence_hashes": binding, "point_truth_available": False},
            stream,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        stream.write("\n")
    print(json.dumps({"scored_cases": len(rows), "point_accuracy_reported": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
