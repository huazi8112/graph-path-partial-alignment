"""Natural-tissue figure inputs reconstructed from sealed plans and numerical readouts."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

Array: TypeAlias = NDArray[Any]
ARMS = ("P/P", "S/P", "P/S", "S/S")
DIRECTIONS = ("source_to_target", "target_to_source")


def read_json(path: Path) -> Any:
    """Read scientific JSON without consulting figures or manuscript artifacts."""
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    """Preserve full-precision output and the recorded order of scientific rows."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_files(root: Path, seal: Path, paths: list[Path]) -> None:
    """Reject changed scientific inputs using their actual producer's file seal."""
    if seal.suffix == ".json":
        expected = read_json(seal)
    else:
        expected = dict(line.split("  ", 1)[::-1] for line in seal.read_text("utf-8").splitlines())
    for path in paths:
        names = [path.relative_to(root).as_posix(), path.relative_to(seal.parent).as_posix()]
        value = next((expected[name] for name in names if name in expected), None)
        if value != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("Scientific input seal differs: " + path.name)


@dataclass(frozen=True)
class Readout:
    """One observed donor/direction; technical fractions and standardized MAE contrasts."""

    donor: str
    direction: str
    region_n: int
    same_layer: tuple[float, float]
    region_coverage: tuple[float, float]
    molecular_n: int
    common_n: int
    delta_mae: tuple[float, float]


def load_dlpfc_ablation(resources: Path) -> tuple[list[Readout], dict[str, Any], list[Path]]:
    """Read own-loss-selected natural plans and recompute the four donor readouts.

    Plans are source-by-target (384,384), fixed mass0.75 with uniform capacities.
    Reference row bindings and scientific tables retain their producer seals.
    No plot cache, archived PDF, manuscript or historical review receipt is read.
    """
    regional = resources / "runs/research/dlpfc_cross_section_path_intervention_001"
    molecular = resources / "runs/research/dlpfc_path_exposed_expression_audit_001"
    graph_root = resources / "runs/quality/bioinformatics_phase1_001/sealed_graphs"
    region_table, molecular_table = (
        regional / "selected_contrasts.csv",
        molecular / "paired_scores.csv",
    )
    geometry = regional / "geometry.json"
    verify_files(resources, regional / "SHA256SUMS.txt", [region_table, geometry])
    verify_files(resources, molecular / "SHA256SUMS.txt", [molecular_table])
    labels = {(row["donor"], row["direction"]): row for row in read_csv(region_table)}
    expression = {
        (row["donor"], row["direction"], row["stratum"]): row for row in read_csv(molecular_table)
    }
    profiles = {row["case"]: row for row in read_json(geometry)}
    readouts = []
    for donor in ("Br8100", "Br5595", "Br5292"):
        for direction in DIRECTIONS:
            a, b, c = (
                labels[donor, direction],
                expression[donor, direction, "exposed"],
                expression[donor, direction, "common_exposed"],
            )
            n, total, common = int(a["eligible_exposed_count"]), int(b["n"]), int(c["n"])
            sender, receiver = (
                ("source", "target") if direction == DIRECTIONS[0] else ("target", "source")
            )
            if (
                n > profiles[donor][sender + "_exposed"]
                or total != profiles[donor][receiver + "_exposed"]
            ):
                raise ValueError("Natural readout denominators differ from geometry.")
            if donor == "Br5292":
                if any((n, total, common)):
                    raise ValueError("The no-exposure control has nonempty exposed data.")
                continue
            for row in (b, c):
                if (
                    abs(
                        float(row["ss_transport_mae"])
                        - float(row["pp_transport_mae"])
                        - float(row["delta_ss_minus_pp"])
                    )
                    > 1e-12
                ):
                    raise ValueError("The saved MAE contrast disagrees with method scores.")
            readouts.append(
                Readout(
                    donor,
                    direction,
                    n,
                    (float(a["same_pp"]), float(a["same_ss"])),
                    (float(a["coverage_pp"]), float(a["coverage_ss"])),
                    total,
                    common,
                    (float(b["delta_ss_minus_pp"]), float(c["delta_ss_minus_pp"])),
                )
            )
    binding = regional / "reference/Br5595.npz"
    verify_files(resources, regional / "reference_seal.json", [binding])
    with np.load(binding, allow_pickle=False) as raw:
        source_rows, target_rows = raw["source_rows"], raw["target_rows"]
    sources = [region_table, molecular_table, geometry, binding]
    xy = []
    for sample, rows in zip(("151669", "151670"), (source_rows, target_rows)):
        path = graph_root / (sample + ".npz")
        with np.load(path, allow_pickle=False) as graph:
            xy.append(graph["xy"][rows].copy())
        sources.append(path)
    region_rows = read_csv(regional / "regional_scores.csv")
    plans, records = {}, {}
    for arm in ARMS:
        folder = regional / "predictions" / ("Br5595_" + arm.lower().replace("/", ""))
        paths = [folder / "plans.npz", folder / "status.json"]
        verify_files(resources, regional / "prediction_seal.json", paths)
        status = read_json(paths[1])
        if status["status"] != "complete":
            raise ValueError("The natural prediction producer has not completed.")
        winner = min(range(len(status["starts"])), key=lambda i: status["starts"][i]["loss"])
        with np.load(paths[0], allow_pickle=False) as raw:
            plan = raw["plans"][winner].copy()
        if (
            plan.shape != (384, 384)
            or not np.isfinite(plan).all()
            or plan.min() < -1e-8
            or abs(float(plan.sum()) - 0.75) > 1e-8
        ):
            raise ValueError("Invalid natural DLPFC selected coupling.")
        if max(plan.sum(0).max(), plan.sum(1).max()) > 1 / 384 + 1e-8:
            raise ValueError("Natural DLPFC coupling exceeds fixed endpoint capacity.")
        (record,) = [
            row
            for row in region_rows
            if row["donor"] == "Br5595"
            and row["arm"] == arm
            and row["direction"] == DIRECTIONS[0]
            and row["selected"] == "True"
        ]
        if int(record["start"]) != winner:
            raise ValueError("Displayed coupling is not its own-loss-selected start.")
        if abs(float(record["objective"]) - status["starts"][winner]["loss"]) > 1e-12:
            raise ValueError("Selected regional objective disagrees with the prediction record.")
        plans[arm], records[arm] = plan, record
        sources.extend(paths)
    return readouts, {"xy": xy[1], "source_xy": xy[0], "plans": plans, "records": records}, sources


def load_mosta(
    resources: Path, mosta_run: str = "runs/research/mosta_path_diagnostic_002"
) -> tuple[dict[str, Any], Array, list[Path]]:
    """Derive common-set agreement and macro recall directly from saved projections.

    Native label projection and donor-majority baselines retain the exact four
    axis/direction scoring masks. Every category with a nonempty common set enters
    macro recall; no region table, figure cache or display-derived values are used.
    """
    folder = (resources / mosta_run).resolve()
    if not folder.is_relative_to(resources.resolve()):
        raise ValueError("The selected MOSTA run escapes its explicit resource root.")
    diagnostic = folder / "fit_diagnostics.json"
    prediction = folder / "x_predictions.npz"
    verify_files(resources, folder / "sha256_manifest.json", [diagnostic, prediction])
    fit = read_json(diagnostic)["x"]["branches"]
    sources = [diagnostic, prediction]
    projection = folder / "x_annotation_projection.npz"
    verify_files(resources, folder / "sha256_manifest.json", [projection])
    sources.append(projection)
    with np.load(projection, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    with np.load(prediction, allow_pickle=False) as data:
        plans = {
            key: data[key + "_plans"][fit[key]["selected_start"]].copy()
            for key in ("ambient", "restricted", "euclidean")
        }
    config_path = folder / "effective_config.json"
    verify_files(resources, folder / "sha256_manifest.json", [config_path])
    sources.append(config_path)
    config = read_json(config_path)
    n, mass = config["endpoints_per_side"], config["transport_mass"]
    for name, plan in plans.items():
        starts = fit[name]["starts"]
        chosen = fit[name]["selected_start"]
        if (
            starts[chosen]["loss"]
            > min(row["loss"] for row in starts) + config["plan_objective_tie_tolerance"]
        ):
            raise ValueError("Displayed MOSTA plan was not selected by its own objective.")
        if (
            plan.shape != (n, n)
            or not np.isfinite(plan).all()
            or plan.min() < -1e-10
            or abs(float(plan.sum()) - mass) > 1e-8
            or max(plan.sum(0).max(), plan.sum(1).max()) > 1 / n + 1e-8
        ):
            raise ValueError("Displayed MOSTA coupling violates its fixed capacity/mass.")
    np.testing.assert_array_equal(plans["ambient"], plans["restricted"])
    scores, macro = [], []
    comparisons, changes = 0, 0
    tolerance = config["path_change_tolerance"]
    for axis in ("x", "y"):
        distances = folder / (axis + "_predictions.npz")
        verify_files(resources, folder / "sha256_manifest.json", [distances])
        sources.append(distances)
        with np.load(distances, allow_pickle=False) as data:
            for side in ("source", "target"):
                ambient = data["ambient_" + side + "_distance"]
                restricted = data["restricted_" + side + "_distance"]
                index = np.triu_indices(len(ambient), 1)
                comparisons += len(index[0])
                changes += int(
                    np.count_nonzero(np.abs(ambient[index] - restricted[index]) > tolerance)
                )
        path = folder / (axis + "_annotation_projection.npz")
        verify_files(resources, folder / "sha256_manifest.json", [path])
        sources.append(path)
        with np.load(path, allow_pickle=False) as data:
            for direction, donor, recipient in (
                ("forward", "source", "target"),
                ("backward", "target", "source"),
            ):
                truth, labels = data[recipient + "_reference"], data[donor + "_reference"]
                names, counts = np.unique(labels, return_counts=True)
                majority = names[np.argmax(counts)]
                mask = data[direction + "_common_mask"]
                supported = np.isin(truth, names)
                predictions = [
                    data[direction + "_" + name + "_predicted_labels"]
                    for name in ("ambient", "euclidean")
                ]
                predictions.append(np.repeat(majority, len(truth)))
                scores.append(
                    [
                        [
                            len(truth),
                            int(mask.sum()),
                            int((mask & supported).sum()),
                            int((mask & (p == truth)).sum()),
                        ]
                        for p in predictions
                    ]
                )
                present = np.unique(truth[mask])
                macro.append(
                    [
                        float(
                            np.mean(
                                [np.mean(p[mask & (truth == label)] == label) for label in present]
                            )
                        )
                        * 100
                        for p in predictions
                    ]
                )
    return (
        {
            "arrays": arrays,
            "plans": plans,
            "fit": fit,
            "scores": np.asarray(scores, dtype=np.int64),
            "path_comparisons": comparisons,
            "path_changes": changes,
        },
        np.asarray(macro),
        sources,
    )
