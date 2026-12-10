"""Score fixed regional marginals on sealed natural DLPFC plans."""

from __future__ import annotations

import csv
import json
import logging
import math
import sys
import zipfile
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402

from paper2_alignment.p07_contracts import FloatArray  # noqa: E402
from paper2_alignment.p07_prediction import require_feasible  # noqa: E402

AUDIT = ROOT / "runs/research/p08_dlpfc_second_donor_002/independent_tradeoff_audit.json"
PROTOCOL = ROOT / "docs/protocols/p08_region_ceiling_v1.md"
CLASSES = (*(f"Layer{i}" for i in range(1, 7)), "WM")
METHODS = ("expression_ot", "paste2_native_costs", "euclidean_gw", "graph_gw")
DONORS = {"Br8100": ["151673", "151674"], "Br5292": ["151509", "151510"]}
ARMS = ("full", "scaled", "partial")
TOLERANCE = 1e-12


def _read(path: Path) -> Any:
    return json.loads(path.read_text("utf-8-sig"))


def _write(path: Path, record: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, allow_nan=False, indent=2)
        stream.write("\n")


def _bound(binding: dict[str, str]) -> Path:
    path = ROOT / binding["path"]
    if sha256(path) != binding["sha256"]:
        raise ValueError("Archived evidence hash mismatch: " + binding["path"])
    return path


def _check(actual: FloatArray | float, expected: FloatArray | float) -> None:
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=TOLERANCE)


def regional_ceiling(row: FloatArray, column: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return simultaneous diagonal upper bounds and a witness class table.

    Inputs are same-order one-dimensional nonnegative class masses with equal
    total within numerical tolerance. The witness assumes all edges allowed.
    """
    if (
        row.ndim != 1
        or row.shape != column.shape
        or not row.size
        or not np.isfinite(row).all()
        or not np.isfinite(column).all()
        or np.any(row < 0)
        or np.any(column < 0)
        or abs(float(row.sum() - column.sum())) > TOLERANCE
    ):
        raise ValueError("Invalid class marginals")
    limit = np.minimum(row, column)
    left, right = row - limit, column - limit
    mass = float(left.sum())
    witness = np.diag(limit)
    if mass > TOLERANCE:
        witness += np.outer(left, right) / mass
    _check(witness.sum(1), row)
    _check(witness.sum(0), column)
    _check(witness.diagonal(), limit)
    return limit, witness


def _score(
    plan: FloatArray,
    source: np.ndarray,
    target: np.ndarray,
    a: FloatArray,
    b: FloatArray,
    mass: float,
) -> dict[str, Any]:
    require_feasible(plan, a, b, mass)
    _check(float(plan.sum()), mass)
    table = source.T @ plan @ target
    independent = np.asarray(
        [[math.fsum(plan[np.ix_(s, t)].ravel()) for t in target.T] for s in source.T]
    )
    _check(table, independent)
    rows, columns = source.T @ plan.sum(1), target.T @ plan.sum(0)
    _check(table.sum(1), rows)
    _check(table.sum(0), columns)
    cap_source, cap_target = source.T @ a, target.T @ b
    weights = (1.0 / cap_source + 1.0 / cap_target) / (2 * len(CLASSES))
    observed = table.diagonal()
    ceiling, witness = regional_ceiling(rows, columns)
    gap = ceiling - observed
    if float(gap.min()) < -TOLERANCE:
        raise ValueError("Observed same-layer mass exceeds marginal ceiling")
    _check(cap_source - observed, (cap_source - rows) + (rows - ceiling) + gap)
    _check(cap_target - observed, (cap_target - columns) + (columns - ceiling) + gap)
    return {
        "mass": mass,
        "u": float(weights @ observed),
        "u_ceiling": float(weights @ ceiling),
        "u_gap": float(weights @ gap),
        "t": float(observed.sum()),
        "t_ceiling": float(ceiling.sum()),
        "t_gap": float(gap.sum()),
        "class_table": table.tolist(),
        "ceiling_witness": witness.tolist(),
        "class": {
            label: {
                "source_capacity": float(cap_source[i]),
                "target_capacity": float(cap_target[i]),
                "source_retained": float(rows[i]),
                "target_retained": float(columns[i]),
                "source_untransported": float(cap_source[i] - rows[i]),
                "target_untransported": float(cap_target[i] - columns[i]),
                "source_excess_over_same_layer_ceiling": float(rows[i] - ceiling[i]),
                "target_excess_over_same_layer_ceiling": float(columns[i] - ceiling[i]),
                "same_layer": float(observed[i]),
                "same_layer_ceiling": float(ceiling[i]),
                "pairing_gap_mass": float(gap[i]),
                "u": float(weights[i] * observed[i]),
                "u_ceiling": float(weights[i] * ceiling[i]),
                "u_gap": float(weights[i] * gap[i]),
            }
            for i, label in enumerate(CLASSES)
        },
    }


def _change(partial: dict[str, Any], scaled: dict[str, Any]) -> dict[str, float]:
    result = {}
    for metric in ("u", "t"):
        result["delta_" + metric] = partial[metric] - scaled[metric]
        result[metric + "_retention_contribution"] = (
            partial[metric + "_ceiling"] - scaled[metric + "_ceiling"]
        )
        result[metric + "_pairing_contribution"] = (
            scaled[metric + "_gap"] - partial[metric + "_gap"]
        )
        _check(
            result["delta_" + metric],
            result[metric + "_retention_contribution"] + result[metric + "_pairing_contribution"],
        )
    return result


def _donor(record: dict[str, Any]) -> dict[str, Any]:
    with np.load(_bound(record["public"]), allow_pickle=False) as inputs:
        a, b = inputs["a"], inputs["b"]
        _check(float(inputs["m"]), 1.0)
    if any(cap.shape != (300,) or np.any(cap <= 0) for cap in (a, b)):
        raise ValueError("Invalid parent capacities")
    _check(float(a.sum()), 1.0)
    _check(float(b.sum()), 1.0)
    with np.load(_bound(record["evaluation"]), allow_pickle=False) as labels:
        source, target = [
            labels[key][:, None] == np.asarray(CLASSES)
            for key in ("source_labels", "target_labels")
        ]
    if any(
        side.shape[0] != 300 or np.any(side.sum(1) != 1) or not np.all(side.any(0))
        for side in (source, target)
    ):
        raise ValueError("Missing or misaligned reference classes")
    result = {}
    for method in METHODS:
        bindings = record["methods"][method]
        paths = [_bound(binding) for binding in bindings["plans"]]
        full, scaled, partial = [np.load(path, allow_pickle=False) for path in paths]
        _check(scaled, 0.75 * full)
        arms = {
            arm: _score(plan, source, target, a, b, mass)
            for arm, plan, mass in zip(
                ARMS, (full, scaled, partial), (1.0, 0.75, 0.75), strict=True
            )
        }
        prior = _read(_bound(bindings["evaluation"]))
        for arm, key in zip(
            ARMS,
            (
                "parent_capacity_metrics",
                "scaled_reference_capacity_metrics",
                "new_capacity_metrics",
            ),
            strict=True,
        ):
            _check(arms[arm]["u"], prior[key]["primary_U"])
            _check(arms[arm]["t"], prior[key]["correct_mass_T"])
        changes = _change(arms["partial"], arms["scaled"])
        class_changes = {}
        for layer in CLASSES:
            s, p = (arms[arm]["class"][layer] for arm in ("scaled", "partial"))
            class_changes[layer] = {
                "delta_u": p["u"] - s["u"],
                "u_retention_contribution": p["u_ceiling"] - s["u_ceiling"],
                "u_pairing_contribution": s["u_gap"] - p["u_gap"],
            }
        for key in ("delta_u", "u_retention_contribution", "u_pairing_contribution"):
            _check(math.fsum(c[key] for c in class_changes.values()), changes[key])
        result[method] = {"arms": arms, "comparison": changes, "per_class_change": class_changes}
    return result


def main() -> int:
    """Allocate once and freeze provenance before reading bound plans and labels."""
    if not PROTOCOL.is_file() or not AUDIT.is_file():
        raise FileNotFoundError(
            "This unregistered legacy P08 CLI requires its original research records. "
            "The shared scoring functions remain available to historical_real_baselines; "
            "use reproduce.py list for supported paper tasks."
        )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    output = new_artifact_directory(ROOT, "research", "p08_region_ceiling")
    logging.info("Allocated %s", output.relative_to(ROOT))
    audit_path = AUDIT.relative_to(ROOT).as_posix()
    old_hash = _read(AUDIT.with_name("closeout_manifest.json"))["files"][audit_path]
    _bound({"path": audit_path, "sha256": old_hash})
    audit = _read(AUDIT)
    snapshot = (
        Path(__file__),
        PROTOCOL,
        ROOT / "code/scripts/Start-Research.ps1",
        ROOT / "code/scripts/project_runtime.py",
        ROOT / "code/src/paper2_alignment/p07_contracts.py",
        ROOT / "code/src/paper2_alignment/p07_prediction.py",
    )
    with zipfile.ZipFile(output / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for path in snapshot:
            archive.write(path, path.relative_to(ROOT).as_posix())
    _write(
        output / "execution_freeze.json",
        {
            "sources": {path.relative_to(ROOT).as_posix(): sha256(path) for path in snapshot},
            "archived_audit": {"path": audit_path, "sha256": old_hash},
            "donors": DONORS,
            "methods": METHODS,
            "classes": CLASSES,
            "arms": ARMS,
            "tolerance": TOLERANCE,
            "numpy": np.__version__,
            "python": sys.version,
            "ot_calls": 0,
        },
    )
    results = {donor: _donor(audit["source_artifacts"][donor]) for donor in DONORS}
    _write(output / "evaluation.json", {"status": "PASS", "donors": results})
    with (output / "comparison.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        columns = tuple(results["Br8100"]["expression_ot"]["comparison"])
        writer.writerow(("donor", "method", *columns))
        for donor, methods in results.items():
            for method, item in methods.items():
                writer.writerow((donor, method, *(item["comparison"][key] for key in columns)))
    logging.info("PASS 24 tables; 8 matched-mass comparisons; zero new OT solves")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
