"""Score joint localization uncertainty on saved MERFISH full-mass plans."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import sys
import zipfile
from fractions import Fraction as F
from pathlib import Path
from typing import Any, TypeAlias

from project_runtime import prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from paper2_alignment.landmark_uncertainty import (  # noqa: E402
    GridPoint,
    Point,
    paired_lower,
    reachable_atoms,
)
from paper2_alignment.merfish_attribution_inputs import resolve_attribution  # noqa: E402
from run_research import ResourceMonitor  # noqa: E402

CONFIG = ROOT / "code/configs/merfish_landmark_uncertainty_v1.json"
PROTOCOL = ROOT / "docs/protocols/merfish_landmark_uncertainty.md"
Float: TypeAlias = NDArray[np.float64]


def _read(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"))


def _json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _points(array: Float) -> list[Point]:
    if array.ndim != 2 or array.shape[1] != 2 or not np.isfinite(array).all():
        raise ValueError("Expected finite planar coordinates.")
    return [(F(float(x)), F(float(y))) for x, y in array]


def _grid(
    sites: list[Point], references: list[Point]
) -> tuple[list[GridPoint], list[GridPoint], int]:
    den = max(value.denominator for xy in [*sites, *references] for value in xy)

    def convert(points: list[Point]) -> list[GridPoint]:
        answer = []
        for x, y in points:
            if den % x.denominator or den % y.denominator:
                raise ValueError("Coordinates do not fit the binary grid.")
            answer.append((int(x * den), int(y * den)))
        return answer

    return convert(sites), convert(references), den


def _barycenters(path: Path, field: str, target: Float) -> list[Point]:
    with np.load(path, allow_pickle=False) as arrays:
        transport = arrays[field]
    if transport.shape != (300, 300) or np.any(transport < 0) or not np.isfinite(transport).all():
        raise ValueError("Expected an archived feasible full-size plan.")
    mass = transport.sum(axis=1)
    if np.any(mass <= 1e-12):
        raise ValueError("All source rows must be covered at the full diagnostic budget.")
    return _points(np.asarray([(row / m) @ target for row, m in zip(transport, mass, strict=True)]))


def _bounds(
    a: list[Point],
    b: list[Point],
    y: list[Point],
    source_sets: list[list[int]],
    radius: int,
    bits: int,
) -> tuple[list[dict[str, Any]], tuple[F, F, F]]:
    rows = []
    sums = [F(0), F(0), F(0)]
    keys = ("independent_euclidean", "paired_euclidean", "paired_squared")
    for index, (target, ids) in enumerate(zip(y, source_sets, strict=True)):
        values = [paired_lower(a[i], b[i], target, F(radius), bits) for i in ids]
        lowest = tuple(min(value[j] for value in values) for j in range(3))
        for j, item in enumerate(lowest):
            sums[j] += item
        rows.append({"index": index, **dict(zip(keys, map(str, lowest), strict=True))})
    return rows, (sums[0] / len(y), sums[1] / len(y), sums[2] / len(y))


def _check_nominal(
    archived: list[dict[str, str]],
    plan_id: str,
    locations: list[Point],
    nominal: list[int],
) -> None:
    records = sorted(
        (row for row in archived if row["plan_id"] == plan_id),
        key=lambda row: int(row["reference_index"]),
    )
    if len(records) != len(nominal):
        raise ValueError(f"Expected a complete nominal archive for {plan_id}.")
    for row, index in zip(records, nominal, strict=True):
        if row["covered"] != "True" or int(row["source_atom_index"]) != index:
            raise ValueError(f"Nominal atom or coverage changed in {plan_id}.")
        expected = json.loads(row["prediction"])
        if not np.allclose([float(x) for x in locations[index]], expected, atol=2e-10, rtol=0):
            raise ValueError(f"Nominal barycenter changed in {plan_id}.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--verification-run", type=Path)
    parser.add_argument("--legacy-attribution", action="store_true")
    args = parser.parse_args()
    output = args.run_directory.resolve()
    if (
        not output.is_relative_to(ROOT / "runs/quality")
        or not (output / "run_metadata.json").is_file()
    ):
        raise ValueError("Initialize an unused quality run with reproduce.py init first.")
    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.FileHandler(output / "run.log", mode="x", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    try:
        cfg = _read(CONFIG)
        base = ROOT / cfg["run"]
        manifest = _read(base / "sha256_manifest.json")
        binds: dict[str, str] = {}

        def checked(name: str) -> Path:
            path = base / name
            if sha256(path) != manifest[name]:
                raise ValueError(f"Archived file identity mismatch for {name}.")
            binds[path.relative_to(ROOT).as_posix()] = manifest[name]
            return path

        attribution_path, attribution_record, attribution_binds = resolve_attribution(
            ROOT, base, args.verification_run, allow_legacy=args.legacy_attribution
        )
        binds.update(attribution_binds)
        cfg["attribution_input"] = attribution_record
        files = [
            CONFIG,
            PROTOCOL,
            Path(__file__),
            ROOT / "code/scripts/Start-Research.ps1",
            ROOT / "code/scripts/project_runtime.py",
            ROOT / "code/scripts/run_research.py",
            ROOT / "code/src/paper2_alignment/landmark_uncertainty.py",
            ROOT / "code/src/paper2_alignment/merfish_attribution_inputs.py",
        ]
        with zipfile.ZipFile(output / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(ROOT).as_posix())
        _json(output / "effective_config.json", cfg)
        _json(
            output / "environment.json",
            {"python": platform.python_version(), "numpy": np.__version__},
        )
        (output / "frozen_protocol.md").write_bytes(PROTOCOL.read_bytes())
        methods = _read(checked("effective_config.json"))["methods"]
        diag = F(float(_read(checked("frame_metadata.json"))["target_diagonal"]))
        ref_binding = _read(checked("evaluation_bindings.json"))
        ref_path = ROOT / ref_binding["path"]
        if sha256(ref_path) != ref_binding["sha256"]:
            raise ValueError("Previously used reference coordinates differ from their binding.")
        binds[ref_binding["path"]] = ref_binding["sha256"]
        refs = sorted(
            (r for r in _csv(ref_path) if r["model"] == "identity"),
            key=lambda r: int(r["annotation_index"]),
        )
        if [int(r["annotation_index"]) for r in refs] != list(range(13)):
            raise ValueError("Expected the already-used 13-reference MERFISH pair.")
        source_ref, target_ref = (
            [(F(float(r[f"{side}_x"])), F(float(r[f"{side}_y"]))) for r in refs]
            for side in ("source", "target")
        )
        with np.load(checked("inputs/common_inputs.npz"), allow_pickle=False) as data:
            source, target = data["source_coordinates"], data["target_coordinates"]
        sites, centers, den = _grid(_points(source), source_ref)
        archived = _csv(checked("per_landmark_results.csv"))
        attribution = {r["method"]: r for r in _csv(attribution_path) if r["track"] == cfg["track"]}
        prefix = cfg["track"]
        prior = _barycenters(checked(f"initializations/{prefix}.npz"), cfg["prior"], target)
        rows = []
        with ResourceMonitor() as monitor:
            access = {
                radius: [reachable_atoms(sites, root, radius * den) for root in centers]
                for radius in cfg["radii"]
            }
            access_ids = {r: [list(group) for group in a] for r, a in access.items()}
            nominal = [min(group) for group in access[0]]
            _check_nominal(archived, f"{prefix}_initial_{cfg['prior']}", prior, nominal)
            _json(
                output / "source_boxes.json",
                {
                    "grid_denominator": den,
                    "witnesses_relative_grid": {
                        r: [
                            {i: [str(a), str(b)] for i, (a, b) in group.items()} for group in groups
                        ]
                        for r, groups in access.items()
                    },
                },
            )
            for method in methods:
                plan_id = f"{prefix}_{method}"
                selected = _barycenters(checked(f"cases/{plan_id}/plans.npz"), "selected", target)
                archived_id = next(
                    r["plan_id"]
                    for r in archived
                    if r["case_id"] == plan_id and r["kind"] == "selected"
                )
                _check_nominal(archived, archived_id, selected, nominal)
                for radius in cfg["radii"]:
                    details, (control, lower, squared) = _bounds(
                        selected, prior, target_ref, access_ids[radius], radius, cfg["sqrt_bits"]
                    )
                    original = float(
                        attribution[method]["delta_covered_mean_error_target_diagonal"]
                    )
                    if radius == 0 and abs(float(lower / diag) - original) > 1e-11:
                        raise ArithmeticError(
                            "Nominal Euclidean contrast disagrees with the archive."
                        )
                    rows.append(
                        {
                            "method": method,
                            "radius": radius,
                            "mean_euclidean_paired_lower": str(lower),
                            "mean_euclidean_independent_lower": str(control),
                            "mean_squared_paired_lower": str(squared),
                            "mean_euclidean_paired_lower_target_diagonal": float(lower / diag),
                            "mean_euclidean_independent_lower_target_diagonal": float(
                                control / diag
                            ),
                            "own_objective_difference": attribution[method]["delta_own_objective"],
                            "per_landmark": details,
                        }
                    )
                logging.info("Recomputed all fixed uncertainty radii for %s", method)
        summary = {}
        for method in methods:
            selected_rows = [r for r in rows if r["method"] == method]
            summary[method] = {
                "paired_max_certified_radius": max(
                    r["radius"] for r in selected_rows if F(r["mean_euclidean_paired_lower"]) > 0
                ),
                "independent_max_certified_radius": max(
                    r["radius"]
                    for r in selected_rows
                    if F(r["mean_euclidean_independent_lower"]) > 0
                ),
            }
        _json(output / "per_radius_results.json", rows)
        _json(output / "input_binding.json", binds)
        _json(
            output / "summary.json",
            {
                "methods": summary,
                "source_atom_counts": {r: list(map(len, a)) for r, a in access.items()},
                "unique_landmarks": len(refs),
            },
        )
        _json(output / "resources.json", monitor.report())
        _json(output / "status.json", {"execution": "PASS"})
    except Exception:
        logging.exception("Landmark uncertainty check failed.")
        _json(output / "status.json", {"execution": "FAIL"})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
