"""Resolve saved joint landmark uncertainty with sharp edge extrema."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import zipfile
from fractions import Fraction as F
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402

from paper2_alignment.landmark_uncertainty import GridPoint, Point  # noqa: E402
from paper2_alignment.sharp_landmark_uncertainty import (  # noqa: E402
    actual_source_witness,
    target_minimum,
)
from run_merfish_landmark_uncertainty import _barycenters, _csv, _grid, _points  # noqa: E402
from run_research import ResourceMonitor  # noqa: E402

CONFIG = ROOT / "code/configs/merfish_landmark_sharp_uncertainty_v1.json"
PROTOCOL = ROOT / "docs/protocols/merfish_landmark_sharp_uncertainty.md"


def _read(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"))


def _json(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")


def _point_range(
    selected: list[Point],
    prior: list[Point],
    y: Point,
    indices: list[int],
    sites: list[GridPoint],
    center: GridPoint,
    width: int,
    den: int,
    bits: int,
    cache: dict[tuple[int, GridPoint, int], Point | None],
) -> dict[str, Any]:
    trials = sorted((*target_minimum(selected[i], prior[i], y, F(width), bits), i) for i in indices)
    lower: F | None = None
    best: tuple[F, Point, int, Point] | None = None
    for lo, hi, target, i in trials:
        if best is not None and lo >= best[0]:
            break
        key = (width, center, i)
        if key not in cache:
            cache[key] = actual_source_witness(sites, center, i, width * den)
        shift = cache[key]
        if shift is None:
            continue
        lower = lo if lower is None else min(lower, lo)
        if best is None or hi < best[0]:
            best = (hi, target, i, shift)
    if best is None or lower is None:
        raise ArithmeticError("No nearest-site winner for the closed source box.")
    hi, target, i, shift = best
    if hi - lower > F(2, 1 << bits):
        raise ArithmeticError("The isolated optimum exceeds the outward rounding envelope.")
    return {
        "lower": str(lower),
        "upper": str(hi),
        "atom": i,
        "source_delta": [str(v / den) for v in shift],
        "target_point": [str(v) for v in target],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--source-run", type=Path)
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
        if args.source_run is not None:
            previous = (ROOT / args.source_run).resolve()
            if not previous.is_relative_to(ROOT / "runs/quality"):
                raise ValueError("The bounds source must stay below selected runs/quality.")
            cfg["source"] = previous.relative_to(ROOT).as_posix()
        previous = ROOT / cfg["source"]
        source_manifest = _read(previous / "sha256_manifest.json")
        binding = _read(previous / "input_binding.json")
        for name in (
            "input_binding.json",
            "source_boxes.json",
            "per_radius_results.json",
            "effective_config.json",
        ):
            path = previous / name
            binding[path.relative_to(ROOT).as_posix()] = source_manifest[name]
        for name, expected in binding.items():
            if sha256(ROOT / name) != expected:
                raise ValueError(f"Input changed: {name}.")
        _json(output / "input_binding.json", binding)
        _json(output / "effective_config.json", cfg)
        _json(
            output / "environment.json",
            {"python": platform.python_version(), "numpy": np.__version__},
        )
        (output / "frozen_protocol.md").write_bytes(PROTOCOL.read_bytes())
        sources = [
            CONFIG,
            PROTOCOL,
            Path(__file__),
            ROOT / "code/scripts/Start-Research.ps1",
            *(
                ROOT / "code/scripts" / f"{name}.py"
                for name in (
                    "project_runtime",
                    "run_research",
                    "run_merfish_landmark_uncertainty",
                )
            ),
            *(
                ROOT / "code/src/paper2_alignment" / f"{name}.py"
                for name in (
                    "landmark_uncertainty",
                    "sharp_landmark_uncertainty",
                )
            ),
        ]
        with zipfile.ZipFile(output / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
            for path in sources:
                archive.write(path, path.relative_to(ROOT).as_posix())
        old = _read(previous / "effective_config.json")
        base = ROOT / old["run"]
        diag = F(float(_read(base / "frame_metadata.json")["target_diagonal"]))
        ref_path = ROOT / _read(base / "evaluation_bindings.json")["path"]
        refs = sorted(
            (r for r in _csv(ref_path) if r["model"] == "identity"),
            key=lambda r: int(r["annotation_index"]),
        )
        source_ref, target_ref = (
            [(F(float(r[f"{side}_x"])), F(float(r[f"{side}_y"]))) for r in refs]
            for side in ("source", "target")
        )
        with np.load(base / "inputs/common_inputs.npz", allow_pickle=False) as data:
            sites, centers, den = _grid(_points(data["source_coordinates"]), source_ref)
            target = data["target_coordinates"]
        saved = _read(previous / "source_boxes.json")
        assert den == saved["grid_denominator"]
        candidates = saved["witnesses_relative_grid"]
        prior = _barycenters(base / f"initializations/{old['track']}.npz", old["prior"], target)
        cases = [
            row
            for row in _read(previous / "per_radius_results.json")
            if row["radius"] == cfg["sanity_radius"] or F(row["mean_euclidean_paired_lower"]) <= 0
        ]
        predicted = {}
        cache: dict[tuple[int, GridPoint, int], Point | None] = {}
        rows = []
        with ResourceMonitor() as monitor:
            for case in cases:
                method, radius = case["method"], case["radius"]
                if method not in predicted:
                    predicted[method] = _barycenters(
                        base / f"cases/{old['track']}_{method}/plans.npz", "selected", target
                    )
                witnesses = [
                    _point_range(
                        predicted[method],
                        prior,
                        y,
                        list(map(int, group)),
                        sites,
                        center,
                        radius,
                        den,
                        cfg["sqrt_bits"],
                        cache,
                    )
                    for center, y, group in zip(
                        centers, target_ref, candidates[str(radius)], strict=True
                    )
                ]
                lower, upper = (
                    sum(F(v[key]) for v in witnesses) / len(witnesses) for key in ("lower", "upper")
                )
                original = F(case["mean_euclidean_paired_lower"])
                if upper < original:
                    raise ArithmeticError("A feasible witness contradicts the prior lower bound.")
                rows.append(
                    {
                        "method": method,
                        "radius": radius,
                        "prior_lower": str(original),
                        "lower": str(lower),
                        "upper": str(upper),
                        "lower_normalized": float(lower / diag),
                        "upper_normalized": float(upper / diag),
                        "outcome": (
                            "preserved" if lower > 0 else "reversed" if upper < 0 else "unresolved"
                        ),
                        "witnesses": witnesses,
                    }
                )
                logging.info("%s radius %d: %s", method, radius, rows[-1]["outcome"])
        counts = {
            key: sum(r["outcome"] == key for r in rows)
            for key in ("preserved", "reversed", "unresolved")
        }
        _json(output / "per_case_results.json", rows)
        _json(
            output / "summary.json",
            {
                "cases": len(rows),
                "outcomes": counts,
                "newly_certified_preserved": sum(
                    r["outcome"] == "preserved" and F(r["prior_lower"]) <= 0 for r in rows
                ),
                "tested_source_sites": len(cache),
            },
        )
        _json(output / "resources.json", monitor.report())
        _json(output / "status.json", {"execution": "PASS"})
    except Exception:
        logging.exception("Sharp uncertainty calculation failed.")
        _json(output / "status.json", {"execution": "FAIL"})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
