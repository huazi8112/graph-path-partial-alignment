"""Join bilateral native exposure to sealed landmark scores and re-evaluate coarse errors."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root

PACKAGE = project_root()
prepare_runtime(PACKAGE)

import numpy as np  # noqa: E402
from scipy.spatial import Delaunay  # type: ignore[import-untyped]  # noqa: E402

OUT = PACKAGE / "runs/research/xenium_exposed_landmark_scoring_001"
RUNS = PACKAGE / "runs"
QA = RUNS / "quality"
GEOM = OUT.parent / "xenium_serial_path_exposure_001"
FIT = OUT.parent / "xenium_serial_external_validation_001"
NATIVE = QA / "xenium_native_landmark_exposure_001"
INTAKE = QA / "xenium_serial_input_intake_001"


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save(path: str, rows: list[dict[str, Any]]) -> None:
    with (OUT / path).open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, default=PACKAGE)
    parser.add_argument(
        "--exposure-run",
        type=Path,
        default=PACKAGE / "runs/quality/xenium_native_landmark_exposure_001",
    )
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args()
    global OUT, RUNS, QA, GEOM, FIT, NATIVE, INTAKE
    OUT = args.run_directory.resolve()
    RUNS = args.resource_root.resolve() / "runs"
    QA = RUNS / "quality"
    GEOM = RUNS / "research/xenium_serial_path_exposure_001"
    FIT = RUNS / "research/xenium_serial_external_validation_001"
    NATIVE = args.exposure_run.resolve()
    INTAKE = QA / "xenium_serial_input_intake_001"
    if not (OUT / "run_metadata.json").is_file():
        raise ValueError("Initialize a fresh public exposed-score directory first.")
    inputs = {}
    mark_file = "reference_quarantine/reference_xy_um.json"
    for folder, names in [
        (GEOM, ["Rep1_distances.npz", "Rep2_distances.npz"]),
        (FIT, ["independent_structural_scores.json", "sealed_plans.npz", "fit_diagnostics.json"]),
        (INTAKE, [mark_file]),
        (NATIVE, ["paired_coverage.csv", "domain_reference_sides.csv"]),
    ]:
        manifest = (
            dict(
                line.split(None, 1)[::-1]
                for line in (folder / "SHA256_manifest.txt").read_text().splitlines()
            )
            if folder == NATIVE
            else read(folder / "sha256_manifest.json")
        )
        for name in names:
            p = folder / name
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            assert manifest[name] == h
            inputs[folder.name + "/" + name] = h
    marks = read(INTAKE / mark_file)
    scores = read(FIT / "independent_structural_scores.json")
    fit = read(FIT / "fit_diagnostics.json")
    assert not fit["scoring_reference_opened"] and marks["pair_keys"] == [0, 1, 2]
    assert (
        scores["reference_sha256"] == hashlib.sha256((INTAKE / mark_file).read_bytes()).hexdigest()
    )
    exposure = {
        int(r["pair_key"]): r
        for r in table(NATIVE / "paired_coverage.csv")
        if r["domain"] == "common_box"
    }
    sides = {
        (r["sample"], int(r["pair_key"])): r
        for r in table(NATIVE / "domain_reference_sides.csv")
        if r["domain"] == "common_box"
    }
    out = []
    summary = []
    with np.load(FIT / "sealed_plans.npz", allow_pickle=False) as plans:
        for direction, side, other, xkey, ykey in [
            ("forward", "Rep1", "Rep2", "source_xy", "target_xy"),
            ("reverse", "Rep2", "Rep1", "target_xy", "source_xy"),
        ]:
            x, y = plans[xkey], plans[ykey]
            mesh = Delaunay(x)
            strict = scores["strict_nearest_atom"][direction]
            coarse = scores["coarse_interpolation"][direction]
            with np.load(GEOM / f"{side}_distances.npz", allow_pickle=False) as geom:
                assert np.array_equal(geom["xy_um"], x)
                for domain, dk in [("nominal", "restricted_um"), ("inset", "inward_um")]:
                    ambient = geom["ambient_um"]
                    restricted = geom[dk]
                    changed = (
                        np.isfinite(ambient)
                        & np.isfinite(restricted)
                        & (restricted > ambient + float(sides[side, 0]["tolerance_um"]))
                    )
                    for i in marks["pair_keys"]:
                        m = np.array(marks["points"][side][i])
                        target = np.array(marks["points"][other][i])
                        exposed = exposure[i][domain + "_both_sides_exposed"] == "True"
                        assert exposed == all(
                            int(sides[s, i][domain + "_exposed_anchors"]) > 0 for s in (side, other)
                        )
                        common = i in coarse["common_landmark_ids"]
                        strict_ok = i in strict["common_landmark_indices"]
                        for sample, coords, landmark in [(side, x, m), (other, y, target)]:
                            nearest = np.linalg.norm(coords - landmark, axis=1).min()
                            assert abs(nearest - float(sides[sample, i]["nearest_panel_um"])) < 1e-7
                            assert nearest > scores["strict_radius_um"]
                        assert not strict_ok and all(
                            method["rows"][i]["evaluation_status"] == "geometry_miss"
                            for method in strict["methods"].values()
                        )
                        row = dict(
                            domain=domain,
                            direction=direction,
                            landmark=i,
                            bilateral_native_exposure=exposed,
                            near_panel_query_um=float(sides[side, i]["nearest_panel_um"]),
                            near_panel_other_um=float(sides[other, i]["nearest_panel_um"]),
                            strict_common=strict_ok,
                            strict_error_um=None,
                            coarse_common=common,
                            farthest_triangle_um=None,
                            incident_exposed_vertices=None,
                        )
                        for arm in ["ambient", "nominal", "inset", "euclidean"]:
                            row[arm + "_coarse_error_um"] = None
                        row["paired_delta_um"] = None
                        if common:
                            tri = int(mesh.find_simplex(m))
                            assert tri >= 0
                            v = mesh.simplices[tri]
                            tf = mesh.transform[tri]
                            b = tf[:2] @ (m - tf[2])
                            w = np.maximum(np.r_[b, 1 - b.sum()], 0)
                            w /= w.sum()
                            row["farthest_triangle_um"] = float(
                                np.linalg.norm(x[v] - m, axis=1).max()
                            )
                            row["incident_exposed_vertices"] = int(
                                (changed[v].any(axis=1) & (w > 0)).sum()
                            )
                            for arm in coarse["methods"]:
                                plan = plans[arm][fit["chosen_start"][arm]]
                                plan = plan if direction == "forward" else plan.T
                                weights = w @ plan[v]
                                assert weights.sum() > 1e-12
                                err = float(np.linalg.norm(weights @ y / weights.sum() - target))
                                archived = coarse["methods"][arm]["rows"][i]
                                assert (
                                    archived["landmark_id"] == i
                                    and abs(err - archived["point_error_um"]) < 1e-7
                                )
                                assert (
                                    abs(
                                        archived["max_triangle_vertex_distance_um"]
                                        - row["farthest_triangle_um"]
                                    )
                                    < 1e-7
                                )
                                row[arm + "_coarse_error_um"] = err
                            row["paired_delta_um"] = (
                                row[domain + "_coarse_error_um"] - row["ambient_coarse_error_um"]
                            )
                        out.append(row)
                    rr = [
                        r
                        for r in out
                        if r["direction"] == direction
                        and r["domain"] == domain
                        and r["bilateral_native_exposure"]
                    ]
                    valid = [r for r in rr if r["coarse_common"]]
                    summary.append(
                        dict(
                            domain=domain,
                            direction=direction,
                            registered=3,
                            exposed=len(rr),
                            strict_common=sum(r["strict_common"] for r in rr),
                            strict_mean_error_um=None,
                            coarse_common=len(valid),
                            coarse_ambient_mean_um=(
                                np.mean([r["ambient_coarse_error_um"] for r in valid])
                                if valid
                                else None
                            ),
                            coarse_restricted_mean_um=(
                                np.mean([r[domain + "_coarse_error_um"] for r in valid])
                                if valid
                                else None
                            ),
                            coarse_paired_delta_um=(
                                np.mean([r["paired_delta_um"] for r in valid]) if valid else None
                            ),
                        )
                    )
    save("landmark_scores.csv", out)
    save("exposed_summary.csv", summary)
    (OUT / "input_sha256.json").write_text(json.dumps(inputs, indent=2) + "\n")

    from workflow_initialization import seal_directory

    seal_directory(OUT)


if __name__ == "__main__":
    main()
