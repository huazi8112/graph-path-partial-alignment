"""Trace strict landmark coverage and incident paths on the complete native pool."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path
from typing import Any, TypeAlias

PACKAGE = Path(__file__).resolve().parents[2]
ROOT = PACKAGE
RUN = ROOT / "runs/quality/xenium_native_landmark_exposure_001"
INTAKE = ROOT / "runs/quality/xenium_serial_input_intake_001"
PATHS = ROOT / "runs/research/xenium_serial_path_exposure_001"
CONTROL = ROOT / "runs/research/xenium_serial_external_validation_001"
SECTIONS = ("Rep1", "Rep2")
RADIUS = 30.0
sys.path[:0] = [str(ROOT / "code/scripts"), str(ROOT / "code/src"), str(PACKAGE / "code/scripts")]

from project_runtime import prepare_runtime, sha256  # noqa: E402

prepare_runtime(ROOT)

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.anatomical_path_exposure import distance_rows, inside_ring  # noqa: E402
from paper2_alignment.xenium_coverage_inputs import distance_to_boundary, knn_graph  # noqa: E402
from paper2_alignment.xenium_roi_inputs import read_rois  # noqa: E402

Array: TypeAlias = NDArray[np.float64]
Rows: TypeAlias = NDArray[np.int64]


def read(path: Path) -> Any:
    """Read a JSON record under the local evidence archive."""
    return json.loads(path.read_text(encoding="utf-8"))


def seal() -> dict[str, str]:
    """Verify existing file identities before they enter the diagnostic."""
    groups = {
        INTAKE: [
            "geometry_input/domain.json",
            "geometry_input/Rep1_native.npz",
            "geometry_input/Rep2_native.npz",
            "reference_quarantine/reference_xy_um.json",
            "original/sandbox.zarr.zip",
        ],
        PATHS: [
            "effective_config.json",
            "geometry_results.json",
            "Rep1_distances.npz",
            "Rep2_distances.npz",
        ],
        CONTROL: [
            "roi_exposure.json",
            *(f"{side.lower()}_roi_{i}_paths.npz" for side in SECTIONS for i in range(4)),
        ],
    }
    bound = {}
    for root, names in groups.items():
        expected = read(root / "sha256_manifest.json")
        for name in names:
            file = root / name
            actual = sha256(file)
            if actual != expected[name]:
                raise ValueError(f"Frozen Xenium artifact changed: {name}")
            bound[file.relative_to(ROOT).as_posix()] = actual
    for name in (
        "code/src/paper2_alignment/xenium_coverage_inputs.py",
        "code/src/paper2_alignment/xenium_roi_inputs.py",
        "code/scripts/project_runtime.py",
        "code/src/paper2_alignment/anatomical_path_exposure.py",
    ):
        bound[name] = sha256(PACKAGE / name)
    return bound


def compare_paths(full: Array, limited: Array, eps: float) -> tuple[int, int]:
    """Return counts of finite path increases and newly disconnected partners."""
    first, second = np.isfinite(full), np.isfinite(limited)
    if np.any(second & ~first):
        raise ValueError("Path restriction made an initially unreachable vertex reachable.")
    change = limited[second] - full[second]
    if np.any(change < -eps):
        raise ValueError("Path restriction shortened a distance beyond the frozen tolerance.")
    return int(np.count_nonzero(change > eps)), int(np.count_nonzero(first & ~second))


def landmark_distances(xy: Array, reference: Array) -> Array:
    """Return Euclidean native-micrometer distances of three landmarks to a cell pool."""
    delta = reference[:, None, :] - xy[None, :, :]
    return np.hypot(delta[..., 0], delta[..., 1])


def trace(
    graph: csr_matrix,
    nominal: Rows,
    inward: Rows,
    nearby: Rows,
    eps: float,
) -> dict[int, tuple[int, int, int, int]]:
    """Compare each nearby anchor to all eligible inward endpoints in three graphs."""
    result: dict[int, tuple[int, int, int, int]] = {}
    if not len(nearby):
        return result
    g_nominal, g_inward = graph[nominal][:, nominal], graph[inward][:, inward]
    targets = np.searchsorted(nominal, inward)
    for i in nearby:
        a = distance_rows(graph, np.array([i], dtype=np.int64))[0, inward]
        n = distance_rows(g_nominal, np.searchsorted(nominal, [i]))[0, targets]
        s = distance_rows(g_inward, np.searchsorted(inward, [i]))[0, :]
        result[int(i)] = (*compare_paths(a, n, eps), *compare_paths(a, s, eps))
        compare_paths(n, s, eps)
    return result


def side_rows(
    sample: str,
    name: str,
    ring: Array,
    xy: Array,
    graph: csr_matrix,
    markers: Array,
    config: dict[str, Any],
    inset_rule: Any,
    expected: dict[str, Any],
    panel_file: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Bind a frozen domain and enumerate every eligible local candidate."""
    nominal_mask = inside_ring(xy, ring)
    nominal = np.flatnonzero(nominal_mask)
    inward = np.flatnonzero(
        nominal_mask & (inset_rule(xy, ring) >= config["path_boundary_inset_native_um"])
    )
    if len(nominal) != expected["nominal_cells"] or len(inward) != expected["inward_cells"]:
        raise ValueError(f"Cannot reproduce original domain: {sample} {name}")
    with np.load(panel_file, allow_pickle=False) as saved:
        panel = saved["xy_um" if name == "common_box" else "native_xys_um"]
        ambient = saved["ambient_um"]
        if len(panel) != config["endpoints_per_side"] or ambient.shape != (192, 192):
            raise ValueError("Unexpected frozen panel size.")
    eps = config["path_change_tolerance"] * float(np.median(ambient[np.triu_indices(192, 1)]))
    pool_distances = landmark_distances(xy[inward], markers)
    nearby = pool_distances <= RADIUS
    path_changes = trace(graph, nominal, inward, inward[nearby.any(axis=0)], eps)
    inside = inside_ring(markers, ring)
    panel_nearest = landmark_distances(panel, markers).min(axis=1)
    observed_nearest = landmark_distances(xy, markers).min(axis=1)
    summary, anchors = [], []
    for key, mask in enumerate(nearby):
        hits = inward[mask]
        counts = [path_changes[int(i)] for i in hits]
        summary.append(
            {
                "sample": sample,
                "domain": name,
                "pair_key": key,
                "inside_nominal": bool(inside[key]),
                "inward_pool_size": len(inward),
                "nearest_observed_um": float(observed_nearest[key]),
                "nearest_panel_um": float(panel_nearest[key]),
                "nearest_inward_um": float(pool_distances[key].min()),
                "local_native_count": len(hits),
                "nominal_exposed_anchors": sum(c[0] > 0 for c in counts),
                "inset_exposed_anchors": sum(c[2] > 0 for c in counts),
                "nominal_disconnect_anchors": sum(c[1] > 0 for c in counts),
                "inset_disconnect_anchors": sum(c[3] > 0 for c in counts),
                "tolerance_um": eps,
            }
        )
        for idx, distance, (n, dn, s, ds) in zip(
            hits, pool_distances[key, mask], counts, strict=True
        ):
            anchors.append(
                dict(
                    sample=sample,
                    domain=name,
                    pair_key=key,
                    native_row=int(idx),
                    distance_um=float(distance),
                    nominal_longer=n,
                    nominal_disconnect=dn,
                    inset_longer=s,
                    inset_disconnect=ds,
                )
            )
    return summary, anchors


def paired(sides: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Combine matching landmark keys, keeping no-coverage cases in the denominator."""
    by_key = {(r["sample"], r["domain"], r["pair_key"]): r for r in sides}
    result = []
    for domain in dict.fromkeys(r["domain"] for r in sides):
        for key in range(3):
            pair = [by_key[side, domain, key] for side in SECTIONS]
            inside = all(r["inside_nominal"] for r in pair)
            native = inside and all(r["local_native_count"] > 0 for r in pair)
            row = dict(
                domain=domain,
                pair_key=key,
                paired_inside_nominal=inside,
                bilateral_native_geometry=native,
                bilateral_panel_geometry=inside
                and all(r["nearest_panel_um"] <= RADIUS for r in pair),
            )
            for arm in ("nominal", "inset"):
                exposure = [r[f"{arm}_exposed_anchors"] > 0 for r in pair]
                row[f"{arm}_any_side_exposed"] = native and any(exposure)
                row[f"{arm}_both_sides_exposed"] = native and all(exposure)
            result.append(row)
    return result


def write_csv(name: str, rows: list[dict[str, Any]]) -> None:
    """Write the per-query results without overwriting previous output."""
    with (RUN / name).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Run only the predeclared local geometric diagnostic."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, default=PACKAGE)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args()
    global ROOT, RUN, INTAKE, PATHS, CONTROL
    ROOT, RUN = args.resource_root.resolve(), args.run_directory.resolve()
    INTAKE = ROOT / "runs/quality/xenium_serial_input_intake_001"
    PATHS = ROOT / "runs/research/xenium_serial_path_exposure_001"
    CONTROL = ROOT / "runs/research/xenium_serial_external_validation_001"
    if not (RUN / "run_metadata.json").is_file():
        raise ValueError("Initialize a fresh public exposure audit directory first.")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    verified = seal()
    config = read(PATHS / "effective_config.json")
    domain = read(INTAKE / "geometry_input/domain.json")
    reference = read(INTAKE / "reference_quarantine/reference_xy_um.json")
    original = read(PATHS / "geometry_results.json")["sections"]
    stats = {
        (r["sample"], r["archive_roi_index"]): r
        for r in read(CONTROL / "roi_exposure.json")["domains"]
    }
    if reference["pair_keys"] != [0, 1, 2] or reference["used_for_geometry_or_fit"] is not False:
        raise ValueError("Unexpected reference keys or provenance.")
    transform = domain["rep2_to_rep1_domain_anchor_fit"]
    inverse = np.linalg.inv(np.asarray(transform["linear"]))
    shift = np.asarray(transform["shift"])
    inset = distance_to_boundary
    roi_file = INTAKE / "original/sandbox.zarr.zip"
    rois = read_rois(roi_file, read(INTAKE / "sha256_manifest.json")["original/sandbox.zarr.zip"])
    sides, anchors = [], []
    for side in SECTIONS:
        with np.load(INTAKE / f"geometry_input/{side}_native.npz", allow_pickle=False) as data:
            xy = data["xy_um"]
        graph = knn_graph(xy, config["nn"])
        tasks = [
            (
                "common_box",
                np.asarray(domain["rings"][side]),
                original[side],
                PATHS / f"{side}_distances.npz",
            )
        ]
        for idx, ring in rois:
            vertices = 0.2125 * (ring if side == "Rep1" else (ring - shift) @ inverse)
            tasks.append(
                (
                    f"roi_{idx}",
                    vertices,
                    stats[side, idx],
                    CONTROL / f"{side.lower()}_roi_{idx}_paths.npz",
                )
            )
        for name, ring, expected, panel in tasks:
            summary, nearby = side_rows(
                side,
                name,
                ring,
                xy,
                graph,
                np.asarray(reference["points"][side]),
                config,
                inset,
                expected,
                panel,
            )
            logging.info("%s %s: %d local anchors across three queries", side, name, len(nearby))
            sides.extend(summary)
            anchors.extend(nearby)
    combined = paired(sides)
    if len(sides) != 30 or len(combined) != 15:
        raise ValueError("The five-domain audit is incomplete.")
    write_csv("domain_reference_sides.csv", sides)
    write_csv("native_anchor_paths.csv", anchors)
    write_csv("paired_coverage.csv", combined)
    with (RUN / "input_hashes.json").open("x", encoding="utf-8") as stream:
        print(json.dumps(verified, indent=2), file=stream)

    from workflow_initialization import seal_directory

    seal_directory(RUN)


if __name__ == "__main__":
    main()
