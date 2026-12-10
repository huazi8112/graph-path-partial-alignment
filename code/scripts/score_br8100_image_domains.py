"""Recompute exploratory Br8100 path geometry from fixed image-only contours."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, TypeAlias, cast

from project_runtime import prepare_runtime, project_root
from public_input_provenance import checked_path, file_sha256, provider_files
from supplement_audit_io import SealedResources, finish, new_output, read_json, save_json

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.anatomical_path_exposure import (  # noqa: E402
    admit_domains,
    distance_rows,
    exposure,
    finite_cohort,
)

SAMPLES = ("151673", "151674")
BRANCHES = ("nominal", "inward_30px")
FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]


def layers(spec: dict[str, Any], image_hashes: dict[str, str]) -> dict[str, Any]:
    """Bind the two drawn tissue outlines and the two fixed candidate domains."""
    schema = {
        "annotator_code": "MODEL_IMAGE_ONLY_DEVELOPMENT",
        "coordinates": spec["image_frame"],
        "image_sha256": image_hashes,
        "scope": spec["scope"],
    }
    outputs: dict[str, Any] = {
        "permissive": {
            **schema,
            "annotation_layer": "permissive_tissue",
            "path_permissive_domains": [],
        },
        **{
            name: {**schema, "annotation_layer": "candidate_shared_anatomy", "path_domains": []}
            for name in BRANCHES
        },
    }
    for sample in SAMPLES:
        section = spec["sections"][sample]
        roof = section["main_sheet_upper_boundary"]
        core = {"structure": "visually_pale_cleft_core", "vertices": section["clear_cleft_core"]}
        outer = section["outer_tissue_outline"]
        outputs["permissive"]["path_permissive_domains"].append(
            {
                "slice_id": sample,
                "include_polygons": [{"structure": "main_connected_tissue", "vertices": outer}],
                "exclude_polygons": [core],
            }
        )
        inward = [[x, y + spec["boundary_shift_pixels"]] for x, y in roof]
        boundary_strip = {
            "structure": "uncertainty_in_working_upper_boundary",
            "vertices": roof + inward[::-1],
        }
        for name, edge in zip(BRANCHES, (roof, inward), strict=True):
            band = {
                "structure": "excluded_superior_band",
                "vertices": [[roof[0][0], 100], [roof[-1][0], 100]] + edge[::-1],
            }
            outputs[name]["path_domains"].append(
                {
                    "slice_id": sample,
                    "include_polygons": [
                        {"structure": "candidate_main_tissue_sheet", "vertices": outer}
                    ],
                    "exclude_polygons": [band, core],
                    "uncertainty_polygons": [boundary_strip],
                }
            )
    return outputs


def common_endpoint_metrics(
    graph: csr_matrix,
    full: IntArray,
    nominal: IntArray,
    inward: IntArray,
    h5_rows: IntArray,
    sample: str,
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, NDArray[Any]]]:
    """Measure all pairs in the fixed conservative endpoint set in three induced graphs."""
    vertices = (full, nominal, inward)
    graphs = tuple(graph[v][:, v] for v in vertices)
    common = inward
    mapping = tuple(cast(IntArray, np.searchsorted(v, common)) for v in vertices)
    cohort_local, components = finite_cohort(
        graphs[2],
        common,
        h5_rows,
        config["finite_cohort_size"],
        config["sampling_seed"],
        sample,
    )
    cohort = common[cohort_local]
    if len(cohort) < 2:
        raise ValueError(f"{sample}: common connected endpoint set has fewer than two vertices.")
    selected = tuple(np.searchsorted(v, cohort) for v in vertices)
    panel = tuple(
        distance_rows(induced, ids)[:, ids] for induced, ids in zip(graphs, selected, strict=True)
    )
    if not all(np.isfinite(d).all() for d in panel):
        raise ValueError(f"{sample}: inconsistent connected panel.")
    scale = float(np.median(panel[0][np.triu_indices(len(cohort), 1)]))
    eps = config["distance_change_tolerance"] * scale
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError(f"{sample}: nonpositive ambient scale.")

    component_totals = {
        arm: dict(unchanged=0, finite_longer=0, newly_disconnected=0) for arm in BRANCHES
    }
    changed_deltas: dict[str, list[FloatArray]] = {arm: [] for arm in BRANCHES}
    changed_ratios: dict[str, list[FloatArray]] = {arm: [] for arm in BRANCHES}
    paired = dict(
        reachable_in_p=0,
        finite_longer_in_both=0,
        disconnected_in_both=0,
        newly_disconnected_after_boundary_shift=0,
        any_change_in_both=0,
        changed_only_in_inward_domain=0,
    )
    columns = np.arange(len(common))
    for start in range(0, len(common), config["shortest_path_source_block"]):
        block = columns[start : start + config["shortest_path_source_block"]]
        upper = block[:, None] < columns
        a, nominal_d, inward_d = (
            distance_rows(induced, loc[block])[:, loc][upper]
            for induced, loc in zip(graphs, mapping, strict=True)
        )
        reachable = np.isfinite(a)
        finite_nominal, finite_inward = np.isfinite(nominal_d), np.isfinite(inward_d)
        if np.any(finite_inward & ~finite_nominal) or np.any(finite_nominal & ~reachable):
            raise ValueError(f"{sample}: reducing the allowed vertices restored a finite path.")
        if np.any(inward_d[finite_inward] < nominal_d[finite_inward] - eps):
            raise ValueError(f"{sample}: the inward variant shortened a surviving path.")
        if np.any(nominal_d[finite_nominal] < a[finite_nominal] - eps):
            raise ValueError(f"{sample}: the nominal variant shortened a surviving path.")
        changed, finite_longer, disconnected = [], [], []
        for name, distances, finite in zip(
            BRANCHES, (nominal_d, inward_d), (finite_nominal, finite_inward), strict=True
        ):
            values = distances[finite] - a[finite]
            longer = np.zeros_like(finite)
            longer[finite] = values > eps
            lost = reachable & ~finite
            changed.append(longer | lost)
            finite_longer.append(longer)
            disconnected.append(lost)
            component_totals[name]["finite_longer"] += int(longer.sum())
            component_totals[name]["newly_disconnected"] += int(lost.sum())
            component_totals[name]["unchanged"] += int((reachable & ~(longer | lost)).sum())
            changed_deltas[name].append(distances[longer] - a[longer])
            changed_ratios[name].append(distances[longer] / a[longer])
        paired["reachable_in_p"] += int(reachable.sum())
        paired["finite_longer_in_both"] += int((finite_longer[0] & finite_longer[1]).sum())
        paired["disconnected_in_both"] += int((disconnected[0] & disconnected[1]).sum())
        paired["newly_disconnected_after_boundary_shift"] += int(
            (disconnected[1] & ~disconnected[0]).sum()
        )
        paired["any_change_in_both"] += int((changed[0] & changed[1]).sum())
        paired["changed_only_in_inward_domain"] += int((changed[1] & ~changed[0]).sum())
        if np.any(changed[0] & ~changed[1]):
            raise ValueError(f"{sample}: a nominally changed pair was lost from the result.")
    total_pairs = len(common) * (len(common) - 1) // 2
    summaries = {}
    for arm in BRANCHES:
        counts = component_totals[arm]
        if sum(counts.values()) != paired["reachable_in_p"]:
            raise ValueError(f"{sample}: incomplete pair classification.")
        finite_delta = np.concatenate(changed_deltas[arm])
        ratio = np.concatenate(changed_ratios[arm])
        summaries[arm] = {
            "counts": counts,
            "positive_distance_delta_pixels_q50_q90_max": (
                np.quantile(finite_delta, (0.5, 0.9, 1)).tolist() if len(finite_delta) else None
            ),
            "positive_distance_ratio_q50_q90_max": (
                np.quantile(ratio, (0.5, 0.9, 1)).tolist() if len(ratio) else None
            ),
        }
    report = {
        "common_endpoint_count": len(common),
        "unordered_pairs": total_pairs,
        "components_inward": components,
        "cohort_count": len(cohort),
        "ambient_panel_scale_pixels": scale,
        "distance_change_tolerance_pixels": eps,
        "initially_unreachable": total_pairs - paired["reachable_in_p"],
        "paired": paired,
        **summaries,
    }
    arrays = {
        "common_endpoint_h5_rows": h5_rows[common],
        "cohort_h5_rows": h5_rows[cohort],
        **{
            f"cohort_{key}_pixels": value
            for key, value in zip(("permissive", *BRANCHES), panel, strict=True)
        },
    }
    return report, arrays


def recompute(resources: Path, providers: Path, output: Path, configuration: Path) -> Path:
    """Freeze exact contour coordinates before reading native spot centers; never fit a plan."""
    from run_mosta_path_diagnostic import knn_graph

    config = read_json(configuration)
    spec_path = checked_path(ROOT, config["contour_configuration"])
    spec = read_json(spec_path)
    if spec["anatomical_homology_admitted"] or spec["landmarks_used"]:
        raise ValueError("This calculation is exploratory image-only geometry.")
    if spec["boundary_shift_pixels"] != 30 or set(spec["sections"]) != set(SAMPLES):
        raise ValueError("Unexpected fixed contour contract.")
    inputs = SealedResources(resources)
    frame_run = config["frame_run"]
    frames = {
        row["sample"]: row
        for row in read_json(inputs.member(frame_run, "frame_binding.json"))
        if row["sample"] in SAMPLES
    }
    if set(frames) != set(SAMPLES):
        raise ValueError("Both native Br8100 frames are required.")
    provider_records = provider_files(
        ROOT, providers, "dlpfc", [frames[s]["raw_image"] for s in SAMPLES]
    )
    images = []
    for sample in SAMPLES:
        frame = frames[sample]
        record = next(row for row in provider_records if row["path"] == frame["raw_image"])
        if frame["raw_image_sha256"] != record["sha256"]:
            raise ValueError("Contour frame and provider image identity differ.")
        inputs.hashes["provider:" + record["path"]] = record["sha256"]
        images.append(
            {
                "slice_id": sample,
                "native_png": Path(record["path"]).name,
                "image_sha256": record["sha256"],
                "width": frame["native_image_size_wh"][0],
                "height": frame["native_image_size_wh"][1],
            }
        )
    output = new_output(output)
    frozen = output / "inputs"
    frozen.mkdir()
    save_json(frozen / "image_only_spec.json", spec)
    save_json(frozen / "effective_config.json", config)
    save_json(frozen / "image_manifest.json", images)
    proposals = layers(spec, {s: frames[s]["raw_image_sha256"] for s in SAMPLES})
    for name, proposal in proposals.items():
        save_json(frozen / (name + ".json"), proposal)
    sources = [
        "code/scripts/score_br8100_image_domains.py",
        "code/scripts/run_mosta_path_diagnostic.py",
        "code/src/paper2_alignment/anatomical_path_exposure.py",
        "code/scripts/supplement_audit_io.py",
        config["contour_configuration"],
    ]
    current_sources = {name: file_sha256(checked_path(ROOT, name)) for name in sources}
    save_json(
        output / "frozen_inputs.json",
        {
            "scope": spec["scope"],
            "valid_for_formal_anatomical_comparison": False,
            "input_hashes": {path.name: file_sha256(path) for path in sorted(frozen.iterdir())},
            "current_geometry_sources": current_sources,
            "landmarks_and_expression_opened": False,
            "historical_review_claimed": False,
        },
    )
    (output / "source_snapshot.py").write_bytes(Path(__file__).read_bytes())
    domains = {
        name: admit_domains(proposal, images, frames, layer=proposal["annotation_layer"])
        for name, proposal in proposals.items()
    }
    results: dict[str, Any] = {}
    for sample in SAMPLES:
        frame = frames[sample]
        coordinate_file = inputs.member(frame_run, frame["frame_artifact"])
        if file_sha256(coordinate_file) != frame["frame_sha256"]:
            raise ValueError("Native-frame identity differs.")
        with np.load(coordinate_file, allow_pickle=False) as raw:
            xy, h5_rows = raw["xy_hires"], raw["h5_rows"]
        masks = {name: domain[sample].contains(xy) for name, domain in domains.items()}
        if np.any(masks["nominal"] & ~masks["permissive"]) or np.any(
            masks["inward_30px"] & ~masks["nominal"]
        ):
            raise ValueError("The fixed domains are not nested.")
        graph = knn_graph(xy, config["neighbors"])
        ordinary, panel = exposure(
            graph,
            masks["nominal"],
            h5_rows,
            config["finite_cohort_size"],
            config["sampling_seed"],
            sample,
            config["distance_change_tolerance"],
            config["shortest_path_source_block"],
            permissive=masks["permissive"],
        )
        paired, arrays = common_endpoint_metrics(
            graph,
            np.flatnonzero(masks["permissive"]),
            np.flatnonzero(masks["nominal"]),
            np.flatnonzero(masks["inward_30px"]),
            h5_rows,
            sample,
            config,
        )
        with (output / f"{sample}_geometry.npz").open("xb") as handle:
            np.savez_compressed(
                handle, **{"nominal_run_" + k: v for k, v in panel.items()}, **arrays
            )
        results[sample] = {
            "native_coordinates_sha256": file_sha256(coordinate_file),
            "vertex_counts": {name: int(mask.sum()) for name, mask in masks.items()},
            "all_nominal_endpoints": ordinary,
            "paired_boundary_sensitivity": paired,
        }
        logging.info("Completed exploratory geometry for %s", sample)
    save_json(output / "geometry_results.json", results)
    save_json(
        output / "status.json",
        {
            "status": "complete_exploratory_geometry",
            "eligible_for_formal_anatomical_comparison": False,
            "formal_reference": "not_admitted",
            "optimization_performed": False,
            "Br5595_used": False,
        },
    )
    finish(output, inputs, Path(__file__), {"status": "PASS", "sections": len(results)})
    return output


def main() -> int:
    """Read only declared inputs and write one new geometry result directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--provider-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "code/configs/br8100_exploratory_geometry_v1.json"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    recompute(args.resource_root, args.provider_root, args.output, args.config)
    print('{"status":"PASS","optimization_performed":false}')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
