"""Rebuild natural supplementary plates from pinned native context and sealed scientific results."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime

PACKAGE = Path(__file__).resolve().parents[2]
prepare_runtime(PACKAGE)
sys.path.insert(0, str(PACKAGE / "code/src"))

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import render_mosta_tissue_figure as mosta_renderer  # noqa: E402
import render_natural_boundary_figure as boundary_renderer  # noqa: E402
import render_natural_dlpfc_figure as dlpfc_renderer  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.natural_figure_inputs import (  # noqa: E402
    ARMS,
    DIRECTIONS,
    load_dlpfc_ablation,
    load_mosta,
    read_csv,
    read_json,
    verify_files,
)
from paper2_alignment.publication_figures import (  # noqa: E402
    load_profile,
    save_publication_figure,
    set_publication_style,
)

FEATURE_NAMES = ("nucleus_area_um2", "transcripts_per_um2")
_json = read_json
_csv = read_csv


def verify_table(path: Path) -> None:
    """Verify producer-generated scientific tables independently of figure archives."""
    verify_files(path.parent, path.parent / "SHA256SUMS.txt", [path])


def load_dlpfc_plate(
    resources: Path, context: Path
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray], list[Path]]:
    """Read sealed plans, score displacement, and cross-check existing expression tables."""
    REGIONAL = resources / "runs/research/dlpfc_cross_section_path_intervention_001"
    MOLECULAR = resources / "runs/research/dlpfc_path_exposed_expression_audit_001"
    DECOMP = resources / "runs/quality/dlpfc_expression_error_decomposition_001"
    STARTS = resources / "runs/quality/dlpfc_accuracy_readout_001"
    readouts, info, sources = load_dlpfc_ablation(resources)
    active, centers, spatial = {}, {}, {}
    arrays: dict[str, np.ndarray] = {"target_xy": info["xy"], "source_xy": info["source_xy"]}
    for arm in ARMS:
        plan = info["plans"][arm]
        mass = plan.sum(axis=0)
        active[arm] = mass > 1e-12
        centers[arm] = np.zeros((384, 2))
        centers[arm][active[arm]] = (
            plan[:, active[arm]].T @ info["source_xy"] / mass[active[arm], None]
        )
    for arm in ARMS:
        joint = active[arm] & active["P/P"]
        displacement = np.linalg.norm(centers[arm][joint] - centers["P/P"][joint], axis=1)
        assert int(active[arm].sum()) == 288
        spatial[arm] = {
            "joint": joint,
            "displacement": displacement,
            "pp_only": active["P/P"] & ~active[arm],
            "arm_only": active[arm] & ~active["P/P"],
            "neither": ~active[arm] & ~active["P/P"],
        }
        for key, value in spatial[arm].items():
            arrays[arm.replace("/", "") + "_" + key] = value
        arrays[arm.replace("/", "") + "_barycenters"] = centers[arm]
    with np.load(context, allow_pickle=False) as stored:
        parent = stored["dlpfc_151670_xy"].copy()
        layers = stored["dlpfc_151670_layers"].copy()
        h5_rows = stored["dlpfc_151670_h5_rows"].copy()
    graph = resources / "runs/quality/bioinformatics_phase1_001/sealed_graphs/151670.npz"
    with np.load(graph, allow_pickle=False) as stored:
        np.testing.assert_array_equal(parent, stored["xy"])
    with np.load(REGIONAL / "reference/Br5595.npz", allow_pickle=False) as stored:
        np.testing.assert_array_equal(parent[stored["target_rows"]], info["xy"])
    cut = float(np.median(parent[:, 0]))
    assert cut == 32 and np.all(info["xy"][:, 0] <= cut) and len(parent) == 3454
    endpoint_root = resources / "runs/research/dlpfc_endpoint_scale_002"
    geometry_path = endpoint_root / "geometry.json"
    parent_geometry = next(r for r in _json(geometry_path) if r["case"] == "151670_384")
    assert cut == float(parent_geometry["cutoff"])
    endpoint_reference = endpoint_root / "reference/151670_384.npz"
    verify_files(resources, endpoint_root / "reference_seal.json", [endpoint_reference])
    with np.load(endpoint_reference, allow_pickle=False) as original_ref:
        np.testing.assert_array_equal(parent[original_ref["source_rows"]], info["xy"])
    arrays.update(parent_xy=parent, parent_layers=layers, parent_h5_rows=h5_rows)

    regional_path = REGIONAL / "regional_scores.csv"
    verify_table(regional_path)
    regional = [
        r
        for r in _csv(regional_path)
        if r["donor"] == "Br5595" and r["selected"] == "True" and r["arm"] in ARMS
    ]
    assert len(regional) == 8
    region_index = {(r["direction"], r["arm"]): r for r in regional}
    region_values = np.array(
        [
            [
                [
                    float(region_index[d, a][key])
                    for key in ["same_per_fixed_capacity", "coverage_per_fixed_capacity"]
                ]
                for a in ARMS
            ]
            for d in DIRECTIONS
        ]
    )
    arrays["regional_same_and_coverage"] = region_values
    for d, n in zip(DIRECTIONS, [135, 188]):
        for arm in ARMS:
            row = region_index[d, arm]
            assert int(row["qualified_endpoint_count"]) == n
            assert int(row["start"]) == int(info["records"][arm]["start"])
            np.testing.assert_allclose(
                float(row["same_mass"]) / (n / 384),
                float(row["same_per_fixed_capacity"]),
                atol=1e-12,
            )

    start_path = STARTS / "summary.csv"
    verify_table(start_path)
    start_rows = [
        r for r in _csv(start_path) if r["donor"] == "Br5595" and r["subset"] == "exposed"
    ]
    start_index = {(r["comparison"], r["query_section"]): r for r in start_rows}
    start_values = np.array(
        [
            [float(start_index[c, section]["mean_pitch"]) for section in ["151669", "151670"]]
            for c in ["paired_0", "paired_1", "paired_2", "selected"]
        ]
    )
    arrays["matched_start_mean_displacements"] = start_values
    delta = np.array([r.delta_mae for r in readouts])
    arrays["expression_delta_all_joint"] = delta
    assert delta.shape == (4, 2)
    assert int(((delta[:, 0] < 0) & (delta[:, 1] > 0)).sum()) == 2

    movement_path = DECOMP / "movement_decomposition.csv"
    score_path = MOLECULAR / "per_plan_scores.csv"
    for path in [
        movement_path,
        score_path,
        DECOMP / "verification.json",
        DECOMP / "report_crosscheck.json",
    ]:
        verify_table(path)
    movement = [
        r
        for r in _csv(movement_path)
        if r["selected"] == "True" and r["population"] == "all_exposed" and int(r["n"]) > 0
    ]
    scores = [
        r
        for r in _csv(score_path)
        if r["selected"] == "True" and r["stratum"] == "exposed" and int(r["n"]) > 0
    ]
    assert len(movement) == 40 and len(scores) == 20
    score_index = {(r["donor"], r["direction"], r["arm"]): r for r in scores}
    movement_index = {(r["donor"], r["direction"], r["arm"], r["baseline"]): r for r in movement}
    columns = [
        (donor, direction, arm)
        for donor in ["Br8100", "Br5595"]
        for direction in DIRECTIONS
        for arm in (*ARMS, "E/E")
    ]
    contrasts = np.empty((2, 20))
    for i, baseline in enumerate(["source_median", "same_marginal_product"]):
        for j, column_key in enumerate(columns):
            score = score_index[column_key]
            record = movement_index[(*column_key, baseline)]
            value = float(score["transport_mae"]) - float(score[baseline + "_mae"])
            np.testing.assert_allclose(value, float(record["delta_mae"]), atol=1e-14)
            np.testing.assert_allclose(
                value,
                float(record["wrong_direction"])
                + float(record["overshoot"])
                - float(record["toward"]),
                atol=1e-14,
            )
            assert value > 0 and record["start"] == score["start"]
            contrasts[i, j] = value
    arrays["transport_minus_baseline_mae"] = contrasts
    sources += [
        context,
        geometry_path,
        endpoint_reference,
        endpoint_root / "reference_seal.json",
        start_path,
        STARTS / "SHA256SUMS.txt",
        movement_path,
        score_path,
        DECOMP / "SHA256SUMS.txt",
        MOLECULAR / "SHA256SUMS.txt",
        DECOMP / "verification.json",
        DECOMP / "report_crosscheck.json",
    ]
    stats = {
        "spatial": {
            arm: {
                "covered": 288,
                "joint": int(spatial[arm]["joint"].sum()),
                "displacement": spatial[arm]["displacement"].tolist(),
            }
            for arm in ARMS
        },
        "regional_rows_both_directions": regional,
        "expression_readouts": [asdict(r) for r in readouts],
        "matched_start_rows": start_rows,
        "baseline_columns": columns,
        "baseline_contrasts": contrasts.tolist(),
        "baselines_lower_mae_counts": [20, 20],
        "saved_plan_and_raw_context_bindings_verified": True,
        "observed_parent_spots": 3454,
        "layer_counts_L1_to_WM": np.bincount(layers, minlength=7).tolist(),
        "native_boundary_x": cut,
        "new_fits": 0,
    }
    return (
        {
            "info": info,
            "spatial": spatial,
            "parent": parent,
            "layers": layers,
            "cut": cut,
            "region": region_values,
            "delta": delta,
            "starts": start_values,
            "baseline": contrasts,
            "readouts": readouts,
        },
        stats,
        arrays,
        list(dict.fromkeys(sources)),
    )


def load_boundary_plate(
    resources: Path, context: Path, mosta_run: str
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray], list[Path]]:
    EXPOSURE = resources / "runs/quality/xenium_native_landmark_exposure_001"
    COVERAGE = resources / "runs/research/xenium_exposed_landmark_scoring_001"
    FEATURES = resources / "runs/quality/xenium_observed_feature_transfer_001"
    info, macro, sources = load_mosta(resources, mosta_run)
    scores = info["scores"]
    if info["path_changes"] != 0 or info["path_comparisons"] != 73344:
        raise ValueError("The declared MOSTA unchanged-path cohort differs.")
    literal = scores[:, :, 3] / scores[:, :, 1] * 100
    exposure_rows = [
        r for r in _csv(EXPOSURE / "paired_coverage.csv") if r["domain"] == "common_box"
    ]
    assert [r["pair_key"] for r in exposure_rows] == ["0", "1", "2"]
    flags = np.array(
        [
            [r[field] == "True" for r in exposure_rows]
            for field in ["nominal_both_sides_exposed", "inset_both_sides_exposed"]
        ]
    )
    np.testing.assert_array_equal(flags.sum(axis=1), [1, 2])
    coverage_rows = _csv(COVERAGE / "exposed_summary.csv")
    coverage = np.array(
        [
            [int(r[k]) for k in ["registered", "exposed", "strict_common", "coarse_common"]]
            for domain in ["nominal", "inset"]
            for direction in ["forward", "reverse"]
            for r in coverage_rows
            if r["domain"] == domain and r["direction"] == direction
        ]
    )
    np.testing.assert_array_equal(
        coverage, [[3, 1, 0, 1], [3, 1, 0, 1], [3, 2, 0, 2], [3, 2, 0, 1]]
    )
    feature_csv = FEATURES / "paired_mae.csv"
    verify_table(feature_csv)
    feature_rows = _csv(feature_csv)
    feature_values, feature_ids, selected_values = [], [], []
    for feature in FEATURE_NAMES:
        registered = [
            r
            for r in feature_rows
            if r["feature"] == feature
            and r["stratum"] == "exposed"
            and r["start"] in ["0", "1", "2"]
        ]
        group = [r for r in registered if int(r["common"]) > 0]
        empty = [
            [r["roi"], r["query_section"], r["start"]] for r in registered if int(r["common"]) == 0
        ]
        assert len(registered) == 24 and len(group) == 21
        values = np.array([[float(r["donor_median_mae"]), float(r["nominal_mae"])] for r in group])
        assert (values[:, 1] > values[:, 0]).all()
        feature_values.append(values)
        feature_ids.append(
            [[int(r[k]) for k in ["roi", "query_section", "start", "common"]] for r in group]
        )
        selected = [
            r
            for r in feature_rows
            if r["feature"] == feature
            and r["stratum"] == "exposed"
            and r["start"] == "selected"
            and int(r["common"]) > 0
        ]
        selected_array = np.array(
            [[float(r["donor_median_mae"]), float(r["nominal_mae"])] for r in selected]
        )
        assert len(selected) == 7 and (selected_array[:, 1] > selected_array[:, 0]).all()
        selected_values.append(selected_array)

    with np.load(context, allow_pickle=False) as archive:
        contexts = [
            archive[f"mosta_{side}_xy"][archive[f"mosta_{side}_window"]]
            for side in ["source", "target"]
        ]
    assert [len(c) for c in contexts] == [3047, 9387]
    arrays = {
        "mosta_counts": scores,
        "mosta_literal_percent": literal,
        "mosta_macro_recall_percent": macro,
        "xenium_bilateral_exposure": flags,
        "xenium_coverage": coverage,
        "xenium_feature_mae": np.asarray(feature_values),
        "xenium_feature_ids": np.asarray(feature_ids),
        "xenium_selected_feature_mae": np.asarray(selected_values),
        "mosta_source_context": contexts[0],
        "mosta_target_context": contexts[1],
        **{f"mosta_{k}": v for k, v in info["arrays"].items()},
        **{f"mosta_{k}_plan": v for k, v in info["plans"].items()},
    }
    stats = {
        "mosta_counts": scores.tolist(),
        "macro_recall_percent": macro.tolist(),
        "recipient_classes": [11, 10, 9, 5],
        "exposure_rows": exposure_rows,
        "coverage_rows": coverage_rows,
        "feature_rows_including_empty_and_selected": feature_rows,
        "matched_start_baseline_wins": [21, 21],
        "selected_start_baseline_wins": [7, 7],
        "empty_matched_conditions": empty,
        "new_fits": 0,
        "distance_changes": info["path_changes"],
        "distance_comparisons": info["path_comparisons"],
        "spatial_destination": (
            "Supplementary candidate; all points and original transforms retained"
        ),
    }
    sources.extend(
        [EXPOSURE / "paired_coverage.csv", COVERAGE / "exposed_summary.csv", feature_csv, context]
    )
    return (
        {"arrays": arrays, "info": info, "contexts": contexts},
        stats,
        arrays,
        list(dict.fromkeys(sources)),
    )


def display_xy(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Preserve the adopted rigid quarter turn and translation in stored units."""
    return np.column_stack(
        (points[:, 1] - reference[:, 1].min(), reference[:, 0].max() - points[:, 0])
    )


def load_mosta_plate(
    resources: Path, context: Path, mosta_run: str
) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray], list[Path]]:
    """Generate all18label spatial contexts and texture directly from public metadata."""
    info, _, sources = load_mosta(resources, mosta_run)
    prediction = resources / mosta_run / "x_predictions.npz"
    with np.load(prediction, allow_pickle=False) as stored:
        indices = [stored[side + "_ids"].copy() for side in ("source", "target")]
    arrays = {
        **{"old_" + key: value for key, value in info["arrays"].items()},
        **{"old_" + key + "_plan": value for key, value in info["plans"].items()},
        "old_region_scores": info["scores"],
    }
    sections, records = [], []
    from scipy.spatial import cKDTree  # type: ignore[import-untyped]

    with np.load(context, allow_pickle=False) as raw:
        for i, side in enumerate(("source", "target")):
            xy, labels = raw[f"mosta_{side}_xy"], raw[f"mosta_{side}_labels"]
            counts, genes = raw[f"mosta_{side}_total_counts"], raw[f"mosta_{side}_detected_genes"]
            texture = np.log(counts / genes)
            np.testing.assert_array_equal(xy[indices[i]], info["arrays"][side + "_xy"])
            np.testing.assert_array_equal(labels[indices[i]], info["arrays"][side + "_reference"])
            cut = float(np.median(xy[:, 0]))
            window = xy[:, 0] <= cut
            spacing = float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]))
            np.testing.assert_allclose(spacing, 1.0, atol=1e-12)
            reference = info["arrays"][side + "_xy"]
            display = display_xy(xy, reference)
            sections.append(
                {
                    "xy": xy,
                    "display": display,
                    "labels": labels,
                    "spacing": spacing,
                    "boundary": float(reference[:, 0].max() - cut),
                    "expression_texture": texture,
                }
            )
            arrays.update(
                {
                    side + "_full_xy": xy,
                    side + "_full_display": display,
                    side + "_full_labels": labels,
                    side + "_sampled_ids": indices[i],
                    side + "_window": window,
                    side + "_total_counts": counts,
                    side + "_detected_genes": genes,
                    side + "_log_counts_per_gene": texture,
                }
            )
            records.append(
                {
                    "side": side,
                    "observations": len(xy),
                    "window_observations": int(window.sum()),
                    "coordinate_sha256": hashlib.sha256(xy.tobytes()).hexdigest(),
                    "classes": len(np.unique(labels)),
                    "nearest_spacing": spacing,
                }
            )
    if set(np.concatenate([row["labels"] for row in sections])) != set(
        mosta_renderer.REGION_COLORS
    ):
        raise ValueError("Native regional labels differ from the complete declared palette.")
    stats = {
        "raw_bindings": records,
        "new_fits": 0,
        "rna_matrix_loaded": False,
        "expression_texture": "ln(obs/total_counts / obs/n_genes_by_counts)",
        "observations": [len(row["xy"]) for row in sections],
        "coordinate_and_selected_plan_bindings_verified": True,
    }
    sources.append(context)
    return {"info": info, "sections": sections}, stats, arrays, sources


def main() -> int:
    """Build S9/S10/S12 without old display arrays, previous art or manuscript inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--mosta-run", default="runs/research/mosta_path_diagnostic_002")
    parser.add_argument(
        "--figures", nargs="+", choices=["s9", "s10", "s12"], default=["s9", "s10", "s12"]
    )
    args = parser.parse_args()
    resources, context = args.resource_root.resolve(), args.context.resolve()
    binding = read_json(context.with_name("context_binding.json"))
    if hashlib.sha256(context.read_bytes()).hexdigest() != binding["context_sha256"]:
        raise ValueError("Generated public native context changed.")
    design = read_json(PACKAGE / "code/configs/manuscript_figure_design.json")
    profile = replace(
        load_profile(),
        name="manuscript_unified",
        double_width_mm=178,
        max_height_mm=170,
        min_font_pt=6.5,
        body_font_pt=7,
        tick_font_pt=6.5,
        panel_font_pt=9,
        max_font_pt=9,
        preview_dpi=450,
    )
    set_publication_style(profile)
    failed = False
    for name in args.figures:
        mpl.rcParams.update(
            {
                "font.family": "Arial",
                "font.size": 6.5,
                "pdf.fonttype": 42,
                "svg.fonttype": "none",
                "text.color": design["palette"]["ink"],
                "axes.labelcolor": design["palette"]["ink"],
                "axes.edgecolor": design["palette"]["axis"],
                "axes.linewidth": 0.5,
                "xtick.color": design["palette"]["ink"],
                "ytick.color": design["palette"]["ink"],
            }
        )
        if name == "s10":
            # The dedicated MOSTA plate retains its adopted warm text tone.
            set_publication_style(profile)
            mpl.rcParams.update(
                {
                    "font.family": "Arial",
                    "font.size": 6.5,
                    "pdf.fonttype": 42,
                    "svg.fonttype": "none",
                    "text.color": "#3C302C",
                }
            )
        run = new_artifact_directory(
            args.output_root.resolve(), "figures", "natural_" + name + "_rebuild"
        )
        if name == "s9":
            data, stats, arrays, sources = load_dlpfc_plate(resources, context)
            figure, axes = dlpfc_renderer._compose(data, design)
            require_matplotlib_panel_alignment(
                figure,
                axes=axes[:4],
                panel_ids=list("abcd"),
                row_groups=[{"id": "four_native_maps", "panels": list("abcd")}],
                column_groups=[],
                strict=True,
                json_out=run / "alignment.json",
            )
            reverse = next(ax for ax in figure.axes if ax.get_label() == "e_reverse")
            require_matplotlib_panel_alignment(
                figure,
                axes=[axes[4], reverse],
                panel_ids=["forward", "reverse"],
                row_groups=[{"id": "regional_directions", "panels": ["forward", "reverse"]}],
                column_groups=[],
                require_panel_labels=False,
                strict=True,
                json_out=run / "regional_alignment.json",
            )
            plotting_source = Path(dlpfc_renderer.__file__)
        elif name == "s10":
            data, stats, arrays, sources = load_mosta_plate(resources, context, args.mosta_run)
            figure, axes, layout = mosta_renderer._compose(data)
            stats["layout"] = layout
            require_matplotlib_panel_alignment(
                figure,
                axes=axes,
                panel_ids=list("abcd"),
                row_groups=[{"id": "upright_sections", "panels": list("abcd")}],
                strict=True,
                json_out=run / "alignment.json",
            )
            plotting_source = Path(mosta_renderer.__file__)
        else:
            data, stats, arrays, sources = load_boundary_plate(resources, context, args.mosta_run)
            figure = boundary_renderer._main_figure(data, design)
            axes = [
                ax for ax in figure.axes if ax.get_label() in ["a", "a_balanced", "c", "c_density"]
            ]
            require_matplotlib_panel_alignment(
                figure,
                axes=axes,
                panel_ids=[ax.get_label() for ax in axes],
                row_groups=[],
                column_groups=[
                    {"id": "regional_summaries", "panels": ["a", "a_balanced"]},
                    {"id": "feature_units", "panels": ["c", "c_density"]},
                ],
                require_panel_labels=False,
                strict=True,
                json_out=run / "alignment.json",
            )
            plotting_source = Path(boundary_renderer.__file__)
        np.savez_compressed(run / "displayed_arrays.npz", **arrays)
        (run / "recomputed_statistics.json").write_text(
            json.dumps(stats, indent=2) + "\n", encoding="utf-8"
        )
        sources += [
            context.with_name("context_binding.json"),
            plotting_source,
            PACKAGE / "code/src/paper2_alignment/natural_figure_inputs.py",
        ]
        common = Path(os.path.commonpath([str(PACKAGE), str(resources), str(run), str(context)]))
        manifest = save_publication_figure(
            figure,
            run / "artwork",
            root=common,
            figure_id="fig_" + name,
            profile=profile,
            sources=list(dict.fromkeys(sources)),
            plot_script=Path(__file__),
            metadata={
                "dataset_kind": "Public tissue observations and own-objective-selected plans",
                "repeat_unit": "Technical readouts within the declared natural tissue pairs",
                "sample_size": "Complete native observations and all selected plans/readouts",
                "metrics": "Capacity, conditional error and agreement on original scoring sets",
                "statistics": stats,
                "data_selection": "No cosmetic downsampling or category removal",
                "transforms": "Original rigid display transforms and complete native contexts",
                "axes_units": "Stored native units, fractions or stated standardized MAE",
                "caption": "Natural-tissue diagnostic evidence.",
                "new_fits": 0,
                "prior_figure_or_manuscript_required": False,
            },
        )
        exported = read_json(manifest)
        has_failure = any(row["status"] == "FAIL" for row in exported["checks"])
        failed |= has_failure
        plt.close(figure)
        print(
            json.dumps(
                {
                    "figure": name,
                    "run": str(run),
                    "status": "FAIL" if has_failure else exported["status"],
                    "new_fits": 0,
                }
            ),
            flush=True,
        )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
