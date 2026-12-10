# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Tighten existing spatial figures without changing plans, scores or observations."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any
from zipfile import ZipFile

from project_runtime import prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.collections import PathCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import plot_consolidated_paper_figures as baseline  # noqa: E402
from paper2_alignment.publication_figures import file_digest, save_publication_figure  # noqa: E402

CANONICAL = ROOT / "runs/quality/paper2_formula_revision_001/revision_007/manuscript_source.zip"
OLD = baseline.OLD
SAVED = baseline.saved
WIDTH = 178.0
Plate = tuple[Figure, list[Axes], list[dict[str, Any]], dict[str, Any], list[Path]]


def position(ax: Axes, bounds: tuple[float, float, float, float], height: float) -> None:
    """Position an axes in millimetres on the fixed-width figure canvas."""
    x, y, width, size = bounds
    ax.set_position((x / WIDTH, y / height, width / WIDTH, size / height))


def point_fingerprint(axes: list[Axes]) -> list[list[str]]:
    """Bind every plotted collection's coordinates and masks, independent of styling."""
    result = []
    for ax in axes:
        row = []
        for artist in ax.collections:
            if isinstance(artist, PathCollection):
                points = artist.get_offsets()
                row.append(
                    hashlib.sha256(
                        np.asarray(points, dtype=np.float64).tobytes()
                        + np.ma.getmaskarray(points).tobytes()
                    ).hexdigest()
                )
        result.append(row)
    return result


def compact_five(plate: Plate, context_file: Path) -> tuple[Plate, dict[str, Any]]:
    """Add all observed recipient cells as context beneath the unchanged atom transport."""
    fig, axes, groups, stats, sources = plate
    original = point_fingerprint(axes)
    height = 140.0
    fig.set_size_inches(WIDTH / 25.4, height / 25.4)
    bindings = json.loads((SAVED.COMMON / "input_bindings.json").read_text())
    raw_path = ROOT / bindings["target_rows"]["path"]
    if file_digest(raw_path) != bindings["target_rows"]["sha256"]:
        raise ValueError("Observed target coordinates no longer match the frozen input.")
    with np.load(raw_path, allow_pickle=False) as raw:
        cells = raw["coordinates"].copy()
    atom_path = SAVED.COMMON / "inputs/target_atoms.npz"
    with np.load(atom_path, allow_pickle=False) as raw:
        labels, atom_xy = raw["cluster_ids"], raw["coordinates"]
    if cells.shape != (84172, 2) or labels.shape != (84172,):
        raise ValueError("Unexpected native-cell/atom membership dimensions.")
    counts = np.bincount(labels, minlength=300)
    recovered = np.column_stack(
        [np.bincount(labels, weights=cells[:, axis], minlength=300) / counts for axis in range(2)]
    )
    np.testing.assert_allclose(recovered, atom_xy, atol=1e-8, rtol=0)
    frame = json.loads((SAVED.REFERENCE / "input_bindings.json").read_text())["target"]
    origin = np.array([frame["native_x_extent"][0], frame["native_y_extent"][0]])
    context = (cells - origin) / frame["native_frame_diagonal"]
    all_points = np.vstack(
        [
            context,
            *[
                np.asarray(c.get_offsets())
                for ax in axes[:3]
                for c in ax.collections
                if isinstance(c, PathCollection) and len(c.get_offsets())
            ],
        ]
    )
    pad = np.ptp(all_points, axis=0) * 0.015
    low, high = all_points.min(0) - pad, all_points.max(0) + pad
    for i, ax in enumerate(axes[:3]):
        position(ax, (10 + 57 * i, 82, 47, 47), height)
        ax.set(
            xlim=(low[0], high[0]),
            ylim=(low[1], high[1]),
            xticks=[0.05, 0.35, 0.65],
            yticks=[0.05, 0.35, 0.65],
        )
        for artist in ax.collections:
            if isinstance(artist, PathCollection):
                artist.set_sizes(artist.get_sizes() * 1.5)
        ax.scatter(
            context[:, 0],
            context[:, 1],
            s=0.08,
            c="#AEB8C0",
            alpha=0.12,
            linewidths=0,
            rasterized=True,
            zorder=-5,
        )
    for i, ax in enumerate(axes[3:]):
        position(ax, (36 + 84 * i, 15, 48, 35), height)
        ax.set_ylabel("Configuration", fontsize=6)
    colorbar = next(ax for ax in fig.axes if ax not in axes)
    position(colorbar, (42, 67, 94, 1.6), height)
    for legend in fig.legends:
        legend.remove()
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker=".",
                color="#AEB8C0",
                lw=0,
                markersize=3,
                label="Target cells · background",
            ),
            Line2D(
                [],
                [],
                marker="o",
                mfc="none",
                mec=baseline.GRAY,
                lw=0,
                markersize=3,
                label="Target atoms · n = 300",
            ),
            Line2D(
                [], [], marker="x", color=baseline.INK, lw=0, markersize=4, label="Target reference"
            ),
            Line2D(
                [],
                [],
                marker="o",
                mfc="white",
                mec=baseline.RUST,
                color=baseline.RUST,
                lw=0.5,
                markersize=3,
                label="Query prediction and error",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=4,
        fontsize=5.8,
        columnspacing=1.1,
        handlelength=1.1,
    )
    after = point_fingerprint(axes)
    assert all(after[i][: len(original[i])] == original[i] for i in range(len(axes)))
    assert all(len(after[i]) == len(original[i]) + 1 for i in range(3))
    change = {
        "raw_context_cells": 84172,
        "transport_atoms_per_side": 300,
        "aggregation_centroid_max_difference": float(np.max(np.abs(recovered - atom_xy))),
        "all_original_collection_coordinates_unchanged": True,
        "common_limits": [low.tolist(), high.tolist()],
        "aspect": "equal",
        "rasterized_layer": "Only all observed target-cell context dots",
        "context_marker_area_pt2": 0.08,
        "context_alpha": 0.12,
        "old_marker_area_multiplier": 1.5,
        "height_mm": height,
    }
    return (fig, axes, groups, stats, [*sources, raw_path, atom_path]), change


def compact_six(plate: Plate, context_file: Path) -> tuple[Plate, dict[str, Any]]:
    """Use the same complete native reference frame for all four graph arms."""
    fig, axes, groups, stats, sources = plate
    original = point_fingerprint(axes)
    old_limits = [list(axes[0].get_xlim()), list(axes[0].get_ylim())]
    points = np.vstack(
        [
            np.asarray(c.get_offsets())
            for c in axes[0].collections
            if isinstance(c, PathCollection) and len(c.get_offsets())
        ]
    )
    assert points.shape == (384, 2)
    with np.load(context_file, allow_pickle=False) as raw:
        context = raw["dlpfc_target_xy"].copy()
    assert context.shape == (3454, 2)
    low, high = context.min(0) - 1, context.max(0) + 1
    assert np.all((points >= low) & (points <= high))
    height = 115.0
    fig.set_size_inches(WIDTH / 25.4, height / 25.4)
    marker_factor = 1.4 * ((np.ptp(points[:, 0]) + 2) / (high[0] - low[0])) ** 2
    for i, ax in enumerate(axes[:4]):
        position(ax, (10 + 42 * i, 76, 34, 33), height)
        ax.set(
            xlim=(low[0], high[0]), ylim=(low[1], high[1]), xticks=[0, 32, 64], yticks=[0, 28, 56]
        )
        ax.set_ylabel("y (array pitches)", fontsize=6)
        for text in ax.texts:
            if text.get_gid() == "panel_label":
                text.set_position((0, 1.07))
        for artist in ax.collections:
            if isinstance(artist, PathCollection):
                artist.set_sizes(np.maximum(artist.get_sizes() * marker_factor, 2.5))
        ax.scatter(
            context[:, 0],
            context[:, 1],
            s=2.3,
            c="#D8DFE5",
            alpha=0.6,
            linewidths=0,
            rasterized=True,
            zorder=-5,
        )
    for ax, bounds in zip(
        axes[4:], ((20, 13, 37, 25), (80, 13, 37, 25), (139, 13, 32, 25)), strict=True
    ):
        position(ax, bounds, height)
    for ax, label in zip(
        axes[4:], ("Path domains", "Donor / direction", "Initialization"), strict=True
    ):
        ax.set_ylabel(label, fontsize=6)
    colorbar = next(ax for ax in fig.axes if ax not in axes)
    position(colorbar, (55, 52, 68, 1.6), height)
    fig.legends[0].set_bbox_to_anchor((0.5, 0.002))
    fig.legends[1].set_bbox_to_anchor((0.99, 51.5 / height))
    fig.legend(
        handles=[
            Line2D([], [], marker=".", c="#C5D0D8", lw=0, markersize=3, label="Observed spots"),
            Line2D(
                [], [], marker="o", mfc="white", mec="#8D9FA9", lw=0, markersize=3, label="P/P only"
            ),
            Line2D(
                [],
                [],
                marker="^",
                mfc="white",
                mec=baseline.RUST,
                lw=0,
                markersize=3,
                label="Arm only",
            ),
            Line2D([], [], marker="o", c=baseline.GRAY, lw=0, markersize=2.5, label="Neither"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 65 / height),
        fontsize=5.7,
        ncol=4,
        handlelength=1.0,
        columnspacing=2,
    )
    after = point_fingerprint(axes)
    assert all(after[i][: len(original[i])] == original[i] for i in range(len(axes)))
    spans = np.ptp(points, axis=0)
    old_area = np.diff(old_limits[0])[0] * np.diff(old_limits[1])[0]
    change = {
        "receiver_endpoints_per_arm": 384,
        "observed_recipient_spots": 3454,
        "limits_before": old_limits,
        "common_full_native_limits": [low.tolist(), high.tolist()],
        "aspect": "equal",
        "all_four_views_same_limits_scale_marker_size": True,
        "point_bounding_box_fraction_before": float(np.prod(spans) / old_area),
        "point_bounding_box_fraction_after": float(np.prod(spans) / np.prod(high - low)),
        "observed_context_bounding_box_fraction": float(
            np.prod(np.ptp(context, axis=0)) / np.prod(high - low)
        ),
        "all_original_collection_coordinates_unchanged": True,
        "marker_area_multiplier": float(marker_factor),
        "minimum_endpoint_marker_area_pt2": 2.5,
        "native_context_role": (
            "All 3,454 native observed spots in every arm; colored points remain "
            "only the original sampled endpoints"
        ),
        "height_mm": height,
    }
    groups = [{"id": "full_native_maps", "panels": list("abcd")}]
    return (
        fig,
        axes,
        groups,
        stats,
        [*sources, context_file, context_file.with_name("native_context_binding.json")],
    ), change


def compact_seven(plate: Plate, context_file: Path) -> tuple[Plate, dict[str, Any]]:
    """Give native tissue context to sparse inputs and target-frame outputs."""
    fig, axes, groups, stats, sources = plate
    original = point_fingerprint(axes)
    height = 150.0
    fig.set_size_inches(WIDTH / 25.4, height / 25.4)
    for ax, bounds in zip(
        axes[:4],
        ((8, 112, 76, 31), (98, 112, 76, 31), (8, 69, 76, 31), (98, 69, 76, 31)),
        strict=True,
    ):
        position(ax, bounds, height)
        for artist in ax.collections:
            if isinstance(artist, PathCollection):
                artist.set_sizes(artist.get_sizes() * 1.5)
    info, _ = OLD.mosta_inputs()
    with np.load(context_file, allow_pickle=False) as raw:
        source = raw["mosta_source_xy"][raw["mosta_source_window"]]
        target = raw["mosta_target_xy"][raw["mosta_target_window"]]
    source_context = OLD.display_xy(source, info["arrays"]["source_xy"])
    target_context = OLD.display_xy(target, info["arrays"]["target_xy"])
    for ax, context in zip(
        axes[:4], (source_context, target_context, target_context, target_context), strict=True
    ):
        ax.scatter(
            context[:, 0],
            context[:, 1],
            s=0.55,
            c="#B8C3CC",
            alpha=0.35,
            linewidths=0,
            rasterized=True,
            zorder=-5,
        )
    source_low = source_context.min(0) - 2
    source_high = source_context.max(0) + 2
    target_ratio = 208 / 82
    center = (source_low + source_high) / 2
    width = max(source_high[0] - source_low[0], (source_high[1] - source_low[1]) * target_ratio)
    span = np.array([width, width / target_ratio])
    source_low, source_high = center - span / 2, center + span / 2
    source_zoom = 208 / width
    position(axes[0], (8, 112, 76, 31), height)
    axes[0].set(
        xlim=(source_low[0], source_high[0]),
        ylim=(source_low[1], source_high[1]),
        xticks=[0, 50, 100],
        yticks=[0, 20, 40],
        xlabel=(
            "Display x (stored units)\n" f"E9.5 source · 192 endpoints · zoom × {source_zoom:.2f}"
        ),
    )
    position(axes[4], (22, 25, 148, 17), height)
    decorations = [ax for ax in fig.axes if ax not in axes]
    assert len(decorations) == 2
    region_legend, footer = decorations
    region_legend.set_position((0, 0, 1, 1))
    region_legend.set_ylim(0, height)
    for label in region_legend.texts:
        x, y = label.get_position()
        label.set_position((x, y - 9))
    for artist in region_legend.collections:
        offsets = np.asarray(artist.get_offsets()).copy()
        offsets[:, 1] -= 9
        artist.set_offsets(offsets)
    region_legend.scatter([135], [51], s=12, c="#B8C3CC", lw=0)
    region_legend.text(137.5, 51, "Observed window", fontsize=6.1, va="center", color=baseline.INK)
    position(footer, (8, 1, 164, 14), height)
    after = point_fingerprint(axes)
    assert all(after[i][: len(original[i])] == original[i] for i in range(len(axes)))
    change = {
        "source_endpoints": 192,
        "target_endpoints": 192,
        "all_collection_coordinates_unchanged": True,
        "target_and_output_limits_unchanged": True,
        "source_context_limits": [source_low.tolist(), source_high.tolist()],
        "source_isotropic_zoom_relative_to_target": float(source_zoom),
        "target_and_methods_shared_scale": True,
        "source_context_rows": len(source_context),
        "target_context_rows": len(target_context),
        "context_rule": "Observed x-median window coordinates; gray is not a transport prediction",
        "rigid_display_transform_unchanged": True,
        "marker_area_multiplier": 1.5,
        "height_mm": height,
        "footer_boundary_results_retained": True,
    }
    groups = [{"id": "inputs", "panels": ["a", "b"]}, {"id": "transport", "panels": ["c", "d"]}]
    return (
        fig,
        axes,
        groups,
        stats,
        [*sources, context_file, context_file.with_name("native_context_binding.json")],
    ), change


def main() -> None:
    """Export an isolated compact preview; canonical manuscript assets remain frozen."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--edition", type=int, required=True)
    parser.add_argument("--figure-skill-scripts", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.figure_skill_scripts))
    from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

    run = args.run_directory.resolve()
    if not run.is_relative_to(ROOT / "runs/figures"):
        raise ValueError("Expected an authorized project figure directory.")
    output = run / f"edition_{args.edition:03}"
    output.mkdir(exist_ok=False)
    context_file = run / "inputs/native_context.npz"
    context_binding = json.loads(context_file.with_name("native_context_binding.json").read_text())
    if file_digest(context_file) != context_binding["cache_sha256"]:
        raise ValueError("Native context coordinates differ from their verified extraction.")
    plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none", "pdf.fonttype": 42})
    for number, draw, compact in (
        (5, baseline.figure_five, compact_five),
        (6, baseline.figure_six, compact_six),
        (7, SAVED.figure_seven, compact_seven),
    ):
        original = draw()
        frozen_statistics = json.dumps(original[3], sort_keys=True)
        with ZipFile(CANONICAL) as archive:
            if number in (5, 6):
                frozen = json.loads(
                    archive.read(f"figure_records/figure_{number:02}/display_values.json")
                )
                assert frozen == original[3], "Original figure statistics drifted."
        plate, changes = compact(original, context_file)
        fig, axes, groups, stats, sources = plate
        assert json.dumps(stats, sort_keys=True) == frozen_statistics
        alignment = require_matplotlib_panel_alignment(
            fig,
            axes=axes,
            panel_ids=list("abcde" if number in (5, 7) else "abcdefg"),
            row_groups=groups,
            require_panel_labels=True,
            strict=True,
        )
        caption = baseline.CAPTIONS[number] if number in (5, 6) else SAVED.CAPTIONS["7"]
        if number == 5:
            caption += ""
        if number == 6:
            caption += ""
        if number == 7:
            caption += ""
        target = output / f"figure_{number:02}"
        save_publication_figure(
            fig,
            target,
            root=ROOT,
            figure_id=f"fig_{number:02}",
            profile=OLD.ev.PROFILE,
            sources=list(
                dict.fromkeys(
                    [
                        *sources,
                        Path(baseline.__file__),
                        Path(SAVED.__file__),
                        Path(OLD.__file__),
                        CANONICAL,
                    ]
                )
            ),
            plot_script=Path(__file__),
            metadata={
                "dataset_kind": "Previously frozen tissue alignment plans",
                "repeat_unit": "Original donor pairs; all starts/queries retain original roles",
                "sample_size": (
                    "All original endpoint, atom, query and configuration counts retained"
                ),
                "metrics": (
                    "Original reference errors, coverage, displacement and "
                    "regional/molecular scores"
                ),
                "statistics": stats,
                "data_selection": "No endpoint, method or unfavorable readout removed",
                "transforms": (
                    "Equal aspect and original coordinate transforms; full native shared "
                    "frame in Fig. 6; explicitly labelled source-only zoom in Fig. 7"
                ),
                "axes_units": "Unchanged; array pitches or uncalibrated stored units as labelled",
                "caption": caption,
                "visual_changes": changes,
                "scope": "Local preview; no new alignment fits or new independent validation",
            },
        )
        (target / "alignment.json").write_text(json.dumps(alignment, indent=2) + "\n")
        (target / "display_values.json").write_text(json.dumps(stats, indent=2) + "\n")
        (target / "visual_changes.json").write_text(json.dumps(changes, indent=2) + "\n")
        for suffix in (".pdf", ".svg", ".png"):
            if not (target / f"fig_{number:02}{suffix}").is_file():
                raise RuntimeError(f"Required publication export was not produced: {suffix}")
        fig.savefig(output / f"figure_{number:02}_preview.png", dpi=300, bbox_inches=None)
        plt.close(fig)
        print(
            json.dumps({"figure": number, "output": target.relative_to(ROOT).as_posix()}),
            flush=True,
        )


if __name__ == "__main__":
    main()
