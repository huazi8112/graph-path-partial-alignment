# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Redraw the frozen MERFISH plate as main Fig. 4 without rescoring any plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))
sys.path.insert(0, str(ROOT / "code/scripts/figure_qa"))

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

WIDTH, HEIGHT = 178.0, 138.0
FROZEN = ROOT / "runs/figures/other/merfish_deepst_design_020"
DESIGN = ROOT / "code/configs/manuscript_visual_unification.json"
TOKENS = json.loads(DESIGN.read_text(encoding="utf-8"))
INK = TOKENS["palette"]["ink"]
ERROR_INK = "#303740"
CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "source_x_position", TOKENS["source_coordinate_cmap"], N=257
)
EXPECTED = {
    "displayed_arrays.npz": "09ba6e2c9f34dd054bd696e46df70b29101c18c49503a937532e4aa95cdce555",
    "readback.json": "4e7ef2a6751047034023781abb93720c8764c44c4ea125ed1f11fe60eff5d1fc",
    "artwork/figure_manifest.json": (
        "1951a61773dc5593668741cdfe00d2d16291ae2c22405625aa25ff29c89c3905"
    ),
}
METHODS = (
    "expression_ot",
    "gw",
    "partial_fgw_025",
    "partial_fgw_050",
    "partial_fgw_075",
    "paste2_native_model",
)
NAMES = (
    "Expression OT",
    "GW",
    "FGW 0.25",
    "FGW 0.50 /\nPASTE2 common",
    "FGW 0.75",
    "PASTE2 native",
    "Feasible initial",
)
MAP_NAMES = ("Feasible initial", "FGW 0.50", "Expression OT")
COLORS = [
    TOKENS["palette"]["reference"],
    *[TOKENS["palette"]["mismatch"]] * 5,
    TOKENS["palette"]["teal"],
]
CAPTION = ""


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _array_record(value: NDArray[Any]) -> dict[str, Any]:
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256_c_bytes": hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest(),
    }


def _load_frozen(run: Path) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    for relative, digest in EXPECTED.items():
        if file_digest(FROZEN / relative) != digest:
            raise ValueError(f"Frozen source changed: {relative}")
    manifest = json.loads((FROZEN / "artwork/figure_manifest.json").read_text(encoding="utf-8"))
    for name in ("fig_05.pdf", "fig_05.svg", "fig_05.png"):
        assert file_digest(FROZEN / "artwork" / name) == manifest["outputs"][name]
    stats = json.loads((FROZEN / "readback.json").read_text(encoding="utf-8"))
    keep = {
        "context_display",
        "reference_display",
        "source_color",
        "approved_rgba",
        "approved_extent",
        "approved_support",
        "approved_colors",
        "approved_groups",
        "approved_layers",
        "approved_coordinates",
        "approved_display_coordinates",
        "target_cells",
        "approved_provider_ids",
        *[f"map_{i}_{suffix}" for i in range(3) for suffix in ("display", "prediction", "errors")],
        *[
            f"{track}_{suffix}"
            for track in ("supplied_100", "supplied_075")
            for suffix in ("common_errors", "coverage", "indices")
        ],
        *[
            f"{track}_{method}_all_errors"
            for track in ("supplied_100", "supplied_075")
            for method in (*METHODS, "paste2_common")
        ],
    }
    arrays: dict[str, NDArray[Any]] = {}
    records = {}
    with np.load(FROZEN / "displayed_arrays.npz", allow_pickle=False) as archive:
        for key in archive.files:
            value = archive[key]
            records[key] = _array_record(value)
            if key in keep:
                value.setflags(write=False)
                arrays[key] = value
    assert keep == set(arrays)
    assert arrays["context_display"].shape == (84172, 2)
    assert arrays["approved_provider_ids"].shape == (84172,)
    np.testing.assert_array_equal(arrays["approved_coordinates"], arrays["target_cells"])
    np.testing.assert_array_equal(arrays["approved_display_coordinates"], arrays["context_display"])
    assert arrays["reference_display"].shape == (13, 2)
    assert len(np.unique(arrays["approved_provider_ids"])) == 84172
    readouts = {(row["track"], row["method"]): row for row in stats["original_selected_readouts"]}
    for i, name in enumerate(MAP_NAMES):
        assert arrays[f"map_{i}_display"].shape == (300, 2)
        assert arrays[f"map_{i}_prediction"].shape == (13, 2)
        np.testing.assert_array_equal(arrays[f"map_{i}_errors"], stats[name]["errors"])
    for track, count in (("supplied_100", 13), ("supplied_075", 9)):
        indices = arrays[f"{track}_indices"]
        assert len(indices) == count
        assert indices.tolist() == stats["common_sets"][track]["forward_reference_indices"]
        np.testing.assert_array_equal(
            arrays[f"{track}_partial_fgw_050_all_errors"],
            arrays[f"{track}_paste2_common_all_errors"],
        )
        for row, method in enumerate(METHODS):
            np.testing.assert_array_equal(
                arrays[f"{track}_common_errors"][row],
                arrays[f"{track}_{method}_all_errors"][indices],
            )
            assert arrays[f"{track}_coverage"][row] == readouts[track, method]["covered_forward"]
            np.testing.assert_allclose(
                arrays[f"{track}_common_errors"][row].mean(),
                readouts[track, method]["common_forward_mean"],
                rtol=0,
                atol=1e-16,
            )
    assert f"{readouts['supplied_075', 'expression_ot']['common_forward_mean']:.3f}" == "0.090"
    _write(
        run / "qa/frozen_array_identity.json",
        {
            "status": "PASS",
            "file_sha256": EXPECTED,
            "all_archived_arrays": records,
            "loaded_for_render": sorted(arrays),
            "new_fits": 0,
            "prediction_or_distance_recomputation": False,
            "statistics": "Read from archived JSON; arithmetic mean cross-check only",
            "duplicate_plan_verification": stats["duplicate_display_binding"],
            "duplicate_limit": "Inherited exact-plan check; frozen per-query equality rechecked",
            "large_arrays_copied_to_run": False,
        },
    )
    return arrays, stats


def _text(fig: Figure, x: float, y: float, value: str, **kwargs: Any) -> Text:
    return fig.text(
        x / WIDTH, y / HEIGHT, value, fontsize=kwargs.pop("fontsize", 6.5), color=INK, **kwargs
    )


def _key(fig: Figure, x: float, y: float, label: str, color: Any) -> None:
    fig.add_artist(
        Rectangle(
            (x / WIDTH, (y - 0.8) / HEIGHT),
            1.8 / WIDTH,
            1.8 / HEIGHT,
            transform=fig.transFigure,
            fc=color,
            ec="none",
        )
    )
    _text(fig, x + 2.5, y, label, va="center")


def _compose(arrays: dict[str, NDArray[Any]], stats: dict[str, Any]) -> tuple[Figure, list[Axes]]:
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    axes = []
    low, high = np.asarray(stats["square_common_limits"])
    for i, x in enumerate((3.0, 63.0, 123.0)):
        ax = fig.add_axes((x / WIDTH, 73 / HEIGHT, 52 / WIDTH, 52 / HEIGHT), label="abc"[i])
        _text(fig, x, 135, "abc"[i], fontsize=9, weight="bold", gid="panel_label")
        _text(fig, x + 26, 134.5, MAP_NAMES[i], ha="center", fontsize=7.5, weight="bold")
        summary = f"Mean error {stats[MAP_NAMES[i]]['mean_error']:.4f}"
        if i < 2:
            objective = stats["objective_initial" if i == 0 else "objective_selected"]
            summary += f" · F {objective:.5f}"
        _text(fig, x + 26, 130.5, summary, ha="center")
        if i == 1:
            _text(
                fig,
                x + 26,
                126.7,
                f"vs a: objective {stats['objective_change_percent']:.1f}%; "
                f"error {stats['error_ratio']:.1f}×",
                ha="center",
                weight="bold",
            )
        ax.imshow(
            arrays["approved_rgba"],
            extent=arrays["approved_extent"],
            origin="lower",
            interpolation="nearest",
            zorder=0,
            gid="approved_tissue_context",
        )
        cells = arrays["context_display"]
        ax.scatter(
            cells[:, 0],
            cells[:, 1],
            s=0.035,
            c=arrays["approved_colors"],
            lw=0,
            rasterized=True,
            zorder=0.1,
            gid="observed_cells",
        )
        ax.contour(
            arrays["approved_support"],
            levels=[0.5],
            extent=arrays["approved_extent"],
            origin="lower",
            colors=["#C0BDB7"],
            linewidths=0.35,
            zorder=0.2,
        )
        bary = arrays[f"map_{i}_display"]
        ax.scatter(
            bary[:, 0],
            bary[:, 1],
            s=4.7,
            c=arrays["source_color"],
            cmap=CMAP,
            vmin=0,
            vmax=1,
            lw=0.20,
            ec="white",
            zorder=3,
            gid="source_barycenters",
        )
        predictions, refs = arrays[f"map_{i}_prediction"], arrays["reference_display"]
        ax.add_collection(
            LineCollection(
                np.stack([predictions, refs], axis=1),
                colors=ERROR_INK,
                linewidths=0.70,
                alpha=0.78,
                zorder=4,
                capstyle="round",
                gid="reference_error_vectors",
            )
        )
        ax.scatter(
            predictions[:, 0],
            predictions[:, 1],
            s=5.88,
            fc="white",
            ec=ERROR_INK,
            lw=0.65,
            zorder=5,
            gid="query_predictions",
        )
        ax.scatter(
            refs[:, 0],
            refs[:, 1],
            s=5.88,
            c=ERROR_INK,
            marker="x",
            lw=0.65,
            zorder=5,
            gid="structural_references",
        )
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal", xticks=[], yticks=[])
        ax.set_axis_off()
        if i == 0:
            start = low + [0.025, 0.018]
            ax.plot([start[0], start[0] + 0.1], [start[1]] * 2, c=INK, lw=0.8, zorder=7)
            ax.text(
                start[0],
                start[1] + 0.012,
                "0.1 frame diagonal",
                fontsize=6.5,
                va="bottom",
                color=INK,
            )
        axes.append(ax)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="x",
                color=ERROR_INK,
                lw=0,
                markersize=2.5,
                markeredgewidth=0.65,
                label="Reference",
            ),
            Line2D(
                [],
                [],
                marker="o",
                mfc="white",
                mec=ERROR_INK,
                color=ERROR_INK,
                lw=0.70,
                markersize=2.1,
                markeredgewidth=0.65,
                label="Prediction / error",
            ),
        ],
        loc="center left",
        bbox_to_anchor=(0, 70 / HEIGHT),
        frameon=False,
        ncol=2,
        fontsize=6.5,
        handletextpad=0.3,
        columnspacing=0.8,
        handlelength=1.1,
    )
    _text(fig, 132, 70, "Source x · normalized position", ha="center", va="center")
    cax = fig.add_axes((153 / WIDTH, 69.3 / HEIGHT, 20 / WIDTH, 1.6 / HEIGHT))
    cax.imshow(np.linspace(0, 1, 256)[None], cmap=CMAP, aspect="auto", interpolation="nearest")
    cax.set(xticks=[], yticks=[])
    cax.set_axis_off()
    _text(fig, 151, 70, "0", ha="right", va="center")
    _text(fig, 175, 70, "1", ha="left", va="center")
    _text(fig, 89, 65.5, "Atlas context (STalign transfer)", ha="center", weight="bold")
    region_labels = [
        "Cortex",
        "Hippocampus",
        "Thalamus",
        "Hypothalamus",
        "Striatum",
        "Pallidum",
        "Olfactory",
        "Subplate",
        "Fiber tracts",
        "Ventricles",
        "Unassigned",
    ]
    for i, label in enumerate(region_labels):
        color = arrays["approved_colors"][np.flatnonzero(arrays["approved_groups"] == i)[0]]
        _key(fig, 9 + (i % 6) * 28, 61.7 - (i // 6) * 3.8, label, color)
    _text(fig, 48, 53.9, "Cortical layers", ha="right", va="center")
    for i, label in enumerate(("1", "2/3", "4", "5", "6a", "6b")):
        color = arrays["approved_colors"][np.flatnonzero(arrays["approved_layers"] == i)[0]]
        _key(fig, 51 + 12 * i, 53.9, label, color)
    readouts = {(r["track"], r["method"]): r for r in stats["original_selected_readouts"]}
    for i, (x, track, count) in enumerate(((39.0, "supplied_100", 13), (108.0, "supplied_075", 9))):
        ax = fig.add_axes((x / WIDTH, 10 / HEIGHT, 45 / WIDTH, 32 / HEIGHT), label="de"[i])
        _text(
            fig, 3 if i == 0 else 105, 48.5, "de"[i], fontsize=9, weight="bold", gid="panel_label"
        )
        _text(
            fig,
            x + 22.5,
            48.5,
            f"Mass {1 if i == 0 else 0.75} · {count} common queries",
            ha="center",
            fontsize=7.5,
            weight="bold",
        )
        for row in range(7):
            if row == 6 and i:
                ax.text(
                    0.30, row, "Not compared", ha="center", va="center", fontsize=6.5, color=INK
                )
                continue
            if row == 6:
                values = arrays["map_0_errors"]
                mean = stats["Feasible initial"]["mean_error"]
            else:
                values = arrays[f"{track}_common_errors"][row]
                mean = readouts[track, METHODS[row]]["common_forward_mean"]
            ax.hlines(row, 0, mean, color=COLORS[row], lw=1.25, zorder=1)
            ax.scatter(
                values,
                row + np.linspace(-0.20, 0.20, len(values)),
                s=5.5,
                color=COLORS[row],
                alpha=0.60,
                lw=0,
                zorder=2,
            )
            ax.scatter([mean], [row], s=21, c=COLORS[row], marker="D", ec="white", lw=0.3, zorder=3)
            y = 10 + (6.5 - row) / 7 * 32
            _text(fig, 96 if i == 0 else 164, y, f"{mean:.3f}", ha="right", va="center")
            if i:
                coverage = arrays[f"{track}_coverage"][row]
                _text(fig, 177, y, f"{coverage}/13", ha="right", va="center")
        ax.set(
            xlim=(0, 0.62),
            ylim=(6.5, -0.5),
            xticks=[0, 0.2, 0.4, 0.6],
            yticks=range(7),
            yticklabels=NAMES if i == 0 else [""] * 7,
            xlabel="Landmark localization error\n(fraction of frame diagonal)",
        )
        ax.tick_params(axis="both", labelsize=6.5, width=0.5, length=2, pad=2, colors=INK)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.label.set_fontsize(6.5)
        ax.set_ylabel("Configuration", fontsize=6.5)
        ax.yaxis.label.set_visible(False)
        if i == 0:
            ax.axvline(
                stats["Feasible initial"]["mean_error"],
                color=COLORS[-1],
                lw=0.8,
                ls=(0, (2, 2)),
                alpha=0.8,
                zorder=0,
            )
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(TOKENS["palette"]["frame"])
        ax.spines["bottom"].set_linewidth(0.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=TOKENS["palette"]["grid"], lw=0.4, ls=(0, (2, 3)))
        axes.append(ax)
    _text(fig, 38, 44, "Configuration", ha="right")
    _text(fig, 96, 44, "Mean (13)", ha="right")
    _text(fig, 164, 44, "Mean (9)", ha="right")
    _text(fig, 177, 44, "Covered", ha="right")
    return fig, axes


def _render_qa(fig: Figure, axes: list[Axes], arrays: dict[str, NDArray[Any]], run: Path) -> None:
    fig.canvas.draw()
    assert isinstance(fig.canvas, FigureCanvasAgg)
    renderer = fig.canvas.get_renderer()
    text_records = []
    for text in fig.findobj(Text):
        if isinstance(text, Text) and text.get_visible() and text.get_text():
            box = text.get_window_extent(renderer)
            record = {
                "text": text.get_text(),
                "size_pt": text.get_fontsize(),
                "bbox_pixels": list(box.bounds),
            }
            text_records.append(record)
            assert float(text.get_fontsize()) >= 6.5
            assert box.x0 >= -0.2 and box.y0 >= -0.2
            assert box.x1 <= fig.bbox.x1 + 0.2 and box.y1 <= fig.bbox.y1 + 0.2
    _write(
        run / "qa/text_bounds.json",
        {
            "status": "PASS",
            "records": text_records,
            "limit": "Canvas bounds; text-to-data occlusion still requires visual review",
        },
    )
    geometry = []
    for i, ax in enumerate(axes[:3]):
        roles = {artist.get_gid(): artist for artist in ax.collections}
        points = roles["source_barycenters"]
        vectors = roles["reference_error_vectors"]
        assert len(roles["observed_cells"].get_offsets()) == 84172
        assert len(points.get_offsets()) == 300
        assert isinstance(vectors, LineCollection) and len(vectors.get_segments()) == 13
        assert points.get_zorder() < vectors.get_zorder() < roles["query_predictions"].get_zorder()
        np.testing.assert_array_equal(points.get_offsets(), arrays[f"map_{i}_display"])
        np.testing.assert_array_equal(points.get_array(), arrays["source_color"])
        assert all(
            len(roles[k].get_offsets()) == 13
            for k in ("query_predictions", "structural_references")
        )
        geometry.append(
            {
                "panel": "abc"[i],
                "cells": 84172,
                "foreground": 300,
                "vectors": 13,
                "draw_order": [3, 4, 5],
                "status": "PASS",
            }
        )
    _write(run / "qa/draw_geometry.json", geometry)
    require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=list("abcde"),
        row_groups=[
            {"id": "spatial_maps", "panels": list("abc")},
            {"id": "common_errors", "panels": list("de")},
        ],
        strict=True,
        json_out=run / "qa/panel_alignment.json",
    )


def main() -> None:
    """Allocate a new figure version and export only frozen displayed evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run = new_artifact_directory(ROOT, "figures", "main_merfish_unified")
    (run / "qa").mkdir()
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    arrays, stats = _load_frozen(run)
    identity = {key: _array_record(value) for key, value in arrays.items()}
    profile = replace(
        load_profile(),
        name="manuscript_unified",
        double_width_mm=WIDTH,
        min_font_pt=6.5,
        body_font_pt=7,
        tick_font_pt=6.5,
        panel_font_pt=9,
        max_font_pt=9,
        preview_dpi=450,
    )
    set_publication_style(profile)
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig, axes = _compose(arrays, stats)
    _render_qa(fig, axes, arrays, run)
    save_publication_figure(
        fig,
        run / "artwork",
        root=ROOT,
        figure_id="fig_04",
        profile=profile,
        sources=[FROZEN / name for name in EXPECTED] + [FROZEN / "artwork/fig_05.pdf"],
        plot_script=Path(__file__),
        config_path=DESIGN,
        metadata={
            "dataset_kind": "Natural MERFISH development pair",
            "repeat_unit": "One S2R3-to-S2R2 pair; technical structural queries",
            "sample_size": "84,172 measured target cells; 300 atoms; 13/9 common queries",
            "metrics": "Archived FGW objective, forward reference errors and coverage",
            "statistics": stats,
            "data_selection": "All frozen evidence and configurations retained",
            "transforms": "Archived display frame reused exactly; equal aspect",
            "axes_units": "Fraction of target frame diagonal",
            "caption": CAPTION,
            "render_changes": {
                "source_gradient": TOKENS["source_coordinate_cmap"],
                "text": "Arial; ink #111827; 6.5 pt minimum; compact grouped atlas legend",
                "atlas": "Exact approved RGBA, cell colors and support; no global adjustments",
                "error_vectors": {"color": ERROR_INK, "width_pt": 0.70, "alpha": 0.78},
                "row_shading": False,
                "quantitative_colors": COLORS,
                "glyphs": "300 foreground dots and all 13 vectors in every spatial panel",
            },
            "evidence_contract": {
                "question": "Does a lower FGW objective ensure lower structural reference error?",
                "claim": (
                    "The selected saved FGW plan improves objective but worsens reference error"
                ),
                "archetype": "Image plate + quant",
                "panel_roles": {
                    "a": "Feasible witness",
                    "b": "Objective/error disagreement",
                    "c": "Expression control",
                    "d": "All full-mass configurations",
                    "e": "Partial-mass common-query and coverage boundary",
                },
                "scope": "Development illustration; transferred atlas is display only",
            },
        },
    )
    export_checks = json.loads((run / "artwork/figure_manifest.json").read_text(encoding="utf-8"))[
        "checks"
    ]
    if any(check["status"] == "FAIL" for check in export_checks):
        raise ValueError("Export QA failed; retain the run and repair before adoption")
    fig.savefig(run / "figure_preview.png", dpi=300, facecolor="white", bbox_inches=None)
    plt.close(fig)
    assert identity == {key: _array_record(value) for key, value in arrays.items()}
    for relative, digest in EXPECTED.items():
        assert file_digest(FROZEN / relative) == digest
    _write(
        run / "qa/source_unchanged.json",
        {"status": "PASS", "frozen_sha256": EXPECTED, "loaded_array_identity_unchanged": True},
    )
    _write(
        run / "status.json",
        {"status": "rendered", "new_fits": 0, "run": run.relative_to(ROOT).as_posix()},
    )
    print(json.dumps({"run": run.relative_to(ROOT).as_posix(), "new_fits": 0}))


if __name__ == "__main__":
    main()
