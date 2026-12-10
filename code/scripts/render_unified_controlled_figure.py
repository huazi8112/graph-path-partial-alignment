# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Restyle main Figure 3 from sealed Figure 4 arrays; no fitting or rescoring.

The display and scientific semantics follow render_controlled_evidence_figure.py.
Only the archived NPZ/readback/manifest and visual configuration are read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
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
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as GraphicsPath  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.spatial import Delaunay  # type: ignore[import-untyped]  # noqa: E402

from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

OLD = ROOT / "runs/figures/other/controlled_evidence_design_013"
DESIGN = ROOT / "code/configs/manuscript_visual_unification.json"
REFERENCE = ROOT / "runs/figures/other/workflow_deepst_design_007/workflow_preview.png"
WIDTH, HEIGHT = 178.0, 150.0
BOXES: dict[str, tuple[float, float, float, float]] = {}
LABELS = [
    "Graph P/P",
    "Graph S/P",
    "Graph P/S",
    "Graph S/S",
    "Euclidean GW",
    "Row signature",
    "Expression OT",
    "Partial FGW",
    "PASTE2 native",
]
SELECTED = ["ambient_graph_gw", "target_restricted_graph_gw", "expression_ot", "paste2_native"]
CAPTION = ""


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _array_hash(array: NDArray[Any]) -> str:
    """Hash exact array bytes separately from its recorded dtype and shape."""
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def _load() -> tuple[dict[str, NDArray[Any]], dict[str, Any], dict[str, Any]]:
    """Read frozen display material only; reject incomplete archived dimensions."""
    with np.load(OLD / "displayed_arrays.npz", allow_pickle=False) as raw:
        arrays = {key: raw[key].copy() for key in raw.files}
    readback = _json(OLD / "readback.json")
    manifest = _json(OLD / "artwork/figure_manifest.json")
    if len(arrays) != 23 or any(
        arrays[key].shape != (9, 24) for key in ["heatmap_075", "heatmap_050"]
    ):
        raise ValueError("Expected all 23 sealed arrays, including both complete score grids")
    if arrays["parent_xy"].shape != (3632, 2) or arrays["target_xy"].shape != (192, 2):
        raise ValueError("Frozen native spatial dimensions changed")
    if arrays["mechanism_by_method"].tolist() != [[0, 24], [10, 14], [7, 17], [11, 13], [0, 24]]:
        raise ValueError("Archived objective classification changed")
    if arrays["paired_counts"].tolist() != [1, 17, 6]:
        raise ValueError("Archived paired classification changed")
    if readback["selected_spatial_methods"] != SELECTED or readback["new_fits"] != 0:
        raise ValueError("Expected the original prospectively fixed four-plan display")
    return arrays, readback, manifest


def _text(fig: Figure, x: float, y: float, label: str, **kwargs: Any) -> Text:
    return fig.text(x / WIDTH, y / HEIGHT, label, fontsize=kwargs.pop("fontsize", 6.5), **kwargs)


def _axes(fig: Figure, box: tuple[float, float, float, float], tag: str) -> Axes:
    x, y, w, h = box
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT), label=tag)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=6.5, length=1.5, width=0.4, pad=1.2)
    return ax


def _tag(ax: Axes, x: float, y: float, tag: str) -> None:
    if ax.figure is None:
        raise ValueError("Panel axes must be attached to a figure")
    ax.text(
        x / WIDTH,
        y / HEIGHT,
        tag,
        transform=ax.figure.transFigure,
        fontsize=9,
        weight="bold",
        gid="panel_label",
    )


def _heatmap(
    fig: Figure,
    values: NDArray[Any],
    means: list[float],
    design: dict[str, Any],
    *,
    tag: str,
    bottom: float,
    mass: str,
) -> Axes:
    """Draw all 216 cells; low-row numbers are display rounding only."""
    x, width, height = 35.0, 62.0, 22.4
    cmap = LinearSegmentedColormap.from_list("identity_mass", design["positive_cmap"])
    ax = _axes(fig, (x, bottom, width, height), tag)
    ticks = list(range(6)) + [6.7, 7.7, 8.7]
    for rows, edges in [(slice(0, 6), np.arange(7) - 0.5), (slice(6, 9), np.arange(4) + 6.2)]:
        for offset, columns in [(0.0, slice(0, 12)), (12.3, slice(12, 24))]:
            ax.pcolormesh(
                np.arange(13) - 0.5 + offset,
                edges,
                values[rows, columns],
                cmap=cmap,
                vmin=0,
                vmax=1,
                shading="flat",
                edgecolors="#CBD5E1",
                linewidth=0.2,
                rasterized=True,
            )
        ax.add_patch(
            Rectangle(
                (-0.5, float(edges[0])),
                24.3,
                float(edges[-1] - edges[0]),
                fc="none",
                ec=design["palette"]["frame"],
                lw=0.55,
                clip_on=False,
            )
        )
    for row in range(6):
        for col in range(24):
            xpos = col + (0.3 if col >= 12 else 0)
            ax.text(
                xpos,
                row,
                f"{values[row, col] * 100:.0f}",
                ha="center",
                va="center",
                fontsize=6.5,
                gid="rounded_cell",
            )
    for boundary in [2.5, 5.5, 8.5, 14.8, 17.8, 20.8]:
        ax.axvline(boundary, color="#94A3B8", lw=0.5)
    ax.set(xlim=(-0.5, 23.8), ylim=(9.2, -0.5))
    ax.set_axis_off()
    for tick, label in zip([1, 4, 7, 10, 13.3, 16.3, 19.3, 22.3], ["C/L", "C/H", "N/L", "N/H"] * 2):
        ax.text(tick, 9.68, label, ha="center", va="top", fontsize=6.5, clip_on=False)
    for tick, label, mean in zip(ticks, LABELS, means):
        ax.text(-1.05, tick, label, ha="right", va="center", fontsize=6.5, clip_on=False)
        # Frozen means use the same full 0–100% scale; no array mean is computed.
        start, extent = (98 - x) / width * 24.3 - 0.5, 4.0 / width * 24.3
        ax.plot([start, start + extent], [tick, tick], color="#D1D5DB", lw=0.35, clip_on=False)
        ax.add_patch(
            Rectangle(
                (start, tick - 0.09),
                mean * extent,
                0.18,
                fc=design["palette"]["reference"],
                ec="none",
                clip_on=False,
            )
        )
        ax.text(
            (109.3 - x) / width * 24.3 - 0.5,
            tick,
            f"{mean:.1%}",
            ha="right",
            va="center",
            fontsize=6.5,
            clip_on=False,
        )
    for row, arm in enumerate(["P/P", "S/P", "P/S", "S/S"]):
        ax.scatter(
            (19.9 - x) / width * 24.3 - 0.5,
            row,
            s=4.5,
            color=design["arms"][arm],
            lw=0,
            clip_on=False,
        )
    bracket_x = (12.0 - x) / width * 24.3 - 0.5
    for first, last in [(-0.5, 5.5), (6.2, 9.2)]:
        ax.plot(
            [bracket_x + 0.35, bracket_x, bracket_x, bracket_x + 0.35],
            [first, first, last, last],
            color=design["palette"]["module"],
            lw=0.55,
            clip_on=False,
        )
    _in(
        fig,
        tag,
        8.0,
        bottom + height * 6.7 / 9.7,
        "Geometry",
        rotation=90,
        rotation_mode="anchor",
        ha="center",
        va="center",
    )
    _in(
        fig,
        tag,
        8.0,
        bottom + height * 1.5 / 9.7,
        "Features",
        rotation=90,
        rotation_mode="anchor",
        ha="center",
        va="center",
    )
    _badge(fig, tag, 9.5, bottom + height + 2.6, "1" if mass == "0.75" else "2")
    _in(fig, tag, 13.0, bottom + height + 1.9, f"Mass {mass}", fontsize=7, weight="bold")
    _in(fig, tag, 104.0, bottom + height + 0.9, "Mean", ha="center")
    _in(fig, tag, x + width * 6 / 24.3, bottom + height + 0.9, "151674 · Br8100", ha="center")
    _in(fig, tag, x + width * 18.3 / 24.3, bottom + height + 0.9, "151670 · Br5595", ha="center")
    return ax


def _frame(fig: Figure, key: str, box: tuple[float, float, float, float], *, outer: bool) -> None:
    """Draw fixed physical-size frames matching the approved workflow figure."""
    BOXES[key] = box
    x, y, width, height = box
    transform = mpl.transforms.Affine2D().scale(1 / WIDTH, 1 / HEIGHT) + fig.transFigure
    frame = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=f"round,pad=0,rounding_size={4 if outer else 1.5}",
        transform=transform,
        fc="white",
        ec="#1E6B52" if outer else "#94A3B8",
        lw=1.1 if outer else 0.55,
        linestyle=(0, (4, 2.5)) if outer else (0, (3, 2)),
        zorder=-10,
    )
    fig.add_artist(frame)


def _in(fig: Figure, key: str, x: float, y: float, label: str, **kwargs: Any) -> Text:
    return _text(fig, x, y, label, gid="box:" + key, **kwargs)


def _badge(fig: Figure, key: str, x: float, y: float, label: str) -> None:
    transform = mpl.transforms.Affine2D().scale(1 / WIDTH, 1 / HEIGHT) + fig.transFigure
    fig.add_artist(Circle((x, y), 1.9, transform=transform, fc="#FDE047", ec="none", zorder=5))
    _in(fig, key, x, y, label, fontsize=7.5, weight="bold", ha="center", va="center", zorder=6)


def _compose(
    arrays: dict[str, NDArray[Any]], readback: dict[str, Any], design: dict[str, Any]
) -> tuple[Figure, list[Axes]]:
    """Draw three workflow-style modules with complete frozen evidence."""
    p = design["palette"]
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="white")
    BOXES.clear()
    for key, module_box in [
        ("main_a", (4, 70, 108, 76)),
        ("main_b", (118, 70, 56, 76)),
        ("main_c", (4, 4, 170, 60)),
    ]:
        _frame(fig, key, module_box, outer=True)
    for key, box in [
        ("a1", (6.0, 105.0, 104.0, 32.0)),
        ("a2", (6.0, 72.0, 104.0, 32.0)),
        ("b1", (120.5, 103.0, 51.0, 33.6)),
        ("b2", (120.5, 72.0, 51.0, 29.0)),
    ]:
        _frame(fig, key, box, outer=False)
    _in(fig, "main_a", 9, 142.1, "Complete controlled experiments", fontsize=7.5, weight="bold")
    _in(fig, "main_a", 9, 138.5, "C/N: crop/notch · L/H: 0.1/2.0 · 3 tech. draws · rounded %")
    _in(fig, "main_b", 123, 142.1, "Objective & recovery", fontsize=7.5, weight="bold")
    _in(fig, "main_b", 123, 138.5, "diagnostics · 24 geometries × 5 objectives")
    axes = [
        _heatmap(
            fig,
            arrays["heatmap_075"],
            readback["heatmap_row_means"]["0.75"],
            design,
            tag="a1",
            bottom=108.8,
            mass="0.75",
        ),
        _heatmap(
            fig,
            arrays["heatmap_050"],
            readback["heatmap_row_means"]["0.5"],
            design,
            tag="a2",
            bottom=75.8,
            mass="0.50",
        ),
    ]
    _tag(axes[0], 2.5, 146.4, "a")
    _badge(fig, "b1", 123.0, 133.7, "1")
    _in(fig, "b1", 126.3, 133.0, "Objective comparisons", fontsize=7, weight="bold")
    for y, color, label in [
        (129.2, p["mismatch"], "Hard competitor beats reference: 28"),
        (126.2, p["reference"], "Reference beats returned plan: 92"),
    ]:
        fig.add_artist(
            Rectangle(
                (121.5 / WIDTH, (y - 0.4) / HEIGHT),
                0.9 / WIDTH,
                0.8 / HEIGHT,
                transform=fig.transFigure,
                fc=color,
                ec="none",
            )
        )
        _in(fig, "b1", 123.1, y, label, va="center")
    objective = _axes(fig, (132.5, 108.0, 29.0, 16.0), "b1")
    objective.set(
        xlim=(0, 24),
        ylim=(4.5, -0.5),
        xticks=[0, 6, 12, 18, 24],
        yticks=np.arange(5),
        yticklabels=["P/P", "S/P", "P/S", "S/S", "E/E"],
    )
    for row, (red, blue) in enumerate(arrays["mechanism_by_method"]):
        objective.barh(row, red, height=0.3, color=p["mismatch"], edgecolor="none")
        objective.barh(row, blue, left=red, height=0.3, color=p["reference"], edgecolor="none")
        objective.text(24.7, row, f"{red}/{blue}", fontsize=6.5, va="center", clip_on=False)
    objective.set_ylabel("GW config.", fontsize=6.5)
    objective.yaxis.set_label_coords(-0.32, 0.5)
    _badge(fig, "b2", 123.0, 98.3, "2")
    _in(fig, "b2", 126.3, 97.6, "Paired identity mass", fontsize=7, weight="bold")
    _in(fig, "b2", 123.0, 94.0, "P/S minus P/P · 24 paired cases")
    paired = _axes(fig, (132.5, 79.5, 29.0, 12.5), "b2")
    paired.set(
        xlim=(0, 24),
        ylim=(2.5, -0.5),
        xticks=[0, 6, 12, 18, 24],
        yticks=np.arange(3),
        yticklabels=["Higher", "Tied", "Lower"],
    )
    paired.set_ylabel("Direction", fontsize=6.5)
    paired.yaxis.set_label_coords(-0.32, 0.5)
    for row, (count, color) in enumerate(
        zip(arrays["paired_counts"], [p["reference"], "#DDE4E9", p["mismatch"]])
    ):
        paired.barh(row, count, height=0.27, color=color, edgecolor="none")
        paired.text(float(count) + 0.6, row, str(count), fontsize=6.5, va="center")
    for ax in [objective, paired]:
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(p["frame"])
        ax.spines["bottom"].set_linewidth(0.45)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=p["grid"], lw=0.3, ls=(0, (2, 3)))
        ax.tick_params(axis="y", length=0, pad=3)
        ax.set_xlabel("Cases", fontsize=6.5)
        ax.xaxis.set_label_coords(1.20, -0.13)
    _tag(objective, 116.5, 146.4, "b")
    axes.extend([objective, paired])
    cax = fig.add_axes((91 / WIDTH, 141.7 / HEIGHT, 17.0 / WIDTH, 1.0 / HEIGHT))
    cmap = LinearSegmentedColormap.from_list("identity_mass", design["positive_cmap"])
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap=cmap),
        cax=cax,
        orientation="horizontal",
        ticks=[0, 1],
    )
    cb.set_ticklabels(["0%", "100%"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, length=1, width=0.4, pad=0.7)
    cb.solids.colorbar = cb
    cb.ax.set_ylabel("Identity mass", fontsize=6.5, rotation=0, ha="center", va="center")
    cb.ax.yaxis.set_label_coords(0.5, 2.3)
    _in(fig, "main_c", 9, 58.5, "Prespecified spatial comparison", fontsize=7.5, weight="bold")
    _in(fig, "main_c", 86, 58.6, "151674 · notch · mass 0.50 · high noise · fixed before fitting")
    parent, xy = arrays["parent_xy"], arrays["target_xy"]
    # Only a display clipping footprint is reconstructed, as in the old renderer.
    triangles = parent[Delaunay(parent).simplices]
    edges = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
    footprint = GraphicsPath.make_compound_path_from_polys(
        triangles[np.max(edges, axis=1) <= 1.000001]
    )
    layer_rgb = np.array([mpl.colors.to_rgb(color) for color in design["cortical_layers"]])
    receiver_cmap = LinearSegmentedColormap.from_list(
        "receiver_fraction", design["correctness_cmap"], N=257
    )
    for i, method in enumerate(SELECTED):
        left, tag, spatial_width = 7 + 41.5 * i, f"c{i + 1}", 34.0
        _frame(fig, tag, (left, 10.0, 39.5, 46.0), outer=False)
        _badge(fig, tag, left + 2.7, 53.2, str(i + 1))
        name = ["Graph P/P", "Graph P/S", "Expression OT", "PASTE2 native"][i]
        _in(fig, tag, left + 6, 52.5, name, fontsize=7, weight="bold")
        score = readback["spatial_scores"][method]["identity_mass"]
        _in(fig, tag, left + 19.75, 49.3, f"{score:.1%} identity mass", ha="center", fontsize=6.5)
        ax = _axes(fig, (left + 2.75, 11.0, spatial_width, spatial_width * 68 / 64), tag)
        ax.set(xlim=(0, 64), ylim=(-1, 67), xticks=[], yticks=[])
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.add_patch(PathPatch(footprint, fc="#FBFCFD", ec="none", zorder=-1))
        ax.scatter(
            parent[:, 0],
            parent[:, 1],
            s=(spatial_width / 64 * 72 / 25.4 * 0.92) ** 2,
            c=layer_rgb[arrays["layer_codes"]],
            alpha=0.35,
            lw=0,
            rasterized=True,
            zorder=0.3,
            gid="cortical_context",
        )
        qx, qlo, qhi = arrays["notch"]
        hatch = Rectangle(
            (0, qlo), qx, qhi - qlo, fc="none", ec="#94A3B8", hatch="////", lw=0, zorder=0.5
        )
        hatch.set_clip_path(footprint, ax.transData)
        ax.add_patch(hatch)
        ax.plot(
            [0, qx, qx, 0], [qlo, qlo, qhi, qhi], color="#7B8A94", lw=0.55, ls=(0, (3, 2)), zorder=1
        )
        if i == 0:
            ax.text(
                2.8,
                (qlo + qhi) / 2,
                "Excluded",
                rotation=90,
                rotation_mode="anchor",
                fontsize=6.5,
                color=p["ink"],
                ha="center",
                va="center",
            )
        covered = arrays["covered_" + method]
        covered_size = 8.5 * (spatial_width / 32) ** 2
        ax.scatter(
            xy[~covered, 0],
            xy[~covered, 1],
            s=covered_size * 0.25,
            fc="none",
            ec="#94A3B8",
            alpha=0.35,
            lw=0.25,
            zorder=2,
            rasterized=True,
            gid="uncovered_receivers",
        )
        ax.scatter(
            xy[covered, 0],
            xy[covered, 1],
            s=covered_size,
            c=arrays["fraction_" + method][covered],
            vmin=0,
            vmax=1,
            cmap=receiver_cmap,
            ec="white",
            lw=0.25,
            zorder=3,
            rasterized=True,
            gid="covered_receivers",
        )
        ax.add_patch(
            Rectangle(
                (0, 0), 1, 1, transform=ax.transAxes, fc="none", ec="#94A3B8", lw=0.5, zorder=6
            )
        )
        axes.append(ax)
    _tag(axes[4], 2.5, 64.6, "c")
    legend = _axes(fig, (7, 5.1, 164, 3.6), "shared_legend")
    legend.set(xlim=(0, 164), ylim=(0, 3.6), xticks=[], yticks=[])
    legend.set_axis_off()
    legend.text(0, 1.8, "Correct/received", fontsize=6.5, va="center")
    for x, color, label in [(29, p["mismatch"], "0%"), (39, p["reference"], "100%")]:
        legend.scatter(x, 1.8, s=8, c=color, lw=0)
        legend.text(x + 1.7, 1.8, label, fontsize=6.5, va="center")
    legend.scatter(53.5, 1.8, s=covered_size * 0.25, fc="none", ec="#94A3B8", alpha=0.35, lw=0.25)
    legend.text(56, 1.8, "Uncovered", fontsize=6.5, va="center")
    legend.text(77, 1.8, "Layers", fontsize=6.5, va="center")
    for i, (name, color) in enumerate(
        zip(["L1", "L2", "L3", "L4", "L5", "L6", "WM"], design["cortical_layers"])
    ):
        legend.scatter(91 + 6.8 * i, 1.8, s=6, c=color, lw=0)
        legend.text(92.2 + 6.8 * i, 1.8, name, fontsize=6.5, va="center")
    legend.plot(
        [142, 142 + 10 * 34 / 64], [1.8, 1.8], color=p["ink"], lw=0.8, solid_capstyle="butt"
    )
    legend.text(149, 1.8, "10 pitches", fontsize=6.5, va="center")
    transform = mpl.transforms.Affine2D().scale(1 / WIDTH, 1 / HEIGHT) + fig.transFigure
    for points in [
        [
            (112.5, 104.8),
            (115.0, 104.8),
            (115.0, 103.2),
            (117.6, 106),
            (115.0, 108.8),
            (115.0, 107.2),
            (112.5, 107.2),
        ],
        [
            (145, 69.5),
            (147, 69.5),
            (147, 67.0),
            (148.7, 67.0),
            (146, 64.5),
            (143.3, 67.0),
            (145, 67.0),
        ],
    ]:
        fig.add_artist(Polygon(points, closed=True, transform=transform, fc="#9CA3AF", ec="none"))
    return fig, axes


def _text_audit(fig: Figure, run: Path) -> None:
    """Record actual text bounds, pair collisions and cell containment at render size."""
    fig.canvas.draw()
    canvas = fig.canvas
    if not isinstance(canvas, FigureCanvasAgg):
        raise ValueError("Text QA requires the selected Matplotlib Agg backend")
    renderer = canvas.get_renderer()
    texts = [
        t for t in fig.findobj(Text) if isinstance(t, Text) and t.get_visible() and t.get_text()
    ]
    bounds, outside, collisions, escaped_cells, escaped_frames = [], [], [], [], []
    for text in texts:
        box = text.get_window_extent(renderer)
        record = {"text": text.get_text(), "gid": text.get_gid(), "bbox_px": list(box.extents)}
        bounds.append(record)
        if not fig.bbox.contains(box.x0, box.y0) or not fig.bbox.contains(box.x1, box.y1):
            outside.append(record)
        key = ""
        gid = text.get_gid() or ""
        if gid.startswith("box:"):
            key = gid[4:]
        elif text.axes is not None and gid != "panel_label":
            key = str(text.axes.get_label())
            if key == "shared_legend":
                key = "main_c"
        if key in BOXES:
            x0, y0, width, height = BOXES[key]
            frame = mpl.transforms.Bbox.from_extents(
                x0 / WIDTH * fig.bbox.width,
                y0 / HEIGHT * fig.bbox.height,
                (x0 + width) / WIDTH * fig.bbox.width,
                (y0 + height) / HEIGHT * fig.bbox.height,
            )
            if not frame.contains(box.x0, box.y0) or not frame.contains(box.x1, box.y1):
                escaped_frames.append({"frame": key, **record})
        if text.get_gid() == "rounded_cell":
            x, y = text.get_position()
            cell = mpl.transforms.Bbox.from_extents(x - 0.5, y - 0.5, x + 0.5, y + 0.5)
            if text.axes is None:
                raise ValueError("Cell labels must belong to a heatmap axes")
            display_cell = text.axes.transData.transform_bbox(cell)
            if not display_cell.contains(box.x0, box.y0) or not display_cell.contains(
                box.x1, box.y1
            ):
                escaped_cells.append(record)
    # Native tick labels are generated at several locations but only ticks
    # inside the active axes interval are visible in the exported figure.
    active = []
    for text in texts:
        if text.axes is not None and not text.axes.axison and text not in text.axes.texts:
            continue
        box = text.get_window_extent(renderer)
        if box.width > 0 and box.height > 0:
            active.append((text, box))
    for i, (a, abox) in enumerate(active):
        for b, bbox in active[i + 1 :]:
            overlap_x = min(abox.x1, bbox.x1) - max(abox.x0, bbox.x0)
            overlap_y = min(abox.y1, bbox.y1) - max(abox.y0, bbox.y0)
            if overlap_x > 0.7 and overlap_y > 0.7:
                collisions.append(
                    {"a": a.get_text(), "b": b.get_text(), "overlap_px": [overlap_x, overlap_y]}
                )
    _write(
        run / "qa/text_bounds.json",
        {
            "status": (
                "FAIL" if outside or collisions or escaped_cells or escaped_frames else "PASS"
            ),
            "text_count": len(texts),
            "outside_figure": outside,
            "text_overlaps": collisions,
            "outside_cell_boxes": escaped_cells,
            "outside_module_or_unit_boxes": escaped_frames,
            "physical_boxes_mm": BOXES,
            "bounds": bounds,
        },
    )


def main() -> None:
    """Export a fresh archival figure version using only sealed display arrays."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    run = (
        args.run.resolve()
        if args.run
        else new_artifact_directory(ROOT, "figures", "main_controlled_unified")
    )
    if (
        not run.is_relative_to(ROOT / "runs/figures/other")
        or not (run / "run_metadata.json").is_file()
    ):
        raise ValueError("Expected a fresh project-runtime allocated figure directory")
    (run / "qa").mkdir(exist_ok=False)
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    arrays, readback, old_manifest = _load()
    design = _json(DESIGN)
    profile = replace(
        load_profile(),
        name="manuscript_unified",
        double_width_mm=WIDTH,
        max_height_mm=HEIGHT + 0.1,
        min_font_pt=6.5,
        tick_font_pt=6.5,
        body_font_pt=7,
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
            "text.color": design["palette"]["ink"],
            "axes.labelcolor": design["palette"]["ink"],
            "xtick.color": design["palette"]["ink"],
            "ytick.color": design["palette"]["ink"],
            "hatch.linewidth": 0.25,
        }
    )
    fig, axes = _compose(arrays, readback, design)
    require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=["a1", "a2", "b1", "b2", "c1", "c2", "c3", "c4"],
        column_groups=[{"id": "stacked_score_grids", "panels": ["a1", "a2"]}],
        row_groups=[{"id": "four_native_tissue_maps", "panels": ["c1", "c2", "c3", "c4"]}],
        json_out=run / "qa/panel_alignment.json",
        strict=True,
    )
    require_matplotlib_panel_alignment(
        fig,
        axes=[axes[2], axes[3]],
        panel_ids=["objective", "paired"],
        column_groups=[{"id": "sidebar", "panels": ["objective", "paired"]}],
        row_groups=[],
        json_out=run / "qa/statistics_alignment.json",
        strict=True,
    )
    _text_audit(fig, run)
    # Byte-identical archive reuse retains the unshown S/P and S/S arrays too.
    shutil.copyfile(OLD / "displayed_arrays.npz", run / "displayed_arrays.npz")
    shutil.copyfile(OLD / "readback.json", run / "readback.json")
    _write(
        run / "qa/array_preservation.json",
        {
            "status": "PASS",
            "source_npz_sha256": file_digest(OLD / "displayed_arrays.npz"),
            "output_npz_sha256": file_digest(run / "displayed_arrays.npz"),
            "new_fits": 0,
            "new_scores": 0,
            "new_mean_computations": 0,
            "arrays": {
                key: {
                    "dtype": str(value.dtype),
                    "shape": list(value.shape),
                    "sha256_bytes": _array_hash(value),
                }
                for key, value in arrays.items()
            },
        },
    )
    _write(
        run / "source_binding.json",
        {
            "source_figure": OLD.relative_to(ROOT).as_posix(),
            "historical_style_origin": "controlled_evidence",
            "figure_number_change": "Old Figure 4 is Figure 3 in the four-main-figure manuscript",
            "panel_mapping": {
                "old_a": "a1",
                "old_b": "a2",
                "old_c_objective": "b1",
                "old_c_paired": "b2",
                "old_d": "c1",
                "old_e": "c2",
                "old_f": "c3",
                "old_g": "c4",
            },
            "parent_sources": old_manifest["sources"],
            "parent_manifest_sha256": file_digest(OLD / "artwork/figure_manifest.json"),
            "notch_clip": "Native display-only Delaunay triangles, max edge <=1.000001 pitches",
            "space_transforms": (
                "None; parent/target arrays and 0..64,-1..67 native bounds retained"
            ),
            "notch": readback["notch"],
            "background_opacity": 0.35,
            "scale_mm_per_pitch": 34 / 64,
            "shared_scale_bar_pitches": 10,
            "low_cell_display": (
                "Geometry-row cells show integer percentages, rounded only for text"
            ),
        },
    )
    sources = [
        OLD / "displayed_arrays.npz",
        OLD / "readback.json",
        OLD / "artwork/figure_manifest.json",
        Path(__file__).resolve(),
        REFERENCE,
    ]
    save_publication_figure(
        fig,
        run / "artwork",
        root=ROOT,
        figure_id="fig_03",
        profile=profile,
        sources=sources,
        plot_script=Path(__file__),
        config_path=DESIGN,
        metadata={
            "dataset_kind": "Previously developed measured sections with controlled masks/counts",
            "repeat_unit": "Two parent sections; three technical endpoint/count draws",
            "sample_size": "48 constructed cases × 9 methods; 192 endpoints per side",
            "metrics": "Frozen identity masses, receiver fractions and objective classifications",
            "statistics": readback,
            "data_selection": "All 432 slots; same four predeclared maps; all six retained",
            "transforms": (
                "Linear fraction color scales; geometry-row rounded display numbers; "
                "native equal-aspect maps"
            ),
            "axes_units": "Dimensionless fractions; native array pitches",
            "caption": CAPTION,
        },
    )
    # The project exporter creates fig_03.pdf, fig_03.svg and 450-dpi fig_03.png.
    fig.savefig(run / "figure_preview.png", dpi=300, facecolor="white", bbox_inches=None)
    plt.close(fig)
    _write(run / "status.json", {"status": "REVIEW_REQUIRED", "new_fits": 0, "new_scores": 0})
    print(json.dumps({"output": run.relative_to(ROOT).as_posix(), "new_fits": 0}))


if __name__ == "__main__":
    main()
