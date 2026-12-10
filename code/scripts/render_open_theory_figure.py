# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Draw one open theoretical mechanism plate from sealed display evidence.

The two graph families remain explicitly separate. Quantitative arrays are read
from their sealed NPZ; analytic polylines are recovered from the sealed SVG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from figure_execution import run_required_check
from project_runtime import new_artifact_directory, prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))
SKILL = ROOT / "code/scripts/figure_qa"
sys.path.insert(0, str(SKILL))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.collections import QuadMesh  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

BASE = ROOT / "runs/figures/other/theory_story_design_008"
BASELINE = ROOT / "runs/figures/other/main_theory_unified_007"
NPZ = BASE / "displayed_arrays.npz"
EXACT = BASE / "exact_readback.json"
SVG = BASE / "fig_02/fig_02.svg"
GRAPHS = ROOT / "runs/figures/p05/p05_theorem1_construction_002/fig_p05_theorem1_construction.json"
CONFIG = ROOT / "code/configs/manuscript_visual_unification.json"
WIDTH, HEIGHT = 178.0, 115.0
STYLE = json.loads(CONFIG.read_text(encoding="utf-8"))
INK = STYLE["palette"]["ink"]
BLUE = STYLE["palette"]["reference"]
CORAL = STYLE["palette"]["mismatch"]
PURPLE = STYLE["palette"]["intervention"]
GREEN = STYLE["palette"]["module"]
GRAY = STYLE["palette"]["frame"]
PROFILE = replace(
    load_profile(),
    name="main_theory_open",
    double_width_mm=WIDTH,
    max_height_mm=HEIGHT,
    min_font_pt=6.5,
    max_font_pt=9.3,
    body_font_pt=7,
    tick_font_pt=6.5,
    panel_font_pt=9,
    preview_dpi=450,
)
CAPTION = ""


def write_json(path: Path, value: Any) -> None:
    """Write a local JSON audit, rejecting nonfinite numeric values."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _axes(fig: Figure, x: float, y: float, w: float, h: float, name: str) -> Axes:
    return fig.add_axes((x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT), label=name)


def read_curve_paths() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read sealed SVG M/L polylines into old data coordinates, without resampling.

    The stored axes limits are x=[0,1.5], y=[-0.03,2.3]. SVG decimal precision
    limits inverse-coordinate accuracy to approximately 1e-7 data units.
    """
    tree = ET.parse(SVG)
    ns = {"s": "http://www.w3.org/2000/svg"}
    result: dict[str, np.ndarray] = {}
    raw: dict[str, Any] = {}
    for name, identity in (("R", "line2d_51"), ("Q", "line2d_52"), ("minimum", "line2d_53")):
        element = tree.find(f".//s:g[@id='{identity}']/s:path", ns)
        if element is None:
            raise ValueError("Sealed analytic SVG path is missing.")
        path = element.attrib["d"]
        if re.search(r"[A-KN-Za-kn-z]", path):
            raise ValueError("Expected the archived M/L-only curve geometry.")
        points = np.array([float(v) for v in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", path)])
        points = points.reshape(-1, 2)
        clip_id = element.attrib["clip-path"][5:-1]
        rect = tree.find(f".//s:clipPath[@id='{clip_id}']/s:rect", ns)
        if rect is None:
            raise ValueError("Curve coordinate calibration is missing.")
        x, y, w, h = (float(rect.attrib[k]) for k in ("x", "y", "width", "height"))
        values = np.column_stack(
            ((points[:, 0] - x) / w * 1.5, (y + h - points[:, 1]) / h * 2.33 - 0.03)
        )
        result[name] = values
        raw[name] = {
            "svg_id": identity,
            "d": path,
            "clip_rectangle": rect.attrib,
            "vertices": len(values),
        }
    return result, raw


def _graph(fig: Figure, graph: dict[str, Any], x: float, y: float, name: str) -> Axes:
    ax = _axes(fig, x, y, 38, 23, name)
    ax.set(xlim=(-1.6, 1.6), ylim=(-1.5, 1.5), aspect="equal")
    ax.set_axis_off()
    positions = {
        v: np.array([np.cos(t), np.sin(t)])
        for v, t in zip(
            ["S1", "S2", "S3", "D3", "D2", "D1"], np.deg2rad([150, 90, 30, -30, -90, -150])
        )
    }
    positions["h"] = np.zeros(2)
    source = "h" in graph["vertices"]
    shared_edges = (
        {frozenset((v, "h")) for v in ("S1", "S2", "S3")} if source else {frozenset(("S1", "S2"))}
    )
    for u, v, _ in graph["direct_edges"]:
        points = np.array([positions[u], positions[v]])
        pair = frozenset((u, v))
        color = (
            BLUE
            if pair in shared_edges
            else CORAL if pair == frozenset(("D1", "D2")) else "#CDD6D1"
        )
        active = color != "#CDD6D1"
        ax.plot(*points.T, color=color, lw=1.0 if active else 0.35, zorder=2 if active else 1)
    labels = (
        [(-0.49, 0.13, "1"), (0.15, 0.5, "1"), (0.52, 0.13, "1")]
        if source
        else [(-0.5, 0.93, "3.5")]
    )
    for x, yy, value in labels:
        ax.text(
            x,
            yy,
            value,
            fontsize=6.5,
            ha="center",
            va="center",
            color=INK,
            bbox={"fc": "white", "ec": "none", "pad": 0.2},
            zorder=5,
        )
    for vertex in graph["vertices"]:
        xy = positions[vertex]
        shared, hub = vertex.startswith("S"), vertex == "h"
        ax.scatter(
            float(xy[0]),
            float(xy[1]),
            s=23,
            marker="D" if hub else "o" if shared else "s",
            fc=PURPLE if hub else BLUE if shared else CORAL,
            ec="white",
            lw=0.4,
            zorder=3,
        )
        label_xy = xy * 1.31 if not hub else xy + [0.25, -0.17]
        ax.text(
            float(label_xy[0]),
            float(label_xy[1]),
            vertex,
            fontsize=6.5,
            color=INK,
            ha="center",
            va="center",
        )
    return ax


def _text(fig: Figure, x: float, y: float, value: str, **kwargs: Any) -> Text:
    return fig.text(
        x / WIDTH,
        y / HEIGHT,
        value,
        fontsize=kwargs.pop("fontsize", 6.5),
        color=kwargs.pop("color", INK),
        va=kwargs.pop("va", "center"),
        **kwargs,
    )


def _line(fig: Figure, xs: list[float], ys: list[float], **kwargs: Any) -> None:
    fig.add_artist(
        plt.Line2D(
            np.array(xs) / WIDTH,
            np.array(ys) / HEIGHT,
            transform=fig.transFigure,
            color=kwargs.pop("color", INK),
            lw=kwargs.pop("lw", 0.65),
            **kwargs,
        )
    )


def _arrow(fig: Figure, start: tuple[float, float], end: tuple[float, float]) -> None:
    fig.add_artist(
        FancyArrowPatch(
            np.array(start) / [WIDTH, HEIGHT],
            np.array(end) / [WIDTH, HEIGHT],
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=8,
            lw=0.75,
            color=INK,
        )
    )


def _matching(fig: Figure, plan: np.ndarray, y: float, color: str, name: str) -> Axes:
    ax = _axes(fig, 51, y, 34, 21, "match_" + name)
    ax.set(xlim=(-0.65, 1.65), ylim=(-0.5, 6.8))
    ax.set_axis_off()
    for side, count in ((0, 7), (1, 6)):
        for i in range(count):
            node = f"S{i+1}" if i < 3 else f"D{i-2}" if i < 6 else "h"
            active = bool(plan[i].sum()) if side == 0 else bool(plan[:, i].sum())
            ax.scatter(
                side,
                6 - i,
                s=16,
                marker="s" if active and i >= 3 else "o",
                fc=color if active else "white",
                ec=color if active else GRAY,
                lw=0.55,
                zorder=3,
            )
            ax.text(
                side + (-0.16 if side == 0 else 0.16),
                6 - i,
                node,
                ha="right" if side == 0 else "left",
                va="center",
                fontsize=6.5,
                color=INK,
            )
    for i, j in np.argwhere(plan > 0):
        ax.plot([0, 1], [6 - i, 6 - j], c=color, lw=1.0, zorder=2)
    return ax


def compose(
    graphs: dict[str, Any], arrays: dict[str, np.ndarray], curves: dict[str, np.ndarray]
) -> Figure:
    """Compose fixed-family support comparison above one independent phase diagram."""
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="white")
    for x, label, title in (
        (2.0, "a", "Fixed inputs · Theorem 1"),
        (49.0, "b", "Reference versus private optimum · Theorem 1"),
    ):
        _text(fig, x, 112.5, label, fontsize=9, weight="bold", gid="panel_label")
        _text(fig, x + 6, 112.5, title, fontsize=7.5, weight="bold")
    _text(fig, 172, 108.2, "k = 3 · p = 1 · unit capacities · mass = 3", ha="right", fontsize=7)
    _text(fig, 26, 107.9, "Source X · 7 vertices", ha="center", fontsize=7)
    _graph(fig, graphs["source"], 7, 83.5, "source_graph")
    _text(fig, 26, 80.6, "Target Y · 6 vertices", ha="center", fontsize=7)
    _graph(fig, graphs["target"], 7, 56.2, "target_graph")
    _text(fig, 5, 52.6, "S1–S2: 2 → 3.5")
    _text(fig, 5, 48.8, "D1–D2: 3 → 901/300")
    _text(fig, 5, 45, "Schematic node positions")
    for x, title in (
        (68, "Matching X → Y"),
        (110.5, "Pairwise loss K"),
        (149, "Objective / shared mass"),
    ):
        _text(fig, x, 104.5, title, fontsize=7, ha="center")
    _text(fig, 149, 101.4, "F = mean of the 9 block entries", ha="center")
    cmap = LinearSegmentedColormap.from_list(
        "open_theory_loss", ["#E0F2FE", "#BAE6FD", "#0284C7", "#0C4A6E"]
    )
    cmap.set_bad("#E5E7EB")
    norm = LogNorm(vmin=float(arrays["K"][3, 4]), vmax=16)
    for i, (name, color, y, fill) in enumerate(
        (("R", BLUE, 77.2, "#F0F9FF"), ("Q", CORAL, 49.2, "#FFF5F5"))
    ):
        fig.add_artist(
            Rectangle(
                (49 / WIDTH, (y - 0.8) / HEIGHT),
                124 / WIDTH,
                24 / HEIGHT,
                transform=fig.transFigure,
                fc=fill,
                ec="none",
                zorder=-4,
            )
        )
        _text(
            fig,
            50,
            y + 22.4,
            "R · Shared reference" if i == 0 else "Q · Unique private optimum",
            fontsize=7,
            color=color,
            weight="bold",
        )
        _matching(fig, arrays["coupling_" + name], y, color, name)
        ax = _axes(fig, 100, y, 21, 21, "loss_" + name)
        block = arrays["K"][i * 3 : i * 3 + 3, i * 3 : i * 3 + 3]
        ax.imshow(np.ma.masked_equal(block, 0), cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_axis_off()
        for edge in (0.5, 1.5):
            ax.plot([edge, edge], [-0.5, 2.5], c=INK, lw=0.35, zorder=2)
            ax.plot([-0.5, 2.5], [edge, edge], c=INK, lw=0.35, zorder=2)
        ax.add_patch(
            Rectangle((-0.5, -0.5), 3, 3, fc="none", ec=INK, lw=0.7, clip_on=False, zorder=3)
        )
        for row in range(3):
            for col in range(3):
                value = block[row, col]
                text = "0" if value == 0 else f"{value:.2f}" if i == 0 else "δ²"
                ax.text(
                    col,
                    row,
                    text,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if i == 0 and value > 0 else INK,
                    zorder=4,
                )
        ax.add_patch(Rectangle((0.5, -0.5), 1, 1, fc="none", ec=color, lw=1.0, zorder=5))
        _text(
            fig,
            110.5,
            y + 22.4,
            "(2 − 3.5)² = 2.25" if i == 0 else "(3 − 901/300)² = δ²",
            ha="center",
            color=color,
        )
        _arrow(fig, (86, y + 10.5), (97, y + 10.5))
        _arrow(fig, (124, y + 10.5), (135, y + 10.5))
        _text(
            fig,
            150,
            y + 14,
            "F(" + name + ") = " + ("1.534" if i == 0 else "7.407e-6"),
            ha="center",
            fontsize=7.5,
            color=color,
            weight="bold",
        )
        _text(
            fig,
            150,
            y + 7,
            ("3/3" if i == 0 else "0/3") + " shared identities",
            ha="center",
            fontsize=7,
            color=color,
            weight="bold",
        )
    _line(fig, [169.5, 172, 172, 169.5], [93, 93, 57, 57], color=GRAY, lw=0.65)
    _arrow(fig, (169.5, 57), (169.5, 52))
    _text(
        fig,
        150,
        50.3,
        "Selected: unique Q",
        ha="center",
        color=CORAL,
        weight="bold",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#FEE2E2", "ec": "none"},
    )
    cax = _axes(fig, 100, 45.5, 21, 1.25, "loss_colorbar")
    reference_image = next(ax for ax in fig.axes if ax.get_label() == "loss_R").images[0]
    bar = fig.colorbar(reference_image, cax=cax, orientation="horizontal")
    bar.set_ticks([])
    bar.outline.set_linewidth(0.35)
    bar.outline.set_edgecolor(GRAY)
    _text(fig, 50, 46.1, "δ² = 1/90000 ≈ 1.11e-5")
    _text(fig, 98.6, 46.1, "δ²", ha="right")
    _text(fig, 122, 46.1, "16")
    cax.set_xlabel("Full 42×42 K (log); gray = 0", fontsize=6.5, color=INK)
    cax.xaxis.set_label_coords(128 / WIDTH, 46.1 / HEIGHT, transform=fig.transFigure)
    cax.xaxis.label.set_horizontalalignment("left")
    cax.xaxis.label.set_verticalalignment("center")
    _line(fig, [4, 174], [41, 41], color="#CBD5E1", lw=0.6)
    _text(fig, 2, 37, "c", fontsize=9, weight="bold", gid="panel_label")
    _text(fig, 8, 37, "Independent shortcut family · Theorem 3", fontsize=7.5, weight="bold")
    motif = _axes(fig, 7, 10, 30, 18, "shortcut_motif")
    motif.set(xlim=(0, 1), ylim=(0, 1))
    motif.set_axis_off()
    pts = np.array([[0.12, 0.75], [0.88, 0.75], [0.5, 0.15]])
    motif.add_patch(
        FancyArrowPatch(
            pts[0],
            pts[1],
            connectionstyle="arc3,rad=-.4",
            arrowstyle="-",
            color="#94A3B8",
            lw=0.8,
            clip_on=False,
        )
    )
    motif.plot(pts[[0, 2, 1], 0], pts[[0, 2, 1], 1], c=PURPLE, lw=1.0)
    for j, (point, label) in enumerate(zip(pts, ["S1", "S2", "h"])):
        motif.scatter(
            float(point[0]),
            float(point[1]),
            s=22,
            marker="D" if j == 2 else "o",
            fc=PURPLE if j == 2 else BLUE,
            ec="white",
            lw=0.45,
            zorder=3,
        )
        motif.annotate(
            label,
            xy=point,
            xytext=(0, -5),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=6.5,
            color=INK,
        )
    motif.text(0.5, 1.1, "6", ha="center", fontsize=6.5, color=INK)
    motif.text(0.23, 0.43, "a", fontsize=6.5, color=INK)
    motif.text(0.73, 0.43, "a", fontsize=6.5, color=INK)
    _text(fig, 22, 5.7, "ℓ = min(6, 2a)", ha="center", fontsize=7)
    _arrow(fig, (39, 21), (49, 21))
    phase = _axes(fig, 62, 14, 109, 19.5, "phase_curve")
    minimum = curves["minimum"]
    closed = np.vstack([minimum, [minimum[-1, 0], 0], [minimum[0, 0], 0]])
    for name, color, clip in (
        ("left", "#E0F2FE", (0, 0, 1, 2.3)),
        ("right", "#FEE2E2", (1, 0, 0.5, 2.3)),
    ):
        polygon = Polygon(closed, closed=True, fc=color, ec="none", alpha=0.45, zorder=0)
        polygon.set_gid("phase_fill_" + name)
        phase.add_patch(polygon)
        polygon.set_clip_path(
            Rectangle((clip[0], clip[1]), clip[2], clip[3], transform=phase.transData)
        )
    for name, color, style in (("R", BLUE, "--"), ("Q", CORAL, ":"), ("minimum", INK, "-")):
        phase.plot(curves[name][:, 0], curves[name][:, 1], c=color, ls=style, lw=1.0, zorder=3)
    phase.scatter([1], [1], s=18, fc="white", ec=INK, lw=0.85, zorder=5)
    phase.axvline(1, c=GRAY, lw=0.55, ls=":", zorder=2)
    phase.set(
        xlim=(0, 1.5),
        ylim=(-0.03, 2.3),
        xticks=[0, 0.5, 1, 1.5],
        yticks=[0, 1, 2],
        ylabel="F / F(Q)",
    )
    phase.tick_params(labelsize=6.5, length=2, pad=2)
    phase.yaxis.label.set_fontsize(6.5)
    phase.yaxis.labelpad = 2
    phase.spines[["top", "right"]].set_visible(False)
    phase.set_xlabel(r"$z=(6^p-\ell^p)/\sqrt{U_p}$", fontsize=9.3, color=INK)
    phase.xaxis.set_label_coords(116.5 / WIDTH, 5.8 / HEIGHT, transform=fig.transFigure)
    phase.xaxis.label.set_verticalalignment("center")
    phase.xaxis.label.set_horizontalalignment("center")
    phase.text(0.75, 0.21, "R-optimal (z < 1)", fontsize=6.5, color=BLUE, ha="center", zorder=4)
    phase.text(1.25, 0.42, "Q-optimal (z > 1)", fontsize=6.5, color=CORAL, ha="center", zorder=4)
    phase.text(0.46, 2.04, "Transition z = 1: {R, Q} only", fontsize=6.5, color=INK)
    phase.annotate(
        "",
        xy=(1, 1),
        xytext=(0.90, 1.51),
        arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.55},
    )
    phase.text(0.58, 1.61, "(no interior mixture)", fontsize=6.5, color=INK)
    for x, label, color, style in (
        (120, "R", BLUE, "--"),
        (134, "Q", CORAL, ":"),
        (148, "Minimum", INK, "-"),
    ):
        _line(fig, [x, x + 3], [37, 37], color=color, lw=1, ls=style)
        _text(fig, x + 4, 37, label, color=color)
    return fig


def color_mapping_audit(fig: Figure, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """Verify actual matrix and rendered colorbar facecolors at the sealed endpoints."""
    fig.canvas.draw()
    axes = {ax.get_label(): ax for ax in fig.axes}
    images = [axes["loss_R"].images[0], axes["loss_Q"].images[0]]
    mesh = next(item for item in axes["loss_colorbar"].collections if isinstance(item, QuadMesh))
    floor = float(arrays["K"][3, 4])
    mappables = cast(list[ScalarMappable], [*images, mesh])
    shared = all(item.norm is images[0].norm and item.cmap is images[0].cmap for item in mappables)
    endpoints = {}
    for name, item in zip(("matrix_R", "matrix_Q", "colorbar"), mappables):
        endpoints[name] = {
            "floor_rgba": list(item.to_rgba(np.array(floor))),
            "maximum_rgba": list(item.to_rgba(np.array(16.0))),
        }
    facecolors = np.atleast_2d(mesh.get_facecolor())
    expected_floor = to_rgba("#E0F2FE")
    expected_max = to_rgba("#0C4A6E")
    assert images[0].cmap is not None
    passed = shared and all(
        np.allclose(row["floor_rgba"], expected_floor)
        and np.allclose(row["maximum_rgba"], expected_max)
        for row in endpoints.values()
    )
    passed = (
        passed
        and np.allclose(facecolors[0], expected_floor)
        and np.allclose(facecolors[-1], expected_max)
        and np.allclose(images[0].cmap.get_bad(), to_rgba("#E5E7EB"))
    )
    if not passed:
        raise ValueError("The matrix/colorbar endpoint mapping differs.")
    return {
        "status": "PASS",
        "shared_cmap_object": shared,
        "shared_norm_object": shared,
        "vmin_from_sealed_K_3_4": floor,
        "vmax": 16,
        "normalization": "LogNorm",
        "expected_floor_rgba": list(expected_floor),
        "expected_maximum_rgba": list(expected_max),
        "actual_mappable_endpoints": endpoints,
        "actual_colorbar_first_facecolor": facecolors[0].tolist(),
        "actual_colorbar_last_facecolor": facecolors[-1].tolist(),
        "masked_zero_rgba": images[0].cmap.get_bad().tolist(),
        "masked_diagonal_count_per_block": [
            int(np.ma.getmaskarray(image.get_array()).sum()) for image in images
        ],
    }


def phase_fill_audit(fig: Figure, curves: dict[str, np.ndarray]) -> dict[str, Any]:
    """Verify fills reuse the archived polyline and split at the same display x."""
    fig.canvas.draw()
    phase = next(ax for ax in fig.axes if ax.get_label() == "phase_curve")
    fills = [
        next(p for p in phase.patches if p.get_gid() == "phase_fill_" + side)
        for side in ("left", "right")
    ]
    xy = [p.get_xy() for p in fills if isinstance(p, Polygon)]
    boxes = [p.get_clip_box() for p in fills]
    if len(xy) != 2 or any(box is None for box in boxes):
        raise ValueError("The phase polygon/clip geometry is unavailable.")
    first_box, second_box = boxes
    assert first_box is not None and second_box is not None
    same_polygon = np.array_equal(xy[0], xy[1])
    same_source = np.array_equal(xy[0][: len(curves["minimum"])], curves["minimum"])
    same_line = np.array_equal(phase.lines[2].get_xydata(), curves["minimum"])
    same_edge = bool(abs(first_box.x1 - second_box.x0) < 1e-9)
    if not all((same_polygon, same_source, same_line, same_edge)):
        raise ValueError("Phase fill does not preserve the archived minimum polyline.")
    return {
        "status": "PASS",
        "same_closed_polygon": same_polygon,
        "minimum_vertices_preserved": same_source,
        "minimum_line_unchanged": same_line,
        "clip_shared_x_pixel": float(first_box.x1),
        "clip_shared_boundary_exact": same_edge,
        "clip_ranges_data": [[0, 1], [1, 1.5]],
        "polygon_byte_hash": hashlib.sha256(xy[0].tobytes()).hexdigest(),
        "new_curve_evaluation": False,
    }


def text_geometry_audit(fig: Figure) -> dict[str, Any]:
    """Measure final text bounds and pairwise intersections on the open page."""
    fig.canvas.draw()
    if not isinstance(fig.canvas, FigureCanvasAgg):
        raise TypeError("Expected the local Agg canvas.")
    renderer = fig.canvas.get_renderer()
    scale = 25.4 / fig.dpi
    rows: list[dict[str, Any]] = []
    for item in fig.findobj(Text):
        if not isinstance(item, Text) or not item.get_visible() or not item.get_text().strip():
            continue
        box = item.get_window_extent(renderer)
        if box.width > 0 and box.height > 0:
            rows.append(
                {
                    "text": item.get_text(),
                    "bbox_mm": [float(v * scale) for v in (box.x0, box.y0, box.x1, box.y1)],
                }
            )
    outside = [
        r
        for r in rows
        if r["bbox_mm"][0] < 0
        or r["bbox_mm"][1] < 0
        or r["bbox_mm"][2] > WIDTH
        or r["bbox_mm"][3] > HEIGHT
    ]
    intersections = []
    for i, first in enumerate(rows):
        a = first["bbox_mm"]
        for second in rows[i + 1 :]:
            b = second["bbox_mm"]
            dx = min(a[2], b[2]) - max(a[0], b[0])
            dy = min(a[3], b[3]) - max(a[1], b[1])
            if dx > 0.1 and dy > 0.1:
                intersections.append(
                    {"first": first["text"], "second": second["text"], "intersection_mm": [dx, dy]}
                )
    return {
        "status": "PASS" if not outside and not intersections else "FAIL",
        "text_count": len(rows),
        "outside_page": outside,
        "text_intersections": intersections,
        "text_bounds": rows,
    }


def run_audits(run: Path) -> dict[str, Any]:
    """Run local skill audits only; retain exact output and missing-dependency status."""
    results = {}
    tasks = {
        "source_validation": ["validate_figure.py", str(Path(__file__).resolve()), "--json"],
        "pdf_text": [
            "audit_pdf_text.py",
            str(run / "fig_02/fig_02.pdf"),
            "--min-pt",
            "6.5",
            "--json",
        ],
        "collisions": [
            "audit_figure_collisions.py",
            str(run / "fig_02/fig_02.pdf"),
            "--json-out",
            str(run / "qa/collisions.json"),
        ],
    }
    for name, args in tasks.items():
        completed = run_required_check(
            [sys.executable, "-B", str(SKILL / args[0]), *args[1:]],
            log_path=run / f"qa/{name}.log",
            timeout=90,
        )
        results[name] = {"exit_code": completed.returncode, "log": f"qa/{name}.log"}
    return results


def main() -> None:
    """Allocate one immutable style-only candidate and archive its provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--draft", action="store_true", help="Preview and measure only; no publication export."
    )
    args = parser.parse_args()
    run = new_artifact_directory(ROOT, "figures", "main_theory_open")
    (run / "qa").mkdir()
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.info("Style-only rendering; no experimental or scientific computation.")
    sources = [
        NPZ,
        EXACT,
        SVG,
        GRAPHS,
        CONFIG,
        BASE / "fig_02/fig_02.pdf",
        ROOT / "code/scripts/render_theory_story_figure.py",
        ROOT / "code/scripts/redesign_theory_figure.py",
        ROOT / "code/scripts/render_light_theory_figure.py",
        BASELINE / "qa/array_identity.json",
        BASELINE / "qa/curve_svg_readback.json",
    ]
    inputs = {p.relative_to(ROOT).as_posix(): file_digest(p) for p in sources}
    arrays = {}
    with np.load(NPZ, allow_pickle=False) as stored:
        for name in stored.files:
            arrays[name] = stored[name]
    exact = json.loads(EXACT.read_text(encoding="utf-8"))
    graphs = json.loads(GRAPHS.read_text(encoding="utf-8"))["graphs"]
    curves, curve_paths = read_curve_paths()
    baseline_curves = json.loads(
        (BASELINE / "qa/curve_svg_readback.json").read_text(encoding="utf-8")
    )
    if curve_paths != baseline_curves["paths"]:
        raise ValueError("Stored analytic paths differ from the frozen display baseline.")
    write_json(
        run / "qa/curve_svg_readback.json",
        {
            "source_sha256": inputs[SVG.relative_to(ROOT).as_posix()],
            "coordinate_operation": (
                "Affine inverse of frozen SVG axes; no resampling, formulas or fitting"
            ),
            "svg_decimal_uncertainty_data_units": 1e-7,
            "paths": curve_paths,
        },
    )
    set_publication_style(PROFILE)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
        }
    )
    fig = compose(graphs, arrays, curves)
    by_name = {ax.get_label(): ax for ax in fig.axes}
    names = ["source_graph", "target_graph", "match_R", "match_Q", "loss_R", "loss_Q"]
    require_matplotlib_panel_alignment(
        fig,
        axes=[by_name[n] for n in names],
        panel_ids=names,
        column_groups=[
            {"id": "graphs", "panels": names[:2]},
            {"id": "support", "panels": names[2:4]},
            {"id": "blocks", "panels": names[4:]},
        ],
        row_groups=[],
        strict=True,
        json_out=run / "qa/panel_alignment.json",
    )
    write_json(run / "qa/color_mapping.json", color_mapping_audit(fig, arrays))
    write_json(run / "qa/phase_fill.json", phase_fill_audit(fig, curves))
    geometry = text_geometry_audit(fig)
    write_json(run / "qa/text_geometry.json", geometry)
    fig.savefig(run / "fig_02_preview.png", dpi=300, facecolor="white")
    integrity = {
        "status": "PASS",
        "source_npz": NPZ.relative_to(ROOT).as_posix(),
        "source_npz_sha256": inputs[NPZ.relative_to(ROOT).as_posix()],
        "arrays": {
            name: {
                "shape": list(values.shape),
                "dtype": str(values.dtype),
                "sha256_bytes": hashlib.sha256(values.tobytes()).hexdigest(),
            }
            for name, values in arrays.items()
        },
        "copied_arrays": False,
        "new_scoring": False,
        "new_enumeration": False,
        "new_solver": False,
    }
    baseline_arrays = json.loads((BASELINE / "qa/array_identity.json").read_text(encoding="utf-8"))
    if integrity["arrays"] != baseline_arrays["arrays"]:
        raise ValueError("Frozen arrays differ from the display baseline.")
    integrity["baseline_all_array_bytes_match"] = True
    integrity["baseline_all_curve_path_strings_match"] = True
    write_json(run / "qa/array_identity.json", integrity)
    if not args.draft:
        if geometry["status"] != "PASS":
            raise ValueError("Text geometry failed; inspect preserved preview and QA.")
        manifest = save_publication_figure(
            fig,
            run / "fig_02",
            root=ROOT,
            figure_id="fig_02",
            profile=PROFILE,
            sources=sources,
            plot_script=Path(__file__),
            config_path=CONFIG,
            metadata={
                "caption": CAPTION,
                "dataset_kind": "Two distinct sealed analytic constructions",
                "repeat_unit": "Analytic graph families; no experimental replicates",
                "sample_size": "7 source / 6 target vertices, full 7x6 plans; two 3x3 loss blocks",
                "metrics": "Frozen normalized objectives and shared-label mass",
                "statistics": exact,
                "axes_units": "Schematic nodes; loss; normalized analytic objective",
                "transforms": (
                    "Open white display; one shared cmap and LogNorm; stored SVG polylines "
                    "mapped affinely back to original data coordinates"
                ),
                "data_selection": (
                    "All original a,b,c evidence retained; "
                    "unchanged full supporting plate referenced"
                ),
                "display_color_contract": {
                    "floor": "#E0F2FE",
                    "maximum": "#0C4A6E",
                    "zero": "#E5E7EB",
                    "normalization": "One shared LogNorm object; sealed K[3,4] to 16",
                },
                "phase_fill_contract": {
                    "geometry": "Two copies of archived minimum polyline closed to y=0",
                    "clip_ranges": [[0, 1], [1, 1.5]],
                    "alpha": 0.45,
                    "colors": ["#E0F2FE", "#FEE2E2"],
                    "new_curve_evaluation": False,
                },
            },
        )
        with zipfile.ZipFile(
            run / "fig_02/code_and_style_snapshot.zip", "a", zipfile.ZIP_DEFLATED
        ) as archive:
            for path in (
                ROOT / "code/scripts/render_theory_story_figure.py",
                ROOT / "code/scripts/redesign_theory_figure.py",
                ROOT / "code/scripts/render_light_theory_figure.py",
            ):
                archive.write(path, path.relative_to(ROOT).as_posix())
        manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
        manifest_data["outputs"]["code_and_style_snapshot.zip"] = file_digest(
            run / "fig_02/code_and_style_snapshot.zip"
        )
        manifest_data["archived_sources"].extend(
            [
                "code/scripts/render_theory_story_figure.py",
                "code/scripts/redesign_theory_figure.py",
                "code/scripts/render_light_theory_figure.py",
            ]
        )
        write_json(manifest, manifest_data)
        if any(check["status"] == "FAIL" for check in manifest_data["checks"]):
            raise ValueError(
                "Publication export validation failed; inspect the preserved manifest."
            )
        write_json(run / "qa/audit_results.json", run_audits(run))
        logging.info("Publication manifest: %s", manifest.relative_to(ROOT))
    plt.close(fig)
    after = {p.relative_to(ROOT).as_posix(): file_digest(p) for p in sources}
    if after != inputs:
        raise ValueError("A source input changed during rendering.")
    write_json(run / "input_identity.json", {"status": "PASS", "before": inputs, "after": after})
    print(json.dumps({"run": str(run), "text_geometry": geometry["status"], "draft": args.draft}))


if __name__ == "__main__":
    main()
