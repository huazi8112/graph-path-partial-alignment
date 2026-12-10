"""Recompose the sealed theoretical figure with schematic perspective geometry.

All quantitative inputs and analytic polylines are read from archived artifacts.
Perspective, lighting and bar fills are display encodings only, never new data.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

from figure_execution import run_required_check
from project_runtime import new_artifact_directory, prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
SKILL = ROOT / "code/scripts/figure_qa"
sys.path.insert(0, str(SKILL))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.font_manager import FontProperties, findfont  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch, PathPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as PlotPath  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import NullLocator  # noqa: E402

import render_open_theory_figure as sealed  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

WIDTH, HEIGHT = 178.0, 122.0
BODY = 6.5
INK = "#1F2937"
BLUE, RED, GOLD = "#2B5B84", "#C04E3D", "#C88A2E"
ZERO, WARM, MIST, DARK = "#E5E7EB", "#F5F2EB", "#93B5CC", "#1B3F5E"
BASELINE = ROOT / "runs/figures/other/main_theory_trace_007"
PROFILE = replace(
    sealed.PROFILE,
    name="theory_perspective",
    double_width_mm=WIDTH,
    max_height_mm=HEIGHT,
    min_font_pt=BODY,
    max_font_pt=9,
    body_font_pt=BODY,
    tick_font_pt=BODY,
)


def digest(path: Path) -> str:
    """Return a local file's SHA256 identity."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data: Any) -> None:
    """Write a small local audit without nonfinite values."""
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def axes(fig: Figure, rect: tuple[float, float, float, float], name: str) -> Axes:
    """Create a named plot area using final physical millimeters."""
    x, y, w, h = rect
    return fig.add_axes((x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT), label=name)


def text(fig: Figure, x: float, y: float, value: str, **kwargs: Any) -> Text:
    """Place editable Arial text at physical coordinates, with a 6.5 pt floor."""
    return fig.text(
        x / WIDTH,
        y / HEIGHT,
        value,
        fontfamily="Arial",
        fontsize=kwargs.pop("fontsize", BODY),
        color=kwargs.pop("color", INK),
        va=kwargs.pop("va", "center"),
        **kwargs,
    )


def line(fig: Figure, xs: list[float], ys: list[float], **kwargs: Any) -> None:
    """Draw a physical-space structural line independent of numerical data."""
    fig.add_artist(
        Line2D(
            np.asarray(xs) / WIDTH,
            np.asarray(ys) / HEIGHT,
            transform=fig.transFigure,
            color=kwargs.pop("color", INK),
            lw=kwargs.pop("lw", 0.6),
            **kwargs,
        )
    )


def arrow(fig: Figure, start: tuple[float, float], end: tuple[float, float]) -> None:
    """Draw a simple evidence-flow arrow on the open canvas."""
    fig.add_artist(
        FancyArrowPatch(
            (start[0] / WIDTH, start[1] / HEIGHT),
            (end[0] / WIDTH, end[1] / HEIGHT),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=6.5,
            color=INK,
            lw=0.6,
        )
    )


def formula(
    fig: Figure,
    x: float,
    y: float,
    value: str,
    *,
    color: str = INK,
    align: str = "left",
    italic: bool = True,
    weight: str = "normal",
) -> None:
    """Typeset same-size Arial runs; subscripts/superscripts shift but never shrink.

    The limited markup accepts _{...} and ^{...}. Arial lacks the membership
    glyph, so that mathematical operator is drawn as a 6.5 pt vector outline;
    no substitute typeface is introduced. Coordinates and offsets are in mm.
    """
    if not isinstance(fig.canvas, FigureCanvasAgg):
        raise TypeError("Expected Agg for physical text measurement.")
    renderer = fig.canvas.get_renderer()
    parts = re.split(r"([_^]\{[^}]+\}|∈|√)", value)
    entries: list[tuple[Text | None, float, float]] = []
    for part in parts:
        if not part:
            continue
        if part == "∈":
            entries.append((None, 1.65, 0.0))
            continue
        offset = 0.0
        if part.startswith("_{") or part.startswith("^{"):
            offset = -0.62 if part[0] == "_" else 0.80
            part = part[2:-1]
        item = text(
            fig,
            x,
            y + offset,
            part,
            color=color,
            va="baseline",
            fontstyle="italic" if italic else "normal",
            weight=weight,
        )
        width = item.get_window_extent(renderer).width * 25.4 / fig.dpi
        entries.append((item, width, offset))
    total = sum(e[1] for e in entries)
    cursor = x - (total / 2 if align == "center" else total if align == "right" else 0)
    radical_start = None
    for placed, width, _ in entries:
        if placed is None:
            # An open ellipse and its midline form the exact membership operator.
            ang = np.linspace(np.pi / 2, 3 * np.pi / 2, 24)
            line(
                fig,
                list(cursor + 0.88 + 0.59 * np.cos(ang)),
                list(y + 0.81 + 0.70 * np.sin(ang)),
                color=color,
                lw=0.6,
            )
            line(fig, [cursor + 0.28, cursor + 1.19], [y + 0.81] * 2, color=color, lw=0.6)
        else:
            placed.set_x(cursor / WIDTH)
            if placed.get_text() == "√":
                radical_start = cursor + width - 0.12
        cursor += width
    if radical_start is not None:
        line(fig, [radical_start, cursor], [y + 2.10, y + 2.10], color=color)


def tint(color: str, toward_white: float) -> tuple[float, float, float]:
    """Return a display-only lightness tint for schematic node facets."""
    rgb = np.array(to_rgb(color))
    value = rgb + (1 - rgb) * toward_white if toward_white >= 0 else rgb * (1 + toward_white)
    return float(value[0]), float(value[1]), float(value[2])


def node(ax: Axes, point: tuple[float, float], color: str, shape: str = "circle") -> None:
    """Draw restrained vector lighting on a schematic node; size encodes no quantity."""
    x, y = point
    ax.add_patch(Ellipse((x + 0.3, y - 0.65), 2.7, 1.2, fc=INK, ec="none", alpha=0.07, zorder=6))
    if shape == "circle":
        ax.add_patch(Ellipse((x, y), 1.8, 1.8, fc=tint(color, -0.18), ec="none", zorder=7))
        for i in range(9):
            rad = 1.55 * (1 - i / 12)
            ax.add_patch(
                Ellipse(
                    (x - i * 0.025, y + i * 0.035),
                    rad,
                    rad,
                    fc=tint(color, i / 23),
                    ec="none",
                    zorder=8 + i / 20,
                )
            )
    elif shape == "square":
        ax.add_patch(
            Polygon(
                [
                    (x - 0.9, y - 0.9),
                    (x + 0.9, y - 0.9),
                    (x + 1.25, y - 0.5),
                    (x + 1.25, y + 1.2),
                    (x - 0.9, y + 0.8),
                ],
                fc=tint(color, -0.20),
                ec="none",
                zorder=7,
            )
        )
        ax.add_patch(Rectangle((x - 0.9, y - 0.8), 1.8, 1.6, fc=color, ec="none", zorder=8))
        ax.add_patch(
            Polygon(
                [(x - 0.9, y + 0.8), (x + 0.9, y + 0.8), (x + 1.25, y + 1.2), (x - 0.55, y + 1.2)],
                fc=tint(color, 0.32),
                ec="none",
                zorder=9,
            )
        )
    else:
        diamond = np.array([[x, y + 1.65], [x + 1.5, y], [x, y - 1.65], [x - 1.5, y]])
        ax.add_patch(Polygon(diamond, fc=color, ec=tint(color, -0.25), lw=0.6, zorder=9))
        ax.add_patch(
            Polygon(
                [diamond[0], diamond[3], (x, y), diamond[1]],
                fc=tint(color, 0.35),
                ec="none",
                zorder=10,
            )
        )


def bridge(
    ax: Axes,
    a: tuple[float, float],
    b: tuple[float, float],
    color: str,
    bend: float = 1.8,
    highlight: bool = False,
) -> None:
    """Draw one cubic schematic edge without changing its endpoints or weight."""
    p, q = np.array(a), np.array(b)
    points = [p, p + (q - p) * 0.30 + [-bend, 1.4], p + (q - p) * 0.78 + [bend / 2, 1.5], q]
    path = PlotPath(points, [PlotPath.MOVETO, PlotPath.CURVE4, PlotPath.CURVE4, PlotPath.CURVE4])
    ax.add_patch(PathPatch(path, fc="none", ec=color, lw=0.6, zorder=5))
    if highlight:
        ax.add_patch(PathPatch(path, fc="none", ec=color, lw=2.1, alpha=0.11, zorder=4))


def graph(fig: Figure, graph_data: dict[str, Any], y: float, source: bool) -> Axes:
    """Render every sealed direct edge on a schematic oblique plane.

    Physical lengths, plane height and shadows are not graph metrics. The
    target's empty ring is an absence annotation, not an extra graph vertex.
    """
    ax = axes(fig, (2, y, 52, 29), "source_graph" if source else "target_graph")
    ax.set(xlim=(0, 52), ylim=(0, 29), aspect="equal")
    ax.set_axis_off()

    def project(u: float, v: float) -> tuple[float, float]:
        return 3.5 + 36 * u + 8.5 * v, 2.2 + 3.5 * u + 8.7 * v

    outline = np.array([project(0, 0), project(1, 0), project(1, 1), project(0, 1)])
    ax.add_patch(Polygon(outline - [0, 0.45], fc="#E6E8E7", ec="none", alpha=0.5, zorder=0))
    ax.add_patch(Polygon(outline, fc="#FCFCFA", ec="#D5D9DA", lw=0.6, zorder=1))
    for lo, hi, color in [(0.025, 0.47, "#ECF1F3"), (0.54, 0.98, "#F4EEE4")]:
        ax.add_patch(
            Polygon(
                [project(lo, 0.06), project(hi, 0.06), project(hi, 0.94), project(lo, 0.94)],
                fc=color,
                ec="none",
                zorder=1.2,
            )
        )
    for v in [0.25, 0.5, 0.75]:
        a, b = project(0, v), project(1, v)
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#DDE2E2", lw=0.6, alpha=0.5, zorder=1.5)
    points = {
        "S1": project(0.09, 0.17),
        "S2": project(0.09, 0.83),
        "S3": project(0.42, 0.50),
        "D1": project(0.65, 0.17),
        "D2": project(0.65, 0.83),
        "D3": project(0.95, 0.50),
        "h": (17.0, 24.0),
    }
    for left, right, _ in graph_data["direct_edges"]:
        if "h" in (left, right) and (left.startswith("S") or right.startswith("S")):
            continue
        a, b = points[left], points[right]
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#B8C1C6", lw=0.6, alpha=0.53, zorder=2)
    a, b = points["D1"], points["D2"]
    ax.plot([a[0], b[0]], [a[1], b[1]], color=RED, lw=0.6, zorder=4)
    if source:
        shadow = project(0.22, 0.50)
        for name in ["S1", "S2", "S3"]:
            a = points[name]
            ax.plot(
                [a[0], shadow[0]],
                [a[1], shadow[1]],
                color=GOLD,
                lw=0.6,
                ls=(0, (2, 2)),
                alpha=0.22,
                zorder=2.2,
            )
            bridge(
                ax, a, points["h"], GOLD, bend=-1.2 if name == "S3" else 1.4, highlight=name != "S3"
            )
        for x, yy in [(10.0, 16.0), (12.7, 20.6), (19.4, 14.3)]:
            ax.text(x, yy, "1", color=INK, fontsize=BODY, ha="center", zorder=12)
        node(ax, points["h"], GOLD, "diamond")
        ax.text(19.8, 24.4, "h", fontstyle="italic", fontsize=BODY, color=GOLD)
        formula(fig, 34.7, y + 23.0, "d_{X} = 2", color=GOLD)
    else:
        a, b = points["S1"], points["S2"]
        ax.plot([a[0], b[0]], [a[1], b[1]], color=BLUE, lw=0.6, zorder=4)
        ax.add_patch(
            Ellipse(
                points["h"], 2.8, 2.8, fc="none", ec="#D3D6D8", lw=0.6, ls=(0, (2, 2)), zorder=2
            )
        )
        ax.text(20.2, 23.7, "No hub", fontsize=BODY, color="#7C858A")
        formula(fig, 4, y + 17.5, "d_{Y} = 3.5", color=BLUE)
    offsets = {
        "S1": (-2.5, -1.4),
        "S2": (3.5, 3.2),
        "S3": (0.0, -4.6),
        "D1": (-0.5, -3.1),
        "D2": (4.0, 3.0),
        "D3": (4.8, -0.5),
    }
    for name in graph_data["vertices"]:
        if name == "h":
            continue
        p = points[name]
        node(ax, p, BLUE if name[0] == "S" else RED, "circle" if name[0] == "S" else "square")
        dx, dy = offsets[name]
        if name == "S3":
            ax.plot([p[0], p[0]], [p[1] - 1.15, p[1] + dy + 1.5], color="#869298", lw=0.6, zorder=3)
        ax.text(
            p[0] + dx,
            p[1] + dy,
            name,
            fontsize=BODY,
            color=INK,
            ha="center",
            va="center",
            zorder=12,
        )
    return ax


def matching(fig: Figure, plan: np.ndarray, y: float, name: str) -> Axes:
    """Read the stored 7-by-6 coupling and retain every node and active edge ID."""
    color = BLUE if name == "R" else RED
    ax = axes(fig, (61, y, 27, 20), "match_" + name)
    ax.set(xlim=(0, 27), ylim=(-1, 21))
    ax.set_axis_off()
    labels = ["S1", "S2", "S3", "D1", "D2", "D3", "h"]
    row_y = (
        [19, 15.2, 11.4, 8.2, 5.5, 2.8, 0.1] if name == "R" else [19, 16.3, 13.6, 10.6, 6.8, 3, 0.3]
    )
    for col, x in [(0, 6), (1, 22)]:
        for i, label in enumerate(labels[: 7 if col == 0 else 6]):
            active = plan[i].sum() > 0 if col == 0 else plan[:, i].sum() > 0
            ax.scatter(
                [x],
                [row_y[i]],
                s=12,
                marker="o" if i < 3 or i == 6 else "s",
                fc=color if active else "white",
                ec=color if active else "#A9B2B8",
                lw=0.6,
                zorder=5,
            )
            ax.text(
                x - 2.0 if col == 0 else x + 2.0,
                row_y[i],
                label,
                fontsize=BODY,
                ha="right" if col == 0 else "left",
                va="center",
                color=INK,
            )
    for n, (row, col) in enumerate(np.argwhere(plan > 0), 1):
        ax.plot([6, 22], [row_y[row], row_y[col]], color=color, lw=0.6, zorder=3)
        global_y = y + (row_y[row] + 1) / 22 * 20
        formula(
            fig,
            75,
            global_y + 1.3,
            ("e" if name == "R" else "q") + "_{" + str(n) + "}",
            color=color,
            align="center",
        )
    return ax


def matrix(
    fig: Figure,
    block: np.ndarray,
    y: float,
    name: str,
    cmap: LinearSegmentedColormap,
    norm: LogNorm,
) -> Axes:
    """Show the archived active 3-by-3 block, preserving its edge-order indices."""
    color, prefix = (BLUE, "e") if name == "R" else (RED, "q")
    ax = axes(fig, (102, y, 19.5, 19.5), "loss_" + name)
    ax.imshow(np.ma.masked_equal(block, 0), cmap=cmap, norm=norm, interpolation="nearest")
    ax.set_axis_off()
    for edge in [-0.5, 0.5, 1.5, 2.5]:
        ax.plot([edge, edge], [-0.5, 2.5], color=INK, lw=0.6, clip_on=False)
        ax.plot([-0.5, 2.5], [edge, edge], color=INK, lw=0.6, clip_on=False)
    for i in range(3):
        formula(
            fig,
            102 + 6.5 * (i + 0.5),
            y + 20.9,
            prefix + "_{" + str(i + 1) + "}",
            color=color,
            align="center",
        )
        formula(
            fig,
            100,
            y + 19.5 - 6.5 * (i + 0.5) - 0.6,
            prefix + "_{" + str(i + 1) + "}",
            color=color,
            align="right",
        )
        for j in range(3):
            v = block[i, j]
            s = "0" if v == 0 else f"{v:.2f}" if name == "R" else "δ^{2}"
            formula(
                fig,
                102 + (j + 0.5) * 6.5,
                y + 19.5 - (i + 0.5) * 6.5 - 0.65,
                s,
                color="white" if name == "R" and v > 0 else INK,
                align="center",
                italic=False,
            )
    ax.add_patch(Rectangle((0.5, -0.5), 1, 1, fc="none", ec=color, lw=0.6, zorder=8))
    return ax


def objective(fig: Figure, exact: dict[str, Any]) -> Axes:
    """Plot sealed exact objectives on one log axis with an explicit positive baseline."""
    ax = axes(fig, (138.5, 52, 35.5, 47), "objective_comparison")
    ax.set_yscale("log")
    ax.set(xlim=(-0.62, 1.62), ylim=(1e-6, 10), xticks=[0, 1], xticklabels=["R", "Q"])
    ax.set_yticks([1e-6, 1e-4, 1e-2, 1, 10])
    ax.set_yticklabels(["", "", "", "", ""])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(0.6)
    ax.tick_params(length=2, width=0.6, pad=2, labelsize=BODY)
    for power in [-6, -4, -2, 0, 1]:
        yy = 52 + (power + 6) / 7 * 47
        formula(
            fig,
            136.6,
            yy - 0.6,
            "10^{" + str(power).replace("-", "−") + "}",
            align="right",
            italic=False,
        )
    for x, name, color in [(0, "R", BLUE), (1, "Q", RED)]:
        value = float(Fraction(exact["loss_" + name + "_exact"]))
        # The top is the exact objective. Lighting changes only the face color.
        for j in range(18):
            shade = tint(color, 0.18 * (1 - j / 17) - 0.10 * (j / 17))
            ax.add_patch(
                Rectangle(
                    (x - 0.29 + j * 0.58 / 18, 1e-6),
                    0.58 / 18,
                    value - 1e-6,
                    fc=shade,
                    ec="none",
                    zorder=3,
                )
            )
        ax.add_patch(
            Rectangle((x - 0.29, 1e-6), 0.58, value - 1e-6, fc="none", ec=color, lw=0.6, zorder=4)
        )
        gx = 138.5 + (x + 0.62) / 2.24 * 35.5
        top = 52 + (np.log10(value) + 6) / 7 * 47
        label = "F = 1.534" if name == "R" else "F = 7.41×10^{−6}"
        formula(
            fig,
            gx + (1.6 if name == "Q" else 0),
            top + 2.4,
            label,
            align="center",
            color=color,
            italic=False,
        )
        text(fig, gx, 45.5, "3/3 shared" if name == "R" else "0/3 shared", color=color, ha="center")
    values = [float(Fraction(exact["loss_" + n + "_exact"])) for n in ["R", "Q"]]
    ys = [52 + (np.log10(v) + 6) / 7 * 47 for v in values]
    line(fig, [155.6, 157.2, 157.2, 155.6], [ys[0], ys[0], ys[1], ys[1]])
    formula(fig, 163, 80.5, "~2×10^{5}×", align="center", italic=False, weight="bold")
    text(fig, 163, 77.0, "lower F", ha="center", weight="bold")
    text(fig, 154.3, 41.9, "Unique global optimum Q (Thm. 1)", ha="center", color=RED)
    return ax


def shortcut(fig: Figure) -> None:
    """Draw the separate two-edge parameterized family in the same schematic perspective."""
    ax = axes(fig, (3, 3.5, 37, 22), "shortcut_motif")
    ax.set(xlim=(0, 37), ylim=(0, 22), aspect="equal")
    ax.set_axis_off()
    plane = np.array([[2, 3], [26, 5], [34, 10], [10, 8]])
    ax.add_patch(Polygon(plane - [0, 0.4], fc="#DDE1E1", ec="none", alpha=0.4))
    ax.add_patch(Polygon(plane, fc="#F5F7F7", ec="#D5D9DA", lw=0.6))
    a, b, h = (7.5, 6.2), (28.5, 8.3), (18, 18.5)
    bridge(ax, a, b, "#8E9DA7", bend=-3.5)
    bridge(ax, a, h, GOLD, highlight=True)
    bridge(ax, b, h, GOLD, bend=-1.8, highlight=True)
    node(ax, a, BLUE)
    node(ax, b, BLUE)
    node(ax, h, GOLD, "diamond")
    for x, y, s in [
        (5.5, 3.2, "S1"),
        (29.2, 5.3, "S2"),
        (21, 19, "h"),
        (9.7, 14.8, "a"),
        (26.5, 16.5, "a"),
        (18.0, 10.1, "6"),
    ]:
        ax.text(
            x,
            y,
            s,
            fontsize=BODY,
            ha="center",
            color=INK,
            fontstyle="italic" if s in {"a", "h"} else "normal",
        )


def compose(
    graphs: dict[str, Any],
    arrays: dict[str, np.ndarray],
    curves: dict[str, np.ndarray],
    exact: dict[str, Any],
) -> Figure:
    """Assemble perspective inputs, traced loss blocks, a common log chart and the switch."""
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="#FFFFFF")
    for x, letter, title in [
        (2, "a", "Fixed graph inputs (Thm. 1)"),
        (59, "b", "Reference versus private optimum (Thm. 1)"),
    ]:
        text(fig, x, 118.5, letter, fontsize=9, weight="bold")
        text(fig, x + 5, 118.5, title, fontsize=7, weight="bold")
    text(fig, 175, 113.7, "k = 3 · p = 1 · mass = 3 · unit capacities", ha="right")
    text(fig, 28, 110.5, "Source X · 7 vertices", ha="center", weight="bold")
    graph(fig, graphs["source"], 79.7, True)
    text(fig, 28, 77.0, "Target Y · 6 vertices", ha="center", weight="bold")
    graph(fig, graphs["target"], 47.0, False)
    formula(fig, 2, 43.0, "Shared S1–S2: d_{X} = 2 vs d_{Y} = 3.5", italic=False)
    formula(fig, 2, 38.7, "Private D1–D2: d_{X} = 3 vs d_{Y} = 901/300", italic=False)
    text(fig, 75, 109, "Matching X → Y", ha="center")
    formula(fig, 109, 108.5, "K_{ef} = (d_{X} − d_{Y})^{2}", align="center")
    text(fig, 155, 109, "Objective F (log scale)", ha="center")
    cmap = LinearSegmentedColormap.from_list("publication_loss", [WARM, MIST, DARK])
    cmap.set_bad(ZERO)
    norm = LogNorm(vmin=float(arrays["K"][3, 4]), vmax=16)
    for i, (name, color, y) in enumerate([("R", BLUE, 80), ("Q", RED, 48)]):
        line(fig, [59, 59], [y + 18, y + 23.5], color=color, lw=2.0)
        text(
            fig,
            62,
            y + 24.5,
            "R · Shared reference" if i == 0 else "Q · Private optimum",
            color=color,
            weight="bold",
        )
        matching(fig, arrays["coupling_" + name], y, name)
        matrix(fig, arrays["K"][i * 3 : i * 3 + 3, i * 3 : i * 3 + 3], y, name, cmap, norm)
        arrow(fig, (89, y + 10), (95, y + 10))
        arrow(fig, (124, y + 10), (128, y + 10))
        example = (
            "(e_{1}, e_{2}): (2 − 3.5)^{2} = 2.25"
            if i == 0
            else ("(q_{1}, q_{2}): (3 − 901/300)^{2} = δ^{2}")
        )
        formula(fig, 94, y - 4.0, example, align="center", color=color)
    cax = axes(fig, (103, 39.4, 18.5, 1.5), "loss_colorbar")
    image = next(a for a in fig.axes if a.get_label() == "loss_R").images[0]
    bar = fig.colorbar(image, cax=cax, orientation="horizontal")
    bar.set_ticks([])
    cast(Any, bar.outline).set_linewidth(0.6)
    cast(Any, bar.outline).set_edgecolor(INK)
    formula(fig, 101.5, 39.3, "δ^{2}", align="right", italic=False)
    text(fig, 123, 40.2, "16")
    formula(fig, 60, 39.6, "K log: δ^{2}=1/90000 · 0 gray", italic=False)
    objective(fig, exact)
    line(fig, [2, 176], [36, 36], color="#D8DDE0")
    text(fig, 2, 32.7, "c", fontsize=9, weight="bold")
    text(fig, 8, 32.7, "Shortcut-driven support switch (Thm. 3)", fontsize=7, weight="bold")
    text(fig, 8, 28.8, "Separate parameterized family · ℓ = min(6, 2a)")
    shortcut(fig)
    formula(fig, 45.5, 24.0, "vary a ∈ [2, 7] → z", align="center", italic=False)
    arrow(fig, (40, 16), (58, 16))
    phase = axes(fig, (66, 8.7, 108, 17.0), "phase_curve")
    phase.axvspan(0, 1, fc=BLUE, alpha=0.12, ec="none", zorder=0)
    phase.axvspan(1, 1.5, fc=RED, alpha=0.12, ec="none", zorder=0)
    for name, color, style in [("R", BLUE, "--"), ("Q", RED, ":"), ("minimum", INK, "-")]:
        phase.plot(curves[name][:, 0], curves[name][:, 1], color=color, ls=style, lw=0.6, zorder=3)
    phase.axvline(1, color="#8F969A", lw=0.6, ls=":")
    phase.scatter([1], [1], s=17, fc="white", ec=INK, lw=0.6, zorder=6)
    phase.set(xlim=(0, 1.5), ylim=(-0.03, 2.3), xticks=[0, 0.5, 1, 1.5], yticks=[0, 1, 2])
    phase.tick_params(labelsize=BODY, length=2, width=0.6, pad=2)
    phase.spines[["top", "right"]].set_visible(False)
    phase.spines[["left", "bottom"]].set_linewidth(0.6)
    phase.set_ylabel("F / F(Q)", fontsize=BODY, labelpad=2)
    phase.text(0.80, 0.14, "R-optimal", fontsize=BODY, color=BLUE, ha="center")
    phase.text(1.25, 0.23, "Q-optimal", fontsize=BODY, color=RED, ha="center")
    phase.text(0.70, 1.99, "{R, Q} only", fontsize=BODY, ha="center")
    phase.text(0.70, 1.49, "(no interior mixture)", fontsize=BODY, ha="center")
    phase.plot([0.91, 0.99], [1.40, 1.06], color=INK, lw=0.6)
    formula(fig, 120, 2.5, "z = (6^{p} − ℓ^{p})/√U_{p}", align="center")
    for x, name, color, style in [
        (134, "R", BLUE, "--"),
        (145, "Q", RED, ":"),
        (157, "Minimum", INK, "-"),
    ]:
        line(fig, [x, x + 3], [29.4, 29.4], color=color, ls=style)
        text(fig, x + 4, 29.4, name, color=color)
    return fig


def geometry(fig: Figure) -> dict[str, Any]:
    """Measure final text bounding boxes, including equal-size superscript runs."""
    fig.canvas.draw()
    if not isinstance(fig.canvas, FigureCanvasAgg):
        raise TypeError("Expected Agg rendering canvas.")
    renderer = fig.canvas.get_renderer()
    rows: list[dict[str, Any]] = []
    for t in fig.findobj(Text):
        if not isinstance(t, Text) or not t.get_visible() or not t.get_text().strip():
            continue
        box = t.get_window_extent(renderer)
        rows.append(
            {
                "text": t.get_text(),
                "size_pt": t.get_fontsize(),
                "bbox_mm": [float(v * 25.4 / fig.dpi) for v in box.extents],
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
    overlaps = []
    for i, a in enumerate(rows):
        for b in rows[i + 1 :]:
            aa, bb = a["bbox_mm"], b["bbox_mm"]
            dx = min(aa[2], bb[2]) - max(aa[0], bb[0])
            dy = min(aa[3], bb[3]) - max(aa[1], bb[1])
            if dx > 0.04 and dy > 0.04:
                overlaps.append(
                    {"first": a["text"], "second": b["text"], "intersection_mm": [dx, dy]}
                )
    return {
        "status": "FAIL" if outside or overlaps else "PASS",
        "outside": outside,
        "overlaps": overlaps,
        "text_bounds": rows,
    }


def stroke_audit(fig: Figure) -> dict[str, Any]:
    """Check visible text against line/Bezier strokes in the final Agg geometry.

    This supplements the unavailable full PDF audit; filled-node boundaries,
    image pixels and arbitrary PDF operators are outside this check.
    """
    fig.canvas.draw()
    if not isinstance(fig.canvas, FigureCanvasAgg):
        raise TypeError("Expected Agg rendering canvas.")
    renderer = fig.canvas.get_renderer()
    labels = [
        t
        for t in fig.findobj(Text)
        if isinstance(t, Text) and t.get_visible() and t.get_text().strip()
    ]
    strokes: list[tuple[str, Any]] = []
    for ax in fig.axes:
        strokes.extend((str(ax.get_label()), s) for s in ax.lines)
        strokes.extend((str(ax.get_label()), s) for s in ax.patches if isinstance(s, PathPatch))
    strokes.extend(("figure", s) for s in fig.artists if isinstance(s, Line2D))
    failures = []
    for role, stroke in strokes:
        path = stroke.get_path().transformed(stroke.get_transform())
        for label in labels:
            box = label.get_window_extent(renderer)
            if path.intersects_bbox(box, filled=False):
                failures.append(
                    {
                        "role": role,
                        "text": label.get_text(),
                        "bbox_mm": [float(v * 25.4 / fig.dpi) for v in box.extents],
                    }
                )
    return {
        "status": "FAIL" if failures else "PASS",
        "failures": failures,
        "scope": "Matplotlib text versus polyline/Bezier strokes; not a full PDF collision audit",
    }


def main() -> None:
    """Export a separately versioned review candidate and its local identity checks."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    run = new_artifact_directory(ROOT, "figures", "main_theory_perspective")
    (run / "qa").mkdir()
    inputs = [
        sealed.NPZ,
        sealed.EXACT,
        sealed.SVG,
        sealed.GRAPHS,
        BASELINE / "source_identity.json",
        BASELINE / "fig_02.pdf",
    ]
    identities = {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs}
    prior = json.loads((BASELINE / "source_identity.json").read_text(encoding="utf-8"))
    with np.load(sealed.NPZ, allow_pickle=False) as stored:
        arrays = {k: stored[k] for k in stored.files}
    hashes = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()}
    curves, paths = sealed.read_curve_paths()
    if hashes != prior["array_hashes"] or paths != prior["curve_paths"]:
        raise ValueError("Sealed arrays or polylines differ from the approved baseline.")
    exact = json.loads(sealed.EXACT.read_text(encoding="utf-8"))
    graphs = json.loads(sealed.GRAPHS.read_text(encoding="utf-8"))["graphs"]
    for font in [FontProperties(family="Arial"), FontProperties(family="Arial", style="italic")]:
        findfont(font, fallback_to_default=False)
    sealed.set_publication_style(PROFILE)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": BODY,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig = compose(graphs, arrays, curves, exact)
    by_name = {a.get_label(): a for a in fig.axes}
    group_names = ["source_graph", "target_graph", "match_R", "match_Q", "loss_R", "loss_Q"]
    require_matplotlib_panel_alignment(
        fig,
        axes=[by_name[n] for n in group_names],
        panel_ids=group_names,
        row_groups=[],
        column_groups=[
            {"id": "graphs", "panels": group_names[:2]},
            {"id": "matchings", "panels": group_names[2:4]},
            {"id": "loss_blocks", "panels": group_names[4:]},
        ],
        strict=True,
        json_out=run / "qa/panel_alignment.json",
    )
    g = geometry(fig)
    write_json(run / "qa/text_geometry.json", g)
    write_json(run / "qa/stroke_clearance.json", stroke_audit(fig))
    for extension in ["pdf", "svg"]:
        fig.savefig(run / ("fig_02." + extension), dpi=450, facecolor="white")
    fig.savefig(run / "fig_02_preview.png", dpi=300, facecolor="white")
    write_json(
        run / "source_identity.json",
        {
            "inputs": identities,
            "array_hashes": hashes,
            "curve_paths": paths,
            "arrays_match_review_baseline": hashes == prior["array_hashes"],
            "curves_match_review_baseline": paths == prior["curve_paths"],
            "inputs_unchanged": all(digest(ROOT / p) == h for p, h in identities.items()),
            "loss_R_exact": exact["loss_R_exact"],
            "loss_Q_exact": exact["loss_Q_exact"],
            "F_ratio_exact": str(Fraction(exact["loss_R_exact"]) / Fraction(exact["loss_Q_exact"])),
            "source_direct_edges": len(graphs["source"]["direct_edges"]),
            "target_direct_edges": len(graphs["target"]["direct_edges"]),
            "K_block_order": "First 3 and next 3 rows/columns of the archived candidate ordering",
            "e_edges": np.argwhere(arrays["coupling_R"] > 0).tolist(),
            "q_edges": np.argwhere(arrays["coupling_Q"] > 0).tolist(),
            "new_objective_evaluation": False,
            "new_solver": False,
            "perspective_metric": False,
            "bar_display_lower_bound": 1e-6,
        },
    )
    shutil.copyfile(Path(__file__), run / Path(__file__).name)
    for name, cmd in {
        "pdf_text": ["audit_pdf_text.py", str(run / "fig_02.pdf"), "--min-pt", "6.5", "--json"],
        "collisions": [
            "audit_figure_collisions.py",
            str(run / "fig_02.pdf"),
            "--json-out",
            str(run / "qa/collisions.json"),
        ],
        "source_validation": ["validate_figure.py", str(Path(__file__)), "--json"],
    }.items():
        run_required_check(
            [sys.executable, str(SKILL / cmd[0]), *cmd[1:]],
            log_path=run / "qa" / (name + ".log"),
            timeout=60,
        )
    plt.close(fig)
    print(
        json.dumps(
            {
                "run": run.relative_to(ROOT).as_posix(),
                "geometry": g["status"],
                "overlaps": g["overlaps"],
                "outside": g["outside"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
