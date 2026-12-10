"""Compose the three-module review plate from frozen numerical arrays.

Every coordinate is plotted in native orientation with isotropic mm/pitch scaling.
The tissue clip triangulation and affine transforms serve display only. They do
not construct a graph, calculate distances, score a plan, or fit a model.
"""

from __future__ import annotations

from itertools import combinations
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyArrow, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.text import Text
from scipy.spatial import Delaunay  # type: ignore[import-untyped]

INK = "#111827"
GRAY = "#4B5563"


def _text(ax: Axes, x: float, y: float, label: str, **kwargs: Any) -> Text:
    return ax.text(
        x,
        y,
        label,
        fontsize=max(6.5, kwargs.pop("fontsize", 6.5)),
        color=kwargs.pop("color", INK),
        va=kwargs.pop("va", "center"),
        **kwargs,
    )


def _arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=6,
            color="#1F2937",
            lw=0.9,
            shrinkA=0,
            shrinkB=0,
        )
    )


def _badge(ax: Axes, x: float, y: float, number: int) -> None:
    ax.add_patch(Circle((x, y), 1.9, fc="#FDE047", ec="none", zorder=10))
    _text(ax, x, y, str(number), ha="center", weight="bold", fontsize=7.5, zorder=11)


def _module(fig: Figure, box: tuple[float, float, float, float], label: str, title: str) -> Axes:
    x, y, w, h = box
    ax = fig.add_axes((x / 178, y / 122, w / 178, h / 122), label=label)
    ax.set(xlim=(0, w), ylim=(0, h), aspect="equal", xticks=[], yticks=[])
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0, 0),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=4",
            fc="white",
            ec="#1E6B52",
            lw=1.1,
            ls=(0, (4, 2.5)),
            clip_on=False,
            zorder=-2,
        )
    )
    _text(ax, -1.5, h + 1.1, label, fontsize=10, weight="bold", gid="panel_label")
    _text(ax, 4.5, h - 4, title, fontsize=7.5, weight="bold")
    return ax


def _matrix(
    ax: Axes, arr: np.ndarray, x: float, y: float, w: float, h: float, cmap: Any, vmax: float
) -> None:
    nr, nc = arr.shape
    for i, row in enumerate(arr):
        for j, value in enumerate(row):
            ax.add_patch(
                Rectangle(
                    (x + j * w / nc, y + (nr - i - 1) * h / nr),
                    w / nc,
                    h / nr,
                    fc=cmap(float(value) / vmax),
                    ec="#D1D5DB",
                    lw=0.35,
                )
            )
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="#1F2937", lw=0.7))


def _tissue(
    ax: Axes,
    data: dict[str, Any],
    style: dict[str, Any],
    x: float,
    y: float,
    domain: str | None = None,
    endpoint_key: str = "target",
) -> None:
    xy = data["xy"]
    s = style["tissue_scale_mm_per_pitch"]
    points = xy * s + [x, y]
    colors = np.array([to_rgb(c) for c in style["layer_colors"]])[data["layer_codes"]]
    alpha = np.full(len(xy), style["tissue_alpha"]["input" if domain is None else "path"])
    if domain == "S":
        alpha[xy[:, 0] > data["boundary"]] = style["tissue_alpha"]["excluded"]
    diameter = s * 72 / 25.4 * 0.96
    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=diameter**2,
        c=np.column_stack((colors, alpha)),
        lw=0,
        zorder=1,
        rasterized=True,
    )
    w, h = xy.max(0) * s
    ax.add_patch(
        Rectangle((x - 0.5, y - 0.5), w + 1, h + 1, fc="none", ec="#94A3B8", lw=0.5, zorder=2)
    )
    if domain is not None:
        segments = data["graph_segments"]
        if domain == "S":
            segments = segments[np.all(segments[:, :, 0] <= data["boundary"], axis=1)]
            footprint = MplPath.make_compound_path_from_polys(data["clip_triangles"] * s + [x, y])
            patch = Rectangle(
                (x + data["boundary"] * s, y),
                w - data["boundary"] * s,
                h,
                fc="none",
                ec="#84918C",
                hatch="////",
                lw=0,
                zorder=2,
            )
            patch.set_clip_path(footprint, ax.transData)
            ax.add_patch(patch)
            ax.plot(
                [x + data["boundary"] * s] * 2,
                [y - 0.5, y + h + 0.5],
                c="#E79A8F",
                lw=0.65,
                ls=(0, (3, 2)),
                zorder=3,
            )
        ax.add_collection(
            LineCollection(
                segments * s + [x, y],
                colors="#8B9692",
                lw=0.10,
                alpha=0.45,
                rasterized=True,
                zorder=1.5,
            )
        )
    candidates = points[data[endpoint_key]]
    ax.scatter(
        candidates[:, 0],
        candidates[:, 1],
        s=10 if domain is None else 6,
        fc=INK,
        ec="white",
        lw=0.35,
        zorder=4,
    )
    if domain is not None:
        route = data["paths"][domain] * s + [x, y]
        color = style["palette"]["path_p" if domain == "P" else "path_s"]
        ax.add_collection(LineCollection([route], colors="white", lw=1.7, zorder=5))
        ax.add_collection(LineCollection([route], colors=color, lw=1.2, zorder=6))
        ax.scatter(
            route[[0, -1], 0], route[[0, -1], 1], s=8, fc="white", ec=color, lw=0.7, zorder=7
        )


def _inputs(ax: Axes, data: dict[str, Any], style: dict[str, Any]) -> None:
    for x, key, label in [(4, "source", r"Source $X$"), (30, "target", r"Target $Y$")]:
        _text(ax, x + 9, 40.5, label, weight="bold", ha="center")
        _tissue(ax, data, style, x, 17.6, endpoint_key=key)
    _text(ax, 28, 44.7, "3,632 observed spots · same section", ha="center", color=GRAY)
    s = style["tissue_scale_mm_per_pitch"]
    ax.plot([4, 4 + 10 * s], [14.4, 14.4], c=INK, lw=0.8)
    _text(ax, 8.5, 14.4, "10 pitches")
    # This empty grid is a feature icon, not an invented gene-expression array.
    for row in range(3):
        for col in range(4):
            ax.add_patch(
                Rectangle((30 + col, 13.3 + row), 0.9, 0.9, fc="#DAEAF4", ec="#66869C", lw=0.25)
            )
    _text(ax, 35, 15.0, "Optional features")
    _text(ax, 28, 10.7, r"8 candidates/side · unit capacities · $m=4$", ha="center")
    for i, (name, color) in enumerate(
        zip(["L1", "L2", "L3", "L4", "L5", "L6", "WM"], style["layer_colors"])
    ):
        legend_x = 4 + i * 6.9
        ax.scatter(legend_x, 5.2, s=10, c=color, lw=0)
        _text(ax, legend_x + 1.4, 5.2, name)


def _paths(ax: Axes, data: dict[str, Any], style: dict[str, Any]) -> None:
    for x, key, name in [(4, "P", "Permissive P"), (28, "S", "Restricted S")]:
        color = style["palette"]["path_p" if key == "P" else "path_s"]
        _text(ax, x + 9, 37.5, name, ha="center", weight="bold")
        _tissue(ax, data, style, x, 14.6, key)
        _text(
            ax,
            x + 9,
            11.5,
            f"{data['stats']['path_lengths'][0 if key == 'P' else 1]} pitches",
            ha="center",
            weight="bold",
            color=color,
        )
    _text(ax, 45.8, 24.5, "Excluded", rotation=90, ha="center", color=GRAY)
    _badge(ax, 4, 42, 1)
    _text(ax, 7, 42, "Path domains · fixed endpoints (5-NN)", weight="bold")
    _arrow(ax, (24, 26), (26.2, 26))
    # The center is a display window only; both complete archived paths are clipped.
    center = np.array([29.0, 55.0])
    circle = Circle(
        (23.9, 7.5),
        4.95,
        fc="white",
        ec=INK,
        lw=0.6,
        clip_on=False,
        zorder=5,
        gid="path_magnifier",
    )
    ax.add_patch(circle)
    for key in ["P", "S"]:
        path = data["paths"][key]
        segments = np.stack((path[:-1], path[1:]), axis=1)
        segments = (segments - center) * 1.05 + [23.9, 7.5]
        lines = LineCollection(
            segments,
            colors=style["palette"]["path_p" if key == "P" else "path_s"],
            lw=1.1,
            linestyles=(0, (3, 1.5)) if key == "P" else "solid",
            zorder=6,
        )
        lines.set_clip_path(circle)
        ax.add_collection(lines)
    selected = center * style["tissue_scale_mm_per_pitch"] + [28, 14.6]
    ax.add_patch(Circle(tuple(selected), 1.5, fc="none", ec=INK, lw=0.5, zorder=8))
    ax.plot([selected[0] - 1.5, 28.4], [selected[1] - 1.0, 9.0], c=GRAY, lw=0.5, zorder=4)
    _text(ax, 33, 4.0, "+1 pitch", weight="bold", color=style["palette"]["path_s"])


def _costs(ax: Axes, data: dict[str, Any], style: dict[str, Any]) -> None:
    cmap = LinearSegmentedColormap.from_list("scaled_cost", style["cost_cmap"])
    delta_cmap = LinearSegmentedColormap.from_list("increase", ["white", "#8B5CF6"])
    _badge(ax, 55.5, 42, 2)
    _text(ax, 58.3, 42, "Target change", weight="bold")
    _text(ax, 62.3, 36.3, r"$\Delta d_Y$", fontsize=9.3, ha="center")
    _text(ax, 62.3, 32.9, "(pitches)", ha="center")
    _matrix(ax, data["delta"], 53.6, 12.9, 17.6, 17.6, delta_cmap, 1.0)
    for i in range(8):
        _text(ax, 54.7 + i * 2.2, 11.1, str(i + 1), ha="center")
        _text(ax, 52.0, 29.4 - i * 2.2, str(i + 1), ha="center")
    _text(ax, 62.3, 7.6, "5 pairs increase", ha="center", weight="bold")
    _text(ax, 62.3, 4.3, "0 / 1 pitch", ha="center", color=GRAY)
    _arrow(ax, (48.4, 23), (50.3, 23))
    _badge(ax, 81, 42, 3)
    _text(ax, 83.7, 42, "Four-arm costs", weight="bold")
    _text(ax, 91, 37.5, "{P, S} × {P, S}", ha="center")
    for x, name in [(80.0, "P"), (93.0, "S")]:
        _text(ax, x + 4.8, 32.9, name, ha="center", weight="bold")
    for y, name, keys in [(20.7, r"$C_X$", ("cx", "cx_s")), (7.3, r"$C_Y$", ("cy_p", "cy_s"))]:
        _text(ax, 79.2, y + 4.8, name, fontsize=9.3, ha="right")
        for x, key in zip([80.0, 93.0], keys):
            _matrix(ax, data[key], x, y, 9.6, 9.6, cmap, 2.61)
    _arrow(ax, (72.0, 23), (74.0, 23))
    # Gradient pixels are color-key decoration, never experimental values.
    for j in range(128):
        ax.add_patch(
            Rectangle((103.5, 7.3 + j * 23 / 128), 1.5, 23 / 128, fc=cmap(j / 127), ec="none")
        )
    ax.add_patch(Rectangle((103.5, 7.3), 1.5, 23, fc="none", ec=INK, lw=0.7))
    _text(ax, 104.2, 32.9, "2.61", ha="center")
    _text(ax, 104.2, 4.7, "0", ha="center")
    _text(ax, 91, 2.8, r"Scaled cost: $d\,/\,26.5$", ha="center")


def _subframe(fig: Figure, x: float, w: float, title: str, number: int) -> Axes:
    ax = fig.add_axes((x / 178, 7 / 122, w / 178, 44 / 122), label=f"c{number}")
    ax.set(xlim=(0, w), ylim=(0, 44), aspect="equal", xticks=[], yticks=[])
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0, 0),
            w,
            44,
            boxstyle="round,pad=0,rounding_size=1.5",
            fc="none",
            ec="#9CA3AF",
            lw=0.5,
            ls=(0, (3, 2)),
            clip_on=False,
            zorder=20,
            gid=f"subunit_frame_c{number}",
        )
    )
    _badge(ax, 2.9, 40.7, number)
    _text(ax, 5.8, 40.7, title, weight="bold", fontsize=6.7)
    return ax


def _matching(ax: Axes, data: dict[str, Any]) -> None:
    _text(ax, 18, 36.2, "P/P plan · P/S costs", ha="center", gid="cross_cost_condition")
    loss = data["example_pairwise_loss"]
    _matrix(
        ax,
        loss,
        2,
        20,
        10,
        10,
        LinearSegmentedColormap.from_list("squared_loss", ["white", "#E64B35"]),
        float(loss.max()),
    )
    _text(ax, 7, 17.8, "Squared loss", ha="center")
    _text(ax, 7, 14.4, "0–0.0014", ha="center")
    # Read the saved plan's occupied support for cross-cost evaluation. This
    # dashed leftward connector does not depict an optimization producing Pi.
    ax.add_patch(
        FancyArrowPatch(
            (17.5, 25),
            (13, 25),
            arrowstyle="-|>",
            mutation_scale=6,
            color=GRAY,
            lw=0.75,
            ls=(0, (2.5, 1.6)),
            shrinkA=0,
            shrinkB=0,
            gid="saved_plan_cross_cost_evaluation",
        )
    )
    plan = data["coupling_pp"]
    _matrix(
        ax, plan, 19, 19, 12, 12, LinearSegmentedColormap.from_list("mass", ["white", "#2B8CBE"]), 1
    )
    _text(ax, 25, 32.5, "Saved P/P plan", ha="center", gid="saved_pp_plan")
    # Occupancy bars copy active rows/columns of the saved hard plan, without rescoring.
    rows, cols = set(np.where(plan > 0)[0]), set(np.where(plan > 0)[1])
    for i in range(8):
        ax.add_patch(
            Rectangle(
                (31.2, 19 + (7 - i) * 1.5),
                1.3,
                1.5,
                fc="#2B8CBE" if i in rows else "white",
                ec=INK,
                lw=0.3,
            )
        )
        ax.add_patch(
            Rectangle(
                (19 + i * 1.5, 16.8),
                1.5,
                1.3,
                fc="#2B8CBE" if i in cols else "white",
                ec=INK,
                lw=0.3,
            )
        )
    _text(
        ax,
        35.7,
        25,
        r"$\leq a$",
        ha="center",
        va="bottom",
        rotation=90,
        rotation_mode="anchor",
        gid="capacity_a_label",
    )
    _text(ax, 25, 13.5, r"$\leq b$", ha="center")
    _text(ax, 18, 9.3, "Nonnegative coupling", ha="center", color=GRAY)
    _text(ax, 18, 4.1, r"$\mathbf{1}^{\mathsf{T}}\Pi\mathbf{1}=m=4$", fontsize=9.3, ha="center")


def _checks(ax: Axes, data: dict[str, Any]) -> None:
    _text(ax, 1.0, 35.4, "Plan ↓", ha="left", color=GRAY, gid="score_plan_rows")
    _text(ax, 19.3, 37.7, "Cost arm →", ha="center", color=GRAY, gid="score_cost_columns")
    for col, name in enumerate(["P/P", "P/S"]):
        _text(ax, 13.3 + col * 12, 34.8, name, ha="center", weight="bold")
    score_labels = [
        ["0", f"{data['cross_objectives'][0, 1]:.2e}".replace("e-0", "e-")],
        [f"{data['cross_objectives'][1, 0]:.2e}".replace("e-0", "e-"), "0"],
    ]
    for i in range(2):
        _text(ax, 3.5, 30.9 - i * 5.0, ["P/P", "P/S"][i], ha="center")
        for j in range(2):
            zero = i == j
            ax.add_patch(
                Rectangle(
                    (7.3 + j * 12, 23.4 + (1 - i) * 5),
                    12,
                    5,
                    fc="#E0F2FE" if zero else "#FEE2E2",
                    ec=INK,
                    lw=0.5,
                )
            )
            _text(
                ax,
                13.3 + j * 12,
                30.9 - i * 5.0,
                score_labels[i][j],
                ha="center",
                color="#0369A1" if zero else "#B91C1C",
                weight="bold" if zero else "normal",
            )
    _text(ax, 17.5, 19.5, "Zero-residual graph · P/S", ha="center")
    nodes = np.array([[10, 13.7], [17.5, 16.7], [25, 13.7], [17.5, 10.7]])
    ax.add_collection(
        LineCollection(
            [nodes[[i, j]] for i, j in combinations(range(4), 2)], colors="#0F766E", linewidths=0.75
        )
    )
    ax.scatter(nodes[:, 0], nodes[:, 1], s=17, fc="#0F766E", ec=INK, lw=0.5, zorder=4)
    _text(ax, 17.5, 8.0, "Unique 4-clique", ha="center", weight="bold")
    _text(ax, 17.5, 4.7, "Exact certificates vs", ha="center", color=GRAY)
    _text(ax, 17.5, 2.0, "numerical starts", ha="center", color=GRAY)


def _identities(ax: Axes, data: dict[str, Any], style: dict[str, Any]) -> None:
    for left, arm, count in [(1.0, "P/P", 4), (22.3, "P/S", 1)]:
        ax.add_patch(
            FancyBboxPatch(
                (left + 5.1, 32.9),
                9.0,
                3.6,
                boxstyle="round,pad=0,rounding_size=0.7",
                fc="#E0F2FE" if arm == "P/P" else "#FEE2E2",
                ec="none",
            )
        )
        _text(
            ax,
            left + 9.6,
            34.7,
            arm,
            ha="center",
            weight="bold",
            color="#0369A1" if arm == "P/P" else "#B91C1C",
        )
        _text(ax, left + 9.6, 30.4, r"$F=0$", fontsize=8, ha="center")
        _text(ax, left + 2, 27.0, r"$X$", ha="center")
        _text(ax, left + 17, 27.0, r"$Y$", ha="center")
        classification = data["stats"]["reference_classification"][arm]
        active_x, active_y = set(), set()
        for category, color, line_style in [
            ("correct", "#0284C7", "solid"),
            ("mismatched", "#DC2626", (0, (3, 2))),
        ]:
            for i, j in classification[category]:
                ax.add_collection(
                    LineCollection(
                        [[(left + 2, 25 - i * 2.1), (left + 17, 25 - j * 2.1)]],
                        colors=color,
                        linewidths=1.05,
                        linestyles=line_style,
                        zorder=2,
                    )
                )
                active_x.add(i)
                active_y.add(j)
        for xx, active in [(left + 2, active_x), (left + 17, active_y)]:
            for i in range(8):
                ax.add_patch(
                    Circle(
                        (xx, 25 - i * 2.1),
                        0.57,
                        fc="#CBE7F4" if i in active else "white",
                        ec=INK,
                        lw=0.45,
                        zorder=3,
                    )
                )
        _text(
            ax,
            left + 9.6,
            8.0,
            f"{count}/4",
            ha="center",
            weight="bold",
            fontsize=10,
            color="#0284C7" if count == 4 else "#DC2626",
        )
        _text(ax, left + 9.6, 4.6, "identities", ha="center")
    ax.add_collection(LineCollection([[(1.1, 1.5), (3.4, 1.5)]], colors="#0284C7", linewidths=0.9))
    _text(ax, 4.1, 1.5, "Reference")
    ax.add_collection(
        LineCollection(
            [[(16.1, 1.5), (18.4, 1.5)]], colors="#DC2626", linewidths=0.9, linestyles=(0, (3, 2))
        )
    )
    _text(ax, 19.1, 1.5, "Mismatch")
    ax.add_patch(Circle((31.4, 1.5), 0.45, fc="white", ec=INK, lw=0.45))
    _text(ax, 32.6, 1.5, "0 mass")


def _evaluation(ax: Axes, data: dict[str, Any], style: dict[str, Any]) -> None:
    cards = [(29.5, 8.2, "#F0EAF8"), (18.4, 10, "#FFF0DF"), (1.0, 16.2, "#E8F3F0")]
    for y, h, color in cards:
        ax.add_patch(
            FancyBboxPatch(
                (1.3, y), 39.4, h, boxstyle="round,pad=0,rounding_size=1.0", fc=color, ec="none"
            )
        )
    # These three tiny pictograms are qualitative category icons, not result panels.
    ax.plot([2.6, 4.4, 6.3], [31.8, 34.3, 34.3], c="#9D78B7", lw=0.75)
    ax.plot([2.6, 6.3], [33.4, 33.4], c="#C69457", lw=0.5, ls=(0, (2, 1)))
    _text(ax, 8, 35.0, "Exact constructions", weight="bold")
    _text(ax, 8, 31.6, "Optimum & support", color=GRAY)
    for i in range(3):
        for j in range(5):
            ax.add_patch(
                Rectangle((2.2 + j * 0.85, 21.9 + i * 0.85), 0.65, 0.65, fc="#D99A65", ec="none")
            )
    _text(ax, 8, 26.0, "Controlled · 48 cases", weight="bold")
    _text(ax, 8, 23.0, "192 endpoints", color=GRAY)
    _text(ax, 8, 20.0, "Known identities", color=GRAY)
    # Two actual point clouds at icon scale, with no invented outline.
    for x in [2.0, 4.2]:
        xy = data["xy"] * 0.027 + [x, 6.5]
        ax.scatter(xy[:, 0], xy[:, 1], s=0.025, c="#7DA7A0", lw=0, rasterized=True)
    _text(ax, 8, 14.9, "Natural tissues", weight="bold")
    _text(ax, 8, 11.9, "DLPFC · MERFISH", color=GRAY)
    _text(ax, 8, 8.9, "MOSTA · Xenium", color=GRAY)
    _text(ax, 8, 5.8, "Coverage & baselines;", color=GRAY)
    _text(ax, 8, 3.0, "anatomy pending", color=GRAY)


def compose(data: dict[str, Any], style: dict[str, Any]) -> tuple[Figure, list[Axes], list[Axes]]:
    """Build a 178 x 122 mm plate; arrays remain unmodified and unsampled.

    Parameters use native graph order, unit-capacity transport arrays, and
    archived dimensionless costs. Geometric transforms below are display-only.
    """
    triangles = data["xy"][Delaunay(data["xy"]).simplices]
    # Local elementary triangles define a hatch clip, never new observations.
    edge_lengths = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
    data["clip_triangles"] = triangles[np.max(edge_lengths, axis=1) <= 1.000001]
    fig = plt.figure(figsize=(178 / 25.4, 122 / 25.4), facecolor="white")
    a = _module(fig, (4, 64, 56, 53), "a", "Inputs · DLPFC 151674")
    b = _module(fig, (67, 64, 107, 53), "b", "Path-domain intervention & four-arm costs")
    c = _module(
        fig, (4, 3, 170, 55), "c", "Partial GW matching, exact checks & reference-aware evaluation"
    )
    _inputs(a, data, style)
    _paths(b, data, style)
    _costs(b, data, style)
    subs = [
        _subframe(fig, 6.5, 36, "Fixed-mass partial GW", 1),
        _subframe(fig, 45.5, 35, "Saved plans & checks", 2),
        _subframe(fig, 83.5, 43, "Equal loss, different identities", 3),
        _subframe(fig, 129.5, 42, "Reference-aware evaluation", 4),
    ]
    _matching(subs[0], data)
    _checks(subs[1], data)
    _identities(subs[2], data, style)
    _evaluation(subs[3], data, style)
    flow = fig.add_axes((0, 0, 1, 1), label="flow_connections", zorder=10)
    flow.set(xlim=(0, 178), ylim=(0, 122), aspect="equal", xticks=[], yticks=[])
    flow.set_axis_off()
    flow.add_patch(
        FancyArrow(
            60.8,
            89,
            5.2,
            0,
            width=1.7,
            head_width=3.4,
            head_length=1.7,
            length_includes_head=True,
            fc="#9CA3AF",
            ec="none",
        )
    )
    flow.add_patch(
        FancyArrow(
            120.5,
            63.4,
            0,
            -4.8,
            width=1.7,
            head_width=3.4,
            head_length=1.7,
            length_includes_head=True,
            fc="#9CA3AF",
            ec="none",
        )
    )
    for x, end in [(42.9, 45.3), (80.9, 83.3), (126.9, 129.3)]:
        _arrow(flow, (x, 29), (end, 29))
    return fig, [a, b, c], subs
