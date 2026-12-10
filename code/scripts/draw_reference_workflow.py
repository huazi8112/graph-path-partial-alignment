"""Compose the seven-stage assessment diagram using the existing sealed control."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from scipy.spatial import ConvexHull  # type: ignore[import-untyped]

WIDTH, HEIGHT = 178.0, 170.0
INK = "#3C302C"
RULE = "#78706B"
PURPLE = "#C65D55"
GREEN = "#D99A65"
CORAL = "#A24457"
PALE = "#F2E8E0"
PATH_P = "#579B91"
PATH_S = "#C56564"
RETURN = "#879F73"
NUMERICAL = "#839ABA"
PLAN_P = "#B46E95"
PLAN_S = "#6F95B4"
STAGE_COLORS = {
    "a": "#D47769",
    "b": "#D5A266",
    "c": "#609B90",
    "d": "#A38AB5",
    "e": "#92A774",
    "f": "#7C9FB7",
    "g": "#C8879E",
}


def _text(ax: Axes, x: float, y: float, label: str, **kwargs: Any) -> None:
    ax.text(
        x, y, label, color=kwargs.pop("color", INK), fontsize=kwargs.pop("fontsize", 6), **kwargs
    )


def _panel(fig: Figure, bounds: tuple[float, float, float, float], tag: str, label: str) -> Axes:
    x, y, width, height = bounds
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, width / WIDTH, height / HEIGHT), label=tag)
    ax.set(xlim=(0, width), ylim=(0, height), aspect="equal")
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0.2, 0.2),
            width - 0.4,
            height - 0.4,
            boxstyle="round,pad=0,rounding_size=0.8",
            fc="white",
            ec=RULE,
            lw=0.65,
        )
    )
    ax.add_patch(
        Rectangle((0.5, height - 6.3), width - 1, 5.8, fc=STAGE_COLORS[tag], ec="none", alpha=0.12)
    )
    _text(ax, 1.8, height - 1.9, tag, weight="bold", fontsize=8, va="top", gid="panel_label")
    _text(ax, 6.5, height - 2.1, label, fontsize=6.8, weight="bold", va="top")
    ax.plot([1.8, width - 1.8], [height - 6.6] * 2, c="#DED5CE", lw=0.4)
    return ax


def _arrow(
    ax: Axes,
    a: tuple[float, float],
    b: tuple[float, float],
    color: str = "#CAA684",
    lw: float = 1.6,
) -> None:
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=7.5, lw=lw, color=color))


def _matrix(
    ax: Axes, values: np.ndarray, x: float, y: float, width: float, cmap: Any, vmax: float
) -> None:
    cell = width / len(values)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            ax.add_patch(
                Rectangle(
                    (x + j * cell, y + (len(values) - i - 1) * cell),
                    cell,
                    cell,
                    fc=cmap(float(value) / vmax),
                    ec="#E8DED5",
                    lw=0.13,
                )
            )
    ax.add_patch(Rectangle((x, y), width, width, fill=False, ec="#BAA69B", lw=0.4))


def _cloud(
    ax: Axes, data: dict[str, Any], x: float, y: float, scale: float, ids: np.ndarray, color: str
) -> None:
    points = data["xy"] * scale + [x, y]
    ax.scatter(points[:, 0], points[:, 1], s=0.11, c="#D6CEC5", lw=0, rasterized=True)
    ax.scatter(
        points[ids, 0], points[ids, 1], s=3.8, c=color, edgecolors="white", lw=0.15, zorder=4
    )


def _path_map(ax: Axes, data: dict[str, Any], key: str, x: float, y: float, scale: float) -> None:
    xy = data["xy"]
    coords = xy * scale + [x, y]
    hull = coords[ConvexHull(coords).vertices]
    ax.add_patch(Polygon(hull, fc="#F5E6E3", ec="#C3AEA5", lw=0.35))
    kept = coords[xy[:, 0] <= data["boundary"]]
    ax.add_patch(Polygon(kept[ConvexHull(kept).vertices], fc="#F4E6D4", ec="none"))
    ax.scatter(coords[:, 0], coords[:, 1], s=0.13, c="#D1BDB0", lw=0, rasterized=True)
    segments = data["routes"][key]["segments"] * scale + [x, y]
    ax.add_collection(LineCollection(segments, colors="#C0A79F", linewidths=0.18, alpha=0.7))
    route = data["routes"][key]["path"] * scale + [x, y]
    color = PATH_P if key == "P" else PATH_S
    ax.plot(*route.T, color="white", lw=1.25)
    ax.plot(*route.T, color=color, lw=0.8)
    ax.scatter(route[[0, -1], 0], route[[0, -1], 1], s=9, fc="white", ec=color, lw=0.6, zorder=5)
    boundary = data["boundary"] * scale + x
    ax.plot([boundary, boundary], [y, y + 66 * scale], c="#89838C", lw=0.5, ls=(0, (2, 2)))
    ax.plot([x + 39 * scale, x + 49 * scale], [y + 5 * scale] * 2, c=INK, lw=0.6)
    _text(ax, x + 44 * scale, y + 9 * scale, "10", ha="center", fontsize=5.5)


def compose(data: dict[str, Any], cost_cmap: Any, mass_cmap: Any) -> tuple[Figure, list[Axes]]:
    """Draw six sequential transitions in a reference-inspired seven-panel composition.

    Quantitative miniatures use the original 8-by-8 distances and certified plans.
    Input feature-table glyphs have no numerical encoding and represent optional fields.
    Native point clouds and both path maps use isotropic coordinate scales.
    """
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="white")
    a = _panel(fig, (5, 132, 81, 32), "a", "Input data")
    b = _panel(fig, (92, 132, 81, 32), "b", "Graph and path domains")
    c = _panel(fig, (5, 87, 168, 39), "c", "Path intervention and four-arm cost construction")
    d = _panel(fig, (5, 47, 81, 34), "d", "Fixed-mass partial matching")
    e = _panel(fig, (92, 47, 81, 34), "e", "Numerical and exact checks")
    f = _panel(fig, (5, 6, 81, 35), "f", "Couplings and transport readouts")
    g = _panel(fig, (92, 6, 81, 35), "g", "Reference-aware evaluation")

    # a: Two input rows, each with coordinates and an unquantified feature-table icon.
    for ypos, color, ids, label in [
        (14.5, PURPLE, data["source"], "Source X"),
        (3.5, GREEN, data["target"], "Target Y"),
    ]:
        _cloud(a, data, 3, ypos, 0.14, ids, color)
        _text(a, 14, ypos + 7.7, label, color=color, weight="bold")
        _text(a, 14, ypos + 3.8, "Coordinates")
        _arrow(a, (29, ypos + 5), (34, ypos + 5), color="#B4B3B6", lw=0.7)
        for i in range(4):
            for j in range(8):
                a.add_patch(
                    Rectangle(
                        (34 + j * 1.1, ypos + 2.5 + i * 1.3),
                        0.9,
                        1.1,
                        fc=color,
                        ec="none",
                        alpha=0.5 if j % 2 else 0.9,
                    )
                )
        _text(a, 34, ypos + 8.2, "Optional features", fontsize=5.6)
        for j in range(8):
            a.add_patch(
                Rectangle((59 + j * 1.65, ypos + 3), 1.25, 3.5, fc=color, ec="white", lw=0.15)
            )
        _text(a, 59, ypos + 8.2, "Capacity vector", fontsize=5.6)
        _text(a, 59, ypos + 0.6, "a" if label == "Source X" else "b", fontsize=5.6)
    _text(a, 4, 1.3, "Illustration: 8 candidates / side; unit capacities; m = 4", fontsize=5.7)

    # b: The path domain is a constraint on graph traversal, not a learned tissue mask.
    for left, key, color, name in [
        (3, "P", PATH_P, "Permissive P"),
        (40, "S", PATH_S, "Restricted S"),
    ]:
        xy = data["xy"]
        positions = xy * 0.27 + [left, 4]
        hull = positions[ConvexHull(positions).vertices]
        kept = xy[:, 0] <= data["boundary"]
        b.add_patch(Polygon(hull, fc="#F7EAE3", ec="#BBAEA4", lw=0.3))
        if key == "S":
            kept_xy = positions[kept]
            b.add_patch(Polygon(kept_xy[ConvexHull(kept_xy).vertices], fc="#E8EFE8", ec="none"))
        graph_segments = data["graph_segments"]
        if key == "S":
            valid = np.all(graph_segments[:, :, 0] <= data["boundary"], axis=1)
            graph_segments = graph_segments[valid]
        b.add_collection(
            LineCollection(
                graph_segments * 0.27 + [left, 4],
                colors="#C0B7AF",
                linewidths=0.14,
                rasterized=True,
            )
        )
        b.scatter(positions[:, 0], positions[:, 1], s=0.13, c="#D9CDC1", lw=0, rasterized=True)
        points = positions[data["target"]]
        b.scatter(points[:, 0], points[:, 1], s=5, fc=color, ec="white", lw=0.2, zorder=4)
        boundary = data["boundary"] * 0.27 + left
        b.plot([boundary, boundary], [4, 22], color="#8E8983", lw=0.5, ls="--")
        _text(b, left + 19.8, 18.3, name, color=color, weight="bold", fontsize=5.9)
        _text(
            b,
            left + 19.8,
            13.1,
            "Graph vertices\nand fixed ends",
            va="top",
            linespacing=1.5,
            fontsize=5.8,
        )
    b.plot([39, 39], [3, 23], color="#D8D5DB", lw=0.4)
    _text(b, 3, 1.4, "Edges and lengths stay fixed; admissible traversals change", fontsize=5.7)

    # c: Native path maps, a true local enlargement and full numerical cost miniatures.
    for x, key, label in [(3, "P", "P: 23 pitches"), (29, "S", "S: 24 pitches")]:
        _path_map(c, data, key, x, 7, 0.32)
        _text(
            c, x + 10, 3.7, label, ha="center", color=PATH_P if key == "P" else PATH_S, fontsize=6
        )
    _arrow(c, (24, 17), (28, 17), color="#99969D", lw=0.7)
    path_p = data["routes"]["P"]["path"]
    path_s = data["routes"]["S"]["path"]
    set_p = {tuple(row) for row in path_p}
    changed = np.array([row for row in path_s if tuple(row) not in set_p])
    center = changed.mean(0)
    low, high = center - [3.8, 5.2], center + [3.8, 5.2]
    zoom_scale = 1.3
    zoom_origin = np.array([61, 10])
    c.add_patch(Rectangle((60.5, 9.5), 10.8, 14.3, fill=False, ec="#A5A1A9", lw=0.4))
    for key, color in [("P", PATH_P), ("S", PATH_S)]:
        route = data["routes"][key]["path"]
        selected = np.all((route >= low) & (route <= high), axis=1)
        points = (route[selected] - low) * zoom_scale + zoom_origin
        c.plot(*points.T, color=color, lw=0.7, ls="--" if key == "P" else "-")
    _text(c, 65.7, 26, "Path inset", ha="center", fontsize=5.8)
    _text(c, 65.7, 5, "+1 pitch", ha="center", color=CORAL)
    _arrow(c, (51.5, 17), (59, 17), color="#99969D", lw=0.7)
    _matrix(c, data["delta"], 79, 9, 17, mass_cmap, 1)
    _text(c, 87.5, 27.3, "Δdᵧ: all 8 × 8", ha="center", fontsize=5.8)
    _text(c, 87.5, 6.6, "0 / 1 pitch", ha="center", fontsize=5.6)
    _text(c, 87.5, 4.7, "5 pairs increase", ha="center", color=CORAL, fontsize=5.8)
    c.plot([102, 102], [3, 30], c="#D8D5DB", lw=0.4)
    vmax = max(float(np.max(data[k])) for k in ["cx", "cx_s", "cp", "cs"])
    for left, bottom, name, values in [
        (110, 17, "Cₓ(P)", data["cx"]),
        (139, 17, "Cₓ(S)", data["cx_s"]),
        (110, 4, "Cᵧ(P)", data["cp"]),
        (139, 4, "Cᵧ(S)", data["cs"]),
    ]:
        _matrix(c, values, left, bottom, 9.2, cost_cmap, vmax)
        _text(c, left + 10.2, bottom + 4.6, name, va="center", fontsize=5.7)
    _text(c, 133, 29.1, "P/P   S/P   P/S   S/S", ha="center", fontsize=6, weight="bold")
    for k in range(40):
        c.add_patch(
            Rectangle((164.5, 4 + 20 * k / 40), 1.3, 20 / 40, fc=cost_cmap(k / 39), ec="none")
        )
    _text(c, 165.1, 1.7, "0", ha="center", fontsize=5.6)
    _text(c, 161, 26.1, f"{vmax:.2f}", ha="center", fontsize=5.6)
    _text(
        c,
        3,
        1.2,
        (
            "Fixed endpoints, capacities, mass, power and scale  ·  illustrative"
            " costs: p = 1; scale = 26.5"
        ),
        fontsize=5.6,
    )

    # d: Objective and capped marginals, illustrated by a complete feasible coupling.
    _text(d, 3, 24.1, "Minimize structural distortion", weight="bold", fontsize=6.1)
    _text(d, 3, 20, r"$F(\Pi)=m^{-2}\sum_{e,f}r_{ef}^{2}\Pi_e\Pi_f$", fontsize=8.4)
    _text(d, 3, 16.1, "Π ≥ 0; Π1 ≤ a; Πᵀ1 ≤ b; ΣΠ = m", fontsize=6.6)
    for left, key, name in [(5, "cx", "Cₓ"), (25, "cp", "Cᵧ")]:
        _matrix(d, data[key], left, 3.5, 11, cost_cmap, vmax)
        _text(d, left + 5.5, 1.2, name, ha="center")
    _arrow(d, (38, 9), (45, 9), color="#9B98A0", lw=0.7)
    _matrix(d, data["plans"][0], 48, 3.5, 11, mass_cmap, 1)
    _text(d, 53.5, 1.2, "Π", ha="center")
    for i, mass in enumerate(data["plans"][0].sum(1)):
        d.add_patch(
            Rectangle(
                (61, 3.5 + (7 - i) * 1.375),
                2.7,
                1,
                fc="#AF97C0" if mass else "white",
                ec="#BAADBF",
                lw=0.25,
            )
        )
    _text(d, 66, 11.2, "Row mass\n≤ capacity", fontsize=5.8, va="center", linespacing=1.6)

    # e: Numerical status is not a global-optimum certificate.
    e.plot([40, 40], [2, 25], c="#D8D5DB", lw=0.4)
    _text(e, 3, 23.8, "Cross-score both saved plans", color=NUMERICAL, weight="bold", fontsize=6.1)
    _text(e, 20, 19.6, "P/P", ha="center", fontsize=5.9)
    _text(e, 31.5, 19.6, "P/S", ha="center", fontsize=5.9)
    for i, label in enumerate(["PP plan", "PS plan"]):
        y = 14.7 - i * 5.5
        _text(e, 3, y, label, fontsize=5.6, va="center")
        for j in range(2):
            value = data["cross_objectives"][i, j]
            e.add_patch(
                Rectangle(
                    (14.5 + j * 11.5, y - 2.5),
                    11.5,
                    5,
                    fc="#E9F0E6" if value == 0 else "#F7E8E3",
                    ec="white",
                    lw=0.5,
                )
            )
            number = "0" if value == 0 else f"{value:.2g}"
            _text(
                e,
                20.2 + j * 11.5,
                y,
                number,
                ha="center",
                va="center",
                fontsize=5.8,
                color=RETURN if value == 0 else CORAL,
            )
    _text(e, 3, 3.2, "Retain starts / budgets / status", fontsize=5.6)
    _text(e, 44, 23.8, "Zero-residual graph", color=RETURN, weight="bold", fontsize=6.1)
    points = np.array([[48, 11], [58, 18], [69, 11], [58, 5]])
    for i in range(4):
        for j in range(i):
            e.plot(*points[[i, j]].T, color="#A2B18E", lw=0.6)
    e.scatter(points[:, 0], points[:, 1], s=8, c=RETURN, ec="white", lw=0.25, zorder=4)
    _text(e, 44, 1.3, "Unique 4-clique certifies control", fontsize=5.6)

    # f: Certified outputs with all entries, not a fabricated dense alignment.
    for left, plan, name, recovery, color in [
        (4, data["plans"][0], "P/P", 4, PLAN_P),
        (43, data["plans"][1], "P/S", 1, PLAN_S),
    ]:
        arm_cmap = LinearSegmentedColormap.from_list("binary_arm", ["#FFFFFF", color])
        _matrix(f, plan, left, 12, 11, arm_cmap, 1)
        _text(f, left + 5.5, 24.7, name, ha="center", color=color, weight="bold")
        for k in range(8):
            y = 12.2 + (7 - k) * 1.5
            for x, mass in [(left + 21, plan.sum(1)[k]), (left + 31, plan.sum(0)[k])]:
                f.scatter(
                    [x], [y], s=3.8, fc=color if mass else "white", ec=color, lw=0.4, zorder=3
                )
        for i, j in zip(*np.nonzero(plan)):
            f.plot(
                [left + 21, left + 31],
                [12.2 + (7 - i) * 1.5, 12.2 + (7 - j) * 1.5],
                color=color,
                lw=0.6,
            )
        _text(f, left + 21, 24.7, "X", ha="center", fontsize=5.6)
        _text(f, left + 31, 24.7, "Y", ha="center", fontsize=5.6)
        _text(f, left + 5.5, 7.7, "F = 0", fontsize=6, ha="center")
        _text(
            f,
            left + 24,
            7.7,
            f"{recovery}/4 pairs",
            color=color,
            fontsize=6,
            weight="bold",
            ha="center",
        )
    _text(f, 4, 1.7, "Coverage + conditional barycentres accompany the plan", fontsize=5.7)

    # g: Distinct evidence roles, with no reference-to-optimization feedback arrow.
    for y, color, title, detail in [
        (23, "#A087B3", "Exact constructions", "Reference optimality and support"),
        (14.1, "#D59A68", "Controlled identities", "48 cases; baselines and ablations"),
        (6.2, "#8AA375", "Natural tissues", "Regional / expression / coverage"),
    ]:
        _text(g, 27, y + 1.7, title, color=color, weight="bold", fontsize=6.1)
        _text(g, 27, y - 1.8, detail, fontsize=5.7)
    z = np.linspace(0, 1.4, 101)
    g.plot(3 + z / 1.4 * 17, 22 + np.minimum(z**2, 1) * 5, color="#A087B3", lw=0.7)
    g.plot([3, 21], [22, 22], color="#ACA0B1", lw=0.4)
    for i in range(48):
        g.add_patch(
            Rectangle((3 + i % 12 * 1.45, 12.6 + i // 12 * 1.2), 1.1, 0.8, fc="#D59A68", ec="none")
        )
    for i, (arm, count) in enumerate(zip(["PP", "SP", "PS", "SS"], data["natural_joint"])):
        g.add_patch(
            Rectangle(
                (3.2 + 4.7 * i, 5),
                3,
                5 * count / 384,
                fc=["#B46E95", "#D59A68", "#6F95B4", "#8AA375"][i],
                ec="none",
            )
        )
        _text(g, 4.7 + 4.7 * i, 5.7, arm, ha="center", fontsize=5.2)
    _text(g, 3, 10.8, "Joint / 384", fontsize=5.2)
    _text(g, 3, 1.5, "Independent anatomical precision remains unestablished", fontsize=5.6)

    connections = fig.add_axes((0, 0, 1, 1), label="connectors", zorder=0)
    connections.set(xlim=(0, WIDTH), ylim=(0, HEIGHT))
    connections.set_axis_off()
    for start, end in [
        ((86.2, 148), (91.8, 148)),
        ((132, 131.8), (132, 126.2)),
        ((45.5, 86.8), (45.5, 81.2)),
        ((86.2, 64), (91.8, 64)),
        ((86.2, 23.5), (91.8, 23.5)),
    ]:
        _arrow(connections, start, end)
    connections.plot([132, 132, 45.5], [46.8, 44, 44], c="#CAA684", lw=1.6)
    _arrow(connections, (45.5, 44), (45.5, 41.2))
    return fig, [a, b, c, d, e, f, g]
