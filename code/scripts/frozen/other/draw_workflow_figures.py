"""Redraw four Bioinformatics figures from the existing exact evidence."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))
from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from fractions import Fraction  # noqa: E402
from itertools import combinations  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

HERE = _FROZEN.run_directory()
ROOT = _FROZEN.output_root
PRIOR = HERE.parent / "paper2_editorial_figures_001"

import draw_editorial_figures as evidence  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402

from paper2_alignment.publication_figures import save_publication_figure  # noqa: E402

INK = "#162A38"
MUTED = "#48616D"
RULE = "#C8D6DB"
PAPER = "#F2F6F7"
BLUE = "#185C87"
PALE_BLUE = "#E7F0F6"
TEAL = "#117971"
PALE_TEAL = "#E4F2EF"
ORANGE = "#B94B30"
PALE_ORANGE = "#F9EAE4"
OCHRE = "#8C6512"
PALE_OCHRE = "#F7EFDA"
PURPLE = "#694989"

Panel = evidence.archived.SavedPanel
Bounds = tuple[float, float, float, float]
Plate = tuple[Figure, list[Axes], list[dict[str, Any]], dict[str, Any], list[Path]]


def _panel(fig: Figure, bounds: Bounds, letter: str = "") -> Axes:
    ax = evidence.region(fig, bounds, letter)
    evidence.drawing(ax, bounds[2], bounds[3])
    ax.set(xticks=[], yticks=[])
    return ax


def _text(ax: Axes, x: float, y: float, label: str, **style: Any) -> None:
    options: dict[str, Any] = {"fontsize": 6.6, "va": "center", "color": INK}
    options.update(style)
    ax.text(x, y, label, **options)


def _rule(ax: Axes, x0: float, x1: float, y: float, color: str = RULE) -> None:
    ax.plot([x0, x1], [y, y], c=color, lw=0.65, solid_capstyle="butt")


def _arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float], color: str) -> None:
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=6.5,
            lw=0.85,
            color=color,
            shrinkA=0,
            shrinkB=0,
        )
    )


def _label(ax: Axes, x: float, y: float, label: str, color: str = INK) -> None:
    _text(ax, x, y, label, fontsize=7, weight="bold", color=color)


def _map(ax: Axes, data: Panel, boundary: float | None = None) -> None:
    ax.set(xlim=(-1, 61), ylim=(-1, 66), aspect="equal")
    if boundary is not None:
        ax.axvspan(-1, boundary, fc=PALE_TEAL, lw=0, zorder=-2)
        ax.axvline(boundary, c=TEAL, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.scatter(data.xy[:, 0], data.xy[:, 1], s=0.38, c=RULE, lw=0, zorder=0, rasterized=True)


def _candidates(ax: Axes, data: Panel) -> None:
    target = data.xy[list(data.target)]
    source = data.xy[list(data.source)]
    ax.scatter(target[:, 0], target[:, 1], s=23, marker="s", fc="none", ec=PURPLE, lw=0.7)
    ax.scatter(source[:, 0], source[:, 1], s=8, fc="white", ec=BLUE, lw=0.7, zorder=3)


def _plan(ax: Axes, edges: tuple[int, ...], reference: tuple[int, ...]) -> None:
    ax.set_autoscale_on(True)
    ax.imshow(np.zeros((8, 8)), cmap=LinearSegmentedColormap.from_list("blank", [PAPER, PAPER]))
    for index in range(9):
        ax.axvline(index - 0.5, c="white", lw=0.35)
        ax.axhline(index - 0.5, c="white", lw=0.35)
    for edge in edges:
        i, j = divmod(edge, 8)
        ax.add_patch(
            Rectangle((j - 0.43, i - 0.43), 0.86, 0.86, fc=BLUE if edge in reference else ORANGE)
        )


def _figure_one(data: Panel) -> Plate:
    record, sources = evidence.paths()
    fig = evidence.make_figure(96)
    xs = (5, 48, 91, 134)
    axes = [_panel(fig, (x, 32, 39, 56), letter) for x, letter in zip(xs, "abcd", strict=True)]
    flow = _panel(fig, (0, 0, 178, 96))
    for x in xs[:-1]:
        _arrow(flow, (x + 37.8, 83), (x + 42.5, 83), MUTED)
    for ax, label, color in zip(
        axes,
        (
            "Fix the inputs",
            "Change the path domain",
            "Recompute the costs",
            "Certify the soft argmin",
        ),
        (INK, TEAL, TEAL, INK),
        strict=True,
    ):
        _label(ax, 0, 51, label, color)
        _rule(ax, 0, 37, 47, color)

    for x, route_mode in ((xs[0], False), (xs[1], True)):
        ax = _panel(fig, (x + 5, 46, 28, 29))
        _map(ax, data, record["boundary"] if route_mode else None)
        if not route_mode:
            _candidates(ax, data)
            ax.plot([39, 59], [4, 4], c=INK, lw=0.9)
            _text(ax, 49, 8, "20 pitches", fontsize=5.7, ha="center")
            continue
        route_xy = data.xy[np.r_[record["full"], record["restricted"]]]
        low = route_xy.min(axis=0) - 4
        high = route_xy.max(axis=0) + 4
        ax.set(xlim=(low[0] - 2, high[0] + 4), ylim=(low[1], high[1]))
        for key, color, ls in (("full", MUTED, "--"), ("restricted", TEAL, "-")):
            ax.plot(*data.xy[record[key]].T, c=color, ls=ls, lw=1, zorder=2 if key == "full" else 1)
        for name, index in zip("AB", record["anchors"], strict=True):
            px, py = data.xy[index]
            ax.scatter(px, py, s=15, fc="white", ec=INK, lw=0.75, zorder=4)
            _text(ax, px - 1.3, py, name, ha="right", weight="bold", zorder=5)

    a, b, c, d = axes
    _text(a, 0, 10.3, "8 source + 8 target candidates")
    _text(a, 0, 6.3, "4 known identities · mass 4")
    _text(a, 0, 2.3, "Unit capacities · fixed scale")
    for y, label, color, ls in (
        (10.3, "Full P · 23 pitches", MUTED, "--"),
        (6.3, "Restricted S · 24 pitches", TEAL, "-"),
    ):
        b.plot([0, 5], [y, y], c=color, ls=ls, lw=1)
        _text(b, 7, y, label)
    _text(b, 0, 2.3, "Same target endpoints A and B")

    matrices = record["matrices"]
    vmax = max(float(matrices[key].max()) for key in ("source_p", "target_s"))
    for j, (key, name) in enumerate((("source_p", "Source P"), ("target_s", "Target S"))):
        sub = _panel(fig, (xs[2] + 0.5 + j * 19, 57.5, 16.5, 16.5))
        sub.set_autoscale_on(True)
        sub.imshow(matrices[key], cmap="GnBu", vmin=0, vmax=vmax, interpolation="nearest")
        _text(c, 8.75 + 19 * j, 22, name, ha="center")
    legend = _panel(fig, (xs[2] + 9.5, 45.7, 17, 1.55))
    legend.set_autoscale_on(True)
    legend.imshow(np.linspace(0, vmax, 64)[None, :], cmap="GnBu", aspect="auto")
    _text(c, 7.7, 14.4, "0", ha="right", fontsize=5.8)
    _text(c, 28, 14.4, f"{vmax:.2f}", fontsize=5.8)
    _text(c, 0, 8.6, "Distances / 26.5 pitches")
    _text(c, 0, 4.0, "Evaluate distortion over all plans")

    for j, (name, entries, n, color) in enumerate(
        (("P/P · R", data.reference, "4/4", BLUE), ("P/S · W", data.competitor, "1/4", ORANGE))
    ):
        sub = _panel(fig, (xs[3] + 0.5 + j * 19, 57.5, 16.5, 16.5))
        _plan(sub, entries, data.reference)
        _text(d, 8.75 + 19 * j, 22, name, color=color, weight="bold", ha="center")
        _text(d, 8.75 + 19 * j, 16.4, n, fontsize=7, color=color, weight="bold", ha="center")
    _text(d, 17.4, 10.8, "Identities recovered", ha="center")
    _text(d, 17.4, 4.0, "Rows: source · columns: target", ha="center", fontsize=6.2)

    checks = _panel(fig, (5, 4, 168, 20), "e")
    for card_x, name, detail, fill, edge in (
        (0, "Geometry", "Which endpoint distances changed?", PALE_TEAL, TEAL),
        (56.5, "Optimality", "Which supports attain the global minimum?", PALE_BLUE, BLUE),
        (113, "Validation", "Does an independent reference agree?", PAPER, MUTED),
    ):
        checks.add_patch(Rectangle((card_x, 0), 54.8, 19, fc=fill, ec="none"))
        _rule(checks, card_x, card_x + 54.8, 19, edge)
        _label(checks, card_x + 3.1, 12.7, name, edge)
        _text(checks, card_x + 3.1, 6.3, detail, fontsize=6.3)
    return (
        fig,
        [*axes, checks],
        [{"id": "workflow", "panels": list("abcd")}],
        {
            "route_lengths": [23, 24],
            "scale": record["scale"],
            "distance_matrices": ["source_p", "target_s"],
            "plans": {"R": data.reference, "W": data.competitor},
        },
        [*sources, *evidence.archived.FROZEN_DIGESTS],
    )


def _figure_two(_: Panel) -> Plate:
    saved, links, loss_r, loss_q = evidence.theorem_record()
    private = [(f"D{i}", f"D{i}") for i in range(1, 4)]
    transposes = [
        member
        for edge, neighbors in links.items()
        if len(neighbors) == 1
        for neighbor in neighbors
        if edge < neighbor
        for member in (edge, neighbor)
    ]
    isolates = [edge for edge in links if not links[edge]]
    order = [*private, *transposes, *isolates]
    assert len(set(order)) == len(links) == 42 and len(isolates) == 33
    assert all(links[e] == set(private) - {e} for e in private)
    assert all(links[e] == {transposes[i ^ 1]} for i, e in enumerate(transposes))
    fig = evidence.make_figure(92)
    metrics = _panel(fig, (5, 14, 52, 70), "a")
    graph = _panel(fig, (62, 14, 60, 70), "b")
    proof = _panel(fig, (127, 14, 46, 70), "c")
    _label(metrics, 0, 65, "Shared-pair distances")
    distances = {(i, j): Fraction(v) for i, j, v in saved["graphs"]["target"]["ambient_distances"]}
    for x, line1, line2 in (
        (17, "Shared", "induced"),
        (31, "Source", "ambient"),
        (45, "Target", "ambient"),
    ):
        _text(metrics, x, 54, line1, ha="center", fontsize=6.2)
        _text(metrics, x, 50.2, line2, ha="center", fontsize=6.2)
    _rule(metrics, 0, 52, 46.5)
    for y, (i, j) in zip((41.4, 34.5, 27.6), combinations(range(1, 4), 2), strict=True):
        distance = float(distances[f"S{i}", f"S{j}"])
        _text(metrics, 0, y, f"S{i}–S{j}")
        _text(metrics, 17, y, f"{distance:.2f}", color=BLUE, ha="center")
        _text(metrics, 31, y, "2.00", color=TEAL, weight="bold", ha="center")
        _text(metrics, 45, y, f"{distance:.2f}", color=BLUE, ha="center")
        _rule(metrics, 0, 52, y - 3.4)
    _text(metrics, 0, 15.6, "Source paths through h")
    _text(metrics, 0, 10.5, "shorten all three shared pairs", color=TEAL, weight="bold")

    _label(graph, 0, 65, "Loss-floor adjacency")
    matrix = _panel(fig, (71, 28, 48, 48))
    matrix.set(xlim=(0, 42), ylim=(42, 0))
    matrix.add_patch(Rectangle((0, 0), 42, 42, fc=PAPER, ec=RULE, lw=0.65))
    for start, stop, fill in ((0, 3, PALE_ORANGE), (3, 9, PALE_BLUE)):
        matrix.add_patch(Rectangle((start, start), stop - start, stop - start, fc=fill, ec="none"))
    for i, edge in enumerate(order):
        for neighbor in links[edge]:
            j = order.index(neighbor)
            matrix.add_patch(
                Rectangle((j + 0.05, i + 0.05), 0.9, 0.9, fc=ORANGE if i < 3 else BLUE)
            )
    for k in (3, 9):
        matrix.axhline(k, color=RULE, lw=0.6)
        matrix.axvline(k, color=RULE, lw=0.6)
    matrix.add_patch(Rectangle((0, 0), 9, 9, fill=False, ec=MUTED, lw=0.7))
    inset = _panel(fig, (85.8, 39, 21, 21))
    inset.set(xlim=(0, 9), ylim=(9, 0))
    inset.add_patch(Rectangle((0, 0), 9, 9, fc="white", ec=MUTED, lw=0.8))
    for k in (3, 5, 7):
        inset.axhline(k, c=RULE, lw=0.55)
        inset.axvline(k, c=RULE, lw=0.55)
    for i, edge in enumerate(order[:9]):
        for neighbor in links[edge]:
            j = order.index(neighbor)
            inset.add_patch(
                Rectangle((j + 0.08, i + 0.08), 0.84, 0.84, fc=ORANGE if i < 3 else BLUE)
            )
    _text(inset, 4.5, -1.1, "Detail of first nine edges", ha="center", fontsize=6.1)
    _text(graph, 30, 10.6, "42 transport edges (both axes)", ha="center", fontsize=6.2)
    for x, y, label, color in (
        (0, 5, "1 private 3-clique", ORANGE),
        (29, 5, "3 transpose pairs", BLUE),
        (0, 0.3, "33 isolates", MUTED),
    ):
        graph.scatter(
            x + 0.9,
            y,
            s=11,
            marker="s",
            fc=PAPER if y < 1 else color,
            ec=RULE if y < 1 else color,
            lw=0.55,
            clip_on=False,
        )
        _text(graph, x + 3.5, y, label, fontsize=6.1)

    _label(proof, 0, 65, "Equality conditions")
    for y, label, detail, color, fill in (
        (47, "Saturate the capacities", "Three entries carry unit mass", INK, PAPER),
        (29, "Reach the pairwise floor", "All three entries form a clique", INK, PAPER),
        (
            10,
            "Select the private plan Q",
            "Its entries form the sole 3-clique",
            ORANGE,
            PALE_ORANGE,
        ),
    ):
        proof.add_patch(Rectangle((0, y), 45.5, 13, fc=fill, ec="none"))
        _text(proof, 2, y + 9.2, label, color=color, weight="bold")
        _text(proof, 2, y + 4, detail, fontsize=6.2)
    for y in (46, 28):
        _arrow(proof, (22.75, y), (22.75, y - 3), MUTED)
    _text(proof, 0, 5.0, f"F(R) = {loss_r}")
    _text(proof, 0, 0.5, f"F(Q) = {loss_q} > 0", color=ORANGE, weight="bold")
    return (
        fig,
        [metrics, graph, proof],
        [{"id": "proof", "panels": list("abc")}],
        {"adjacency_order": order, "F_R": str(loss_r), "F_Q": str(loss_q)},
        [evidence.THEOREM],
    )


def _plot(fig: Figure, bounds: Bounds, letter: str = "") -> Axes:
    ax = evidence.region(fig, bounds, letter)
    evidence.tidy(ax)
    return ax


def _figure_three(_: Panel) -> Plate:
    saved = evidence.theorem_three_inputs()
    case = saved["archived_threshold_cases"][0]
    energy = Fraction(case["U_p"])
    coefficient = Fraction(4, 9) / 3600 - Fraction(2, 9) * energy
    assert case["k"] == 3 and case["p"] == 1 and coefficient > 0
    z = np.array([float(Fraction(row["z"])) for row in saved["grid"]])
    opt = np.array([float(Fraction(row["optimum_loss_over_E"])) for row in saved["grid"]])
    assert np.array_equal(np.minimum(z**2, 1).round(12), opt.round(12))

    fig = evidence.make_figure(108)
    mechanism = _panel(fig, (9, 78, 161, 23), "a")
    mechanism.plot([7, 58], [14, 14], c=BLUE, lw=1)
    mechanism.plot([7, 32.5, 58], [14, 3.5, 14], c=TEAL, lw=1)
    mechanism.scatter([7, 58], [14, 14], s=20, c=BLUE, ec="white", lw=0.5, zorder=3)
    mechanism.scatter([32.5], [3.5], s=20, marker="D", c=TEAL, zorder=3)
    _text(mechanism, 32.5, 19.4, "Shared induced distance 6", ha="center")
    _text(mechanism, 16, 6.8, "a", color=TEAL)
    _text(mechanism, 48, 6.8, "a", color=TEAL)
    _text(mechanism, 37, 2.3, "Private hub", fontsize=6.1)
    _arrow(mechanism, (64, 11), (74, 11), MUTED)
    _label(mechanism, 79, 14.4, "Source ambient distance", TEAL)
    _text(mechanism, 79, 7.1, "ℓ = min(6, 2a)", fontsize=7)
    _arrow(mechanism, (112, 11), (122, 11), MUTED)
    _label(mechanism, 127, 14.4, "Scale the residual")
    _text(mechanism, 127, 7.1, r"$z=(6^p-\ell^p)/\sqrt{U_p}$", fontsize=8)

    backing = _panel(fig, (9, 9, 96, 61), "b")
    gap = _plot(fig, (23, 34, 81, 29))
    value = _plot(fig, (23, 11, 81, 13))
    mi_backing = _panel(fig, (115, 9, 57, 61), "c")
    mix = _plot(fig, (132, 18, 38, 45))
    for ax in (gap, value):
        ax.set_xlim(0, 1.5)
        ax.axvspan(0, 1, fc=PALE_BLUE, lw=0, zorder=-3)
        ax.axvspan(1, 1.5, fc=PALE_ORANGE, lw=0, zorder=-3)
        ax.axvline(1, c=MUTED, lw=0.7, ls=":", zorder=-1)
    change = z**2 - 1
    gap.plot(z[z <= 1], change[z <= 1], c=BLUE, lw=1)
    gap.plot(z[z >= 1], change[z >= 1], c=ORANGE, lw=1)
    gap.axhline(0, color=RULE, lw=0.65, zorder=-1)
    gap.scatter([1], [0], marker="D", s=22, fc="white", ec=INK, lw=0.8, zorder=3)
    gap.set(
        ylim=(-1.15, 1.38),
        yticks=[-1, 0, 1],
        xticks=[],
        xlabel="Normalized residual z",
        ylabel="[F(R) − F(Q)] / F(Q)",
    )
    gap.xaxis.label.set_visible(False)  # The lower axes carry their shared x label.
    _text(gap, 0.48, 0.69, "Unique R", color=BLUE, weight="bold", ha="center")
    _text(gap, 1.28, -0.77, "Unique Q", color=ORANGE, weight="bold", ha="center")
    gap.annotate(
        "{R, Q}",
        xy=(1, 0),
        xytext=(0.93, 0.92),
        ha="center",
        fontsize=6.6,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.65},
    )
    value.plot(z, opt, c=INK, lw=1)
    value.set(
        ylim=(-0.05, 1.15),
        yticks=[0, 1],
        xticks=[0, 0.5, 1, 1.5],
        xlabel="Normalized residual z",
        ylabel="Min F / F(Q)",
    )

    alpha = np.linspace(0, 1, 301)
    bound = np.minimum.reduce([3 * alpha, 3 * (1 - alpha), np.ones(len(alpha))])
    mix.fill_between(alpha, 0, bound, color=PALE_ORANGE)
    mix.plot(alpha, bound, c=ORANGE, lw=1)
    mix.scatter([0, 1], [0, 0], marker="D", s=20, fc="white", ec=INK, lw=0.8, zorder=4)
    mix.set(
        xlim=(-0.04, 1.04),
        ylim=(-0.06, 1.25),
        xticks=[0, 0.5, 1],
        yticks=[0, 0.5, 1],
        xlabel="Fraction on Q (α)",
        ylabel="Normalized excess-loss bound",
    )
    _text(mix, 0.5, 1.16, "At the tie (z = 1)", ha="center", weight="bold")
    _text(mix, 0.5, 0.53, "Positive for\n0 < α < 1", ha="center", color=ORANGE)
    return (
        fig,
        [mechanism, backing, mi_backing],
        [{"id": "transition_evidence", "panels": list("bc")}],
        {"threshold_case": case, "bound_coefficient": str(coefficient)},
        [evidence.TRANSITION],
    )


def _figure_four(data: Panel) -> Plate:
    fig = evidence.make_figure(94)
    spatial = _panel(fig, (5, 9, 47, 77), "a")
    summary = _panel(fig, (56.5, 9, 65, 77), "b")
    overview = _panel(fig, (126, 9, 47, 77), "c")
    _label(spatial, 0, 73, "151674 · target-only restriction")
    amap = _panel(fig, (5, 26.5, 47, 48))
    _map(amap, data, float(np.median(data.xy[:, 0])))
    _candidates(amap, data)
    for start, end in data.physical_pairs(data.competitor):
        p, q = data.xy[start], data.xy[end]
        if start == end:
            amap.scatter(p[0], p[1], s=14, c=INK, lw=0, zorder=5)
        else:
            vector = (q - p) / np.linalg.norm(q - p)
            _arrow(amap, tuple(p + 0.6 * vector), tuple(q - 0.6 * vector), ORANGE)
    amap.plot([38, 58], [3, 3], c=INK, lw=0.9)
    _text(amap, 48, 7.3, "20 array pitches", ha="center", fontsize=6.0)
    for x, y, mark, fc, color, label in (
        (1.5, 10.3, "o", "white", BLUE, "Source candidate"),
        (26, 10.3, "s", "white", PURPLE, "Target candidate"),
        (1.5, 3.9, "o", INK, INK, "Identity"),
    ):
        spatial.scatter(x, y, marker=mark, s=13, fc=fc, ec=color, lw=0.7)
        _text(spatial, x + 2.9, y, label, fontsize=6.0)
    _arrow(spatial, (24.2, 3.9), (28.2, 3.9), ORANGE)
    _text(spatial, 30.2, 3.9, "Mismatch", fontsize=6.0)

    _label(summary, 0, 73, "Four arms on the same endpoints")
    for x, label in ((0, "Arm"), (44, "Soft argmin"), (56.5, "Identities")):
        _text(summary, x, 62.5, label, fontsize=6.1)
    loss = _plot(fig, (68.5, 29, 29, 36))
    loss.set(
        xlim=(-0.22, 4.05),
        ylim=(3.5, -0.5),
        xticks=[0, 1, 2, 3, 4],
        yticks=[],
        xlabel="Loss × 10,000",
    )
    loss.spines["left"].set_visible(False)
    loss.set_ylabel("Path-domain arm")
    loss.yaxis.label.set_visible(False)  # The table supplies the aligned row labels.
    loss.axvline(0, c=RULE, lw=0.55, zorder=-1)
    exact = []
    for y, (arm, solution, identities) in enumerate(
        zip(
            evidence.archived.ARM_ORDER,
            ("{R}", "{R}", "{W}", "{R, W}"),
            ("4/4", "4/4", "1/4", "4/4 or 1/4"),
            strict=True,
        )
    ):
        row = data.arm_rows[evidence.archived.CASE, arm]
        r, minimum = Fraction(row["reference_exact"]), Fraction(row["best_hard_exact"])
        exact.append({"arm": arm, "R": str(r), "minimum": str(minimum), "soft_argmin": solution})
        center = 51.5 - 9 * y
        _rule(summary, 0, 65, center - 4.15)
        _text(summary, 0, center, arm, weight="bold" if y == 2 else "normal")
        color = ORANGE if y == 2 else OCHRE if y == 3 else BLUE
        _text(summary, 44, center, solution, color=color, weight="bold")
        _text(summary, 56.5, center, identities, color=color, fontsize=6.1)
        loss.plot([float(minimum * 10000), float(r * 10000)], [y, y], c=ORANGE, lw=0.85)
        loss.scatter(float(r * 10000), y, s=33, marker="o", fc="white", ec=BLUE, lw=0.75, zorder=3)
        loss.scatter(float(minimum * 10000), y, s=10, marker="s", fc=ORANGE, lw=0, zorder=4)
    for x, marker, fc, edge, label in (
        (2, "o", "white", BLUE, "Reference R"),
        (26, "s", ORANGE, ORANGE, "Certified minimum"),
    ):
        summary.scatter(x, 8.8, marker=marker, s=15, fc=fc, ec=edge, lw=0.7)
        _text(summary, x + 3.3, 8.8, label, fontsize=6.0)
    _text(summary, 0, 2.9, "P: full domain · S: restricted domain", fontsize=6.1)

    _label(overview, 0, 73, "Eight technical windows")
    markers = (("o", BLUE, PALE_BLUE), ("D", OCHRE, PALE_OCHRE), ("x", ORANGE, PALE_ORANGE))
    codes = []
    for j, arm in enumerate(evidence.archived.ARM_ORDER):
        _text(overview, 17 + 8.4 * j, 63, arm, ha="center", fontsize=6.1)
    for i, case in enumerate(data.cases):
        center = 57.5 - 5.25 * i
        _text(
            overview,
            0,
            center,
            case.replace("_curve", "").replace("section_", "M"),
            fontsize=6.1,
            weight="bold" if case == evidence.archived.CASE else "normal",
        )
        statuses = []
        for j, arm in enumerate(evidence.archived.ARM_ORDER):
            row = data.arm_rows[case, arm]
            status = (
                2
                if row["reference_hard_optimal"] != "True"
                else 0 if row["hard_minimizers"] == "1" else 1
            )
            statuses.append(status)
            marker, color, fill = markers[status]
            x = 17 + 8.4 * j
            overview.add_patch(Rectangle((x - 3.75, center - 2.26), 7.5, 4.52, fc=fill, ec="none"))
            overview.scatter(x, center, s=11, marker=marker, c=color, lw=0.65)
        codes.append(statuses)
    for y, (marker, color, _), label in zip(
        (14, 8.8, 3.6), markers, ("Unique R", "Tie with R", "R excluded"), strict=True
    ):
        overview.scatter(1.7, y, s=13, marker=marker, c=color, lw=0.65)
        _text(overview, 5.4, y, label, fontsize=6.1)
    return (
        fig,
        [spatial, summary, overview],
        [{"id": "ablation", "panels": list("abc")}],
        {"exact_four_arms": exact, "windows": data.cases, "hard_status": codes},
        list(evidence.archived.FROZEN_DIGESTS),
    )


def main() -> None:
    """Render the four plates and bind each export to its numerical evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figure-skill-scripts", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(_FROZEN.package / "code/scripts/figure_qa"))
    from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

    args.output.mkdir()
    panel = evidence.archived.read_inputs()
    captions = (_frozen_input(HERE / "captions.md")).read_text(encoding="utf-8").split("\n## ")[1:]
    for index, draw in enumerate((_figure_one, _figure_two, _figure_three, _figure_four), 1):
        fig, axes, rows, stats, sources = draw(panel)
        # Comparison within Figure 1 is equal-span. In Figures 2 and 4 the
        # matrix, table and proof/map columns need different widths.
        width_exemptions = (
            [
                {
                    "panels": list("abc"),
                    "checks": ["panel-width"],
                    "reason": "Different widths for matrix, table and supporting panel",
                }
            ]
            if index in (2, 4)
            else []
        )
        audit = require_matplotlib_panel_alignment(
            fig,
            axes=axes,
            panel_ids=list("abcde"[: len(axes)]),
            row_groups=rows,
            exemptions=width_exemptions,
            require_panel_labels=True,
            strict=True,
        )
        folder = args.output / f"figure_{index:02}"
        save_publication_figure(
            fig,
            folder,
            root=ROOT,
            figure_id=f"fig_{index:02}",
            profile=evidence.PROFILE,
            sources=[
                *sources,
                HERE / "captions.md",
                PRIOR / "draw_editorial_figures.py",
                Path(evidence.archived.__file__),
            ],
            plot_script=Path(__file__),
            include_tiff=True,
            metadata={
                "dataset_kind": "Saved exact construction or same-section coordinate control",
                "repeat_unit": "Deterministic construction or technical window",
                "sample_size": (
                    "151674",
                    "42 candidate edges",
                    "One analytic family",
                    "Eight technical windows",
                )[index - 1],
                "metrics": "Distances, transport support and exact objective quantities",
                "statistics": stats,
                "data_selection": "Sealed manuscript evidence",
                "transforms": "Documented per figure in the caption and reconstruction source",
                "axes_units": "Array pitches, normalized distance or exact loss",
                "caption": captions[index - 1].strip(),
            },
        )
        (folder / "alignment.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        plt.close(fig)
        print(f"Figure {index}", flush=True)


if __name__ == "__main__":
    main()
