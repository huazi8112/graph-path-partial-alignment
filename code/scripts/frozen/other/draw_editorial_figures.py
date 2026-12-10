"""Compose four Paper 2 plates directly from the manuscript evidence."""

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
from dataclasses import replace  # noqa: E402
from fractions import Fraction  # noqa: E402
from itertools import combinations, product  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, cast  # noqa: E402

ROOT = _FROZEN.output_root
from project_runtime import prepare_runtime  # noqa: E402

prepare_runtime(ROOT)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import plot_visium_alignment as archived  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

HERE = _FROZEN.run_directory()
WIDTH = 178
PROFILE = replace(
    load_profile(),
    double_width_mm=WIDTH,
    body_font_pt=7,
    tick_font_pt=6.3,
    panel_font_pt=8.5,
    max_font_pt=10,
    preview_dpi=600,
)
INK = "#193444"
BLUE = "#146F9C"
ORANGE = "#C25A22"
TEAL = "#167D78"
PURPLE = "#7753A0"
NEUTRAL = "#A7B6C0"
GRAY = "#637786"
RULE = "#D1DDE4"
PALE_BLUE = "#EDF5F9"
PALE_ORANGE = "#FCF0E7"
PALE_GRAY = "#F3F6F8"
SHARED = "#DCECF3"
THEOREM = ROOT / "runs/figures/p05/p05_theorem1_construction_002/fig_p05_theorem1_construction.json"
THEOREM_HASH = "7ea66f2e2860438f469ee7795a3bfc76ad97eca9d7e841dda55532e8d6c89211"
TRANSITION = (
    ROOT
    / "runs/quality/submission_revision_001/figures/figure_03/p05_exact_support_transition.json"
)
TRANSITION_HASH = "974aa655242721174df7a69c1d27749b043d268c84e31b1435baa46cb9205eef"
DISTANCES = (
    ROOT / "runs/quality/bioinformatics_experiment_closure_001/151674_bilateral_distances.npz"
)
INPUTS = ROOT / "runs/quality/bioinformatics_phase2_exposure_001/inputs.json"
ANCHORS = ROOT / "runs/quality/bioinformatics_phase2_exposure_001/reference/151674_curve.json"


def make_figure(height: float) -> Figure:
    """Use the manuscript column width as the physical drawing width."""
    set_publication_style(PROFILE)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": INK,
            "axes.labelcolor": INK,
            "legend.frameon": False,
        }
    )
    return plt.figure(figsize=(WIDTH / 25.4, height / 25.4), facecolor="white")


def region(fig: Figure, bounds: tuple[float, float, float, float], letter: str = "") -> Axes:
    """Create a semantic panel measured in physical millimeters."""
    x, y, w, h = bounds
    height = fig.get_figheight() * 25.4
    ax = fig.add_axes((x / WIDTH, y / height, w / WIDTH, h / height))
    if letter:
        ax.text(
            0,
            1.035,
            letter,
            transform=ax.transAxes,
            fontsize=8.5,
            weight="bold",
            va="bottom",
            gid="panel_label",
        )
    return ax


def drawing(ax: Axes, width: float = 1, height: float = 1) -> None:
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()


def caption(ax: Axes, x: float, y: float, s: str, *, size: float = 7, **kwargs: Any) -> None:
    ax.text(x, y, s, fontsize=size, va="center", **kwargs)


def tidy(ax: Axes) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.1, pad=2)


def curve(
    ax: Axes, p: tuple[float, float], q: tuple[float, float], color: str, bend: float = 0, **kw: Any
) -> None:
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            connectionstyle=f"arc3,rad={bend}",
            arrowstyle="-",
            lw=1.1,
            color=color,
            **kw,
        )
    )


def candidate_plan(ax: Axes, edges: tuple[int, ...], ref: tuple[int, ...]) -> None:
    """Render a full 8-by-8 plan using row/column labels only in the caption."""
    drawing(ax, 8, 8)
    ax.add_patch(Rectangle((0, 0), 8, 8, fc=PALE_GRAY, ec=RULE, lw=0.5))
    for i in range(1, 8):
        ax.plot([i, i], [0, 8], lw=0.3, color="white")
        ax.plot([0, 8], [i, i], lw=0.3, color="white")
    for edge in edges:
        i, j = divmod(edge, 8)
        ax.add_patch(
            Rectangle(
                (j + 0.08, 7 - i + 0.08), 0.84, 0.84, fc=BLUE if edge in ref else ORANGE, ec="none"
            )
        )
    for edge in ref:
        i, j = divmod(edge, 8)
        ax.add_patch(
            Rectangle((j + 0.14, 7 - i + 0.14), 0.72, 0.72, fill=False, ec=BLUE, lw=0.6, ls="--")
        )


def paths() -> tuple[dict[str, Any], list[Path]]:
    """Recover display routes and verify their lengths against archived arrays."""
    a = json.loads(_frozen_input(ANCHORS).read_text(encoding="utf-8"))
    anchors = a["anchor_graph_rows"]
    with np.load(_frozen_input(archived.GRAPH), allow_pickle=False) as z:
        xy = z["xy"]
        graph = csr_matrix((z["weights"], z["indices"], z["indptr"]), shape=(len(xy), len(xy)))
    scale = next(
        row["scale"]
        for row in json.loads(_frozen_input(INPUTS).read_text())
        if row["case"] == archived.CASE
    )
    boundary = float(np.median(xy[:, 0]))
    record: dict[str, Any] = {"xy": xy, "boundary": boundary, "scale": scale, "anchors": anchors}
    with np.load(_frozen_input(DISTANCES), allow_pickle=False) as d:
        record["matrices"] = {k: d[k] for k in d.files}
    for key, domain, expected in (
        ("full", np.arange(len(xy)), 23),
        ("restricted", np.flatnonzero(xy[:, 0] <= boundary), 24),
    ):
        start, end = cast(NDArray[np.intp], np.searchsorted(domain, anchors))
        distances, predecessor = dijkstra(
            graph[domain][:, domain], directed=False, indices=int(start), return_predecessors=True
        )
        route = [int(end)]
        while route[-1] != start:
            previous = int(predecessor[route[-1]])
            if previous < 0:
                raise ValueError("Archived anchor pair is disconnected")
            route.append(previous)
        assert np.isclose(distances[end], expected)
        record[key] = domain[route]
    return record, [ANCHORS, DISTANCES, INPUTS, archived.GRAPH]


def figure_one(
    data: archived.SavedPanel,
) -> tuple[Figure, list[Axes], list[list[str]], dict[str, Any], list[Path]]:
    """One large paired spatial view feeds three distinct diagnostic objects."""
    fig = make_figure(117)
    hero = region(fig, (7, 47, 164, 64), "a")
    metrics = region(fig, (8, 5, 49, 29), "b")
    coupling = region(fig, (65, 5, 49, 29), "c")
    evidence = region(fig, (122, 5, 49, 29), "d")
    drawing(hero, 164, 64)
    drawing(metrics)
    drawing(coupling)
    drawing(evidence)
    record, inputs = paths()
    xy = data.xy
    # Equal physical scale in both spatial frames, translated only for display.
    multiplier = 0.70
    side_x = {"source": 2.8, "target": 115.2}
    y0 = 11
    for side, rows, mark in (("source", data.source, "o"), ("target", data.target, "s")):
        transformed = xy * multiplier + np.array([side_x[side], y0])
        hero.scatter(
            transformed[:, 0], transformed[:, 1], s=0.75, c="#D4E0E6", lw=0, rasterized=True
        )
        shared = sorted(set(data.source) & set(data.target))
        hull_rows = list(rows)
        from scipy.spatial import ConvexHull  # type: ignore[import-untyped]  # noqa: E402

        hull = ConvexHull(transformed[hull_rows])
        points = transformed[hull_rows][hull.vertices]
        hero.fill(points[:, 0], points[:, 1], color=PALE_BLUE, alpha=0.65, zorder=0)
        selected = transformed[list(rows)]
        hero.scatter(
            selected[:, 0], selected[:, 1], marker=mark, s=16, fc="white", ec=INK, lw=0.65, zorder=6
        )
        shared_xy = transformed[shared]
        hero.scatter(
            shared_xy[:, 0], shared_xy[:, 1], marker="o", s=39, fc="none", ec=BLUE, lw=1, zorder=7
        )
        # A small native grid is shown only around candidate edges.
        g = np.load(_frozen_input(archived.GRAPH), allow_pickle=False)
        drawn = set()
        for i in rows:
            for j in g["indices"][g["indptr"][i] : g["indptr"][i + 1]]:
                pair = tuple(sorted((i, int(j))))
                if pair in drawn:
                    continue
                drawn.add(pair)
                p, q = transformed[list(pair)]
                hero.plot([p[0], q[0]], [p[1], q[1]], lw=0.35, c=NEUTRAL, zorder=1)
        g.close()
        if side == "target":
            split = side_x[side] + record["boundary"] * multiplier
            hero.plot([split, split], [y0, y0 + 66 * multiplier], color=GRAY, lw=0.7, ls=":")
        label = (
            "Source · full path domain P"
            if side == "source"
            else "Target · restricted path domain S"
        )
        caption(hero, side_x[side] + 22, 5.1, label, ha="center", weight="bold")
        for letter, row, offset in zip("AB", record["anchors"], (-3.5, 3.5), strict=True):
            point = transformed[row]
            caption(hero, point[0] + offset, point[1] + 2.0, letter, size=6.4, weight="bold")
    transformed_x = xy * multiplier + np.array([side_x["source"], y0])
    transformed_y = xy * multiplier + np.array([side_x["target"], y0])
    for s, t in data.physical_pairs(data.reference):
        p, q = tuple(transformed_x[s]), tuple(transformed_y[t])
        curve(hero, p, q, BLUE, bend=0.08, ls=(0, (3, 2)), zorder=2, alpha=0.8)
    for s, t in data.physical_pairs(data.competitor):
        p, q = tuple(transformed_x[s]), tuple(transformed_y[t])
        curve(hero, p, q, ORANGE, bend=-0.07, zorder=3, alpha=0.9)
    hero.legend(
        handles=[
            Line2D([], [], color=BLUE, ls="--", lw=1.1, label="Reference R · 4 identities"),
            Line2D([], [], color=ORANGE, lw=1.1, label="Certified P/S plan W · 1 identity"),
        ],
        loc="center",
        bbox_to_anchor=(0.50, 0.01),
        frameon=False,
        ncol=2,
        fontsize=6.4,
    )
    hero.plot([75, 89], [57, 57], color=INK, lw=1)
    caption(hero, 82, 54.5, "20 array pitches", size=6, ha="center")

    rmatrix = record["matrices"]
    vmax = max(float(rmatrix[k].max()) for k in ("source_p", "target_s"))
    for x, key in [(8, "source_p"), (34, "target_s")]:
        ax = region(fig, (x, 12, 19, 19))
        distance_image = ax.imshow(
            rmatrix[key], cmap="Blues", vmin=0, vmax=vmax, interpolation="nearest"
        )
        ax.set_axis_off()
    color_axis = region(fig, (56, 12, 1.3, 19))
    colorbar = fig.colorbar(distance_image, cax=color_axis, ticks=[0, vmax])
    colorbar.ax.set_xlabel("d", fontsize=6, labelpad=1)
    colorbar.ax.set_yticklabels(["0", f"{vmax:.2f}"], fontsize=5.5)
    colorbar.ax.tick_params(length=1.1, pad=1)
    caption(metrics, 0.19, 0.03, "Source P", ha="center", size=6.5)
    caption(metrics, 0.73, 0.03, "Target S", ha="center", size=6.5)
    caption(metrics, 0.48, -0.07, "Distance arrays on one scale", ha="center", size=6.3)
    for x, plan in ((65, data.reference), (92, data.competitor)):
        ax = region(fig, (x, 12, 19, 19))
        candidate_plan(ax, plan, data.reference)
    caption(coupling, 0.19, 0.03, "P/P · R", ha="center", size=6.5)
    caption(coupling, 0.73, 0.03, "P/S · W", ha="center", size=6.5)
    caption(coupling, 0.48, -0.07, "8 × 8 coupling · mass 4", ha="center", size=6.3)
    for y, color, first, second in (
        (0.88, BLUE, "Metric exposure", "23 to 24 array pitches"),
        (0.50, ORANGE, "Certified support", "4/4 to 1/4 identities"),
        (0.12, TEAL, "Independent evaluation", "Required on natural section pairs"),
    ):
        evidence.plot([0, 0.03], [y, y], color=color, lw=1)
        caption(evidence, 0.08, y, first, weight="bold", size=6.8)
        caption(evidence, 0.08, y - 0.16, second, size=6.1)
    return (
        fig,
        [hero, metrics, coupling, evidence],
        [["b", "c", "d"]],
        {
            "reference": data.reference,
            "competitor": data.competitor,
            "route_lengths": [23, 24],
            "native_display_scale_mm_per_pitch": multiplier,
            "distance_arrays": "full source_p and target_s in stored order",
        },
        inputs,
    )


def theorem_record() -> (
    tuple[dict[str, Any], dict[tuple[str, str], set[tuple[str, str]]], Fraction, Fraction]
):
    if file_digest(_frozen_input(THEOREM)) != THEOREM_HASH:
        raise ValueError("Sealed theorem illustration changed")
    saved = json.loads(_frozen_input(THEOREM).read_text())
    distances = {}
    vertices = {}
    for side in ("source", "target"):
        graph = saved["graphs"][side]
        vertices[side] = graph["vertices"]
        d = {(i, j): Fraction(v) for i, j, v in graph["ambient_distances"]}
        d |= {(j, i): v for (i, j), v in d.items()}
        d |= {(i, i): Fraction(0) for i in graph["vertices"]}
        distances[side] = d
    edges = list(product(vertices["source"], vertices["target"]))
    links: dict[tuple[str, str], set[tuple[str, str]]] = {e: set() for e in edges}
    delta = Fraction(saved["delta"])
    for e, f in combinations(edges, 2):
        error = abs(distances["source"][e[0], f[0]] - distances["target"][e[1], f[1]])
        assert error >= delta
        if error == delta:
            links[e].add(f)
            links[f].add(e)
    loss = sum(
        (distances["source"][f"S{i}", f"S{j}"] - distances["target"][f"S{i}", f"S{j}"]) ** 2
        for i, j in ((1, 2), (1, 3), (2, 3))
    ) * Fraction(2, 9)
    assert loss == Fraction(4969, 3240)
    return saved, links, loss, Fraction(saved["private_plan_loss"])


def small_matrix(
    fig: Figure, bounds: tuple[float, float, float, float], values: np.ndarray, vmax: float
) -> Axes:
    ax = region(fig, bounds)
    ax.imshow(values, vmin=0, vmax=vmax, cmap="Blues", interpolation="nearest")
    for i in range(3):
        for j in range(3):
            if i != j:
                caption(
                    ax,
                    j,
                    i,
                    f"{values[i,j]:.2f}",
                    size=6,
                    ha="center",
                    color="white" if values[i, j] > 2.8 else INK,
                )
    ax.set_axis_off()
    for i in range(3):
        caption(ax, i, 2.72, f"S{i + 1}", size=6, ha="center")
    return ax


def figure_two(
    _: archived.SavedPanel,
) -> tuple[Figure, list[Axes], list[list[str]], dict[str, Any], list[Path]]:
    """Make the complete compatibility graph the central proof object."""
    saved, links, loss_r, loss_q = theorem_record()
    fig = make_figure(122)
    metrics = region(fig, (8, 54, 50, 59), "a")
    network = region(fig, (68, 54, 102, 59), "b")
    conclusion = region(fig, (8, 7, 162, 27), "c")
    drawing(metrics)
    drawing(network, 100, 65)
    drawing(conclusion)
    induced = np.zeros((3, 3))
    for row in saved["graphs"]["target"]["ambient_distances"]:
        i, j, value = row
        if i.startswith("S") and j.startswith("S"):
            a, b = int(i[1:]) - 1, int(j[1:]) - 1
            induced[a, b] = induced[b, a] = float(Fraction(value))
    assert np.count_nonzero(induced) == 6
    ambient = np.full((3, 3), 2.0) - np.eye(3) * 2
    small_matrix(fig, (11, 87, 20, 20), induced, 3.6)
    small_matrix(fig, (35, 87, 20, 20), induced, 3.6)
    caption(metrics, 0.25, 0.995, "Shared induced", ha="center", size=6.4)
    caption(metrics, 0.72, 0.995, "Target ambient", ha="center", size=6.4)
    small_matrix(fig, (11, 60, 20, 20), ambient, 3.6)
    metrics.annotate(
        "", (0.46, 0.39), (0.28, 0.54), arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.1}
    )
    caption(metrics, 0.52, 0.43, "Private hub", size=6.6, color=TEAL)
    caption(metrics, 0.52, 0.31, "shortens all", size=6.6)
    caption(metrics, 0.52, 0.19, "shared paths", size=6.6)
    caption(metrics, 0.25, 0.025, "Source ambient", ha="center", size=6.4)

    core = [e for e, neighbors in links.items() if len(neighbors) == 2]
    leaves = [e for e, neighbors in links.items() if len(neighbors) == 1]
    isolates = [e for e, neighbors in links.items() if not neighbors]
    assert (len(core), len(leaves), len(isolates)) == (3, 6, 33)
    triangle = np.array([[42, 22], [64, 22], [53, 41]])
    for first, second in combinations(triangle, 2):
        network.plot([first[0], second[0]], [first[1], second[1]], color=ORANGE, lw=1, zorder=3)
    network.fill(triangle[:, 0], triangle[:, 1], color=PALE_ORANGE, zorder=0)
    for (x, y), edge in zip(triangle, core, strict=True):
        network.scatter(x, y, s=51, marker="s", fc=ORANGE, ec="white", lw=0.7, zorder=5)
        label = f"{edge[0]} → {edge[1]}"
        caption(network, x, y + (4 if y > 30 else -5), label, size=6.8, ha="center", weight="bold")
    # All 33 isolated edges remain visible, distributed on two open arcs.
    rings = [(20, 38, 15, 14, np.linspace(70, 290, 17)), (87, 36, 11, 22, np.linspace(-80, 80, 16))]
    for x0, y0, rx, ry, angles in rings:
        rad = np.deg2rad(angles)
        network.scatter(
            x0 + rx * np.cos(rad), y0 + ry * np.sin(rad), s=14, fc="#D4E0E7", ec="#8FA4B2", lw=0.45
        )
    transpose_pairs = []
    seen = set()
    for e in leaves:
        if e in seen:
            continue
        (f,) = links[e]
        seen |= {e, f}
        transpose_pairs.append((e, f))
    for x, pair in zip((23, 52, 81), transpose_pairs, strict=True):
        network.plot([x - 4, x + 4], [7, 7], color=BLUE, lw=1)
        network.scatter([x - 4, x + 4], [7, 7], s=23, marker="o", color=BLUE, ec="white", lw=0.5)
    caption(network, 53, 61, "Complete loss-floor graph · 42 candidate edges", ha="center", size=7)
    caption(
        network,
        53,
        53.6,
        "A unique 3-clique selects the private plan",
        ha="center",
        color=ORANGE,
        weight="bold",
        size=7.2,
    )
    caption(network, 4, 11.8, "33 isolates", size=6.6)
    caption(
        network, 52, 0.5, "3 transpose components · maximum clique size 2", ha="center", size=6.6
    )
    # The exact 3-clique is the equality object for the continuous soft bound.
    for x, label, second in (
        (0.00, "Entry capacities", "Exactly k entries saturate"),
        (0.35, "Pairwise loss floor", "All positive entries are compatible"),
        (0.73, "Unique soft minimizer", "Only Q meets both conditions"),
    ):
        conclusion.plot([x, x + 0.20], [0.92, 0.92], lw=1, color=ORANGE if x > 0.7 else BLUE)
        caption(conclusion, x, 0.69, label, weight="bold", size=7.2)
        caption(conclusion, x, 0.42, second, size=6.5)
    caption(
        conclusion, 0.50, 0.09, f"F(R) = {loss_r}       F(Q) = {loss_q} > 0", ha="center", size=7.2
    )
    return (
        fig,
        [metrics, network, conclusion],
        [["a", "b"]],
        {
            "loss_R_exact": str(loss_r),
            "loss_Q_exact": str(loss_q),
            "core": core,
            "transpose_components": transpose_pairs,
            "isolate_count": len(isolates),
            "all_floor_neighbors": {str(k): sorted(v) for k, v in links.items()},
        },
        [THEOREM],
    )


def theorem_three_inputs() -> dict[str, Any]:
    if file_digest(_frozen_input(TRANSITION)) != TRANSITION_HASH:
        raise ValueError("Sealed threshold verification changed")
    return json.loads(_frozen_input(TRANSITION).read_text())


def figure_three(
    _: archived.SavedPanel,
) -> tuple[Figure, list[Axes], list[list[str]], dict[str, Any], list[Path]]:
    """Separate the value transition from the certificate against soft mixtures."""
    saved = theorem_three_inputs()
    first = saved["archived_threshold_cases"][0]
    eta = Fraction(first["eta"])
    energy = Fraction(first["U_p"])
    assert first["k"] == 3 and first["p"] == 1 and energy == 3 * eta**2
    z = np.array([float(Fraction(row["z"])) for row in saved["grid"]])
    r = z**2
    v = np.minimum(r, 1)
    fig = make_figure(114)
    transition = region(fig, (15, 52, 151, 53), "a")
    mechanism = region(fig, (10, 8, 62, 29), "b")
    mixtures = region(fig, (94, 8, 72, 29), "c")
    transition.axvspan(0, 1, fc=PALE_BLUE, zorder=-2)
    transition.axvspan(1, 1.5, fc=PALE_ORANGE, zorder=-2)
    transition.plot(z, r, lw=1, ls=(0, (4, 2)), color=BLUE, label="R")
    transition.hlines(1, 0, 1.5, color=ORANGE, lw=1.4, ls=(0, (1, 2)), label="Q")
    transition.plot(z, v, color=INK, lw=1, label="Global minimum")
    transition.axvline(1, color=GRAY, lw=0.8, ls=":")
    transition.scatter(1, 1, s=30, marker="D", ec=INK, fc="white", zorder=6)
    caption(transition, 0.26, 1.89, "Unique R", weight="bold", color=BLUE)
    caption(transition, 1.20, 1.89, "Unique Q", weight="bold", color=ORANGE)
    transition.annotate(
        "Exact soft argmin {R, Q}",
        (1, 1),
        (0.68, 1.54),
        textcoords="data",
        arrowprops={"arrowstyle": "-", "lw": 0.65, "color": GRAY},
        ha="center",
        fontsize=6.8,
    )
    transition.set(
        xlim=(0, 1.5),
        ylim=(-0.06, 2.25),
        xlabel="Normalized shared-pair residual z",
        ylabel="Objective / F(Q)",
        xticks=[0, 0.5, 1, 1.5],
        yticks=[0, 0.5, 1, 1.5, 2],
    )
    tidy(transition)
    transition.legend(
        loc="upper left", bbox_to_anchor=(0, 1.02), ncol=3, fontsize=6.4, frameon=False
    )
    drawing(mechanism)
    mechanism.plot([0.06, 0.56], [0.79, 0.79], color=BLUE, lw=1)
    mechanism.plot([0.06, 0.31, 0.56], [0.79, 0.30, 0.79], color=ORANGE, lw=1)
    mechanism.scatter([0.06, 0.56], [0.79, 0.79], s=25, c=BLUE, ec="white", lw=0.5)
    mechanism.scatter(0.31, 0.30, marker="D", s=22, c=ORANGE)
    caption(mechanism, 0.31, 0.93, "Induced distance 6", ha="center", size=6.5)
    caption(mechanism, 0.10, 0.49, "a", size=7.2, color=ORANGE)
    caption(mechanism, 0.50, 0.49, "a", size=7.2, color=ORANGE)
    caption(mechanism, 0.31, 0.12, "Private hub", ha="center", size=6.2)
    caption(mechanism, 0.67, 0.74, "Two edges", size=6.4)
    caption(mechanism, 0.67, 0.51, "vary together", size=6.4)
    caption(mechanism, 0.67, 0.24, "ℓ = min(6, 2a)", size=7.2)
    alpha = np.linspace(0, 1, 301)
    bound = np.minimum.reduce([3 * alpha, 3 * (1 - alpha), np.ones(len(alpha))])
    mixture_k = Fraction(4, 9) / 3600 - Fraction(2, 9) * energy
    assert mixture_k > 0
    mixtures.fill_between(alpha, 0, bound, color=PALE_ORANGE)
    mixtures.plot(alpha, bound, color=ORANGE, lw=1)
    mixtures.scatter([0, 1], [0, 0], marker="D", s=24, fc="white", ec=INK, zorder=4)
    caption(
        mixtures, 0.5, 0.55, "Every interior mixture has positive excess", size=6.3, ha="center"
    )
    mixtures.set(
        xlim=(-0.02, 1.02),
        ylim=(-0.05, 1.12),
        xlabel="Mixture mass fraction on Q",
        ylabel="Normalized excess-loss bound",
        xticks=[0, 0.5, 1],
        yticks=[0, 0.5, 1],
    )
    tidy(mixtures)
    return (
        fig,
        [transition, mechanism, mixtures],
        [["b", "c"]],
        {
            "threshold_case": first,
            "bound_coefficient_exact": str(mixture_k),
            "bound_curve": "min(3 alpha, 3(1-alpha), 1)",
            "bound_scope": "A3 excess bound for (1-alpha)R+alpha Q at the critical parameter",
        },
        [TRANSITION],
    )


def spatial_arm(ax: Axes, data: archived.SavedPanel, plans: tuple[tuple[int, ...], ...]) -> None:
    """Display the complete optimal plan set in the same fixed coordinate frame."""
    xy = data.xy
    cutoff = float(np.median(xy[:, 0]))
    ax.axvspan(0, cutoff, fc=PALE_BLUE, zorder=-2)
    ax.axvline(cutoff, color=GRAY, lw=0.55, ls=":")
    ax.scatter(xy[:, 0], xy[:, 1], s=0.54, color="#C8D6DE", lw=0, rasterized=True)
    for rows, marker, color, size in (
        (data.source, "o", BLUE, 12),
        (data.target, "s", PURPLE, 21),
    ):
        coords = xy[list(rows)]
        ax.scatter(
            coords[:, 0], coords[:, 1], marker=marker, s=size, fc="none", ec=color, lw=0.6, zorder=4
        )
    for edges in plans:
        for s, t in data.physical_pairs(edges):
            if s == t:
                ax.scatter(xy[s, 0], xy[s, 1], s=8, fc=INK, ec="none", zorder=7)
            else:
                ax.add_patch(
                    FancyArrowPatch(
                        tuple(xy[s]),
                        tuple(xy[t]),
                        arrowstyle="-|>",
                        color=ORANGE,
                        lw=1.05,
                        mutation_scale=7,
                        shrinkA=1,
                        shrinkB=1,
                        zorder=5,
                    )
                )
    ax.set(xlim=(-1, 62), ylim=(-2, 67), aspect="equal", xticks=[0, 30, 60], yticks=[0, 30, 60])
    tidy(ax)


def figure_four(
    data: archived.SavedPanel,
) -> tuple[Figure, list[Axes], list[list[str]], dict[str, Any], list[Path]]:
    """A complete 2-by-2 spatial ablation, paired losses and all eight windows."""
    fig = make_figure(151)
    positions = [(12, 94, 53, 48), (72, 94, 53, 48), (12, 28, 53, 48), (72, 28, 53, 48)]
    configurations = [
        ("P/P", (data.reference,), "Unique R · 4/4"),
        ("P/S", (data.competitor,), "Unique W · 1/4"),
        ("S/P", (data.reference,), "Unique R · 4/4"),
        ("S/S", (data.reference, data.competitor), "{R,W} · 4/4 or 1/4"),
    ]
    axes = []
    for bounds, (arm, plans, recovery), letter in zip(
        positions, configurations, "abcd", strict=True
    ):
        ax = region(fig, bounds, letter)
        spatial_arm(ax, data, plans)
        ax.set_xlabel("x (array pitches)")
        ax.set_ylabel("y (array pitches)")
        ax.text(
            0.5,
            -0.28,
            f"{arm}  ·  {recovery}",
            transform=ax.transAxes,
            ha="center",
            fontsize=6.8,
            weight="bold",
            color=ORANGE if arm in ("P/S", "S/S") else BLUE,
        )
        axes.append(ax)
    objectives = region(fig, (137, 99, 33, 39), "e")
    overview = region(fig, (138, 42, 32, 32), "f")
    exact = []
    for y, arm, solution in zip(range(4), archived.ARM_ORDER, ("R", "R", "W", "R,W"), strict=True):
        r = data.arm_rows[archived.CASE, arm]
        ref, best = Fraction(r["reference_exact"]), Fraction(r["best_hard_exact"])
        a, b = float(ref * 10000), float(best * 10000)
        objectives.plot([a, b], [y - 0.10, y + 0.10], lw=0.7, color=RULE)
        objectives.scatter(a, y - 0.10, marker="o", s=18, fc=BLUE, ec=BLUE, lw=0.5)
        objectives.scatter(b, y + 0.10, marker="s", s=18, fc="white", ec=ORANGE, lw=0.8)
        exact.append({"arm": arm, "ref": str(ref), "minimum": str(best), "soft_optimum": solution})
    objectives.set(
        ylim=(3.5, -0.5),
        xlim=(-0.2, 4.1),
        yticks=range(4),
        yticklabels=archived.ARM_ORDER,
        xticks=[0, 2, 4],
        xlabel="Loss × 10,000",
        ylabel="Path domains",
    )
    tidy(objectives)
    objectives.spines["left"].set_visible(False)
    objectives.yaxis.set_label_position("right")
    objectives.yaxis.label.set_fontsize(6)
    objectives.tick_params(axis="y", length=0)
    objectives.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=BLUE, label="R"),
            Line2D([], [], marker="s", ls="", mfc="white", mec=ORANGE, label="Minimum"),
        ],
        fontsize=6.2,
        ncol=1,
        loc="upper right",
        bbox_to_anchor=(1, 1.25),
        frameon=False,
    )
    codes = []
    for i, case in enumerate(data.cases):
        row = []
        for j, arm in enumerate(archived.ARM_ORDER):
            values = data.arm_rows[case, arm]
            status = (
                2
                if values["reference_hard_optimal"] != "True"
                else 0 if values["hard_minimizers"] == "1" else 1
            )
            marker, color = [("o", BLUE), ("D", "#947427"), ("x", ORANGE)][status]
            overview.scatter(j, i, marker=marker, c=color, s=14, lw=0.65)
            row.append(status)
        codes.append(row)
    overview.set(
        xlim=(-0.5, 3.5),
        ylim=(7.5, -0.5),
        yticks=range(8),
        yticklabels=[s.replace("_curve", "").replace("section_", "M") for s in data.cases],
        xticks=range(4),
        xticklabels=["PP", "SP", "PS", "SS"],
        xlabel="Arm",
        ylabel="Window",
    )
    overview.tick_params(length=0, pad=2, labelsize=6)
    overview.yaxis.set_label_position("right")
    overview.yaxis.label.set_fontsize(6)
    overview.xaxis.label.set_fontsize(6)
    overview.xaxis.tick_top()
    overview.spines[:].set_visible(False)
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", mfc="none", mec=BLUE, label="Source candidate"),
            Line2D([], [], marker="s", ls="", mfc="none", mec=PURPLE, label="Target candidate"),
            Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, label="Identity"),
            Line2D([], [], c=ORANGE, lw=1.05, label="Mismatch"),
        ],
        ncol=4,
        fontsize=6.3,
        frameon=False,
        loc="center",
        bbox_to_anchor=(0.38, 0.015),
    )
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=BLUE, label="Unique R"),
            Line2D([], [], marker="D", ls="", color="#947427", label="Tie with R"),
            Line2D([], [], marker="x", ls="", color=ORANGE, label="R excluded"),
        ],
        fontsize=6.2,
        loc="center",
        bbox_to_anchor=(0.86, 0.18),
        frameon=False,
    )
    axes.extend([objectives, overview])
    return (
        fig,
        axes,
        [["a", "b"], ["c", "d"]],
        {
            "all_four_soft_argmins": exact,
            "hard_status_by_case": codes,
            "case_order": data.cases,
        },
        list(archived.FROZEN_DIGESTS),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figure-skill-scripts", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(_FROZEN.package / "code/scripts/figure_qa"))
    from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

    args.output.mkdir()
    data = archived.read_inputs()
    for number, draw in enumerate((figure_one, figure_two, figure_three, figure_four), 1):
        fig, axes, groups, statistics, sources = draw(data)
        audit = require_matplotlib_panel_alignment(
            fig,
            axes=axes,
            panel_ids=list("abcdef"[: len(axes)]),
            row_groups=[{"id": f"r{i}", "panels": g} for i, g in enumerate(groups)],
            require_panel_labels=True,
            strict=True,
        )
        folder = args.output / f"figure_{number:02}"
        save_publication_figure(
            fig,
            folder,
            root=ROOT,
            figure_id=f"fig_{number:02}",
            profile=PROFILE,
            sources=list(
                dict.fromkeys([*sources, *archived.FROZEN_DIGESTS, HERE / "figure_captions.tex"])
            ),
            plot_script=Path(__file__),
            include_tiff=True,
            metadata={
                "dataset_kind": "Sealed theorem construction or measured-coordinate control",
                "repeat_unit": "Deterministic construction or same-section technical window",
                "sample_size": {
                    1: "One measured section",
                    2: "42 candidate edges; k=3",
                    3: "One analytic family",
                    4: "Eight fixed windows × four arms",
                }[number],
                "metrics": "Exact metric, transport support or proven objective bounds",
                "statistics": statistics,
                "data_selection": "Published manuscript evidence",
                "transforms": "Only transformations described in the numerical source map",
                "axes_units": "Native array pitches or explicitly normalized mathematical loss",
                "caption": f"Figure {number}. See the companion captions.",
            },
        )
        (folder / "alignment.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        plt.close(fig)
        print(f"Figure {number}", flush=True)


if __name__ == "__main__":
    main()
