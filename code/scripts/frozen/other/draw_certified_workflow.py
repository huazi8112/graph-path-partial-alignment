# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Draw the controlled path-domain workflow and verify its displayed certificates."""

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
from itertools import combinations  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, cast  # noqa: E402

HERE = _FROZEN.run_directory()
ROOT = _FROZEN.output_root

import draw_editorial_figures as ev  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # type: ignore[import-untyped]  # noqa: E402
from scipy.spatial import ConvexHull  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.publication_figures import save_publication_figure  # noqa: E402

INK = "#1A303C"
GRAY = "#BDC9D0"
LIGHT = "#F0F3F5"
BLUE = "#1A638B"
AMBER = "#AF5425"
HEIGHT = 168
MATRIX = LinearSegmentedColormap.from_list("distance", ["#FAFCFC", "#9DC3CD", "#175270"])


def canvas(fig: Any, bounds: tuple[float, float, float, float], letter: str = "") -> Axes:
    """Create a millimeter-coordinate drawing region with no hidden tick labels."""
    ax = ev.region(fig, bounds, letter)
    ev.drawing(ax, bounds[2], bounds[3])
    ax.set(xticks=[], yticks=[])
    return ax


def zero_cliques(cx: np.ndarray, cy: np.ndarray) -> list[tuple[int, ...]]:
    """Enumerate zero-residual four-cliques using exact stored scalar equality."""
    edges = list(np.ndindex((8, 8)))
    adjacency = []
    for e, (i, j) in enumerate(edges):
        adjacency.append(
            {
                f
                for f, (u, v) in enumerate(edges)
                if f > e and i != u and j != v and cx[i, u] == cy[j, v]
            }
        )
    found = []
    for a in range(64):
        for b in adjacency[a]:
            common = adjacency[a] & adjacency[b]
            for c in common:
                for d in common & adjacency[c]:
                    found.append((a, b, c, d))
    return sorted(found)


def path_union(record: dict[str, Any], targets: tuple[int, ...], restricted: bool) -> np.ndarray:
    """Recover one archived-graph shortest path for each of the 28 target pairs."""
    with np.load(_frozen_input(ev.archived.GRAPH), allow_pickle=False) as saved:
        graph = csr_matrix(
            (saved["weights"], saved["indices"], saved["indptr"]),
            shape=(len(record["xy"]), len(record["xy"])),
        )
    domain = (
        np.flatnonzero(record["xy"][:, 0] <= record["boundary"])
        if restricted
        else np.arange(graph.shape[0])
    )
    rows = cast(NDArray[np.intp], np.searchsorted(domain, targets))
    assert np.array_equal(domain[rows], targets)
    distance, pred = dijkstra(
        graph[domain][:, domain], directed=False, indices=rows, return_predecessors=True
    )
    key = "target_s" if restricted else "target_p"
    np.testing.assert_allclose(
        distance[:, rows] / record["scale"], record["matrices"][key], atol=2e-13, rtol=0
    )
    segments = set()
    for i, j in combinations(range(8), 2):
        current = int(rows[j])
        while current != rows[i]:
            previous = int(pred[i, current])
            if previous < 0:
                raise ValueError("Disconnected target pair")
            segments.add(tuple(sorted((int(domain[current]), int(domain[previous])))))
            current = previous
    return record["xy"][np.array(sorted(segments))]


def draw_graph(
    fig: Any,
    bounds: tuple[float, float, float, float],
    record: dict[str, Any],
    data: Any,
    restricted: bool,
    color: str,
) -> None:
    """Draw graph-domain envelopes, all-pair path context and a fixed example path."""
    ax = ev.region(fig, bounds)
    ax.set(xlim=(-2, 62), ylim=(-2, 66), aspect="equal", xticks=[], yticks=[])
    ax.set_axis_off()
    xy = record["xy"]
    hull = xy[ConvexHull(xy).vertices]
    retained = xy[xy[:, 0] <= record["boundary"]]
    inside = retained[ConvexHull(retained).vertices]
    ax.add_patch(
        Polygon(hull, fc="#F4F7F8" if restricted else "#EDF4F7", ec="#C4D3DA", lw=0.5, zorder=-2)
    )
    ax.add_patch(Polygon(inside, fc="#F7EAE0" if restricted else "#E1EDF2", ec="none", zorder=-1))
    segments = path_union(record, data.target, restricted)
    ax.add_collection(
        LineCollection(segments.tolist(), colors="#A3B5BF", linewidths=0.3, alpha=0.8)
    )
    path = record["restricted" if restricted else "full"]
    ax.plot(*xy[path].T, c="white", lw=1, zorder=2)
    ax.plot(*xy[path].T, c=color, lw=0.8, zorder=3)
    ax.plot([record["boundary"]] * 2, [0, 65.8], c=INK, lw=0.55, ls=(0, (2, 2)))
    ax.text(46, 57, "P", fontsize=7, color=GRAY if restricted else color, ha="center")
    ax.text(15, 60, "S", fontsize=7, color=INK, ha="center")
    offsets = {
        0: (-5, -2),
        1: (5, 2),
        2: (5, 3),
        3: (-5, 0),
        4: (-5, 0),
        5: (-5, 1),
        6: (-5, -1),
        7: (5, 1),
    }
    for j, row in enumerate(data.target):
        point = cast(tuple[float, float], data.xy[row])
        ax.scatter(*point, marker="o", fc="white", ec=color, s=14, lw=0.7, zorder=4)
        dx, dy = offsets[j]
        ax.annotate(
            str(j + 1),
            point,
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6,
            ha="left" if dx > 0 else "right",
            va="center",
            color=INK,
        )


def draw_distance(
    fig: Any,
    matrix: np.ndarray,
    bounds: tuple[float, float, float, float],
    changed: np.ndarray,
    vmax: float,
) -> Axes:
    ax = ev.region(fig, bounds)
    ax.imshow(matrix, cmap=MATRIX, vmin=0, vmax=vmax, interpolation="nearest")
    ax.set(xticks=[0, 3, 7], yticks=[0, 3, 7], xticklabels=[1, 4, 8], yticklabels=[1, 4, 8])
    ax.set(xlabel="Target j′", ylabel="Target j")
    ax.xaxis.label.set_fontsize(6)
    ax.yaxis.label.set_fontsize(6)
    ax.tick_params(labelsize=5.8, length=0, pad=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i, j in zip(*np.nonzero(changed), strict=True):
        ax.add_patch(Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, ec=AMBER, lw=0.65))
    return ax


def draw_plan(
    fig: Any,
    edges: tuple[int, ...],
    reference: tuple[int, ...],
    bounds: tuple[float, float, float, float],
) -> Axes:
    ax = ev.region(fig, bounds)
    ax.imshow(np.zeros((8, 8)), cmap=LinearSegmentedColormap.from_list("empty", [LIGHT, LIGHT]))
    for i in np.arange(0.5, 7, 1):
        ax.axvline(i, color="white", lw=0.4)
        ax.axhline(i, color="white", lw=0.4)
    for edge in reference:
        i, j = divmod(edge, 8)
        ax.add_patch(Rectangle((j - 0.44, i - 0.44), 0.88, 0.88, fill=False, ec=INK, lw=0.55))
    for edge in edges:
        i, j = divmod(edge, 8)
        ax.add_patch(
            Rectangle((j - 0.35, i - 0.35), 0.7, 0.7, fc=BLUE if edge in reference else AMBER, lw=0)
        )
    ax.set(xticks=[], yticks=[])
    ax.set_axis_off()
    for spine in ax.spines.values():
        spine.set_visible(False)
    return ax


def draw_correspondence(
    ax: Axes, edges: tuple[int, ...], reference: tuple[int, ...], y: float
) -> tuple[list[int], list[int]]:
    """Draw all nodes and exact unit-mass links, grouping the four known identities."""
    source_order = [0, 1, 2, 4, 3, 5, 6, 7]
    target_order = [2, 3, 5, 1, 0, 4, 6, 7]
    levels = y + 30 - 4 * np.arange(8)
    source_y = {node: levels[i] for i, node in enumerate(source_order)}
    target_y = {node: levels[i] for i, node in enumerate(target_order)}
    for edge in reference:
        i, j = divmod(edge, 8)
        ax.plot([5, 28], [source_y[i], target_y[j]], c="#AFBDC5", lw=0.5, ls=(0, (1, 2)), zorder=0)
    for edge in edges:
        i, j = divmod(edge, 8)
        ax.plot(
            [5, 28],
            [source_y[i], target_y[j]],
            c=BLUE if edge in reference else AMBER,
            lw=0.85,
            zorder=1,
        )
    for source, positions, center, marker in ((True, source_y, 5, "o"), (False, target_y, 28, "D")):
        for node, level in positions.items():
            active = [e for e in edges if (e // 8 if source else e % 8) == node]
            color = (BLUE if active[0] in reference else AMBER) if active else "#9AABB5"
            ax.scatter(
                center,
                level,
                s=15,
                marker=marker,
                fc=color if active else "white",
                ec=color,
                lw=0.65,
                zorder=3,
            )
            ax.text(
                center + (-3.4 if source else 3.4),
                level,
                str(node + 1),
                fontsize=6,
                color=INK,
                ha="center",
                va="center",
            )
    ax.text(5, y + 32.8, "X", fontsize=7, color=INK, ha="center")
    ax.text(28, y + 32.8, "Y", fontsize=7, color=INK, ha="center")
    return source_order, target_order


def main() -> None:
    """Export the case workflow with data, geometry and certificate verification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-skill-scripts", type=Path, required=True)
    parser.parse_args()
    data = ev.archived.read_inputs()
    record, inputs = ev.paths()
    metrics = record["matrices"]
    cx, cp, cs = [metrics[k] for k in ("source_p", "target_p", "target_s")]
    changed = cs > cp + 1e-12
    assert np.count_nonzero(np.triu(changed, 1)) == 5
    assert np.all(cs >= cp - 1e-12)
    cliques = [zero_cliques(cx, matrix) for matrix in (cp, cs)]
    assert cliques == [[data.reference], [data.competitor]]
    assert np.min(cx[np.triu_indices(8, 1)]) > 0 and np.min(cp[np.triu_indices(8, 1)]) > 0
    for matrix, edges in zip((cp, cs), (data.reference, data.competitor), strict=True):
        ii, jj = np.divmod(edges, 8)
        assert np.array_equal(cx[np.ix_(ii, ii)], matrix[np.ix_(jj, jj)])
    fig = ev.make_figure(HEIGHT)
    full = canvas(fig, (0, 0, 178, HEIGHT))
    # Shared controls and source geometry feed both branches.
    full.text(5, 161, "Fixed inputs", fontsize=7, weight="bold", color=INK)
    full.text(
        29,
        161,
        "8 source + 8 target candidates    ·    unit capacities    ·    mass m = 4",
        fontsize=7,
        color=INK,
    )
    full.text(
        5,
        153,
        r"Source metric $C_X=d_X^P/26.5$    ·    target endpoints and graph weights fixed",
        fontsize=7.5,
        color=INK,
    )
    full.plot([5, 173], [148, 148], color=GRAY, lw=0.55)
    columns = [(5, 35, "a"), (49, 31, "b"), (91, 34, "c"), (138, 35, "d")]
    panels = []
    for x, w, letter in columns:
        panels.append(canvas(fig, (x, 44, w, 95), letter))
    a, b, c, d = panels
    a.text(0, 94, "Target path domain", fontsize=7, color=INK)
    b.text(0, 94, "All-pair target metric", fontsize=7, color=INK)
    c.text(0, 94, "Full soft certification", fontsize=7, color=INK)
    d.text(0, 94, "Certified correspondence", fontsize=7, color=INK)
    vmax = max(cx.max(), cp.max(), cs.max())
    for row, (domain, mat, color, edges, count) in enumerate(
        (("P", cp, BLUE, data.reference, 4), ("S", cs, AMBER, data.competitor, 1))
    ):
        y = 101 - row * 52
        draw_graph(fig, (4.5, y + 1, 36, 34), record, data, row == 1, color)
        a.text(
            17.5,
            y - 44 - 5,
            f"Full graph {domain}" if row == 0 else f"Restricted domain {domain}",
            fontsize=7,
            color=color,
            ha="center",
        )
        a.text(
            17.5,
            y - 44 - 10,
            f"Pair 6–2 · {23 if row==0 else 24} pitches",
            fontsize=6.2,
            color=INK,
            ha="center",
        )
        draw_distance(
            fig, mat, (51, y + 4, 27, 27), changed if row else np.zeros((8, 8), bool), vmax
        )
        b.text(
            15.5, y - 44 - 9, rf"$C_Y=d_Y^{domain}/26.5$", fontsize=7.5, color=color, ha="center"
        )
        # Process arrows land in gaps between content regions.
        for left, right in ((40, 44), (80, 89), (126, 132)):
            full.add_patch(
                FancyArrowPatch(
                    (left, y + 18),
                    (right, y + 18),
                    arrowstyle="-|>",
                    lw=0.75,
                    color=INK,
                    mutation_scale=7,
                )
            )
        points = np.array([[6, 8], [25, 8], [25, 23], [6, 23]])
        for u, v in combinations(points, 2):
            c.plot([u[0], v[0]], [y - 44 + u[1], y - 44 + v[1]], color=GRAY, lw=0.65)
        c.scatter(points[:, 0], y - 44 + points[:, 1], s=20, fc=color, ec="white", lw=0.5, zorder=3)
        c.text(15.5, y - 44 + 34, "min F = 0", fontsize=7, color=INK, ha="center")
        for point, edge in zip(points, edges, strict=True):
            i, j = divmod(edge, 8)
            c.text(
                point[0],
                y - 44 + point[1] + (2.8 if point[1] > 15 else -3.5),
                f"({i+1},{j+1})",
                fontsize=6.2,
                color=INK,
                ha="center",
            )
        c.text(
            15.5,
            y - 44 - 4,
            "1 zero-loss 4-clique / 64 edges",
            fontsize=6.1,
            color=INK,
            ha="center",
        )
        source_order, target_order = draw_correspondence(d, edges, data.reference, y - 44)
        draw_plan(fig, edges, data.reference, (138, y - 14, 13, 13))
        d.text(
            26,
            y - 44 - 7,
            f"{count}/4",
            fontsize=10,
            color=color,
            weight="bold",
            ha="center",
        )
        d.text(26, y - 44 - 12.5, "identities", fontsize=6.3, color=INK, ha="center")
    # Compact legends use the same exact meanings in both branches.
    full.text(5, 26, r"$S\subset P$ · same 8 endpoints", fontsize=7.5, color=INK)
    full.text(5, 21.5, "All 28 endpoint pairs recomputed", fontsize=6.1, color=INK)
    colorbar = ev.region(fig, (51, 29, 27, 1.5))
    colorbar.imshow(
        np.linspace(0, vmax, 100)[None, :], cmap=MATRIX, aspect="auto", vmin=0, vmax=vmax
    )
    colorbar.set_axis_off()
    colorbar.set(xticks=[], yticks=[])
    full.text(49, 26, "0", fontsize=5.8, color=INK)
    full.text(80, 26, f"{vmax:.2f}", fontsize=5.8, color=INK, ha="right")
    full.text(49, 21.5, "Outlined cells · 5 pairs increase", fontsize=6.1, color=INK)
    full.text(91, 26, "Vertex · transport edge (i,j)", fontsize=6.2, color=INK)
    full.text(91, 21.5, "Link · equal pairwise distances", fontsize=6.2, color=INK)
    full.text(138, 31, "Dotted · known identities", fontsize=6.2, color=INK)
    full.text(138, 26, "Circles X · diamonds Y", fontsize=6.4, color=INK)
    full.text(138, 21.5, "Inset · complete coupling matrix", fontsize=6.1, color=INK)
    full.plot([5, 173], [17.5, 17.5], color=GRAY, lw=0.55)
    full.text(5, 11, "Same optimization in both branches", fontsize=6.8, color=INK, weight="bold")
    full.text(
        66,
        11,
        r"$F(\Pi)=\frac{1}{16}\sum_{i,u,j,v}[C_X(i,u)-C_Y(j,v)]^2\Pi_{ij}\Pi_{uv}$",
        fontsize=8,
        color=INK,
    )
    full.text(
        5,
        4.2,
        (
            r"$\Pi\geq 0,\quad \Pi\mathbf{1}\leq\mathbf{1},\quad"
            r"\Pi^\mathsf{T}\mathbf{1}\leq\mathbf{1},\quad\sum_{ij}\Pi_{ij}=4$"
        ),
        fontsize=8,
        color=INK,
    )
    full.text(107, 4.2, "Fractional entries allowed · p = 1", fontsize=6.5, color=INK)
    sys.path.insert(0, str(_FROZEN.package / "code/scripts/figure_qa"))
    from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

    alignment = require_matplotlib_panel_alignment(
        fig,
        axes=panels,
        panel_ids=list("abcd"),
        row_groups=[{"id": "workflow_stages", "panels": list("abcd")}],
        require_panel_labels=True,
        exemptions=[
            {
                "panels": list("abcd"),
                "checks": ["panel-width", "horizontal-gutter"],
                "reason": "Semantic stages have different widths and reserved connector gutters.",
            }
        ],
        strict=True,
    )
    caption = ""
    save_publication_figure(
        fig,
        HERE / "artwork",
        root=ROOT,
        figure_id="fig_01",
        profile=replace(ev.PROFILE, double_width_mm=178),
        plot_script=Path(__file__),
        sources=list(
            dict.fromkeys(
                [
                    *inputs,
                    *ev.archived.FROZEN_DIGESTS,
                    Path(ev.__file__),
                    Path(ev.archived.__file__),
                ]
            )
        ),
        metadata={
            "dataset_kind": "Sealed constructed within-section geometry comparison",
            "repeat_unit": "One graph/candidate-set instance",
            "sample_size": 1,
            "metrics": "Target distance change, exact zero-cliques and recovered identities",
            "statistics": {
                "changed_target_pairs": 5,
                "zero_cliques": cliques,
                "reference_edges": data.reference,
                "alternative_edges": data.competitor,
                "normalization": record["scale"],
                "p": 1,
                "bipartite_source_order": source_order,
                "bipartite_target_order": target_order,
            },
            "data_selection": "All target pairs and 64 candidate couplings in the sealed example",
            "transforms": (
                "Native coordinates; graph convex envelopes; all-pair path union; fixed "
                "example pair; bipartite order recorded; insets preserve original index order"
            ),
            "axes_units": "Array pitches, normalized distances and unit transport mass",
            "caption": caption,
        },
    )
    (HERE / "artwork/alignment.json").write_text(
        json.dumps(alignment, indent=2) + "\n", encoding="utf-8"
    )
    fig.savefig(HERE / "preview.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
