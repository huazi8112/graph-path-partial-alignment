# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Render the sealed fixed-endpoint workflow in the approved matrix-led style."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))
sys.path.insert(0, str(ROOT / "code/scripts/figure_qa"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # type: ignore[import-untyped]  # noqa: E402
from scipy.spatial import ConvexHull  # type: ignore[import-untyped]  # noqa: E402

import redesign_theory_figure as style  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    save_publication_figure,
    set_publication_style,
)

INK, BLUE, RUST, GRAY, RULE = style.INK, style.TEAL, style.RUST, style.GRAY, style.RULE
# This historical auxiliary renderer referenced two undefined pale colors. Use
# existing reference/mismatch ramp backgrounds as display defaults; numeric data
# and the adopted publication figures are not changed by this source repair.
PALE_REFERENCE = style.STYLE["colormaps"]["recovery"][0]
PALE_MISMATCH = style.STYLE["colormaps"]["deviation"][0]
WIDTH, HEIGHT = 178.0, 118.0
PROFILE = replace(style.PROFILE, double_width_mm=WIDTH, preview_dpi=600)
QUALITY = ROOT / "runs/quality"
GRAPH = QUALITY / "bioinformatics_phase1_001/sealed_graphs/151674.npz"
DISTANCES = QUALITY / "bioinformatics_experiment_closure_001/151674_bilateral_distances.npz"
BINDING = QUALITY / "visium_certificate_replay_001/replay/binding.json"
REPLAY = QUALITY / "visium_certificate_replay_001/expected_reconstruction.json"
OLD_MANIFEST = (
    ROOT / "runs/figures/other/paper2_certified_workflow_007/artwork/figure_manifest.json"
)
CANONICAL = ROOT / "runs/research/controlled_missingness_noise_001/manuscript/source"
OLD_FIGURE = CANONICAL / "figures/seven_main/fig_01.pdf"

CAPTION = ""
ALT_TEXT = ""
CONTROL_CAPTION = ""


def _panel(fig: Figure, bounds: tuple[float, float, float, float], label: str) -> Axes:
    x, y, w, h = bounds
    ax = fig.add_axes(
        (x / WIDTH, y / (fig.get_figheight() * 25.4), w / WIDTH, h / (fig.get_figheight() * 25.4)),
        label=label,
    )
    ax.set(xlim=(0, w), ylim=(0, h), xticks=[], yticks=[])
    ax.set_axis_off()
    item = ax.text(
        0,
        1 + 1.5 / h,
        label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        color=INK,
        va="bottom",
    )
    item.set_gid("panel_label")
    return ax


def _axes(fig: Figure, bounds: tuple[float, float, float, float], label: str) -> Axes:
    x, y, w, h = bounds
    ax = fig.add_axes(
        (x / WIDTH, y / (fig.get_figheight() * 25.4), w / WIDTH, h / (fig.get_figheight() * 25.4)),
        label=label,
    )
    ax.tick_params(labelsize=6, length=2, pad=1.8, colors=INK)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.6)
    return ax


def _four_cliques(cx: np.ndarray, cy: np.ndarray) -> list[tuple[int, ...]]:
    """Check exact stored scalar equality on all 64 candidate transport edges."""
    edges = list(np.ndindex((8, 8)))
    adjacency = [
        {f for f, (u, v) in enumerate(edges) if f > e and cx[i, u] == cy[j, v]}
        for e, (i, j) in enumerate(edges)
    ]
    found = []
    for a in range(64):
        for b in adjacency[a]:
            common = adjacency[a] & adjacency[b]
            for c in common:
                for d in common & adjacency[c]:
                    found.append((a, b, c, d))
    return sorted(found)


def _trace(pred: np.ndarray, start: int, end: int, domain: np.ndarray) -> list[int]:
    path = [end]
    while path[-1] != start:
        previous = int(pred[path[-1]])
        if previous < 0 or len(path) > len(domain):
            raise ValueError("A displayed path is disconnected or cyclic.")
        path.append(previous)
    return [int(domain[i]) for i in path]


def _load() -> tuple[dict[str, Any], dict[str, Any], list[Path]]:
    original = json.loads(OLD_MANIFEST.read_text(encoding="utf-8"))
    sources = [GRAPH, DISTANCES, BINDING, REPLAY]
    for path in sources:
        key = path.relative_to(ROOT).as_posix()
        if file_digest(path) != original["sources"][key]:
            raise ValueError(f"Frozen input changed: {path.name}")
    binding = json.loads(BINDING.read_text(encoding="utf-8"))
    replay = json.loads(REPLAY.read_text(encoding="utf-8"))
    with np.load(GRAPH, allow_pickle=False) as saved:
        xy = saved["xy"]
        graph = csr_matrix(
            (saved["weights"], saved["indices"], saved["indptr"]), shape=(len(xy), len(xy))
        )
    with np.load(DISTANCES, allow_pickle=False) as saved:
        arrays = {name: saved[name] for name in saved.files}
    source = np.array(binding["endpoints"]["source_graph_rows"])
    target = np.array(binding["endpoints"]["target_graph_rows"])
    reference = tuple(replay["reference_edges"])
    alternative = tuple(replay["four_arms"]["P/S"]["soft_optimum_edge_sets"][0])
    identities = tuple(
        sorted(8 * i + j for i, u in enumerate(source) for j, v in enumerate(target) if u == v)
    )
    if identities != reference or len(set(reference) & set(alternative)) != 1:
        raise ValueError("Original endpoint identities do not match the saved recovery counts.")
    cx, cp, cs = [arrays[name] for name in ("source_p", "target_p", "target_s")]
    if [_four_cliques(cx, cy) for cy in (cp, cs)] != [[reference], [alternative]]:
        raise ValueError("The original unique zero-clique certificates changed.")
    for matrix in (cx, cp, cs):
        if np.min(matrix[np.triu_indices(8, 1)]) <= 0:
            raise ValueError("Within-view positivity required by the soft certificate failed.")
    scale = float(original["metadata"]["statistics"]["normalization"])
    if scale != 26.5:
        raise ValueError("Unexpected normalization.")
    boundary = float(np.median(xy[:, 0]))
    routes = {}
    for restricted, key, expected in ((False, "P", cp), (True, "S", cs)):
        domain = np.flatnonzero(xy[:, 0] <= boundary) if restricted else np.arange(len(xy))
        rows = np.asarray(np.searchsorted(domain, target), dtype=np.int64)
        if not np.array_equal(domain[rows], target):
            raise ValueError("A target endpoint was removed by the illustrated restriction.")
        shortest_result: Any = dijkstra(
            graph[domain][:, domain], directed=False, indices=rows, return_predecessors=True
        )
        distance = np.asarray(shortest_result[0])
        predecessor = np.asarray(shortest_result[1])
        np.testing.assert_allclose(distance[:, rows] / scale, expected, atol=2e-13, rtol=0)
        segments: set[tuple[int, int]] = set()
        for i, j in combinations(range(8), 2):
            route_ids = _trace(predecessor[i], int(rows[i]), int(rows[j]), domain)
            segments.update((min(u, v), max(u, v)) for u, v in zip(route_ids[:-1], route_ids[1:]))
        selected = _trace(predecessor[5], int(rows[5]), int(rows[1]), domain)
        length = float(distance[5, rows[1]])
        if not np.isclose(length, 24 if restricted else 23):
            raise ValueError("The displayed path length changed.")
        routes[key] = {
            "segments": xy[np.array(sorted(segments))],
            "path": xy[np.array(selected)],
            "length": length,
        }
    source_distance = dijkstra(graph, directed=False, indices=source)[:, source]
    np.testing.assert_allclose(source_distance / scale, cx, atol=2e-13, rtol=0)
    source_domain = np.flatnonzero(xy[:, 0] <= boundary)
    source_rows = np.asarray(np.searchsorted(source_domain, source), dtype=np.int64)
    if not np.array_equal(source_domain[source_rows], source):
        raise ValueError("A source endpoint is outside its restricted path domain.")
    source_s_distance = dijkstra(
        graph[source_domain][:, source_domain], directed=False, indices=source_rows
    )[:, source_rows]
    np.testing.assert_allclose(source_s_distance / scale, arrays["source_s"], atol=2e-13, rtol=0)
    delta = (cs - cp) * scale
    changed = delta > 1e-12
    if np.count_nonzero(np.triu(changed, 1)) != 5 or np.any(delta < -1e-12):
        raise ValueError("The five-pair monotone distance change is not preserved.")
    np.testing.assert_allclose(delta[changed], 1, atol=2e-13, rtol=0)
    plans = []
    for edges, cy in ((reference, cp), (alternative, cs)):
        plan = np.zeros((8, 8))
        ii, jj = np.divmod(edges, 8)
        plan[ii, jj] = 1
        if plan.sum() != 4 or np.any(plan.sum(0) > 1) or np.any(plan.sum(1) > 1):
            raise ValueError("A displayed plan violates the original feasible set.")
        if np.sum((cx[np.ix_(ii, ii)] - cy[np.ix_(jj, jj)]) ** 2) != 0:
            raise ValueError("A displayed optimum is no longer zero loss.")
        plans.append(plan)
    data = {
        "xy": xy,
        "boundary": boundary,
        "source": source,
        "target": target,
        "cx": cx,
        "cx_s": arrays["source_s"],
        "cp": cp,
        "cs": cs,
        "delta": delta,
        "changed": changed,
        "reference": reference,
        "alternative": alternative,
        "plans": plans,
        "routes": routes,
        "scale": scale,
    }
    stats = {
        "input_hash_checks": "PASS",
        "case": "Visium 151674 same-section construction",
        "source_count": 8,
        "target_count": 8,
        "all_graph_vertices": len(xy),
        "path_lengths": [23, 24],
        "changed_unordered_pairs": 5,
        "candidate_transport_edges": 64,
        "zero_cliques": [reference, alternative],
        "known_pair_recovery": [4, 1],
        "known_pairs": 4,
        "soft_status": "unique_zero_loss_both",
        "scale": scale,
        "p": 1,
        "mass": 4,
        "new_solver_run": False,
        "overview_path_arms": ["P/P", "P/S", "S/P", "S/S"],
        "source_restricted_readback": "PASS",
        "geometric_readback": (
            "All stored source/target endpoint distances " "checked against the frozen graph"
        ),
    }
    return data, stats, sources


def _tiny_matrix(
    ax: Axes, values: np.ndarray, x: float, y: float, width: float, cmap: str, vmax: float
) -> None:
    """Draw an explicitly illustrative data-object thumbnail from a saved array."""
    palette = plt.get_cmap(cmap)
    size = width / values.shape[1]
    for i, j in np.ndindex(values.shape):
        ax.add_patch(
            Rectangle(
                (x + j * size, y + (values.shape[0] - 1 - i) * size),
                size,
                size,
                fc=palette(values[i, j] / vmax),
                ec="none",
            )
        )


def _overview(fig: Figure, data: dict[str, Any]) -> list[Axes]:
    steps = []
    labels = ["Inputs", "Graphs / domains", "Cost arrays", "Solve / certify", "Outputs", "Evaluate"]
    for index, label in enumerate(labels):
        x = 7.0 + 28 * index
        ax = _axes(fig, (x, 61, 24, 45), f"overview_step_{index+1}")
        ax.set(xlim=(0, 24), ylim=(0, 45), xticks=[], yticks=[])
        ax.set_axis_off()
        ax.add_patch(Circle((1.5, 1.5), 1.35, fc=INK, ec="none"))
        ax.text(1.5, 1.5, str(index + 1), ha="center", va="center", color="white", fontsize=6.0)
        ax.text(4, 1.5, label, ha="left", va="center", color=INK, fontsize=6.4, fontweight="bold")
        steps.append(ax)
    input_ax = steps[0]
    for x, ids, marker, label in (
        (0.6, data["source"], "o", "X"),
        (13.1, data["target"], "D", "Y"),
    ):
        xy = data["xy"] * 9 / 62 + np.array([x, 24])
        input_ax.scatter(xy[:, 0], xy[:, 1], s=0.025, c="#B9C7D0", lw=0, rasterized=True)
        input_ax.scatter(xy[ids, 0], xy[ids, 1], s=1.5, c=INK, marker=marker, lw=0)
        input_ax.text(x + 4.5, 39, label, ha="center", fontsize=6.4, color=INK)
    input_ax.text(
        12,
        14,
        "Coords / features\ncapacities; given m",
        ha="center",
        va="center",
        fontsize=6.0,
        linespacing=1.5,
    )
    domain_ax = steps[1]
    for i, j in np.ndindex((2, 2)):
        domain_ax.add_patch(
            Rectangle((4 + j * 9, 22 + (1 - i) * 7), 8.8, 6.8, fc=style.PALE_GRAY, ec=RULE, lw=0.4)
        )
        domain_ax.text(
            8.5 + j * 9,
            25.5 + (1 - i) * 7,
            [["P/P", "P/S"], ["S/P", "S/S"]][i][j],
            ha="center",
            va="center",
            fontsize=6.1,
            color=INK,
        )
    for x, label in ((8.5, "P"), (17.5, "S")):
        domain_ax.text(x, 39, label, ha="center", va="center", fontsize=6.0, color=INK)
    for y, label in ((32.5, "P"), (25.5, "S")):
        domain_ax.text(2, y, label, ha="center", va="center", fontsize=6.0, color=INK)
    domain_ax.text(12, 43.2, "X rows / Y cols", ha="center", va="center", fontsize=6.0, color=INK)
    domain_ax.text(
        12,
        14,
        "Define graphs;\nfix endpoints / weights",
        ha="center",
        va="center",
        fontsize=6.0,
        linespacing=1.5,
    )
    cost_ax = steps[2]
    vmax = max(float(data[key].max()) for key in ("cx", "cx_s", "cp", "cs"))
    for x, key, label in ((0.5, "cx", "CX"), (14, "cp", "CY")):
        _tiny_matrix(cost_ax, data[key], x, 24, 9.5, "cividis", vmax)
        cost_ax.text(x + 4.75, 39, label, ha="center", fontsize=6.2, color=INK)
    cost_ax.text(
        12,
        14,
        "Shortest paths\nshared scale & p",
        ha="center",
        va="center",
        fontsize=6.0,
        linespacing=1.5,
    )
    solve_ax = steps[3]
    solve_ax.text(
        12, 40, "Partial GW", ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK
    )
    solve_ax.plot([0, 2, 5], [32.5, 32.5, 28], c=INK, lw=0.55)
    solve_ax.plot([2, 2, 5], [32.5, 20, 20], c=style.TEAL, lw=0.55, ls=":")
    solve_ax.text(7, 28, "Numerical returns", ha="left", va="center", fontsize=6.0, color=INK)
    solve_ax.text(
        7,
        20,
        "Small-case\ncertificate",
        ha="left",
        va="center",
        fontsize=6.0,
        color=style.TEAL,
        linespacing=1.4,
    )
    solve_ax.text(
        12,
        11.5,
        "Recorded starts /\nbudgets & status",
        ha="center",
        va="center",
        fontsize=6.0,
        linespacing=1.5,
    )
    output_ax = steps[4]
    plan = data["plans"][1]
    _tiny_matrix(output_ax, plan, 2, 24, 10, "Blues", 1)
    for x, values in ((15, plan.sum(1)), (20, plan.sum(0))):
        for i, value in enumerate(values):
            output_ax.add_patch(
                Rectangle((x, 24 + (7 - i) * 1.25), 3 * value, 0.65, fc=INK, ec="none")
            )
    output_ax.text(7, 39, "Π", ha="center", fontsize=8, color=INK)
    output_ax.text(18.5, 39, "r, c", ha="center", fontsize=6.2, color=INK)
    output_ax.text(
        12,
        14,
        "Π, F, coverage &\ncovered barycentres",
        ha="center",
        va="center",
        fontsize=6.0,
        linespacing=1.5,
    )
    eval_ax = steps[5]
    for y, label, color, weight in (
        (37, "Controlled", BLUE, "bold"),
        (33, "Known pairs", INK, "normal"),
        (26, "Natural auxiliary", GRAY, "bold"),
        (22, "Region / expression", INK, "normal"),
    ):
        eval_ax.text(
            12, y, label, ha="center", va="center", fontsize=6.0, color=color, fontweight=weight
        )
    eval_ax.text(
        12,
        14,
        "Objective & reference\n+ joint coverage",
        ha="center",
        va="center",
        fontsize=6.0,
        linespacing=1.5,
    )
    eval_ax.text(
        12, 8, "Baselines / sensitivity", ha="center", va="center", fontsize=6.0, color=INK
    )
    for index in range(5):
        _arrow(fig, (31.5 + 28 * index, 89), (34.5 + 28 * index, 89))
    fig.text(
        6 / WIDTH,
        52 / HEIGHT,
        (
            "Comparators retain declared objectives and processing; "
            "exact certification applies only where available."
        ),
        fontsize=6.0,
        color=INK,
    )
    fig.add_artist(
        FancyArrowPatch(
            (111.5 / WIDTH, 81 / HEIGHT),
            (118.2 / WIDTH, 86.5 / HEIGHT),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=4.5,
            lw=0.5,
            ls=":",
            color=style.TEAL,
        )
    )
    return steps


def _map(
    fig: Figure,
    data: dict[str, Any],
    key: str,
    center: float,
    color: str,
    *,
    x: float = 9,
    width: float = 27,
) -> Axes:
    height = width * 68 / 62
    ax = _axes(fig, (x, center - height / 2, width, height), f"map_{key}")
    xy = data["xy"]
    hull = xy[ConvexHull(xy).vertices]
    kept = xy[xy[:, 0] <= data["boundary"]]
    ax.add_patch(Polygon(hull, fc="#F4F7F8", ec=RULE, lw=0.4))
    ax.add_patch(
        Polygon(
            kept[ConvexHull(kept).vertices],
            fc=PALE_REFERENCE if key == "P" else PALE_MISMATCH,
            ec="none",
        )
    )
    ax.scatter(xy[:, 0], xy[:, 1], s=0.12, c="#B6C4CD", alpha=0.55, lw=0, rasterized=True)
    ax.add_collection(
        LineCollection(
            data["routes"][key]["segments"], colors="#97AAB6", linewidths=0.25, alpha=0.8
        )
    )
    route = data["routes"][key]["path"]
    ax.plot(*route.T, c="white", lw=1, zorder=3)
    ax.plot(*route.T, c=color, lw=0.8, zorder=4)
    ax.axvline(data["boundary"], c=INK, lw=0.55, ls=(0, (2, 2)))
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
    for j, row in enumerate(data["target"]):
        point = xy[row]
        ax.scatter(float(point[0]), float(point[1]), s=12, fc="white", ec=color, lw=0.65, zorder=5)
        dx, dy = offsets[j]
        ax.annotate(
            str(j + 1),
            point,
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.0,
            color=INK,
            ha="left" if dx > 0 else "right",
            va="center",
        )
    ax.text(14, 63, "S", ha="center", fontsize=6.0, color=INK)
    ax.text(48, 56, "P", ha="center", fontsize=6.0, color=GRAY)
    ax.text(
        48, 65, "P/P" if key == "P" else "P/S", ha="center", va="center", fontsize=6.2, color=color
    )
    ax.plot([45, 55], [7, 7], c=INK, lw=0.7)
    ax.text(50, 10, "10", ha="center", va="center", fontsize=6.0, color=INK)
    ax.set(xlim=(0, 62), ylim=(-1, 67), aspect="equal", xticks=[], yticks=[])
    ax.set_axis_off()
    fig.text(
        (x + width / 2) / WIDTH,
        (center - height / 2 - 3.2) / HEIGHT,
        f"{int(data['routes'][key]['length'])} pitches",
        ha="center",
        va="center",
        fontsize=6.1,
        color=color,
    )
    return ax


def _summary_band(fig: Figure, data: dict[str, Any]) -> Axes:
    _map(fig, data, "P", 22.8, BLUE, x=9, width=27)
    _map(fig, data, "S", 22.8, RUST, x=44, width=27)
    # The only intra-band arrow denotes the path-domain intervention, not solver input.
    _arrow(fig, (37.5, 22.8), (42.5, 22.8), color=GRAY)
    delta = _axes(fig, (87.5, 12, 20, 20), "distance_change")
    artist = delta.imshow(data["delta"], cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
    delta.set(xticks=[0, 3, 7], yticks=[0, 3, 7], xticklabels=[1, 4, 8], yticklabels=[1, 4, 8])
    delta.set_xlabel("j′", fontsize=6.0, labelpad=1.5)
    delta.set_ylabel("j", fontsize=6.0, labelpad=1.5)
    for i, j in zip(*np.nonzero(data["changed"]), strict=True):
        delta.text(j, i, "1", ha="center", va="center", fontsize=6.0, color="white")
    cax = _axes(fig, (111, 12, 1.2, 20), "change_scale")
    bar = fig.colorbar(artist, cax=cax, ticks=[0, 1])
    bar.ax.tick_params(labelsize=6, length=1.5, pad=1.5)
    bar.set_label("Pitches", fontsize=6.0, labelpad=1)
    fig.text(
        97.5 / WIDTH,
        36.5 / HEIGHT,
        "Δ target distance",
        ha="center",
        va="center",
        fontsize=6.1,
        color=INK,
    )
    for x, key, edges, color in (
        (137, "P/P", data["reference"], BLUE),
        (160, "P/S", data["alternative"], RUST),
    ):
        fig.text(x / WIDTH, 31 / HEIGHT, key, ha="center", va="center", fontsize=6.2, color=color)
        recovered = 0
        for index, edge in enumerate(data["reference"]):
            active = edge in edges
            recovered += int(active)
            fig.add_artist(
                Line2D(
                    [(x - 4.5 + 3 * index) / WIDTH],
                    [25 / HEIGHT],
                    marker="o",
                    ms=3.1,
                    mfc=BLUE if active else "white",
                    mec=BLUE if active else GRAY,
                    lw=0,
                    transform=fig.transFigure,
                )
            )
        fig.text(
            x / WIDTH,
            18.5 / HEIGHT,
            f"{recovered} / 4",
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color=color,
        )
    fig.text(
        148.5 / WIDTH,
        12.5 / HEIGHT,
        "Known-pair recovery",
        ha="center",
        va="center",
        fontsize=6.0,
        color=INK,
    )
    fig.text(
        148.5 / WIDTH,
        7.8 / HEIGHT,
        "Both certified min F = 0",
        ha="center",
        va="center",
        fontsize=6.0,
        color=INK,
    )
    return delta


def _compose_control(data: dict[str, Any]) -> tuple[Figure, list[Axes], list[Axes]]:
    height = 78.0
    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4), facecolor="white")
    positions = [8, 43, 78, 113, 148]
    roots = [_panel(fig, (x, 18, 24, 47), label) for x, label in zip(positions, "abcde")]
    matrices = [data["cp"], data["cs"], data["delta"], data["plans"][0], data["plans"][1]]
    names = [
        "control_target_P",
        "control_target_S",
        "control_delta",
        "control_coupling_PP",
        "control_coupling_PS",
    ]
    roles = ["CY · P", "CY · S", "ΔdY (pitches)", "P/P · min F = 0", "P/S · min F = 0"]
    vmax = max(float(data["cp"].max()), float(data["cs"].max()))
    axes = []
    distance_artist = None
    mass_artist = None
    delta_artist = None
    for index, (x, matrix, name, role) in enumerate(zip(positions, matrices, names, roles)):
        ax = _axes(fig, (x, 32, 24, 24), name)
        artist = ax.imshow(
            matrix,
            cmap="cividis" if index < 2 else "Blues",
            vmin=0,
            vmax=vmax if index < 2 else 1,
            interpolation="nearest",
        )
        ax.set(xticks=[0, 3, 7], yticks=[0, 3, 7], xticklabels=[1, 4, 8], yticklabels=[1, 4, 8])
        ax.set_xlabel("j′" if index < 3 else "Target j", fontsize=6.0, labelpad=1.5)
        ax.set_ylabel("j" if index < 3 else "Source i", fontsize=6.0, labelpad=1.5)
        if index < 2:
            distance_artist = artist
        elif index == 2:
            delta_artist = artist
        else:
            mass_artist = artist
        if index == 1:
            for i, j in zip(*np.nonzero(data["changed"]), strict=True):
                ax.add_patch(
                    Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fc="none", ec=RUST, lw=0.65)
                )
        if index >= 2:
            for i, j in zip(*np.nonzero(matrix > 1e-12), strict=True):
                ax.text(j, i, "1", ha="center", va="center", fontsize=6.0, color="white")
        if index >= 3:
            for v in np.arange(-0.5, 8, 1):
                ax.axhline(v, c=RULE, lw=0.25)
                ax.axvline(v, c=RULE, lw=0.25)
            for edge in data["reference"]:
                i, j = divmod(edge, 8)
                ax.add_patch(
                    Rectangle(
                        (j - 0.43, i - 0.43), 0.86, 0.86, fc="none", ec=BLUE, lw=0.65, ls="--"
                    )
                )
            for i, j in zip(*np.nonzero(matrix), strict=True):
                if 8 * i + j not in data["reference"]:
                    ax.add_patch(
                        Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fc="none", ec=RUST, lw=0.8)
                    )
            fig.text(
                (x + 12) / WIDTH,
                21.5 / height,
                "4/4 known pairs" if index == 3 else "1/4 known pairs",
                ha="center",
                va="center",
                fontsize=6.2,
                color=BLUE if index == 3 else RUST,
            )
        fig.text(
            (x + 12) / WIDTH,
            61 / height,
            role,
            ha="center",
            va="center",
            fontsize=6.1,
            color=BLUE if index in (0, 3) else RUST if index in (1, 4) else INK,
        )
        axes.append(ax)
    if distance_artist is None or mass_artist is None or delta_artist is None:
        raise ValueError("The companion control must retain all five complete matrices.")
    for x, width, artist, label, ticks in (
        (8, 59, distance_artist, "Normalized distance", [0, vmax]),
        (78, 24, delta_artist, "Pitch increase", [0, 1]),
        (113, 59, mass_artist, "Transport mass", [0, 1]),
    ):
        cax = _axes(fig, (x, 12, width, 2.2), f"control_scale_{x}")
        bar = fig.colorbar(artist, cax=cax, orientation="horizontal", ticks=ticks)
        bar.ax.tick_params(labelsize=6, length=1.5, pad=1.5)
        bar.set_label(label, fontsize=6.0, labelpad=1)
        if x == 8:
            bar.set_ticklabels(["0", f"{vmax:.2f}"])
    fig.text(
        8 / WIDTH,
        74 / height,
        "Fixed endpoints · common scale 26.5 · unit capacities · mass = 4 · p = 1",
        fontsize=6.1,
        color=INK,
        va="center",
    )
    return fig, roots, axes


def _arrow(
    fig: Figure, start: tuple[float, float], end: tuple[float, float], *, color: str = INK
) -> None:
    fig.add_artist(
        FancyArrowPatch(
            (start[0] / WIDTH, start[1] / HEIGHT),
            (end[0] / WIDTH, end[1] / HEIGHT),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=5,
            lw=0.6,
            color=color,
        )
    )


def _compose(data: dict[str, Any]) -> tuple[Figure, list[Axes]]:
    set_publication_style(PROFILE)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="white")
    stages = [
        _panel(fig, (6, 57, 166, 55), "a"),
        _panel(fig, (6, 7, 68, 31), "b"),
        _panel(fig, (82, 7, 34, 31), "c"),
        _panel(fig, (124, 7, 48, 31), "d"),
    ]
    _overview(fig, data)
    _summary_band(fig, data)
    fig.add_artist(Line2D([6 / WIDTH, 172 / WIDTH], [48.5 / HEIGHT] * 2, c=RULE, lw=0.6))
    fig.text(
        15 / WIDTH,
        46 / HEIGHT,
        "Fixed-endpoint example · Visium 151674 · 8 + 8 candidates · mass = 4 · p = 1",
        fontsize=6.1,
        color=INK,
        va="center",
    )
    return fig, stages


def main() -> None:
    """Export an independently reviewable figure without replacing the adopted paper."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = (
        args.output or new_artifact_directory(ROOT, "figures", "figure_one_redesign")
    ).resolve()
    if (
        not output.is_relative_to(ROOT / "runs/figures")
        or not (output / "run_metadata.json").is_file()
    ):
        raise ValueError("A fresh project_runtime figure allocation is required.")
    if (output / "figure_01").exists():
        raise FileExistsError("Never overwrite a previous figure export.")
    logging.basicConfig(filename=output / "render.log", level=logging.INFO, encoding="utf-8")
    data, stats, sources = _load()
    old_digest = file_digest(OLD_FIGURE)
    fig, stages = _compose(data)
    require_matplotlib_panel_alignment(
        fig,
        axes=stages,
        panel_ids=list("abcd"),
        row_groups=[{"id": "example_stages", "panels": ["b", "c", "d"]}],
        column_groups=[],
        exemptions=[
            {
                "panels": ["b"],
                "checks": ["panel-width"],
                "reason": "The compact intervention uses two native-coordinate maps.",
            },
            {
                "panels": ["d"],
                "checks": ["panel-width"],
                "reason": "The outcome column contains reference-recovery glyphs and counts.",
            },
        ],
        json_out=output / "panel_alignment.json",
        overlay_svg=output / "panel_alignment.svg",
        require_panel_labels=True,
        strict=True,
    )
    by_name = {ax.get_label(): ax for ax in fig.axes}
    overview_names = [f"overview_step_{i}" for i in range(1, 7)]
    require_matplotlib_panel_alignment(
        fig,
        axes=[by_name[n] for n in overview_names],
        panel_ids=overview_names,
        row_groups=[{"id": "six_overview_steps", "panels": overview_names}],
        column_groups=[],
        json_out=output / "overview_alignment.json",
        strict=True,
    )

    require_matplotlib_panel_alignment(
        fig,
        axes=[by_name[n] for n in ["map_P", "map_S"]],
        panel_ids=["map_P", "map_S"],
        row_groups=[{"id": "paired_native_paths", "panels": ["map_P", "map_S"]}],
        column_groups=[],
        json_out=output / "comparable_plot_alignment.json",
        strict=True,
    )
    np.savez_compressed(
        output / "displayed_arrays.npz",
        source_CX=data["cx"],
        source_restricted_CX=data["cx_s"],
        target_P=data["cp"],
        target_S=data["cs"],
        delta_pitches=data["delta"],
        coupling_PP=data["plans"][0],
        coupling_PS=data["plans"][1],
        source_ids=data["source"],
        target_ids=data["target"],
    )
    (output / "scientific_readback.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest = save_publication_figure(
        fig,
        output / "figure_01",
        root=ROOT,
        figure_id="fig_01",
        profile=PROFILE,
        sources=[
            *sources,
            OLD_MANIFEST,
            OLD_FIGURE,
            CANONICAL / "manuscript.tex",
            Path(style.__file__),
        ],
        plot_script=Path(__file__),
        include_tiff=True,
        metadata={
            "caption": CAPTION,
            "alt_text": ALT_TEXT,
            "dataset_kind": "Overall assessment framework with frozen same-section illustration",
            "repeat_unit": "One deterministic endpoint instance; not a biological replicate series",
            "sample_size": 1,
            "metrics": "Path lengths, full endpoint distances and known-pair recovery",
            "statistics": stats,
            "data_selection": (
                "Main overview plus a compact diagnostic band; complete numerical "
                "controls retained in the companion plate and displayed arrays"
            ),
            "transforms": (
                "Identical native map frame/aspect; shared distance "
                "and mass scales; native-pitch difference"
            ),
            "axes_units": "Array pitches, normalized endpoint distances and unit transport mass",
            "review_status": "Awaiting visual review; adopted manuscript unchanged",
            "old_figure_sha256": old_digest,
        },
    )
    fig.savefig(output / "review_preview.png", dpi=300, facecolor="white", bbox_inches=None)
    plt.close(fig)
    control, control_roots, control_axes = _compose_control(data)
    require_matplotlib_panel_alignment(
        control,
        axes=control_roots,
        panel_ids=list("abcde"),
        row_groups=[{"id": "complete_control_panels", "panels": list("abcde")}],
        column_groups=[],
        json_out=output / "control_panel_alignment.json",
        require_panel_labels=True,
        strict=True,
    )
    control_names = [ax.get_label() for ax in control_axes]
    require_matplotlib_panel_alignment(
        control,
        axes=control_axes,
        panel_ids=control_names,
        row_groups=[{"id": "complete_control_plot_areas", "panels": control_names}],
        column_groups=[],
        json_out=output / "control_plot_alignment.json",
        strict=True,
    )
    control_manifest = save_publication_figure(
        control,
        output / "supplementary_control",
        root=ROOT,
        figure_id="fig_s_workflow_control",
        profile=PROFILE,
        sources=[*sources, OLD_MANIFEST, OLD_FIGURE, Path(style.__file__)],
        plot_script=Path(__file__),
        include_tiff=True,
        metadata={
            "caption": CONTROL_CAPTION,
            "alt_text": (
                "Complete paired target costs, native-pitch difference " "and certified couplings."
            ),
            "dataset_kind": "Complete frozen same-section numerical control",
            "repeat_unit": "One deterministic endpoint instance",
            "sample_size": 1,
            "metrics": "All endpoint costs, distance changes and unit-mass coupling entries",
            "statistics": stats,
            "data_selection": "All five complete 8-by-8 matrices retained",
            "transforms": "Original row/column order and common per-quantity color scales",
            "axes_units": "Normalized distance, pitches and transported mass",
            "review_status": (
                "Supplementary control candidate; " "not inserted into canonical supplement"
            ),
        },
    )
    control.savefig(
        output / "control_review_preview.png", dpi=300, facecolor="white", bbox_inches=None
    )
    plt.close(control)
    if file_digest(OLD_FIGURE) != old_digest:
        raise ValueError("The adopted figure changed unexpectedly.")
    logging.info("Only rendering and frozen-graph readback performed; no new solver run.")
    print(
        json.dumps(
            {
                "output": str(output),
                "manifest": str(manifest),
                "control_manifest": str(control_manifest),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
