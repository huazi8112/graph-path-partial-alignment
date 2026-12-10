# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Simplify Fig. 1 using only the 19 arrays and annotations sealed in design 007.

No graph search, fitting or objective evaluation. A display-only tissue mask is reconstructed.
All coordinate changes below are isotropic display transforms in millimetres.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import Any, TypeAlias, cast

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
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import Colormap, LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import (  # noqa: E402
    Circle,
    FancyArrow,
    FancyArrowPatch,
    FancyBboxPatch,
    Patch,
    Rectangle,
)
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.spatial import Delaunay  # type: ignore[import-untyped]  # noqa: E402

import render_theory_perspective_figure as geometry_tools  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    load_profile,
    save_publication_figure,
    set_publication_style,
)
from paper2_alignment.workflow_certificate_primitives import bind_endpoint_rows  # noqa: E402

BASE = ROOT / "runs/figures/other/workflow_deepst_design_007"
CONFIG = ROOT / "code/configs/workflow_deepst_trial.json"
NUMERIC_BINDING = ROOT / "code/configs/workflow_replay_v1.json"
FIG2 = ROOT / "runs/figures/other/main_scale_evidence_016"
COLLECTION = ROOT / "runs/figures/other/main_figures_review_001/collection_manifest.json"
WIDTH, HEIGHT, FONT = 178.0, 108.0, 6.5
INK, GRAY, GREEN = "#111827", "#475569", "#1E6B52"
BLUE, RED, TEAL, PURPLE = "#0088CC", "#E64B35", "#2A7B76", "#8B5CF6"
PITCH = 0.28
Array: TypeAlias = NDArray[Any]
PROFILE = replace(
    load_profile(),
    double_width_mm=178,
    # Keep the established production ceiling; audit the exact 108 mm canvas separately.
    max_height_mm=122,
    min_font_pt=6.5,
    body_font_pt=6.5,
    tick_font_pt=6.5,
    panel_font_pt=9,
    max_font_pt=10,
    preview_dpi=450,
)


def digest(path: Path) -> str:
    """Hash an existing file without rewriting it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> Any:
    """Read an immutable local metadata record."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    """Write a compact, human-readable review record."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def array_identity(array: Array) -> dict[str, Any]:
    """Record full dtype, shape and C-order bytes; no numeric rounding."""
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256_bytes": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
    }


def reconstructed_hatch(xy: Array) -> MplPath:
    """Recreate the display-only tissue footprint from native observed coordinates.

    The original drawing used Delaunay triangles whose three edges are at most
    1.000001 array pitches. Triangle order is irrelevant to their filled union.
    This mask never enters graph construction, path lengths, fitting or scores.
    """
    triangles = xy[Delaunay(xy).simplices]
    lengths = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
    local = triangles[np.max(lengths, axis=1) <= 1.000001]
    return MplPath.make_compound_path_from_polys(local)


def load_frozen() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Read 007 in place and verify all 19 arrays, endpoint rows and stored routes."""
    data: dict[str, Any] = {}
    identities = {}
    inputs = {}
    for name, prefix in [
        ("displayed_arrays.npz", ""),
        ("tissue_context.npz", "tissue/"),
        ("archived_path_vertices.npz", "paths/"),
    ]:
        inputs[(BASE / name).relative_to(ROOT).as_posix()] = digest(BASE / name)
        with np.load(BASE / name, allow_pickle=False) as archive:
            for key in archive.files:
                data[prefix + key] = archive[key]
                identities[prefix + key] = array_identity(archive[key])
    if len(identities) != 19:
        raise ValueError("Expected precisely the 19 sealed 007 arrays.")
    for key, expected in read_json(BASE / "qa/array_integrity.json")["arrays"].items():
        if identities[key] != expected:
            raise ValueError(f"Sealed array identity changed: {key}")
    data["stats"] = read_json(BASE / "readback.json")
    data["xy"], data["layers"] = data["tissue/native_xy"], data["tissue/layer_codes"]
    data["boundary"] = read_json(BASE / "qa/path_readback.json")["boundary_pitches"]
    data["hatch_clip"] = reconstructed_hatch(data["xy"])
    endpoint_binding = read_json(NUMERIC_BINDING)["endpoints"]
    for key in ["source", "target"]:
        raw_rows = data["stats"]["tissue_context"]["all_endpoints_bound"][key]
        graph_rows = data["stats"].get("graph_endpoint_rows", {}).get(key)
        data[key] = bind_endpoint_rows(data["tissue/h5_rows"], raw_rows, graph_rows)
        if data[key].tolist() != endpoint_binding[key + "_graph_rows"]:
            raise ValueError(
                "Workflow endpoint selectors differ from the published numeric binding."
            )
    for key in ["p", "s"]:
        if not np.array_equal(data["paths/path_" + key], data["xy"][data["paths/rows_" + key]]):
            raise ValueError("An archived route no longer matches its native observed vertices.")
    style = read_json(CONFIG)
    for filename in [
        "readback.json",
        "qa/path_readback.json",
        "qa/array_integrity.json",
    ]:
        inputs[(BASE / filename).relative_to(ROOT).as_posix()] = digest(BASE / filename)
    return (
        data,
        style,
        {
            "status": "PASS",
            "array_count": 19,
            "arrays": identities,
            "input_files": inputs,
            "fits": 0,
            "new_scores": 0,
            "path_searches": 0,
            "data_files_copied": 0,
        },
    )


def text(ax: Axes, x: float, y: float, label: str, **kwargs: Any) -> Text:
    """Position editable text using module-local millimetres."""
    options: dict[str, Any] = {"fontsize": FONT, "color": INK, "va": "center"}
    options.update(kwargs)
    return ax.text(x, y, label, **options)


def arrow(
    ax: Axes, start: tuple[float, float], end: tuple[float, float], *, dashed: bool = False
) -> None:
    """Draw a thin black connector; dashed means saved-plan cross-cost evaluation."""
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=5,
            lw=0.65,
            color=INK,
            shrinkA=0,
            shrinkB=0,
            linestyle=(0, (2.5, 1.5)) if dashed else "-",
        )
    )


def module(fig: Figure, box: tuple[float, float, float, float], label: str) -> Axes:
    """Keep only the three requested DeepST outer frames, without header bands."""
    x, y, width, height = box
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, width / WIDTH, height / HEIGHT), label=label)
    ax.set(xlim=(0, width), ylim=(0, height), aspect="equal", xticks=[], yticks=[])
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0, 0),
            width,
            height,
            boxstyle="round,pad=0,rounding_size=4",
            fc="white",
            ec=GREEN,
            lw=1.0,
            ls=(0, (4, 2.5)),
            clip_on=False,
            zorder=-2,
            gid="outer_frame",
        )
    )
    text(ax, -1.5, height + 1.1, label, fontsize=9, weight="bold", gid="panel_label")
    titles = {
        "a": "Inputs · DLPFC 151674",
        "b": "Path-domain intervention (5-NN) & four-arm costs",
        "c": "Fixed-mass partial GW, exact checks & evaluation",
    }
    text(ax, 3.5, height - 3.9, titles[label], fontsize=7.5, weight="bold", gid="stage_title")
    return ax


def matrix(
    ax: Axes,
    array: Array,
    box: tuple[float, float, float, float],
    cmap: Colormap,
    vmax: float,
    key: str,
) -> None:
    """Draw every sealed matrix cell, with a white zero and 0.45 pt black grid."""
    x, y, width, height = box
    nr, nc = array.shape
    for i, row in enumerate(array):
        for j, value in enumerate(row):
            ax.add_patch(
                Rectangle(
                    (x + j * width / nc, y + (nr - i - 1) * height / nr),
                    width / nc,
                    height / nr,
                    fc=cmap(float(value) / vmax),
                    ec=INK,
                    lw=0.45,
                    gid=f"matrix:{key}:{i}:{j}",
                )
            )
    ax.add_patch(Rectangle((x, y), width, height, fc="none", ec=INK, lw=0.55))


def tissue(
    ax: Axes,
    data: dict[str, Any],
    style: dict[str, Any],
    x: float,
    y: float,
    key: str,
    domain: str | None = None,
) -> None:
    """Plot all 3632 native spots and all eight endpoints; no reconstructed graph mesh."""
    xy = data["xy"]
    points = xy * PITCH + [x, y]
    width, height = xy.max(axis=0) * PITCH
    colors = np.asarray([to_rgb(color) for color in style["layer_colors"]])[data["layers"]]
    alpha = np.full(len(xy), style["tissue_alpha"]["input" if domain is None else "path"])
    if domain == "s":
        clip = data["hatch_clip"]
        footprint = MplPath(clip.vertices * PITCH + [x, y], clip.codes)
        hatch = Rectangle(
            (x + data["boundary"] * PITCH, y),
            width - data["boundary"] * PITCH,
            height,
            fc="none",
            ec="#94A3B8",
            hatch="////",
            lw=0,
            zorder=2,
        )
        hatch.set_clip_path(footprint, ax.transData)
        ax.add_patch(hatch)
        alpha[xy[:, 0] > data["boundary"]] = style["tissue_alpha"]["excluded"]
    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=(PITCH * 72 / 25.4 * 0.96) ** 2,
        c=np.column_stack((colors, alpha)),
        lw=0,
        rasterized=True,
        gid="tissue:" + (domain or key),
        zorder=1,
    )
    width, height = xy.max(axis=0) * PITCH
    ax.add_patch(Rectangle((x - 0.5, y - 0.5), width + 1, height + 1, fc="none", ec=GRAY, lw=0.5))
    if domain == "s":
        ax.plot(
            [x + data["boundary"] * PITCH] * 2,
            [y - 0.5, y + height + 0.5],
            c=GRAY,
            lw=0.5,
            ls=(0, (3, 2)),
            gid="restricted_boundary",
        )
    candidates = points[data[key]]
    ax.scatter(
        candidates[:, 0],
        candidates[:, 1],
        s=10 if domain is None else 6,
        fc=INK,
        ec="white",
        lw=0.35,
        zorder=4,
        gid="endpoints:" + (domain or key),
    )
    if domain is not None:
        route = data["paths/path_" + domain] * PITCH + [x, y]
        color = BLUE if domain == "p" else RED
        ax.add_collection(LineCollection([route], colors="white", lw=1.7, zorder=5))
        ax.add_collection(
            LineCollection([route], colors=color, lw=1.0, zorder=6, gid="route:" + domain)
        )
        ax.scatter(
            route[[0, -1], 0], route[[0, -1], 1], s=8, fc="white", ec=color, lw=0.65, zorder=7
        )


def inputs_panel(ax: Axes, data: dict[str, Any], style: dict[str, Any]) -> None:
    """Restore concise input specifications beneath the two frozen tissue views."""
    for x, key, label in [(6.7, "source", "Source X"), (31.7, "target", "Target Y")]:
        tissue(ax, data, style, x, 20.5, key)
        text(ax, x + 8.3, 17.4, label, ha="center")
    text(ax, 28, 14.1, "3,632 spots (same section)", ha="center")
    text(ax, 28, 10.9, "8 candidates/side · unit capacities · m = 4", ha="center")
    ax.plot([4.5, 4.5 + 10 * PITCH], [7.6, 7.6], c=INK, lw=0.65)
    text(ax, 8.8, 7.6, "10 pitches")
    for i in range(3):
        for j in range(4):
            ax.add_patch(
                Rectangle((30 + j * 0.7, 6.6 + i * 0.7), 0.7, 0.7, fc="white", ec=GRAY, lw=0.45)
            )
    text(ax, 34.3, 7.6, "Optional features")
    for i, (label, color) in enumerate(
        zip(["L1", "L2", "L3", "L4", "L5", "L6", "WM"], style["layer_colors"])
    ):
        x = 4.5 + i * 6.9
        ax.scatter(x, 4.4, s=8, c=color, lw=0)
        text(ax, x + 1.4, 4.4, label)


def path_panel(ax: Axes, data: dict[str, Any], style: dict[str, Any]) -> None:
    """Keep full paths and a 10% smaller inset; the excluded label avoids every endpoint."""
    for i, (x, domain, label) in enumerate(
        [(4.5, "p", "Permissive P"), (27.0, "s", "Restricted S")]
    ):
        tissue(ax, data, style, x, 20.5, "target", domain)
        text(ax, x + 8.3, 17.4, label, ha="center")
        text(
            ax,
            x + 8.3,
            14.4,
            f"({data['stats']['path_lengths'][i]:g} pitches)",
            ha="center",
            color=BLUE if i == 0 else RED,
        )
    arrow(ax, (22.3, 29), (26, 29))
    text(
        ax,
        42.5,
        32.5,
        "Excluded",
        rotation=90,
        rotation_mode="anchor",
        ha="center",
        color=GRAY,
        gid="excluded_label",
    )
    circle = Circle((23.0, 8.1), 4.05, fc="white", ec=INK, lw=0.55, gid="magnifier")
    ax.add_patch(circle)
    for key, color in [("p", BLUE), ("s", RED)]:
        route = data["paths/path_" + key]
        segments = (np.stack((route[:-1], route[1:]), axis=1) - [29.0, 55.0]) * 1.05 + [23.0, 8.1]
        lines = LineCollection(
            segments,
            colors=color,
            lw=0.8,
            linestyles=(0, (3, 1.5)) if key == "p" else "solid",
            gid="inset:" + key,
        )
        lines.set_clip_path(circle)
        ax.add_collection(lines)
    selected = np.array([29.0, 55.0]) * PITCH + [27.0, 20.5]
    ax.add_patch(Circle(tuple(selected), 1.5, fc="none", ec=INK, lw=0.5))
    ax.plot([selected[0] - 1.5, 25.5], [selected[1] - 1, 11.25], c=GRAY, lw=0.45, zorder=0)
    text(ax, 29, 7.8, "+1 pitch", color=RED)


def costs_panel(ax: Axes, data: dict[str, Any], style: dict[str, Any]) -> None:
    """Retain all 320 delta/cost cells and restore the four-arm domain labels."""
    cmap = LinearSegmentedColormap.from_list("cost", style["cost_cmap"])
    delta = LinearSegmentedColormap.from_list("delta", ["white", PURPLE])
    matrix(ax, data["delta"], (53, 20.5, 18.4, 18.4), delta, 1, "delta")
    for i in range(8):
        text(ax, 54.15 + i * 2.3, 18.5, str(i + 1), ha="center")
        text(ax, 51.1, 37.75 - i * 2.3, str(i + 1), ha="center")
    text(ax, 54.0, 14.5, r"$\Delta d_Y$", fontsize=9.3)
    text(ax, 62.8, 14.5, "(pitches)")
    text(ax, 62.2, 10.5, "5 pairs (+1 pitch)", ha="center")
    arrow(ax, (45, 29), (48.8, 29))
    arrow(ax, (72.3, 25.2), (75.3, 25.2))
    text(ax, 88.5, 40.1, "{P, S} × {P, S}", ha="center")
    for x, label in [(79.4, "P"), (89.4, "S")]:
        text(ax, x + 4.1, 36.8, label, ha="center")
    for y, label, keys in [(26.3, r"$C_X$", ["cx", "cx_s"]), (15.3, r"$C_Y$", ["cy_p", "cy_s"])]:
        text(ax, 78.3, y + 4.1, label, ha="right", fontsize=9.3)
        for x, key in zip([79.4, 89.4], keys):
            matrix(ax, data[key], (x, y, 8.2, 8.2), cmap, 2.61, key)
    for j in range(128):
        ax.add_patch(
            Rectangle((99.5, 15.3 + j * 19.2 / 128), 1.2, 19.2 / 128, fc=cmap(j / 127), ec="none")
        )
    ax.add_patch(Rectangle((99.5, 15.3), 1.2, 19.2, fc="none", ec=INK, lw=0.5))
    text(ax, 100.1, 36.8, "2.61", ha="center", gid="cost_scale_max")
    text(ax, 100.1, 12.0, "0", ha="center")
    text(ax, 89.6, 7.5, "Four-arm costs (d / 26.5)", ha="center")


def matching_panel(ax: Axes, data: dict[str, Any]) -> None:
    """Read the saved plan left-to-right into its four-edge cross-cost loss block."""
    loss, plan = data["example_pairwise_loss"], data["coupling_pp"]
    matrix(
        ax,
        loss,
        (26.8, 24.5, 9, 9),
        LinearSegmentedColormap.from_list("loss", ["white", RED]),
        float(loss.max()),
        "example_pairwise_loss",
    )
    matrix(
        ax,
        plan,
        (5.6, 23.5, 11, 11),
        LinearSegmentedColormap.from_list("mass", ["white", BLUE]),
        1,
        "coupling_pp",
    )
    arrow(ax, (22.8, 29), (25.5, 29), dashed=True)
    text(ax, 31.3, 37.4, "P/S costs", ha="center", color=GRAY)
    text(ax, 31.3, 21.0, "Edge-pair loss", ha="center")
    # Mathtext scales subscripts to 70%; 9.3 pt keeps the actual ef glyphs >= 6.5 pt.
    text(ax, 24.7, 17.5, r"$K_{ef}$", fontsize=9.3, ha="center")
    text(ax, 34.2, 17.5, "0–0.0014", ha="center")
    text(ax, 11.1, 37.4, "Saved P/P plan", ha="center")
    rows, cols = set(np.where(plan > 0)[0]), set(np.where(plan > 0)[1])
    for i in range(8):
        ax.add_patch(
            Rectangle(
                (16.9, 23.5 + (7 - i) * 11 / 8),
                1.2,
                11 / 8,
                fc=BLUE if i in rows else "white",
                ec=INK,
                lw=0.45,
            )
        )
        ax.add_patch(
            Rectangle(
                (5.6 + i * 11 / 8, 21.3),
                11 / 8,
                1.2,
                fc=BLUE if i in cols else "white",
                ec=INK,
                lw=0.45,
            )
        )
    text(ax, 19.6, 29, "≤ a", ha="center", rotation=90, rotation_mode="anchor")
    text(ax, 11.1, 18.1, "≤ b", ha="center")
    text(ax, 21, 13.8, "Π ≥ 0", ha="center")
    text(ax, 21, 9.5, r"$\mathbf{1}^{\mathsf{T}}\Pi\mathbf{1}=m=4$", fontsize=9.3, ha="center")
    text(ax, 21, 5.4, "Partial GW", ha="center")


def checks_panel(ax: Axes, data: dict[str, Any]) -> None:
    """Retain the table orientation and explicitly identify the P/S clique certificate."""
    text(ax, 59.5, 41.2, "Cost arm →", ha="center", color=GRAY)
    text(ax, 42, 37.4, "Plan ↓", ha="center", color=GRAY)
    for j, arm in enumerate(["P/P", "P/S"]):
        text(ax, 53.25 + j * 12.5, 37.4, arm, ha="center")
    for i, arm in enumerate(["P/P", "P/S"]):
        text(ax, 42, 31.5 - i * 5, arm, ha="center")
        for j in range(2):
            value = data["cross_objectives"][i, j]
            label = "0" if value == 0 else f"{value:.2e}".replace("e-0", "e-")
            ax.add_patch(
                Rectangle(
                    (47 + j * 12.5, 24 + (1 - i) * 5),
                    12.5,
                    5,
                    fc="white",
                    ec=INK,
                    lw=0.5,
                    gid=f"cross:{i}:{j}",
                )
            )
            text(
                ax,
                53.25 + j * 12.5,
                31.5 - i * 5,
                label,
                ha="center",
                color=BLUE if value == 0 else RED,
                gid=f"cross_value:{i}:{j}",
            )
    text(ax, 59.5, 20.5, "Zero-residual graph (P/S)", ha="center")
    nodes = np.array([[52, 14.7], [59.5, 17.1], [67, 14.7], [59.5, 12.3]])
    ax.add_collection(
        LineCollection(
            [nodes[[i, j]] for i, j in combinations(range(4), 2)],
            colors=TEAL,
            lw=0.65,
            gid="zero_clique_edges",
        )
    )
    ax.scatter(
        nodes[:, 0],
        nodes[:, 1],
        s=17,
        c=TEAL,
        ec="white",
        lw=0.5,
        zorder=4,
        gid="zero_clique_nodes",
    )
    text(ax, 59.5, 5.4, "Unique 4-clique · exact vs starts", ha="center")


def identities_panel(ax: Axes, data: dict[str, Any]) -> None:
    """Retain the two assignments, all nodes and the exact reference counts."""
    for left, arm, count in [(80.0, "P/P", 4), (97.0, "P/S", 1)]:
        text(ax, left + 5.5, 40.5, f"{arm} (F = 0)", ha="center", color=BLUE if count == 4 else RED)
        text(ax, left, 36.8, "X", ha="center")
        text(ax, left + 11, 36.8, "Y", ha="center")
        classification = data["stats"]["reference_classification"][arm]
        active_x: set[int] = set()
        active_y: set[int] = set()
        for category, color, linestyle in [
            ("correct", BLUE, "solid"),
            ("mismatched", RED, (0, (3, 2))),
        ]:
            for i, j in classification[category]:
                ax.add_collection(
                    LineCollection(
                        [[(left, 33.8 - i * 1.7), (left + 11, 33.8 - j * 1.7)]],
                        colors=color,
                        lw=0.8,
                        linestyles=linestyle,
                        gid=f"identity:{arm}:{i}:{j}",
                    )
                )
                active_x.add(i)
                active_y.add(j)
        for x, active in [(left, active_x), (left + 11, active_y)]:
            for i in range(8):
                ax.add_patch(
                    Circle(
                        (x, 33.8 - i * 1.7),
                        0.50,
                        fc="#DAEAF4" if i in active else "white",
                        ec=INK,
                        lw=0.45,
                        zorder=4,
                    )
                )
        text(
            ax,
            left + 5.5,
            18.2,
            f"{count}/4 identities",
            ha="center",
            color=BLUE if count == 4 else RED,
        )
    for x, label, color, ls in [(79, "Ref.", BLUE, "-"), (89.5, "Mismatch", RED, (0, (3, 2)))]:
        ax.plot([x, x + 2.2], [11.0, 11.0], c=color, lw=0.65, ls=ls)
        text(ax, x + 3.0, 11.0, label)
    ax.add_patch(Circle((82, 6.3), 0.45, fc="white", ec=INK, lw=0.45))
    text(ax, 84, 6.3, "0 mass")


def evaluation_panel(ax: Axes, data: dict[str, Any], style: dict[str, Any]) -> None:
    """Connect three explicit evidence routes; tiny glyphs do not claim new measurements."""
    ax.plot([111.5, 115.5], [29, 29], c=INK, lw=0.65, gid="evidence_branch_stem")
    ax.plot([115.5, 115.5], [10.5, 37.5], c=INK, lw=0.65, gid="evidence_branch_bar")
    for y in [37.5, 24, 10.5]:
        arrow(ax, (115.5, y), (118.1, y))
    # An unscaled support-switch glyph, not a sampled theorem curve.
    ax.plot([120.0, 122.0, 122.0, 124.8], [35.7, 35.7, 39.0, 39.0], c=TEAL, lw=0.65)
    ax.plot([120.0, 124.8], [37.3, 37.3], c=PURPLE, lw=0.45, ls=(0, (2, 2)))
    text(ax, 127, 39.2, "Exact constructions", weight="bold")
    text(ax, 127, 35.5, "Support & switch bounds", color=GRAY)
    xy = data["xy"] * 0.09 + [119.8, 21.0]
    colors = np.asarray(style["layer_colors"])[data["layers"]]
    ax.scatter(
        xy[:, 0], xy[:, 1], s=0.09, c=colors, lw=0, rasterized=True, gid="controlled_thumbnail"
    )
    text(ax, 127, 25.7, "Controlled (192–768)", weight="bold")
    text(ax, 127, 22.0, "Certificates · 48 cases", color=GRAY)
    for start, end, color in [((120, 10), (121.5, 12), BLUE), ((123, 12), (124.5, 9), RED)]:
        ax.plot([start[0], end[0]], [start[1], end[1]], color=GRAY, lw=0.55)
        ax.scatter(*start, s=9, c=INK, marker="x", lw=0.65)
        ax.scatter(*end, s=9, fc="white", ec=color, lw=0.65)
    text(ax, 127, 12.2, "Natural diagnostics", weight="bold")
    text(ax, 127, 8.5, "MERFISH · DLPFC · MOSTA · Xenium", color=GRAY)


def compose(data: dict[str, Any], style: dict[str, Any]) -> tuple[Figure, list[Axes]]:
    """Compose three open modules; all matrix cells and native paths stay intact."""
    set_publication_style(PROFILE)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": FONT,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
            "mathtext.sf": "Arial",
            "mathtext.fallback": None,
            "hatch.linewidth": 0.22,
        }
    )
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="white")
    a = module(fig, (4, 57, 56, 47), "a")
    b = module(fig, (67, 57, 107, 47), "b")
    c = module(fig, (4, 3, 170, 50), "c")
    inputs_panel(a, data, style)
    path_panel(b, data, style)
    costs_panel(b, data, style)
    matching_panel(c, data)
    checks_panel(c, data)
    identities_panel(c, data)
    evaluation_panel(c, data, style)
    for start, end in [(38, 39.5), (73.5, 77.3)]:
        arrow(c, (start, 29), (end, 29))
    for x, y, dx, dy in [(60.8, 80.5, 5.2, 0), (120.5, 56.6, 0, -3.2)]:
        fig.add_artist(
            FancyArrow(
                x / WIDTH,
                y / HEIGHT,
                dx / WIDTH,
                dy / HEIGHT,
                width=1.7 / (HEIGHT if dx else WIDTH),
                head_width=3.4 / (HEIGHT if dx else WIDTH),
                head_length=1.7 / (WIDTH if dx else HEIGHT),
                transform=fig.transFigure,
                length_includes_head=True,
                fc="#9CA3AF",
                ec="none",
                gid="module_flow",
            )
        )
    return fig, [a, b, c]


def working_caption() -> str:
    """Return a functional export description; manuscript captions are not inputs."""
    return "Graph-path workflow: fixed geometry, candidate domains, coupling and evaluation."


def audit_render(
    fig: Figure, panels: list[Axes], data: dict[str, Any], style: dict[str, Any]
) -> dict[str, Any]:
    """Verify rendered data against the sealed arrays and measure physical inner margins."""
    fig.canvas.draw()
    renderer = getattr(fig.canvas, "get_renderer")()
    text_gaps: list[dict[str, Any]] = []
    patch_gaps: list[dict[str, Any]] = []
    for ax in panels:
        frame = ax.get_window_extent(renderer)
        for artist in [*ax.texts, *ax.patches]:
            if artist.get_gid() in {"panel_label", "outer_frame"}:
                continue
            box = artist.get_window_extent(renderer)
            minimum = float(
                min(box.x0 - frame.x0, frame.x1 - box.x1, box.y0 - frame.y0, frame.y1 - box.y1)
                * 25.4
                / fig.dpi
            )
            # Clearance is measured from the inside of the 1 pt module frame.
            minimum -= 0.5 * 25.4 / 72
            if not isinstance(artist, Text):
                minimum -= float(cast(Patch, artist).get_linewidth()) * 25.4 / 144
            record = {
                "module": ax.get_label(),
                "gap_mm": minimum,
                "item": artist.get_text() if isinstance(artist, Text) else artist.get_gid(),
            }
            (text_gaps if isinstance(artist, Text) else patch_gaps).append(record)
    colors = {
        "delta": (LinearSegmentedColormap.from_list("qa_delta", ["white", PURPLE]), 1.0),
        "coupling_pp": (LinearSegmentedColormap.from_list("qa_mass", ["white", BLUE]), 1.0),
        "example_pairwise_loss": (
            LinearSegmentedColormap.from_list("qa_loss", ["white", RED]),
            float(data["example_pairwise_loss"].max()),
        ),
    }
    for key in ["cx", "cx_s", "cy_p", "cy_s"]:
        colors[key] = (LinearSegmentedColormap.from_list("qa_cost", style["cost_cmap"]), 2.61)
    matrix_cells = 0
    for ax in panels:
        for patch in ax.patches:
            gid = patch.get_gid() or ""
            if gid.startswith("matrix:"):
                _, key, i, j = gid.split(":")
                cmap, maximum = colors[key]
                expected = cmap(float(data[key][int(i), int(j)]) / maximum)
                if not np.allclose(np.asarray(patch.get_facecolor()), expected, rtol=0, atol=1e-12):
                    raise ValueError(f"Matrix cell changed: {gid}")
                matrix_cells += 1
    spatial = []
    for ax, key, origin in [
        (panels[0], "source", [6.7, 20.5]),
        (panels[0], "target", [31.7, 20.5]),
        (panels[1], "p", [4.5, 20.5]),
        (panels[1], "s", [27.0, 20.5]),
    ]:
        artists = {a.get_gid(): a for a in ax.collections}
        observed = np.asarray(artists["tissue:" + key].get_offsets())
        if not np.allclose(observed, data["xy"] * PITCH + origin, rtol=0, atol=1e-12):
            raise ValueError("A displayed tissue observation changed.")
        endpoints = data["source" if key == "source" else "target"]
        if not np.allclose(
            artists["endpoints:" + key].get_offsets(),
            data["xy"][endpoints] * PITCH + origin,
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError("A fixed endpoint changed.")
        if key in ["p", "s"]:
            route = cast(LineCollection, artists["route:" + key]).get_segments()[0]
            if not np.allclose(
                route, data["paths/path_" + key] * PITCH + origin, rtol=0, atol=1e-12
            ):
                raise ValueError("An archived full path changed.")
        spatial.append({"map": key, "observed": len(observed), "endpoints": len(endpoints)})
    for arm, key in [("P/P", "coupling_pp"), ("P/S", "coupling_ps")]:
        drawn = sorted(
            tuple(map(int, (a.get_gid() or "").split(":")[-2:]))
            for a in panels[2].collections
            if (a.get_gid() or "").startswith("identity:" + arm + ":")
        )
        if drawn != sorted(map(tuple, np.argwhere(data[key] > 0))):
            raise ValueError("A bipartite link differs from its saved coupling.")
    thumbnail = next(a for a in panels[2].collections if a.get_gid() == "controlled_thumbnail")
    if not np.allclose(
        thumbnail.get_offsets(), data["xy"] * 0.09 + [119.8, 21.0], rtol=0, atol=1e-12
    ):
        raise ValueError("The controlled thumbnail lost observations.")
    excluded = next(t for t in panels[1].texts if t.get_gid() == "excluded_label")
    excluded_box = excluded.get_window_extent(renderer)
    endpoint_artist = next(a for a in panels[1].collections if a.get_gid() == "endpoints:s")
    pixels = panels[1].transData.transform(np.asarray(endpoint_artist.get_offsets()))
    dx = np.maximum(np.maximum(excluded_box.x0 - pixels[:, 0], pixels[:, 0] - excluded_box.x1), 0)
    dy = np.maximum(np.maximum(excluded_box.y0 - pixels[:, 1], pixels[:, 1] - excluded_box.y1), 0)
    marker_radius_px = (np.sqrt(6) / 2 + 0.35 / 2) * fig.dpi / 72
    excluded_clearance = float((np.hypot(dx, dy).min() - marker_radius_px) * 25.4 / fig.dpi)
    checks = {
        "all_400_matrix_cells": matrix_cells == 400,
        "all_tissue_and_route_coordinates": True,
        "both_saved_matchings": True,
        "all_3632_thumbnail_points": len(np.asarray(thumbnail.get_offsets())) == 3632,
        "excluded_clear_of_all_black_nodes": excluded_clearance >= 0.5,
        "text_padding_at_least_2_5_mm": all(r["gap_mm"] >= 2.5 for r in text_gaps),
        "patch_padding_at_least_2_5_mm": all(r["gap_mm"] >= 2.5 for r in patch_gaps),
        "only_three_rounded_outer_frames": sum(isinstance(a, FancyBboxPatch) for a in fig.findobj())
        == 3,
        "only_two_gray_module_arrows": sum(isinstance(a, FancyArrow) for a in fig.findobj()) == 2,
        "physical_size": bool(np.allclose(fig.get_size_inches() * 25.4, [178, 108])),
    }
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "text_margins": text_gaps,
        "minimum_patch_margin_mm": min(r["gap_mm"] for r in patch_gaps),
        "patch_margin_failures": [r for r in patch_gaps if r["gap_mm"] < 2.5],
        "spatial": spatial,
        "matrix_cells": matrix_cells,
        "excluded_to_nearest_black_node_mm": excluded_clearance,
    }


def overview(run: Path) -> None:
    """Reuse the other figures in place; this collage is not a new adoption table."""
    adopted = {v["figure"]: v for v in read_json(COLLECTION)["figures"]}
    sources = [
        run / "workflow_preview.png",
        FIG2 / "figure_preview.png",
        ROOT / adopted[3]["files"]["png"]["path"],
        ROOT / adopted[4]["files"]["png"]["path"],
    ]
    names = [
        "Workflow — candidate",
        "Controlled scale evidence — candidate",
        "Controlled experiments",
        "MERFISH diagnosis",
    ]
    heights = [108, 116, 145, 134]
    sheet = plt.figure(figsize=(183 / 25.4, 147 / 25.4), facecolor="white")
    records = []
    for i, (source, label, height) in enumerate(zip(sources, names, heights)):
        x, top = (3 if i % 2 == 0 else 185), (282 if i < 2 else 146)
        ax = sheet.add_axes((x / 366, (top - height) / 294, 178 / 366, height / 294))
        ax.imshow(plt.imread(source), interpolation="antialiased")
        ax.set_axis_off()
        sheet.text(
            x / 366,
            (top + 5) / 294,
            f"Fig. {i + 1} | {label}",
            fontsize=7,
            weight="bold",
            color=INK,
            va="bottom",
        )
        records.append(
            {"figure": i + 1, "path": source.relative_to(ROOT).as_posix(), "sha256": digest(source)}
        )
    sheet.savefig(run / "overview.png", dpi=300, facecolor="white")
    plt.close(sheet)
    write_json(
        run / "overview_sources.json",
        {"status": "review_only", "files_reused": records, "formal_adoption_table_modified": False},
    )


def main() -> None:
    """Allocate an independent candidate, verify the sealed inputs and export after QA."""
    logging.basicConfig(level=logging.WARNING)
    run = new_artifact_directory(ROOT, "figures", "workflow_deepst_design")
    (run / "qa").mkdir()
    data, style, provenance = load_frozen()
    write_json(run / "source_identity.json", provenance)
    fig, panels = compose(data, style)
    require_matplotlib_panel_alignment(
        fig,
        axes=panels,
        panel_ids=list("abc"),
        column_groups=[],
        row_groups=[{"id": "upper_modules", "panels": ["a", "b"]}],
        exemptions=[
            {
                "panels": ["a", "b"],
                "checks": ["panel-width"],
                "reason": "Preserve the approved unequal input/intervention module widths.",
            }
        ],
        json_out=run / "qa/panel_alignment.json",
        require_panel_labels=True,
        strict=True,
    )
    geometry_tools.HEIGHT = HEIGHT
    geometry = geometry_tools.geometry(fig)
    write_json(run / "qa/text_geometry.json", geometry)
    strokes = geometry_tools.stroke_audit(fig)
    write_json(run / "qa/stroke_clearance.json", strokes)
    integrity = audit_render(fig, panels, data, style)
    write_json(run / "qa/rendered_integrity.json", integrity)
    fig.savefig(run / "workflow_preview.png", dpi=300, facecolor="white")
    if any(item["status"] != "PASS" for item in [geometry, integrity, strokes]):
        raise ValueError(f"Text geometry failed: {geometry['overlaps']} {geometry['outside']}")
    manifest = save_publication_figure(
        fig,
        run / "artwork",
        root=ROOT,
        figure_id="fig_01",
        profile=PROFILE,
        sources=[
            BASE / name
            for name in [
                "displayed_arrays.npz",
                "tissue_context.npz",
                "archived_path_vertices.npz",
                "readback.json",
            ]
        ]
        + [Path(__file__)],
        plot_script=Path(__file__),
        metadata={
            "dataset_kind": (
                "Sealed same-section geometric workflow; qualitative evidence categories"
            ),
            "repeat_unit": "One fixed construction, not independent biological slices",
            "sample_size": "3632 observed spots; 8 candidates per side; mass 4",
            "metrics": (
                "Saved distances, paths, matrices, cross-objectives, certificates and identities"
            ),
            "statistics": data["stats"],
            "data_selection": "All 19 original arrays bound in place",
            "transforms": (
                "Isotropic display placement, no rotation, clipping of the local inset only"
            ),
            "axes_units": "Array pitches; d/26.5; squared residuals; unit mass",
            "caption": working_caption(),
            "new_fits": 0,
            "new_scores": 0,
        },
    )
    for name in ["fig_01.pdf", "fig_01.svg", "fig_01.png"]:
        if not (manifest.parent / name).is_file():
            raise RuntimeError(f"Missing export: {name}")
    for name, command in {
        "source_validation": [
            sys.executable,
            str(SKILL / "validate_figure.py"),
            str(Path(__file__)),
            "--json",
        ],
        "pdf_text": [
            sys.executable,
            str(SKILL / "audit_pdf_text.py"),
            str(manifest.parent / "fig_01.pdf"),
            "--min-pt",
            "6.5",
            "--json",
        ],
        "collisions": [
            sys.executable,
            str(SKILL / "audit_figure_collisions.py"),
            str(manifest.parent / "fig_01.pdf"),
            "--json-out",
            str(run / "qa/collisions.json"),
        ],
        "preflight": [
            sys.executable,
            str(ROOT / "code/scripts/preflight_figures.py"),
            "--manifest",
            str(manifest),
        ],
    }.items():
        run_required_check(command, log_path=run / "qa" / (name + ".log"), timeout=60)
    assert all(
        digest(ROOT / name) == expected for name, expected in provenance["input_files"].items()
    )
    assert all(
        array_identity(data[key]) == expected for key, expected in provenance["arrays"].items()
    )
    write_json(
        run / "qa/unchanged_inputs.json",
        {
            "status": "PASS",
            "array_count": 19,
            "before_after_file_hashes": True,
            "before_after_array_bytes": True,
        },
    )
    metadata = read_json(run / "run_metadata.json")
    metadata.update(
        {
            "status": "rendered_pending_visual_review",
            "adopted": False,
            "new_fits": 0,
            "new_scores": 0,
            "data_files_copied": 0,
            "network_used": False,
            "baseline": BASE.relative_to(ROOT).as_posix(),
            "visual_baseline": "runs/figures/other/workflow_deepst_design_012",
        }
    )
    write_json(run / "run_metadata.json", metadata)
    plt.close(fig)
    print(
        json.dumps(
            {
                "run": run.relative_to(ROOT).as_posix(),
                "arrays": 19,
                "geometry": geometry["status"],
                "fits": 0,
                "scores": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
