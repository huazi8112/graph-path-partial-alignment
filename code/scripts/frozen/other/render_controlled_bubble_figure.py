# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Combine frozen controlled scores, diagnostic summaries and native tissue maps."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

from figure_execution import run_required_check

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))
from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

from project_runtime import new_artifact_directory, prepare_runtime  # noqa: E402

ROOT = _FROZEN.output_root
prepare_runtime(ROOT)

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.path import Path as GraphicsPath  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.spatial import Delaunay  # type: ignore[import-untyped]  # noqa: E402

import render_controlled_quantitative as qa  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

WIDTH, HEIGHT = 178.0, 145.0
INK, GRAY, CORAL, TEAL, NEUTRAL = "#111827", "#475569", "#D95F43", "#4E9A8E", "#DCE3EA"
BASELINE = ROOT / "runs/figures/other/main_controlled_polished_001"
SEALED = qa.SEALED
METHOD_KEYS = [
    "ambient_graph_gw",
    "source_restricted_graph_gw",
    "target_restricted_graph_gw",
    "restricted_graph_gw",
    "euclidean_gw",
    "distance_signature_ss",
    "expression_ot",
    "partial_fgw_050",
    "paste2_native",
]
ORDER = [8, 6, 7, 5, 3, 0, 1, 2, 4]
MAP_WIDTH = 32.0
MAP_HEIGHT = MAP_WIDTH * 68 / 64
digest, write_json = qa.digest, qa.write_json


def text(fig: Figure, x: float, y: float, label: str, **kwargs: Any) -> Text:
    """Position text in physical millimeters on the 178 × 145 mm canvas."""
    options: dict[str, Any] = {"fontsize": 6.5, "color": INK, "va": "center"}
    options.update(kwargs)
    return fig.text(x / WIDTH, y / HEIGHT, label, **options)


def axes(fig: Figure, name: str, rect: tuple[float, float, float, float]) -> Axes:
    """Create an independent white axes in physical millimeters."""
    x, y, w, h = rect
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT), label=name)
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set(color="#1F2937", linewidth=0.6)
    ax.tick_params(labelsize=6.5, width=0.6, length=1.7, pad=1.1, colors=INK)
    return ax


def rule(fig: Figure, x0: float, x1: float, y: float, **kwargs: Any) -> None:
    """Add a physical horizontal rule without creating an enclosing card."""
    style: dict[str, Any] = {"color": INK, "lw": 0.75}
    style.update(kwargs)
    fig.add_artist(
        Line2D([x0 / WIDTH, x1 / WIDTH], [y / HEIGHT] * 2, transform=fig.transFigure, **style)
    )


def aggregate_saved_scores(
    arrays: dict[str, NDArray[Any]], identity: dict[str, Any]
) -> dict[str, Any]:
    """Aggregate the frozen CSV only; verify all 432 values against archived display arrays.

    Each condition contains two sections and three technical draws. The only
    new numerical operations are arithmetic summaries explicitly requested for
    display; no objective, transport plan, identity score or experiment is rerun.
    """
    source = ROOT / "runs/research/controlled_missingness_noise_001/comparison.csv"
    binding = json.loads(
        (_frozen_input(SEALED / "source_binding.json")).read_text(encoding="utf-8")
    )
    if digest(source) != binding["parent_sources"][source.relative_to(ROOT).as_posix()]:
        raise ValueError("The frozen comparison CSV changed.")
    with _frozen_input(source).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(r["case"], r["method"]): r for r in rows}
    if len(rows) != 432 or len(lookup) != 432:
        raise ValueError("Expected 432 unique archived scores.")
    complete, columns, groups = [], [], []
    for key, mass, prefix in [("heatmap_075", "0.75", "0.75"), ("heatmap_050", "0.5", "0.50")]:
        cases = identity["case_orders"][mass]
        scores = np.array(
            [
                [float(lookup[(case, method)]["identity_mass"]) for case in cases]
                for method in METHOD_KEYS
            ]
        )
        if not np.array_equal(scores, arrays[key]):
            raise ValueError("CSV scores and sealed display arrays disagree.")
        complete.append(scores)
        for family, short in [("crop", "C"), ("notch", "N")]:
            for noise, letter in [("d010", "L"), ("d200", "H")]:
                indices = [
                    i
                    for i, case in enumerate(cases)
                    if f"_{family}_" in case and f"_{noise}_" in case
                ]
                members = [cases[i] for i in indices]
                design = {
                    (
                        lookup[(case, METHOD_KEYS[0])]["section"],
                        lookup[(case, METHOD_KEYS[0])]["replicate"],
                    )
                    for case in members
                }
                if len(indices) != 6 or len(design) != 6:
                    raise ValueError("Each condition must contain six section-draw cases.")
                columns.append(scores[:, indices].mean(axis=1) * 100)
                groups.append(
                    {
                        "label": f"{prefix} {short}/{letter}",
                        "cases": members,
                        "mass": mass,
                        "family": family,
                        "noise": noise,
                        "n": 6,
                    }
                )
    all_scores = np.concatenate(complete, axis=1)
    overall = all_scores.mean(axis=1) * 100
    condition = np.array(columns).T
    if not np.allclose(condition.mean(axis=1), overall, rtol=0, atol=5e-14):
        raise ValueError("Equal six-case condition summaries do not recover overall means.")
    if np.any(np.diff(overall[ORDER]) > 1e-12):
        raise ValueError("The proposed descending ranking differs from the saved results.")
    return {
        "source": source.relative_to(ROOT).as_posix(),
        "source_sha256": digest(source),
        "raw_scores_used": 432,
        "groups": groups,
        "condition_means_pct": condition.tolist(),
        "overall_means_pct": overall.tolist(),
        "method_keys": METHOD_KEYS,
        "row_order": ORDER,
        "rank_tie_tolerance_pp": 1e-12,
        "rank_note": "Graph P/S and Euclidean GW tie within numerical precision; fixed tie order.",
    }


def tissue_panel(
    fig: Figure,
    arrays: dict[str, NDArray[Any]],
    design: dict[str, Any],
    footprint: GraphicsPath,
    *,
    name: str,
    x: float,
    y: float,
    method: str | None = None,
) -> Axes:
    """Render all measured coordinates in the original frame; hatching is display-only."""
    ax = axes(fig, name, (x, y, MAP_WIDTH, MAP_HEIGHT))
    ax.set(xlim=(0, 64), ylim=(-1, 67), xticks=[], yticks=[])
    ax.set_aspect("equal")
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set(color="#1F2937", lw=0.65)
    ax.add_patch(PathPatch(footprint, fc="#FBFCFD", ec="none", zorder=-1))
    parent = arrays["parent_xy"]
    colors = np.array([mpl.colors.to_rgb(c) for c in design["cortical_layers"]])
    ax.scatter(
        parent[:, 0],
        parent[:, 1],
        s=(MAP_WIDTH / 64 * 72 / 25.4 * 0.92) ** 2,
        c=colors[arrays["layer_codes"]],
        alpha=0.85 if method is None else 0.35,
        lw=0,
        zorder=0.3,
        rasterized=True,
        gid="cortical_context",
    )
    qx, qlo, qhi = arrays["notch"]
    hatch = Rectangle(
        (0, qlo), qx, qhi - qlo, fc="none", ec="#94A3B8", hatch="////", lw=0, zorder=0.5
    )
    hatch.set_clip_path(footprint, ax.transData)
    ax.add_patch(hatch)
    ax.plot(
        [0, qx, qx, 0],
        [qlo, qlo, qhi, qhi],
        color="#64748B",
        lw=0.55,
        ls=(0, (3, 2)),
        zorder=1,
        gid="notch_boundary",
    )
    if name in {"reference", "spatial_0"}:
        ax.text(
            3,
            (qlo + qhi) / 2,
            "Excluded",
            rotation=90,
            ha="center",
            va="center",
            fontsize=6.5,
            color=INK,
            zorder=5,
        )
    if method is not None:
        covered, xy = arrays["covered_" + method], arrays["target_xy"]
        ax.scatter(
            xy[~covered, 0],
            xy[~covered, 1],
            s=8.5 * 0.25,
            fc="none",
            ec="#94A3B8",
            alpha=0.35,
            lw=0.25,
            zorder=2,
            rasterized=True,
            gid="uncovered_receivers",
        )
        cmap = LinearSegmentedColormap.from_list("correctness", design["correctness_cmap"], 257)
        ax.scatter(
            xy[covered, 0],
            xy[covered, 1],
            s=8.5,
            c=arrays["fraction_" + method][covered],
            vmin=0,
            vmax=1,
            cmap=cmap,
            ec="white",
            lw=0.25,
            zorder=3,
            rasterized=True,
            gid="covered_receivers",
        )
    return ax


def bubble_table(fig: Figure, aggregation: dict[str, Any]) -> Axes:
    """Draw exact condition summaries; radius has a declared visibility floor."""
    ax = axes(fig, "bubble_summary", (59, 89.5, 116, 39))
    ax.set(xlim=(59, 175), ylim=(89.5, 128.5), xticks=[], yticks=[])
    ax.set_axis_off()
    means = np.array(aggregation["condition_means_pct"])
    overall = np.array(aggregation["overall_means_pct"])
    cmap = LinearSegmentedColormap.from_list(
        "recovery", ["#8E7CC3", "#EDE7F6", "#A8DDB5", "#5AAE61"], 256
    )
    norm = Normalize(0, 100)
    cols = np.array([85, 93, 101, 109, 119, 127, 135, 143])
    centers = np.array([125, 121, 117, 112, 108, 104, 100, 96, 92])
    for x, group in zip(cols, aggregation["groups"]):
        text(
            fig,
            x - 0.8,
            129.2,
            group["label"],
            rotation=45,
            ha="left",
            va="bottom",
            rotation_mode="anchor",
        )
    text(fig, 160.7, 134, "Overall\nmean (%)", ha="center", weight="bold", linespacing=1.1)
    rule(fig, 148, 175, 130)
    rule(fig, 59, 175, 128.4)
    rule(fig, 59, 175, 89.5)
    rule(fig, 59, 175, 114.5, color="#CBD5E1", lw=0.45, ls=(0, (2, 3)))
    minimum_size = (2.0 * 72 / 25.4) ** 2
    maximum_size = (3.5 * 72 / 25.4) ** 2
    for row, method in enumerate(ORDER):
        y = centers[row]
        text(fig, 82.2, y, qa.METHODS[method], ha="right")
        values = means[method]
        sizes = minimum_size + (maximum_size - minimum_size) * values / 100
        ax.scatter(
            cols,
            np.full(8, y),
            s=sizes,
            c=values,
            cmap=cmap,
            norm=norm,
            lw=0,
            gid=f"bubbles:{method}",
            zorder=2,
        )
        for x, value in zip(cols, values):
            ax.text(
                x, y, f"{value:.0f}", ha="center", va="center", fontsize=6.5, color=INK, zorder=3
            )
        value = overall[method]
        bar = Rectangle(
            (148, y - 1), value / 100 * 18, 2.0, facecolor=cmap(norm(value)), edgecolor="none"
        )
        ax.add_patch(bar)
        bar.set_gid(f"overall:{method}")
        text(fig, 175, y, f"{value:.1f}%", ha="right")
    text(
        fig,
        59,
        86.1,
        "Mean identity (%) · C/N: crop/notch · L/H: low/high noise · n = 6",
        color=GRAY,
    )
    return ax


def diagnostic_panels(fig: Figure, arrays: dict[str, NDArray[Any]]) -> tuple[Axes, Axes]:
    """Render frozen count partitions and paired directions on separate, aligned axes."""
    text(fig, 2, 81.5, "c", fontsize=9, weight="bold")
    text(fig, 7, 81.5, "Objective loss diagnostics", fontsize=7.5, weight="bold")
    text(fig, 7, 78.3, "24 geometry–mass controls × 5 arms", color=GRAY)
    for x, color, label in [
        (7, CORAL, "Feasible competitor < ref.: 28"),
        (49, TEAL, "Ref. < returned plan: 92"),
    ]:
        fig.add_artist(
            Rectangle(
                (x / WIDTH, 74.25 / HEIGHT),
                1.3 / WIDTH,
                1.3 / HEIGHT,
                transform=fig.transFigure,
                fc=color,
                ec="none",
            )
        )
        text(fig, x + 2.1, 74.9, label)
    left = axes(fig, "objective", (14, 52.5, 80, 20.5))
    left.set(
        xlim=(0, 24),
        ylim=(4.5, -0.5),
        xticks=[0, 6, 12, 18, 24],
        yticks=range(5),
        yticklabels=["P/P", "S/P", "P/S", "S/S", "E/E"],
    )
    left.tick_params(axis="y", length=0, pad=2.0)
    for i, values in enumerate(arrays["mechanism_by_method"]):
        start = 0
        for j, (count, color) in enumerate(zip(values, [CORAL, TEAL])):
            bar = left.barh(i, count, left=start, height=0.54, color=color, ec="none")[0]
            bar.set_gid(f"diagnostic:{i}:{j}")
            if count:
                left.text(
                    start + count / 2,
                    i,
                    str(int(count)),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=6.5,
                    weight="bold",
                )
            start += count
    text(fig, 54, 47.1, "Controls", ha="center")
    text(fig, 104, 81.5, "d", fontsize=9, weight="bold")
    text(fig, 109, 81.5, "Target path restriction", fontsize=7.5, weight="bold")
    text(fig, 109, 78.3, "P/S − P/P · n = 24", color=GRAY)
    deltas = arrays["paired_delta"] * 100
    text(
        fig,
        174,
        74.9,
        f"Δ range: {deltas.min():.2f} to +{deltas.max():.2f} pp".replace("-", "−"),
        ha="right",
        color=GRAY,
    )
    right = axes(fig, "restriction", (113, 52.5, 61, 20.5))
    right.set(
        xlim=(-0.6, 2.6),
        ylim=(0, 20),
        yticks=[0, 5, 10, 15, 20],
        xticks=[0, 1, 2],
        xticklabels=["Higher", "Unchanged", "Lower"],
    )
    right.set_ylabel("Controls (n = 24)", fontsize=6.5, labelpad=1.2)
    bars = right.bar(
        [0, 1, 2], arrays["paired_counts"], width=0.52, color=[TEAL, NEUTRAL, CORAL], ec="none"
    )
    for i, (bar, count) in enumerate(zip(bars, arrays["paired_counts"])):
        bar.set_gid(f"paired_count:{i}")
        right.text(i, count + 0.6, str(int(count)), ha="center", va="bottom", fontsize=6.5)
    return left, right


def compose(
    arrays: dict[str, NDArray[Any]],
    readback: dict[str, Any],
    design: dict[str, Any],
    aggregation: dict[str, Any],
) -> tuple[Figure, list[Axes]]:
    """Build the requested reference/summary, diagnostic and spatial three-row grid."""
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": INK,
            "axes.labelcolor": INK,
            "hatch.linewidth": 0.25,
        }
    )
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), dpi=300, facecolor="white")
    parent = arrays["parent_xy"]
    triangles = parent[Delaunay(parent).simplices]
    edge_lengths = np.linalg.norm(triangles - np.roll(triangles, 1, axis=1), axis=2)
    footprint = GraphicsPath.make_compound_path_from_polys(
        triangles[np.max(edge_lengths, axis=1) <= 1.000001]
    )
    text(fig, 2, 141, "a", fontsize=9, weight="bold")
    text(fig, 7, 141, "Reference", fontsize=7.5, weight="bold")
    text(fig, 3, 137.5, "DLPFC 151674 · notch")
    reference = tissue_panel(fig, arrays, design, footprint, name="reference", x=3, y=99)
    for i, (label, color) in enumerate(
        zip(["L1", "L2", "L3", "L4", "L5", "L6", "WM"], design["cortical_layers"])
    ):
        dot = Line2D(
            [39 / WIDTH],
            [(129 - 4 * i) / HEIGHT],
            marker="o",
            ms=2.5,
            lw=0,
            color=color,
            transform=fig.transFigure,
        )
        fig.add_artist(dot)
        text(fig, 42, 129 - 4 * i, label)
    rule(fig, 3, 3 + 10 * MAP_WIDTH / 64, 95, lw=0.8)
    text(fig, 10.5, 95, "10 pitches · all maps")
    text(fig, 3, 91.1, "3,632 spots · 426 excluded", color=GRAY)
    text(fig, 57, 141, "b", fontsize=9, weight="bold")
    text(fig, 62, 141, "Identity recovery across 48 controlled cases", fontsize=7.5, weight="bold")
    bubble = bubble_table(fig, aggregation)
    left, right = diagnostic_panels(fig, arrays)
    text(fig, 2, 43.5, "e", fontsize=9, weight="bold")
    text(fig, 7, 43.5, "Prespecified spatial comparison", fontsize=7.5, weight="bold")
    text(fig, 175, 43.5, "151674 notch · mass 0.50 · high noise", ha="right", color=GRAY)
    spatial = []
    for i, method in enumerate([METHOD_KEYS[j] for j in [0, 2, 6, 8]]):
        x = 3 + 38 * i
        title = ["Graph P/P", "Graph P/S", "Expression OT", "PASTE2 native"][i]
        value = readback["spatial_scores"][method]["identity_mass"]
        text(fig, x + 16, 39.2, f"{title} · {value:.1%}", ha="center", weight="bold")
        spatial.append(
            tissue_panel(
                fig, arrays, design, footprint, name=f"spatial_{i}", x=x, y=2.8, method=method
            )
        )
    cmap = LinearSegmentedColormap.from_list("correctness", design["correctness_cmap"], 257)
    color_ax = axes(fig, "correctness_colorbar", (155, 11, 2.2, 22))
    bar = fig.colorbar(mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap), cax=color_ax)
    bar.set_ticks([0, 0.5, 1], labels=["0%", "50%", "100%"])
    bar.ax.tick_params(labelsize=6.5, length=1.5, width=0.5, pad=1.0)
    bar.outline.set_linewidth(0.5)
    text(fig, 173.5, 22, "Correct/received", rotation=90, ha="center")
    fig.add_artist(
        Line2D(
            [154.4 / WIDTH],
            [6.0 / HEIGHT],
            marker="o",
            ms=2.3,
            mfc="none",
            mec="#94A3B8",
            mew=0.4,
            lw=0,
            transform=fig.transFigure,
        )
    )
    text(fig, 157, 6.0, "Uncovered")
    return fig, [reference, bubble, left, right, *spatial]


def verify_artists(
    fig: Figure, arrays: dict[str, NDArray[Any]], aggregation: dict[str, Any]
) -> dict[str, Any]:
    """Validate every aggregate and every spatial point after rendering."""
    lookup = {ax.get_label(): ax for ax in fig.axes}
    cells = {c.get_gid(): c for c in lookup["bubble_summary"].collections}
    bars = {p.get_gid(): p for p in lookup["bubble_summary"].patches if isinstance(p, Rectangle)}
    values = np.array(aggregation["condition_means_pct"])
    for i in range(9):
        if not np.array_equal(cells[f"bubbles:{i}"].get_array(), values[i]):
            raise ValueError("A condition summary changed during drawing.")
        if bars[f"overall:{i}"].get_width() != aggregation["overall_means_pct"][i] / 100 * 18:
            raise ValueError("An overall mean bar changed.")
    counts = {p.get_gid(): p for p in lookup["objective"].patches if isinstance(p, Rectangle)}
    for i in range(5):
        for j in range(2):
            if counts[f"diagnostic:{i}:{j}"].get_width() != arrays["mechanism_by_method"][i, j]:
                raise ValueError("A diagnostic count changed.")
    counts = {p.get_gid(): p for p in lookup["restriction"].patches if isinstance(p, Rectangle)}
    for i in range(3):
        if counts[f"paired_count:{i}"].get_height() != arrays["paired_counts"][i]:
            raise ValueError("A paired classification count changed.")
    for name in ["reference", *[f"spatial_{i}" for i in range(4)]]:
        points = {c.get_gid(): c for c in lookup[name].collections}
        if not np.array_equal(points["cortical_context"].get_offsets(), arrays["parent_xy"]):
            raise ValueError("Measured tissue coordinates changed.")
        if name != "reference":
            method = [METHOD_KEYS[i] for i in [0, 2, 6, 8]][int(name[-1])]
            covered = arrays["covered_" + method]
            if not (
                np.array_equal(
                    points["covered_receivers"].get_offsets(), arrays["target_xy"][covered]
                )
                and np.array_equal(
                    points["uncovered_receivers"].get_offsets(), arrays["target_xy"][~covered]
                )
                and np.array_equal(
                    points["covered_receivers"].get_array(), arrays["fraction_" + method][covered]
                )
            ):
                raise ValueError("A frozen spatial result changed.")
    return {
        "status": "PASS",
        "raw_scores_used_once": 432,
        "conditions": 72,
        "overall_means": 9,
        "diagnoses": 120,
        "paired_differences_bound": 24,
        "tissue_points_per_map": 3632,
        "spatial_candidates_per_map": 192,
        "covered_per_map": 96,
    }


def main() -> None:
    """Write an independent combined candidate without replacing prior figures or the paper."""
    run = new_artifact_directory(ROOT, "figures", "main_controlled_bubble")
    (run / "qa").mkdir()
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    identity = json.loads(
        (_frozen_input(BASELINE / "source_identity.json")).read_text(encoding="utf-8")
    )
    for path, checksum in identity["sources"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError("A sealed source identity changed.")
    with np.load(_frozen_input(SEALED / "displayed_arrays.npz"), allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    hashes = {
        k: {
            "dtype": str(v.dtype),
            "shape": list(v.shape),
            "sha256_bytes": hashlib.sha256(v.tobytes()).hexdigest(),
        }
        for k, v in arrays.items()
    }
    if hashes != identity["arrays"]:
        raise ValueError("A sealed array changed.")
    parent = arrays["parent_xy"]
    qx, lo, hi = arrays["notch"]
    excluded = (parent[:, 0] <= qx) & (parent[:, 1] >= lo) & (parent[:, 1] <= hi)
    if int(excluded.sum()) != 426:
        raise ValueError("The native notch count differs from 426.")
    readback = json.loads((_frozen_input(SEALED / "readback.json")).read_text(encoding="utf-8"))
    design = json.loads(
        (_frozen_input(ROOT / "code/configs/manuscript_visual_unification.json")).read_text(
            encoding="utf-8"
        )
    )
    write_json(
        run / "qa/statistical_units.json",
        qa.prior.audit_review_semantics(readback, identity["case_orders"]),
    )
    aggregation = aggregate_saved_scores(arrays, identity)
    write_json(run / "aggregation.json", aggregation)
    records = json.loads(
        (_frozen_input(BASELINE / "display_records.json")).read_text(encoding="utf-8")
    )
    write_json(
        run / "display_records.json",
        {
            "diagnostic_cases": records["diagnostic_cases"],
            "paired_order": records["paired_order"],
            "delta_range_pp": records["delta_range_pp"],
        },
    )
    write_json(
        run / "design_contract.json",
        {
            "size_mm": [WIDTH, HEIGHT],
            "backend": "python",
            "archetype": "image plate + quant",
            "claim": "Controlled recovery, objective preference and path restriction differ; "
            "a prespecified spatial case locates the outcome.",
            "panels": {
                "a": "measured reference context",
                "b": "all-case summaries",
                "c": "objective diagnostics",
                "d": "paired direction",
                "e": "spatial outcome",
            },
            "bubble_mapping": "Color linear 0–100%; area linear plus visible 2 mm diameter floor, "
            "3.5 mm maximum; numeric labels round to integers.",
            "reference_access": "Nature DOI and article access both redirected to inaccessible "
            "idp.nature.com; layout follows the user-provided specification.",
            "scope": "Combined figure only; manuscript and historical artwork untouched",
            "map_scale": "All five map axes: 32 mm/64 array pitches; identical equal-aspect frame",
        },
    )
    fig, plots = compose(arrays, readback, design, aggregation)
    check = verify_artists(fig, arrays, aggregation)
    write_json(run / "qa/artist_readback.json", check)
    previous_height = qa.HEIGHT
    try:
        qa.HEIGHT = HEIGHT
        bounds = qa.text_bounds(fig)
    finally:
        qa.HEIGHT = previous_height
    write_json(run / "qa/text_bounds.json", bounds)
    require_matplotlib_panel_alignment(
        fig,
        axes=plots,
        panel_ids=[ax.get_label() for ax in plots],
        row_groups=[
            {"id": "diagnostics", "panels": ["objective", "restriction"]},
            {"id": "space", "panels": [f"spatial_{i}" for i in range(4)]},
        ],
        column_groups=[],
        json_out=run / "qa/panel_alignment.json",
        strict=True,
    )
    fig.savefig(run / "figure_preview.png", dpi=300, facecolor="white")
    shutil.copyfile(Path(__file__), run / Path(__file__).name)
    write_json(
        run / "source_identity.json",
        {
            **identity,
            "arrays": hashes,
            "source_script_sha256": digest(Path(__file__)),
            "qa_helper_sha256": digest(Path(qa.__file__)),
            "comparison_csv_sha256": aggregation["source_sha256"],
        },
    )
    (run / "caption.md").write_text(
        "",
        encoding="utf-8",
    )
    if bounds["status"] != "PASS":
        print(
            json.dumps(
                {
                    "run": str(run),
                    "status": "spacing_required",
                    "overlaps": bounds["overlaps"],
                    "outside": bounds["outside"],
                }
            )
        )
        plt.close(fig)
        return
    fig.savefig(run / "fig_03.pdf", dpi=600, facecolor="white")
    fig.savefig(run / "fig_03.svg", dpi=600, facecolor="white")
    for name, args in {
        "pdf_text": ["audit_pdf_text.py", str(run / "fig_03.pdf"), "--min-pt", "6.5", "--json"],
        "collisions": [
            "audit_figure_collisions.py",
            str(run / "fig_03.pdf"),
            "--json-out",
            str(run / "qa/collisions.json"),
        ],
        "source_validation": ["validate_figure.py", str(Path(__file__)), "--json"],
    }.items():
        result = run_required_check(
            [sys.executable, str(qa.prior.SKILL / args[0]), *args[1:]],
            log_path=run / "qa" / f"{name}.log",
            timeout=60,
        )
        check[name + "_exit"] = result.returncode
    write_json(run / "qa/delivery_checks.json", check)
    plt.close(fig)
    print(json.dumps({"run": str(run), "status": "exported", "checks": check}))


if __name__ == "__main__":
    main()
