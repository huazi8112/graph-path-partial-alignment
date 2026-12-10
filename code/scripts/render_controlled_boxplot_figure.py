# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Restyle upper controlled evidence panels while pixel-locking the reviewed tissue row."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

from figure_execution import run_required_check
from project_runtime import new_artifact_directory, prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.cbook import boxplot_stats  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from PIL import Image  # noqa: E402

import render_controlled_dotstrip_figure as baseline  # noqa: E402

SKILL = baseline.SKILL
sys.path.insert(0, str(SKILL))
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

BASELINE = ROOT / "runs/figures/other/main_controlled_dotstrip_002"
WIDTH, HEIGHT = baseline.WIDTH, baseline.HEIGHT
INK, BLUE, INDIGO, RED, GRAY = "#111827", "#2E7DAF", "#7E6BA8", "#D95F43", "#94A3B8"
TILE_BLUE = "#3B7EA1"
text, axes = baseline.text, baseline.axes
write_json, digest = baseline.previous.write_json, baseline.previous.digest


def grouped_boxes(
    fig: Figure, arrays: dict[str, NDArray[Any]], readback: dict[str, Any]
) -> tuple[Axes, list[dict[str, Any]]]:
    """Plot 18 distributions; jitter changes x categories only, never saved score y.

    Each box summarizes 24 archived technical cases. Quartiles use NumPy's
    linear percentile convention; whiskers reach observed values within 1.5 IQR.
    Every observation is plotted, including values outside the whiskers.
    """
    ax = axes(fig, (13, 71, 90, 36), "grouped_boxes")
    ax.set(xlim=(-0.6, 8.6), ylim=(-3, 104))
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set(color="#CBD5E1", linewidth=0.5)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Identity mass (%)", fontsize=6.5, labelpad=2)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, linestyle=(0, (2, 3)), linewidth=0.4, color="#DCE2E9")
    ax.axvspan(-0.6, 5.5, color="#F7F9FC", zorder=-4)
    ax.axvspan(5.5, 8.6, color="#F8F6FC", zorder=-4)
    ax.axvline(5.5, color="#CBD5E1", lw=0.6, ls=(0, (2, 3)), zorder=0)
    labels = [
        "Graph\nP/P",
        "Graph\nS/P",
        "Graph\nP/S",
        "Graph\nS/S",
        "Euclid.\nGW",
        "Row\nsignature",
        "Expr.\nOT",
        "Partial\nFGW",
        "PASTE2\nnative",
    ]
    ax.set_xticks(np.arange(9), labels)
    ax.tick_params(axis="x", length=0, pad=3)
    summaries = []
    # Deterministic, value-independent offsets avoid extra stochastic experiments.
    offsets = (np.arange(24) * 11 % 24 - 11.5) / 11.5 * 0.105
    for key, mass, color, shift in [
        ("heatmap_075", "0.75", BLUE, -0.19),
        ("heatmap_050", "0.5", INDIGO, 0.19),
    ]:
        for method in range(9):
            values = arrays[key][method] * 100
            stats = boxplot_stats(values, whis=1.5)[0]
            position = method + shift
            ax.bxp(
                [stats],
                positions=[position],
                widths=0.30,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                boxprops={
                    "facecolor": to_rgba(color, 0.30),
                    "edgecolor": color,
                    "linewidth": 0.85,
                    "zorder": 2,
                },
                medianprops={"color": color, "linewidth": 1.1, "zorder": 4},
                whiskerprops={"color": color, "linewidth": 0.75},
                capprops={"color": color, "linewidth": 0.75},
            )
            ax.scatter(
                position + offsets,
                values,
                s=3.3,
                color=color,
                alpha=0.48,
                linewidths=0,
                zorder=3,
                gid=f"cases:{key}:{method}",
                clip_on=False,
            )
            mean = readback["heatmap_row_means"][mass][method] * 100
            ax.scatter(
                position,
                mean,
                s=10,
                marker="D",
                color=color,
                edgecolors="white",
                linewidths=0.35,
                zorder=5,
                gid=f"mean:{key}:{method}",
            )
            summaries.append(
                {
                    "array": key,
                    "method_index": method,
                    "n": len(values),
                    "archived_mean_percent": mean,
                    **{k: float(stats[k]) for k in ["med", "q1", "q3", "whislo", "whishi"]},
                    "outside_whiskers_still_shown": len(stats["fliers"]),
                }
            )
    text(fig, 43.3, 110.3, "Coordinate-only (Geometry)", ha="center", weight="bold")
    text(fig, 87.8, 110.3, "With expression (Features)", ha="center", weight="bold")
    # One compact common legend, without a surrounding box.
    handles = [
        Patch(facecolor=to_rgba(BLUE, 0.30), edgecolor=BLUE, label="Mass 0.75"),
        Patch(facecolor=to_rgba(INDIGO, 0.30), edgecolor=INDIGO, label="Mass 0.50"),
        Line2D([], [], ls="none", marker="o", color=GRAY, markersize=2, label="Cases (n = 24/box)"),
        Line2D([], [], ls="none", marker="D", color=INK, markersize=2.3, label="Mean"),
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(13 / WIDTH, 115.2 / HEIGHT),
        bbox_transform=fig.transFigure,
        ncol=4,
        frameon=False,
        fontsize=6.5,
        handlelength=0.9,
        handletextpad=0.4,
        columnspacing=0.9,
        borderaxespad=0,
    )
    text(fig, 58, 61.4, "Boxes: median & IQR; whiskers: 1.5 IQR", ha="center", color="#4B5563")
    return ax, summaries


def waffle(
    fig: Figure, arrays: dict[str, NDArray[Any]], readback: dict[str, Any]
) -> tuple[Axes, list[dict[str, Any]]]:
    """Bind each of 120 colored cells to an archived case and objective.

    Within each row excluded-reference cases appear first; the other cases
    follow in archived order. Columns are count positions, not shared case IDs.
    """
    ax = axes(fig, (106, 95, 70, 13), "objective_tiles")
    ax.set(xlim=(106, 176), ylim=(95, 108))
    ax.set_axis_off()
    mechanism = readback["mechanism"]
    hard = {tuple(v) for v in mechanism["hard_competitor_beats_reference"]}
    nonatt = {tuple(v) for v in mechanism["known_reference_beats_return"]}
    if len(hard) != 28 or len(nonatt) != 92 or hard & nonatt:
        raise ValueError("Frozen diagnostic classifications are inconsistent.")
    cases = readback["paired_identity"]["case_order"]
    records = []
    for row, (arm, method) in enumerate(
        zip(["P/P", "S/P", "P/S", "S/S", "E/E"], mechanism["method_order"])
    ):
        left = [c for c in cases if (c, method) in hard]
        right = [c for c in cases if (c, method) in nonatt]
        if len(left) + len(right) != 24 or [len(left), len(right)] != list(
            arrays["mechanism_by_method"][row]
        ):
            raise ValueError("Each objective must bind to all 24 archived geometries.")
        y = 106.4 - row * 2.5
        ax.text(114.4, y, arm, ha="right", va="center", fontsize=6.5)
        for column, case in enumerate(left + right):
            excluded = column < len(left)
            x = 116 + column * 1.90
            item = FancyBboxPatch(
                (x, y - 0.725),
                1.45,
                1.45,
                boxstyle="round,pad=0,rounding_size=0.14",
                lw=0,
                facecolor=RED if excluded else TILE_BLUE,
                gid=f"tile:{method}:{case}",
            )
            ax.add_patch(item)
            records.append(
                {
                    "method": method,
                    "case": case,
                    "column": column + 1,
                    "classification": "exclusion" if excluded else "nonattainment",
                }
            )
        for x, value in [(165, len(left)), (173.5, len(right))]:
            ax.text(x, y, str(value), ha="center", va="center", fontsize=6.5, color=INK)
    text(fig, 165, 110.2, "Excl.", ha="center")
    text(fig, 173.5, 110.2, "Nonatt.", ha="center")
    for y, color, label in [
        (115.2, RED, "Feasible competitor beats reference (28)"),
        (112.3, TILE_BLUE, "Reference beats returned plan (92)"),
    ]:
        text(fig, 109, y, "■", color=color)
        text(fig, 112, y, label)
    return ax, records


def waterfall(
    fig: Figure, arrays: dict[str, NDArray[Any]], readback: dict[str, Any]
) -> tuple[Axes, list[dict[str, Any]]]:
    """Display saved differences in pp; only the case order changes.

    Higher/tied/lower follows the frozen 1e-12 fraction tolerance. Tiny floating
    differences classed as ties are not snapped to zero in the plotted values.
    """
    ax = axes(fig, (120, 69, 55, 17.5), "paired_waterfall")
    delta = arrays["paired_delta"]
    paired = readback["paired_identity"]
    if not np.array_equal(delta, paired["difference_ps_minus_pp"]):
        raise ValueError("The paired array no longer equals its frozen readback.")
    order = np.argsort(-delta, kind="stable")
    values = delta[order] * 100
    tolerance = paired["tolerance"]
    labels = np.where(
        delta[order] > tolerance, "higher", np.where(delta[order] < -tolerance, "lower", "tied")
    )
    counts = [int(np.sum(labels == name)) for name in ["higher", "tied", "lower"]]
    if counts != list(arrays["paired_counts"]):
        raise ValueError("Frozen paired classification differs.")
    ax.set(xlim=(0.3, 24.7), ylim=(-8.5, 2))
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(True)
    ax.spines["left"].set(color="#CBD5E1", linewidth=0.5)
    ax.set_yticks([-8, -4, 0, 2])
    ax.set_xticks([1, 6, 12, 18, 24])
    text(fig, 147.5, 61.4, "Geometries ordered by Δ (n = 24)", ha="center")
    ax.set_ylabel("Δ identity mass (pp)", fontsize=6.5, labelpad=1)
    ax.axhline(0, color="#64748B", lw=0.7, zorder=0)
    for y in [-8, -4]:
        ax.axhline(y, color="#E2E8F0", lw=0.4, ls=(0, (2, 3)), zorder=-1)
    ranks = np.arange(1, 25)
    for label, color in [("higher", BLUE), ("tied", GRAY), ("lower", RED)]:
        mask = labels == label
        ax.vlines(ranks[mask], 0, values[mask], color=color, lw=0.9)
        ax.scatter(
            ranks[mask],
            values[mask],
            s=9,
            color=color,
            edgecolors="white",
            linewidths=0.3,
            zorder=3,
            gid=f"paired:{label}",
        )
    for x, value, color in [
        (120, "Higher: 1", BLUE),
        (138, "Tied: 17", "#64748B"),
        (157, "Lower: 6", RED),
    ]:
        text(fig, x, 88.7, value, color=color)
    records = [
        {
            "rank": i + 1,
            "case": paired["case_order"][int(j)],
            "source_index": int(j),
            "delta_fraction": float(delta[j]),
            "display_pp": float(values[i]),
            "classification": str(labels[i]),
        }
        for i, j in enumerate(order)
    ]
    return ax, records


def compose(
    arrays: dict[str, NDArray[Any]],
    readback: dict[str, Any],
    design: dict[str, Any],
    case_orders: dict[str, list[str]],
) -> tuple[Figure, list[Axes], dict[str, Any]]:
    """Keep all c artists and their positions, altering only the upper evidence."""
    fig, _ = baseline.compose(arrays, readback, design, case_orders)
    keep = {"c1", "c2", "c3", "c4", "spatial_legend", "correctness_colorbar"}
    for ax in list(fig.axes):
        if ax.get_label() not in keep:
            ax.remove()
    for item in list(fig.texts):
        if item.get_position()[1] * HEIGHT > 58:
            item.remove()
    for artist in list(fig.artists):
        if not isinstance(artist, Line2D) or not np.allclose(
            np.asarray(artist.get_ydata()) * HEIGHT, 57.8, rtol=0, atol=1e-12
        ):
            artist.remove()
    text(fig, 2, 124.5, "a", fontsize=9, weight="bold", gid="panel_label")
    text(fig, 8, 124.5, "Identity recovery across 48 controlled cases", fontsize=7.5, weight="bold")
    text(fig, 8, 120.2, "192 endpoints/side · all 432 saved scores")
    text(fig, 106, 124.5, "b", fontsize=9, weight="bold", gid="panel_label")
    text(fig, 112, 124.5, "Objective diagnostics", fontsize=7.5, weight="bold")
    text(fig, 112, 120.2, "5 arms × 24 distinct geometries · 1 tile = 1 case")
    text(fig, 112, 92.8, "Target path restriction · P/S − P/P", fontsize=7, weight="bold")
    boxes, stats = grouped_boxes(fig, arrays, readback)
    tiles, tile_records = waffle(fig, arrays, readback)
    paired, paired_records = waterfall(fig, arrays, readback)
    tissue = [ax for ax in fig.axes if ax.get_label() in {"c1", "c2", "c3", "c4"}]
    return (
        fig,
        [boxes, tiles, paired, *tissue],
        {
            "box_summaries": stats,
            "tile_cases": tile_records,
            "paired_order": paired_records,
        },
    )


def verify_artists(
    fig: Figure,
    arrays: dict[str, NDArray[Any]],
    readback: dict[str, Any],
    records: dict[str, Any],
) -> dict[str, Any]:
    """Check plotted quantitative coordinates and all c source artists."""
    byname = {ax.get_label(): ax for ax in fig.axes}
    artists = {v.get_gid(): v for v in byname["grouped_boxes"].collections}
    for key, mass in [("heatmap_075", "0.75"), ("heatmap_050", "0.5")]:
        for method in range(9):
            observed = artists[f"cases:{key}:{method}"].get_offsets()[:, 1]
            if not np.array_equal(observed, arrays[key][method] * 100):
                raise ValueError("A boxplot point's quantitative coordinate changed.")
            mean = artists[f"mean:{key}:{method}"].get_offsets()[0, 1]
            if mean != readback["heatmap_row_means"][mass][method] * 100:
                raise ValueError("An archived mean changed.")
    if len({(r["case"], r["method"]) for r in records["tile_cases"]}) != 120:
        raise ValueError("Waffle cases were duplicated or lost.")
    tiles = byname["objective_tiles"].patches
    if len(tiles) != 120:
        raise ValueError("The waffle must contain exactly 120 tiles.")
    for patch, row in zip(tiles, records["tile_cases"]):
        color = RED if row["classification"] == "exclusion" else TILE_BLUE
        if not np.array_equal(patch.get_facecolor(), to_rgba(color)):
            raise ValueError("A diagnostic tile has the wrong classification color.")
    paired = {v.get_gid(): v for v in byname["paired_waterfall"].collections}
    for label in ["higher", "tied", "lower"]:
        want = np.array(
            [
                [r["rank"], r["display_pp"]]
                for r in records["paired_order"]
                if r["classification"] == label
            ]
        )
        if not np.array_equal(paired[f"paired:{label}"].get_offsets(), want):
            raise ValueError("A paired difference changed during rendering.")
    for i, spatial_method in enumerate(baseline.previous.baseline.SELECTED):
        c = {v.get_gid(): v for v in byname[f"c{i+1}"].collections}
        mask = arrays["covered_" + spatial_method]
        if not (
            np.array_equal(c["cortical_context"].get_offsets(), arrays["parent_xy"])
            and np.array_equal(c["covered_receivers"].get_offsets(), arrays["target_xy"][mask])
            and np.array_equal(c["uncovered_receivers"].get_offsets(), arrays["target_xy"][~mask])
            and np.array_equal(
                c["covered_receivers"].get_array(), arrays["fraction_" + spatial_method][mask]
            )
        ):
            raise ValueError("The locked spatial row differs from its data.")
    return {
        "status": "PASS",
        "case_points": 432,
        "archived_means": 18,
        "diagnostic_tiles": 120,
        "paired_differences": 24,
        "native_maps": 4,
    }


def pixel_lock(run: Path) -> dict[str, Any]:
    """Compare the full c row including its title, separator, legends and scale."""
    original = np.asarray(Image.open(BASELINE / "figure_preview.png").convert("RGBA"))
    new = np.asarray(Image.open(run / "figure_preview.png").convert("RGBA"))
    if original.shape != new.shape:
        raise ValueError("Figure dimensions changed; c cannot be pixel-locked.")
    start = int(np.floor((HEIGHT - 58) / HEIGHT * original.shape[0]))
    a, b = original[start:], new[start:]
    count = int(np.count_nonzero(np.any(a != b, axis=2)))
    result = {
        "status": "PASS" if count == 0 else "FAIL",
        "changed_pixels": count,
        "compared_pixels": int(a.shape[0] * a.shape[1]),
        "crop_start_row": start,
        "baseline_sha256_pixels": hashlib.sha256(a.tobytes()).hexdigest(),
        "new_sha256_pixels": hashlib.sha256(b.tobytes()).hexdigest(),
    }
    write_json(run / "qa/locked_c_pixels.json", result)
    if count:
        raise ValueError("The approved c panel changed visually.")
    return result


def main() -> None:
    """Export only Fig. 3 to a new directory, with no model or score computation."""
    run = new_artifact_directory(ROOT, "figures", "main_controlled_boxplot")
    (run / "qa").mkdir()
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    if digest(Path(baseline.__file__)) != digest(BASELINE / Path(baseline.__file__).name):
        raise ValueError("The approved spatial baseline source has changed.")
    prior = json.loads((BASELINE / "source_identity.json").read_text(encoding="utf-8"))
    for name, saved in prior["sources"].items():
        if digest(ROOT / name) != saved:
            raise ValueError(f"A baseline dependency changed: {name}")
    with np.load(baseline.SEALED / "displayed_arrays.npz", allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    array_ids = {
        k: {
            "dtype": str(v.dtype),
            "shape": list(v.shape),
            "sha256_bytes": hashlib.sha256(v.tobytes()).hexdigest(),
        }
        for k, v in arrays.items()
    }
    if array_ids != prior["arrays"]:
        raise ValueError("The sealed arrays changed.")
    readback = json.loads((baseline.SEALED / "readback.json").read_text(encoding="utf-8"))
    design = json.loads(baseline.previous.baseline.DESIGN.read_text(encoding="utf-8"))
    baseline.previous.baseline.set_publication_style(baseline.previous.baseline.load_profile())
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "hatch.linewidth": 0.25,
        }
    )
    fig, plots, records = compose(arrays, readback, design, prior["case_orders"])
    write_json(run / "display_records.json", records)
    write_json(run / "qa/artist_readback.json", verify_artists(fig, arrays, readback, records))
    old_height = baseline.previous.HEIGHT
    try:
        baseline.previous.HEIGHT = HEIGHT
        bounds = baseline.previous.text_audit(fig)
    finally:
        baseline.previous.HEIGHT = old_height
    write_json(run / "qa/text_bounds.json", bounds)
    require_matplotlib_panel_alignment(
        fig,
        axes=plots,
        panel_ids=[ax.get_label() for ax in plots],
        row_groups=[{"id": "native_maps", "panels": ["c1", "c2", "c3", "c4"]}],
        column_groups=[],
        json_out=run / "qa/panel_alignment.json",
        strict=True,
    )
    fig.savefig(run / "figure_preview.png", dpi=300, facecolor="white")
    pixel_lock(run)
    shutil.copyfile(Path(__file__), run / Path(__file__).name)
    write_json(
        run / "source_identity.json",
        {
            "sources": prior["sources"],
            "arrays": array_ids,
            "baseline": BASELINE.relative_to(ROOT).as_posix(),
            "case_orders": prior["case_orders"],
            "new_fits": 0,
            "new_scores": 0,
            "new_box_summaries_from_archived_scores": 18,
            "baseline_script_sha256": digest(Path(baseline.__file__)),
            "sources_unchanged": all(digest(ROOT / p) == h for p, h in prior["sources"].items()),
        },
    )
    caption = ""
    (run / "caption.md").write_text(caption, encoding="utf-8")
    write_json(
        run / "display_changes.json",
        {
            "size_mm": [WIDTH, HEIGHT],
            "scope": "Upper a/b only; c pixel-locked",
            "archetype": (
                "Distributions, objective diagnoses, paired effects, fixed spatial example"
            ),
            "claim": (
                "Saved identity recovery and geometric objective preference are distinct readouts"
            ),
            "a": "18 boxplots plus all 432 scores and 18 archived mean diamonds",
            "b": "120 case-bound tiles and 24 exact paired differences",
            "jitter": "Deterministic x offsets independent of values; all y scores unchanged",
            "tile_gap_mm": 0.45,
            "tile_order": "Exclusion then nonattainment, archive order within class",
            "historical_artifacts": "Read only; no manuscript or other figures changed",
            "alignment_exemption": (
                "a spans both b sections; quantitative axes have different roles"
            ),
        },
    )
    if bounds["status"] != "PASS":
        print(
            json.dumps(
                {
                    "run": str(run),
                    "status": "needs_spacing",
                    "outside": bounds["outside"],
                    "overlaps": bounds["overlaps"],
                }
            )
        )
        plt.close(fig)
        return
    fig.savefig(run / "fig_03.pdf", dpi=450, facecolor="white")
    fig.savefig(run / "fig_03.svg", dpi=450, facecolor="white")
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
        run_required_check(
            [sys.executable, str(SKILL / args[0]), *args[1:]],
            log_path=run / "qa" / (name + ".log"),
            timeout=60,
        )
    plt.close(fig)
    print(json.dumps({"run": str(run), "status": "exported"}))


if __name__ == "__main__":
    main()
