"""Recompose frozen MERFISH maps, landmark distributions, divergence and coverage."""

from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cbook
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from numpy.typing import NDArray

import render_controlled_quantitative as text_qa
import render_unified_merfish_figure as frozen
from figure_execution import run_required_check

ROOT = frozen.ROOT
WIDTH, HEIGHT = 178.0, 128.0
INK, MUTED = "#111827", "#475569"
TEAL, CORAL = "#4E9A8E", "#D95F43"
SKILL = ROOT / "code/scripts/figure_qa"
ORDER = (-1, 0, 3, 5, 4, 2, 1)
LABELS = (
    "Feasible\ninitial",
    "Expression\nOT",
    "FGW 0.50 /\nPASTE2-c",
    "PASTE2\nnative",
    "FGW 0.75",
    "FGW 0.25",
    "GW",
)


def _text(fig: Figure, x: float, y: float, value: str, **kwargs: Any) -> Any:
    return fig.text(
        x / WIDTH,
        y / HEIGHT,
        value,
        fontsize=kwargs.pop("fontsize", 6.5),
        color=kwargs.pop("color", INK),
        va=kwargs.pop("va", "center"),
        **kwargs,
    )


def _axis(fig: Figure, x: float, y: float, w: float, h: float, label: str) -> Axes:
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT), label=label)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)
        ax.spines[side].set_color("#1F2937")
    ax.tick_params(width=0.6, length=2, pad=2, labelsize=6.5, colors=INK)
    ax.set_facecolor("white")
    return ax


def _soften(rgb: NDArray[Any]) -> NDArray[Any]:
    """Display-only 15% HSV saturation reduction; hue, value and optional alpha unchanged."""
    out = np.array(rgb, dtype=float, copy=True)
    hsv = mpl.colors.rgb_to_hsv(out[..., :3])
    hsv[..., 1] *= 0.85
    out[..., :3] = mpl.colors.hsv_to_rgb(hsv)
    return out


def _region_key(fig: Figure, x: float, y: float, label: str, color: Any) -> None:
    fig.add_artist(
        Line2D(
            [x / WIDTH],
            [y / HEIGHT],
            transform=fig.transFigure,
            marker="o",
            markersize=2.5,
            color=color,
            linestyle="none",
        )
    )
    _text(fig, x + 1.8, y, label)


def _spatial_plate(
    arrays: dict[str, NDArray[Any]], stats: dict[str, Any]
) -> tuple[Figure, list[Axes], dict[str, NDArray[Any]]]:
    fig, old_axes = frozen._compose(arrays, stats)
    fig.set_size_inches(WIDTH / 25.4, HEIGHT / 25.4)
    spatial = old_axes[:3]
    for t in list(fig.texts):
        t.remove()
    for artist in list(fig.artists):
        artist.remove()
    for legend in list(fig.legends):
        legend.remove()
    for ax in list(fig.axes):
        if ax not in spatial:
            ax.remove()
    display = {
        "rgba": _soften(arrays["approved_rgba"]),
        "colors": _soften(arrays["approved_colors"]),
    }
    for i, (x, ax) in enumerate(zip((2.0, 50.0, 98.0), spatial)):
        ax.set_position((x / WIDTH, 73 / HEIGHT, 45 / WIDTH, 45 / HEIGHT))
        ax.images[0].set_data(display["rgba"])
        roles = {a.get_gid(): a for a in ax.collections}
        roles["observed_cells"].set_facecolor(display["colors"].tolist())
        ax.set_axis_on()
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.65)
            spine.set_color("#1F2937")
        for t in list(ax.texts):
            t.remove()
        for line in list(ax.lines):
            line.remove()
        _text(fig, x, 125.1, "abc"[i], weight="bold", fontsize=9, gid="panel_label")
        _text(fig, x + 22.5, 125, frozen.MAP_NAMES[i], ha="center", weight="bold", fontsize=7.5)
        sub = f"Mean error {stats[frozen.MAP_NAMES[i]]['mean_error']:.4f}"
        if i < 2:
            value = stats["objective_initial" if i == 0 else "objective_selected"]
            sub += f" · F {value:.5f}"
        else:
            sub += " · Expression-only"
        _text(fig, x + 22.5, 121.3, sub, ha="center")

    low, high = np.asarray(stats["square_common_limits"])
    length_mm = 45 * 0.1 / (high[0] - low[0])
    fig.add_artist(
        Line2D(
            [3 / WIDTH, (3 + length_mm) / WIDTH],
            [70 / HEIGHT] * 2,
            transform=fig.transFigure,
            color=INK,
            lw=0.8,
            gid="shared_scale",
        )
    )
    _text(fig, 4.5 + length_mm, 70, "0.1 frame diagonal · all maps")
    _text(fig, 24.5, 66.4, "84,172 cells · 300 atoms", ha="center", color=MUTED)
    _text(
        fig,
        72.5,
        70,
        f"b vs a: objective {stats['objective_change_percent']:.1f}%; "
        f"error {stats['error_ratio']:.1f}×",
        weight="bold",
        ha="center",
    )
    _text(fig, 120.5, 70, "Atlas context: STalign transfer", ha="center")
    _text(fig, 120.5, 66.4, "Display only", ha="center", color=MUTED)

    _text(fig, 148, 125, "Source x", weight="bold")
    cax = fig.add_axes((148 / WIDTH, 110 / HEIGHT, 2 / WIDTH, 11.5 / HEIGHT))
    cax.imshow(
        np.linspace(0, 1, 256)[:, None],
        origin="lower",
        cmap=frozen.CMAP,
        aspect="auto",
        interpolation="nearest",
    )
    cax.set_axis_off()
    _text(fig, 151.2, 121, "1")
    _text(fig, 151.2, 110.5, "0")
    fig.add_artist(
        Line2D(
            [157 / WIDTH],
            [119 / HEIGHT],
            transform=fig.transFigure,
            marker="x",
            markersize=3,
            color=frozen.ERROR_INK,
            lw=0,
        )
    )
    _text(fig, 159, 119, "Reference")
    fig.add_artist(
        Line2D(
            [156 / WIDTH, 158 / WIDTH],
            [114.5 / HEIGHT] * 2,
            transform=fig.transFigure,
            color=frozen.ERROR_INK,
            lw=0.7,
        )
    )
    fig.add_artist(
        Line2D(
            [157 / WIDTH],
            [114.5 / HEIGHT],
            transform=fig.transFigure,
            marker="o",
            markersize=2.4,
            mfc="white",
            mec=frozen.ERROR_INK,
            lw=0,
        )
    )
    _text(fig, 159, 114.5, "Prediction")
    _text(fig, 148, 105.7, "Atlas regions", weight="bold")
    # Long names span both mini-columns rather than being clipped or abbreviated.
    keys = [
        (0, "Cortex", 148, 102),
        (5, "Pallidum", 163, 102),
        (1, "Hippocampus", 148, 98.8),
        (2, "Thalamus", 148, 95.6),
        (4, "Striatum", 163, 95.6),
        (3, "Hypothalamus", 148, 92.4),
        (6, "Olfactory", 148, 89.2),
        (7, "Subplate", 163, 89.2),
        (8, "Fiber tracts", 148, 86),
        (9, "Ventricles", 163, 86),
        (10, "Unassigned", 148, 82.8),
    ]
    for group, label, x, y in keys:
        color = display["colors"][np.flatnonzero(arrays["approved_groups"] == group)[0]]
        _region_key(fig, float(x), float(y), label, color)
    _text(fig, 148, 78.9, "Layers 1–6b", weight="bold")
    for i, label in enumerate(("1", "2/3", "4", "5", "6a", "6b")):
        color = display["colors"][np.flatnonzero(arrays["approved_layers"] == i)[0]]
        _region_key(fig, 148 + 9 * (i % 3), 75.5 - 3.2 * (i // 3), label, color)
    return fig, spatial, display


def _box_panel(
    fig: Figure, arrays: dict[str, NDArray[Any]], stats: dict[str, Any]
) -> tuple[Axes, list[dict[str, Any]]]:
    _text(fig, 2, 60.5, "d", fontsize=9, weight="bold", gid="panel_label")
    _text(fig, 9, 60.5, "Landmark error across configurations", fontsize=7.5, weight="bold")
    fig.legend(
        handles=[
            Patch(fc=mpl.colors.to_rgba(TEAL, 0.28), ec=TEAL, label="Mass 1 · 13 common"),
            Patch(fc=mpl.colors.to_rgba(CORAL, 0.28), ec=CORAL, label="Mass 0.75 · 9 common"),
            Line2D([], [], marker="o", markersize=2.2, color=MUTED, lw=0, label="Landmarks"),
            Line2D([], [], marker="D", markersize=2.5, color=MUTED, lw=0, label="Mean"),
        ],
        loc="center left",
        bbox_to_anchor=(2 / WIDTH, 56.7 / HEIGHT),
        frameon=False,
        fontsize=6.5,
        ncol=4,
        columnspacing=0.65,
        handlelength=0.9,
        handletextpad=0.3,
    )
    ax = _axis(fig, 12, 12, 94, 40, "d")
    records = []
    readouts = {(r["track"], r["method"]): r for r in stats["original_selected_readouts"]}
    for category, source_row in enumerate(ORDER):
        for mass_index, (track, color) in enumerate(
            zip(("supplied_100", "supplied_075"), (TEAL, CORAL))
        ):
            if source_row < 0 and mass_index:
                continue
            if source_row < 0:
                values = arrays["map_0_errors"]
                mean = stats["Feasible initial"]["mean_error"]
            else:
                values = arrays[f"{track}_common_errors"][source_row]
                mean = readouts[track, frozen.METHODS[source_row]]["common_forward_mean"]
            pos = category if source_row < 0 else category + (-0.24 if mass_index == 0 else 0.24)
            box = cbook.boxplot_stats(values, whis=1.5)[0]
            artists = ax.bxp(
                [box],
                positions=[pos],
                widths=0.30,
                patch_artist=True,
                showcaps=False,
                showfliers=False,
                manage_ticks=False,
                boxprops={
                    "facecolor": mpl.colors.to_rgba(color, 0.28),
                    "edgecolor": color,
                    "lw": 0.65,
                },
                medianprops={"color": color, "lw": 1.15},
                whiskerprops={"color": color, "lw": 0.55},
            )
            tag = f"{track}_{source_row}"
            artists["boxes"][0].set_gid("box_" + tag)
            artists["medians"][0].set_gid("median_" + tag)
            ax.scatter(
                pos + np.linspace(-0.105, 0.105, len(values)),
                values,
                s=6.5,
                c=color,
                alpha=0.56,
                lw=0,
                zorder=3,
                gid="individual_" + tag,
            )
            ax.scatter(
                [pos],
                [mean],
                s=17,
                c=color,
                marker="D",
                ec="white",
                lw=0.4,
                zorder=4,
                gid="mean_" + tag,
            )
            ax.text(pos, 0.562, f"{mean:.3f}", fontsize=6.5, ha="center", va="center", color=INK)
            records.append(
                {
                    "tag": tag,
                    "source_row": source_row,
                    "track": track,
                    "count": len(values),
                    "position": pos,
                    "mean": mean,
                    "median": float(box["med"]),
                    "q1": float(box["q1"]),
                    "q3": float(box["q3"]),
                    "whislo": float(box["whislo"]),
                    "whishi": float(box["whishi"]),
                }
            )
    ax.axhline(
        stats["Feasible initial"]["mean_error"],
        color=TEAL,
        lw=0.6,
        ls=(0, (2, 3)),
        alpha=0.5,
        zorder=0,
    )
    ax.set(
        xlim=(-0.5, 6.5),
        ylim=(0, 0.6),
        xticks=range(7),
        xticklabels=LABELS,
        yticks=[0, 0.2, 0.4, 0.6],
        ylabel="Landmark error (frame diagonal)",
    )
    ax.yaxis.label.set_fontsize(6.5)
    ax.yaxis.labelpad = 2
    ax.tick_params(axis="x", length=0, pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E2E8F0", lw=0.45, ls=(0, (2, 3)))
    _text(fig, 12, 2.5, "Boxes: median / IQR; whiskers: 1.5×IQR", color=MUTED)
    return ax, records


def _diagnostics(fig: Figure, arrays: dict[str, NDArray[Any]], stats: dict[str, Any]) -> list[Axes]:
    _text(fig, 112, 60.5, "e", fontsize=9, weight="bold", gid="panel_label")
    _text(fig, 118, 60.5, "Objective–error divergence", fontsize=7.5, weight="bold")
    _text(fig, 143.5, 57.1, "FGW 0.50 vs initial (= 1×)", ha="center")
    ax = _axis(fig, 128, 43, 47, 9, "e_ratio")
    ratios = [stats["objective_selected"] / stats["objective_initial"], stats["error_ratio"]]
    for y, ratio, color in zip((1, 0), ratios, (TEAL, CORAL)):
        ax.barh(y, ratio, height=0.48, color=color, edgecolor="none", gid=f"ratio_{y}")
    ax.axvline(1, color="#64748B", lw=0.65, ls=(0, (2, 2)), zorder=3)
    ax.set(
        xlim=(0, 10),
        ylim=(-0.6, 1.6),
        yticks=[1, 0],
        yticklabels=["Objective", "Error"],
        xticks=[0, 1, 5, 10],
        xticklabels=["0", "1", "5", "10×"],
    )
    ax.tick_params(axis="y", length=0)
    ax.text(
        ratios[0] + 0.45,
        1,
        f"{ratios[0]:.2f}× ({stats['objective_change_percent']:.1f}%)",
        va="center",
        fontsize=6.5,
    )
    ax.text(
        ratios[1] - 0.15,
        0,
        f"{ratios[1]:.1f}×",
        va="center",
        ha="right",
        fontsize=6.5,
        color="white",
        weight="bold",
    )
    _text(
        fig,
        146,
        37.8,
        f"Mean error: {stats['Feasible initial']['mean_error']:.4f} → "
        f"{stats['FGW 0.50']['mean_error']:.4f}",
        ha="center",
    )
    _text(fig, 112, 35.1, "Coverage at mass 0.75 (out of 13)", fontsize=6.5, weight="bold")
    cov = _axis(fig, 138, 12, 37, 16, "e_coverage")
    labels = ["Expression OT", "GW", "FGW 0.25", "FGW 0.50 / PASTE2-c", "FGW 0.75", "PASTE2 native"]
    coverage = arrays["supplied_075_coverage"]
    cov.barh(range(6), coverage, height=0.54, color=TEAL, edgecolor="none", gid="coverage")
    for row, value in enumerate(coverage):
        cov.text(13.6, row, f"{value}/13", ha="right", va="center", fontsize=6.5)
    common = stats["common_sets"]["supplied_075"]
    counts = [
        len(common["bidirectional_reference_indices"]),
        len(common["forward_reference_indices"]),
    ]
    assert counts == [5, 9]
    for n in counts:
        cov.axvline(n, color="#475569", lw=0.65, ls=(0, (2, 2)), zorder=3)
    cov.set(
        xlim=(0, 13),
        ylim=(5.6, -0.6),
        yticks=range(6),
        yticklabels=labels,
        xticks=[0, 5, 9, 13],
        xlabel="Covered references",
    )
    cov.tick_params(axis="y", length=0, pad=2)
    cov.xaxis.label.set_fontsize(6.5)
    cov.xaxis.labelpad = 2
    _text(fig, 138 + 37 * 5 / 13, 31, "5\nbidir.", ha="center")
    _text(fig, 138 + 37 * 9 / 13, 31, "9 common\nfwd", ha="center")
    return [ax, cov]


def compose(
    arrays: dict[str, NDArray[Any]], stats: dict[str, Any]
) -> tuple[Figure, list[Axes], dict[str, Any]]:
    """Build the 178 by 128 mm evidence plate; preserve original native and score arrays."""
    fig, maps, display = _spatial_plate(arrays, stats)
    fig.add_artist(
        Line2D(
            [2 / WIDTH, 176 / WIDTH],
            [63.7 / HEIGHT] * 2,
            transform=fig.transFigure,
            lw=0.5,
            color="#CBD5E1",
        )
    )
    box_ax, records = _box_panel(fig, arrays, stats)
    diagnostic_axes = _diagnostics(fig, arrays, stats)
    return fig, [*maps, box_ax, *diagnostic_axes], {"display": display, "boxes": records}


def verify(
    fig: Figure,
    axes: list[Axes],
    arrays: dict[str, NDArray[Any]],
    stats: dict[str, Any],
    rendered: dict[str, Any],
) -> dict[str, Any]:
    """Check rendering against frozen coordinates, query errors, means and coverage."""
    for i, ax in enumerate(axes[:3]):
        roles = {a.get_gid(): a for a in ax.collections}
        for name, key in [
            ("observed_cells", "context_display"),
            ("source_barycenters", f"map_{i}_display"),
            ("query_predictions", f"map_{i}_prediction"),
            ("structural_references", "reference_display"),
        ]:
            np.testing.assert_array_equal(np.asarray(roles[name].get_offsets()), arrays[key])
        points = roles["source_barycenters"]
        vectors = roles["reference_error_vectors"]
        assert isinstance(points, PathCollection) and isinstance(vectors, LineCollection)
        np.testing.assert_array_equal(np.asarray(points.get_array()), arrays["source_color"])
        np.testing.assert_array_equal(
            vectors.get_segments(),
            np.stack([arrays[f"map_{i}_prediction"], arrays["reference_display"]], axis=1),
        )
        assert points.get_zorder() < vectors.get_zorder() < roles["query_predictions"].get_zorder()
        np.testing.assert_array_equal(
            np.asarray(ax.images[0].get_array()), rendered["display"]["rgba"]
        )
    np.testing.assert_array_equal(
        rendered["display"]["rgba"][..., 3], arrays["approved_rgba"][..., 3]
    )
    groups = {a.get_gid(): a for a in axes[3].collections}
    lines = {a.get_gid(): a for a in axes[3].lines}
    for record in rendered["boxes"]:
        tag, row, track = record["tag"], record["source_row"], record["track"]
        values = arrays["map_0_errors"] if row < 0 else arrays[f"{track}_common_errors"][row]
        np.testing.assert_array_equal(
            np.asarray(groups["individual_" + tag].get_offsets())[:, 1], values
        )
        assert np.asarray(groups["mean_" + tag].get_offsets())[0, 1] == record["mean"]
        np.testing.assert_array_equal(lines["median_" + tag].get_ydata(), [record["median"]] * 2)
    ratios = [stats["objective_selected"] / stats["objective_initial"], stats["error_ratio"]]
    ratio_bars = [p for p in axes[4].patches if isinstance(p, Rectangle)]
    coverage_bars = [p for p in axes[5].patches if isinstance(p, Rectangle)]
    assert len(ratio_bars) == 2 and len(coverage_bars) == 6
    np.testing.assert_array_equal([p.get_width() for p in ratio_bars], ratios)
    np.testing.assert_array_equal(
        [p.get_width() for p in coverage_bars], arrays["supplied_075_coverage"]
    )
    fig.canvas.draw()
    frozen.require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=["a", "b", "c", "d", "e_ratio", "e_coverage"],
        row_groups=[{"id": "maps", "panels": ["a", "b", "c"]}],
        column_groups=[],
        strict=True,
    )
    # Independent lower blocks have unequal heights, but share the composite top/bottom.
    box, upper, lower = [a.get_position() for a in axes[3:]]
    assert abs(box.y1 - upper.y1) * HEIGHT < 0.01
    assert abs(box.y0 - lower.y0) * HEIGHT < 0.01
    return {
        "status": "PASS",
        "maps": {"cells_each": 84172, "atoms_each": 300, "vectors_each": 13},
        "individual_errors": sum(r["count"] for r in rendered["boxes"]),
        "box_count": len(rendered["boxes"]),
        "ratios": ratios,
        "coverage": arrays["supplied_075_coverage"].tolist(),
        "common_forward": 9,
        "common_bidirectional": 5,
        "background": "HSV saturation ×0.85 uniformly; all geometry/labels/alpha unchanged",
        "statistical_unit": "Technical structural reference in one development pair",
    }


def main() -> None:
    """Export a new local review candidate, without updating manuscript or prior artwork."""
    run = frozen.new_artifact_directory(ROOT, "figures", "main_merfish_compact")
    (run / "qa").mkdir()
    shutil.copyfile(Path(__file__), run / Path(__file__).name)
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    arrays, stats = frozen._load_frozen(run)
    identity = {k: frozen._array_record(v) for k, v in arrays.items()}
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6.5,
            "axes.labelsize": 6.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "text.color": INK,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "figure.facecolor": "white",
        }
    )
    frozen._write(
        run / "design_contract.json",
        {
            "size_mm": [WIDTH, HEIGHT],
            "backend": "python",
            "archetype": "image plate + quant",
            "question": (
                "Does improving a saved FGW objective guarantee better structural reference error?"
            ),
            "panels": {
                "a": "initial witness",
                "b": "selected FGW",
                "c": "expression comparator",
                "d": "all common-query error distributions",
                "e": "objective divergence and coverage",
            },
            "format": (
                "Pure white, framed maps, side legend; boxplots and two independent diagnostic axes"
            ),
            "statistics": (
                "Boxes Q1–Q3, median, 1.5 IQR whiskers; all individual errors; saved mean diamonds"
            ),
            "scope": (
                "One development pair; no independent anatomical validation. "
                "Queries are not biological replicates."
            ),
            "baseline": (
                "main_merfish_framed_003; all scientific inputs remain merfish_deepst_design_020"
            ),
        },
    )
    fig, axes, rendered = compose(arrays, stats)
    check = verify(fig, axes, arrays, stats, rendered)
    frozen._write(run / "qa/artist_readback.json", check)
    frozen._write(run / "box_summary.json", rendered["boxes"])
    previous_height = text_qa.HEIGHT
    try:
        text_qa.HEIGHT = HEIGHT
        bounds = text_qa.text_bounds(fig)
    finally:
        text_qa.HEIGHT = previous_height
    frozen._write(run / "qa/text_bounds.json", bounds)
    frozen.require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=["a", "b", "c", "d", "e_ratio", "e_coverage"],
        row_groups=[{"id": "maps", "panels": ["a", "b", "c"]}],
        column_groups=[],
        strict=True,
        json_out=run / "qa/panel_alignment.json",
    )
    frozen._write(
        run / "source_identity.json",
        {
            "files": frozen.EXPECTED,
            "arrays": identity,
            "frozen_directory": str(frozen.FROZEN.relative_to(ROOT)),
            "script_sha256": frozen.file_digest(Path(__file__)),
            "helpers": {
                str(Path(str(m.__file__)).relative_to(ROOT)): frozen.file_digest(
                    Path(str(m.__file__))
                )
                for m in (frozen, text_qa)
            },
            "display_transform": (
                "HSV saturation multiplier 0.85, all three maps and legend keys alike"
            ),
        },
    )
    fig.savefig(run / "figure_preview.png", dpi=300, facecolor="white")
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
    fig.savefig(run / "fig_04.pdf", dpi=600, facecolor="white")
    fig.savefig(run / "fig_04.svg", dpi=600, facecolor="white")
    checks = {}
    for name, args in {
        "pdf_text": ["audit_pdf_text.py", str(run / "fig_04.pdf"), "--min-pt", "6.5", "--json"],
        "collisions": [
            "audit_figure_collisions.py",
            str(run / "fig_04.pdf"),
            "--json-out",
            str(run / "qa/collisions.json"),
        ],
        "source_validation": ["validate_figure.py", str(Path(__file__)), "--json"],
    }.items():
        result = run_required_check(
            [sys.executable, str(SKILL / args[0]), *args[1:]],
            log_path=run / "qa" / f"{name}.log",
            timeout=60,
        )
        checks[name] = result.returncode
    assert identity == {k: frozen._array_record(v) for k, v in arrays.items()}
    assert all(frozen.file_digest(frozen.FROZEN / p) == h for p, h in frozen.EXPECTED.items())
    frozen._write(
        run / "qa/delivery_checks.json", {"array_preservation": "PASS", "tool_exit_codes": checks}
    )
    plt.close(fig)
    print(json.dumps({"run": str(run), "status": "exported", "checks": checks}))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.exception("Render or QA failure; preserve version and source evidence")
        raise
