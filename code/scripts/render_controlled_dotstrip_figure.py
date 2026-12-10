# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Display all sealed controlled scores as dot strips, retaining native tissue plates."""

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
SKILL = ROOT / "code/scripts/figure_qa"
sys.path.insert(0, str(SKILL))

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.collections import PathCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

import render_open_controlled_figure as previous  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

BASELINE = ROOT / "runs/figures/other/main_controlled_open_002"
SEALED = previous.SEALED
ORDER = ROOT / "runs/figures/other/paper2_reference_redesign_003/fig_04/figure_manifest.json"
WIDTH, HEIGHT = 178.0, 128.0
INK, GRID, BLUE, RED = "#111827", "#CBD5E1", "#0284C7", "#E64B35"
ROWS = previous.ROW_POSITIONS


def text(fig: Figure, x: float, y: float, value: str, **kwargs: Any) -> Text:
    """Place text using physical millimeters and a 6.5 pt minimum."""
    return fig.text(
        x / WIDTH,
        y / HEIGHT,
        value,
        fontsize=kwargs.pop("fontsize", 6.5),
        va=kwargs.pop("va", "center"),
        color=kwargs.pop("color", INK),
        **kwargs,
    )


def axes(fig: Figure, box: tuple[float, float, float, float], name: str) -> Axes:
    """Create an explicitly sized axes in millimeters."""
    x, y, w, h = box
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT), label=name)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.spines["bottom"].set_linewidth(0.5)
    ax.tick_params(labelsize=6.5, length=1.5, width=0.4, pad=1.1)
    return ax


def rule(fig: Figure, x0: float, x1: float, y: float) -> None:
    """Separate evidence rows with one fine line."""
    fig.add_artist(
        Line2D(
            [x0 / WIDTH, x1 / WIDTH],
            [y / HEIGHT, y / HEIGHT],
            transform=fig.transFigure,
            color=GRID,
            lw=0.5,
        )
    )


def dotstrip(
    fig: Figure,
    values: NDArray[Any],
    means: list[float],
    cases: list[str],
    *,
    left: float,
    tag: str,
    mass: str,
    labels: bool,
) -> Axes:
    """Draw all scores at unchanged x values with value-independent vertical offsets.

    Each row contains 24 cases. Display units are percentages. Crop is filled
    and notch is open. Only y is displaced, by at most 0.30 method-row units;
    the deterministic offset order is unrelated to scores or method quality.
    Means are read from the archive. Horizontal rods run from zero to mean,
    and are not confidence intervals or error bars.
    """
    ax = axes(fig, (left, 68, 26, 40.5), tag)
    ax.set(xlim=(0, 100), ylim=(9.2, -0.5), xticks=[0, 25, 50, 75, 100], yticks=[])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=0.35, ls=(0, (2, 3)))
    jitter = np.linspace(-0.30, 0.30, 24)[(np.arange(24) * 7) % 24]
    crop = np.array(["_crop_" in case for case in cases])
    if len(cases) != 24 or int(crop.sum()) != 12:
        raise ValueError("The frozen case order must contain 12 crop and 12 notch cases.")
    for row, (value_row, mean) in enumerate(zip(values, means)):
        y = ROWS[row]
        color = "#C95B5B" if row < 6 else BLUE
        strong = "#B85A4A" if row < 6 else BLUE
        for name, mask in [("crop", crop), ("notch", ~crop)]:
            ax.scatter(
                value_row[mask] * 100,
                y + jitter[mask],
                s=5.0,
                facecolors=color if name == "crop" else "none",
                edgecolors=color,
                linewidths=0.4,
                alpha=0.60 if name == "crop" else 0.80,
                clip_on=False,
                zorder=3,
                gid=f"cases:{tag}:{row}:{name}",
            )
        ax.plot(
            [0, mean * 100],
            [y, y],
            color=strong,
            lw=1.1,
            zorder=2,
            solid_capstyle="butt",
            gid=f"mean_rod:{tag}:{row}",
        )
        ax.scatter(
            [mean * 100],
            [y],
            s=14,
            marker="D",
            c=strong,
            ec="white",
            lw=0.35,
            zorder=4,
            clip_on=False,
            gid=f"mean:{tag}:{row}",
        )
        ax.text(132, y, f"{mean:.1%}", ha="right", va="center", fontsize=6.5, clip_on=False)
        if labels:
            ax.text(
                -7,
                y,
                previous.baseline.LABELS[row],
                fontsize=6.5,
                ha="right",
                va="center",
                clip_on=False,
            )
    ax.axhline(5.85, color=GRID, lw=0.5, ls=(0, (2, 3)))
    if labels:
        for lo, hi, label in [(-0.5, 5.5, "Geometry"), (6.2, 9.2, "Features")]:
            bx = -89
            ax.plot(
                [bx + 2, bx, bx, bx + 2], [lo, lo, hi, hi], color="#94A3B8", lw=0.5, clip_on=False
            )
            ax.text(
                bx - 11,
                (lo + hi) / 2,
                label,
                fontsize=6.5,
                rotation=90,
                rotation_mode="anchor",
                ha="center",
                va="center",
                clip_on=False,
            )
    text(fig, left + 13, 116.0, "Transported mass", ha="center")
    text(fig, left + 13, 112.5, f"{mass} (24 cases)", ha="center", weight="bold")
    return ax


def diagnostic(fig: Figure, arrays: dict[str, NDArray[Any]]) -> list[Axes]:
    """Keep all 120 diagnoses and 24 paired classifications on common count axes."""
    text(fig, 106, 124.5, "b", fontsize=9, weight="bold", gid="panel_label")
    text(fig, 112, 124.5, "Objective diagnostics", fontsize=7.5, weight="bold")
    text(fig, 112, 120.2, "24 geometries × 5 arms")
    for y, color, label in [
        (116.0, RED, "Feasible competitor beats reference (28)"),
        (112.8, BLUE, "Reference beats returned plan (92)"),
    ]:
        fig.add_artist(
            Rectangle(
                (109 / WIDTH, (y - 0.4) / HEIGHT),
                0.9 / WIDTH,
                0.8 / HEIGHT,
                transform=fig.transFigure,
                fc=color,
                ec="none",
            )
        )
        text(fig, 111, y, label)
    upper = axes(fig, (124, 87.5, 48, 21), "objective")
    lower = axes(fig, (124, 68, 48, 12.6), "paired")
    for ax in [upper, lower]:
        ax.set(xlim=(0, 24), xticks=[0, 6, 12, 18, 24])
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=0.35, ls=(0, (2, 3)))
        ax.tick_params(axis="y", length=0, pad=3)
    upper.set(
        ylim=(4.5, -0.5), yticks=np.arange(5), yticklabels=["P/P", "S/P", "P/S", "S/S", "E/E"]
    )
    upper.tick_params(axis="x", labelbottom=False)
    for row, (red, blue) in enumerate(arrays["mechanism_by_method"]):
        upper.barh(row, red, height=0.58, color=RED, edgecolor="none")
        upper.barh(row, blue, left=red, height=0.58, color=BLUE, edgecolor="none")
        for start, count in [(0, red), (red, blue)]:
            if count:
                upper.text(
                    start + count / 2,
                    row,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    weight="bold",
                    color="white",
                )
    text(fig, 112, 84.2, "Target path restriction: P/S vs P/P", fontsize=7, weight="bold")
    lower.set(ylim=(2.5, -0.5), yticks=np.arange(3), yticklabels=["Higher", "Tied", "Lower"])
    for row, (count, color) in enumerate(zip(arrays["paired_counts"], [BLUE, GRID, RED])):
        lower.barh(row, count, height=0.58, color=color, edgecolor="none")
        lower.text(float(count) + 0.6, row, str(count), va="center", fontsize=6.5)
    text(fig, 148, 62.8, "Distinct geometries (n = 24)", ha="center")
    return [upper, lower]


def footer(fig: Figure, design: dict[str, Any]) -> None:
    """Use the same correctness gradient as the foreground native point layers."""
    legend = axes(fig, (2, 1.5, 174, 5.5), "spatial_legend")
    legend.set(xlim=(0, 174), ylim=(0, 5.5))
    legend.set_axis_off()
    legend.text(0, 3.5, "Correct/received", fontsize=6.5, va="center")
    cmap = LinearSegmentedColormap.from_list("receiver_fraction", design["correctness_cmap"], N=257)
    cax = axes(fig, (29, 5.1, 20, 1.2), "correctness_colorbar")
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
        cax=cax,
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    cb.set_ticklabels(["0%", "50%", "100%"])
    cax.set_frame_on(False)
    cb.ax.tick_params(labelsize=6.5, length=1, width=0.4, pad=0.7)
    legend.scatter(52, 3.5, s=3, facecolors="none", edgecolors="#94A3B8", lw=0.4)
    legend.text(54, 3.5, "Uncovered", fontsize=6.5, va="center")
    legend.text(76, 3.5, "Layers", fontsize=6.5, va="center")
    for i, (name, color) in enumerate(
        zip(["L1", "L2", "L3", "L4", "L5", "L6", "WM"], design["cortical_layers"])
    ):
        legend.scatter(90 + 6.8 * i, 3.5, s=6, c=color, lw=0)
        legend.text(91.2 + 6.8 * i, 3.5, name, fontsize=6.5, va="center")
    legend.plot([144, 144 + 10 * 34 / 64], [3.5, 3.5], color=INK, lw=0.8, solid_capstyle="butt")
    legend.text(151, 3.5, "10 pitches", fontsize=6.5, va="center")


def compose(
    arrays: dict[str, NDArray[Any]],
    readback: dict[str, Any],
    design: dict[str, Any],
    case_orders: dict[str, list[str]],
) -> tuple[Figure, list[Axes]]:
    """Retain the four native map artists at their previous physical size."""
    fig, old_axes = previous.compose(arrays, readback, design)
    tissue = [a for a in old_axes if a.get_label() in {"c1", "c2", "c3", "c4"}]
    for ax in list(fig.axes):
        if ax not in tissue:
            ax.remove()
    for item in list(fig.texts) + list(fig.artists):
        item.remove()
    fig.set_size_inches(WIDTH / 25.4, HEIGHT / 25.4)
    for i, ax in enumerate(tissue):
        ax.set_position(((5 + 44 * i) / WIDTH, 8 / HEIGHT, 34 / WIDTH, (34 * 68 / 64) / HEIGHT))
    text(fig, 2, 124.5, "a", fontsize=9, weight="bold", gid="panel_label")
    text(
        fig,
        8,
        124.5,
        "Identity recovery across all 48 controlled cases",
        fontsize=7.5,
        weight="bold",
    )
    text(fig, 8, 120.2, "192 endpoints/side")
    strips = []
    for key, mass, left in [("heatmap_075", "0.75", 29), ("heatmap_050", "0.5", 68)]:
        strips.append(
            dotstrip(
                fig,
                arrays[key],
                readback["heatmap_row_means"][mass],
                case_orders[mass],
                left=left,
                tag=key.replace("heatmap", "strip"),
                mass="0.75" if mass == "0.75" else "0.50",
                labels=(left == 29),
            )
        )
    text(fig, 63, 62.8, "Identity mass (%)", ha="center")
    legend = axes(fig, (29, 58.5, 73, 2.7), "case_legend")
    legend.set(xlim=(0, 73), ylim=(0, 2.7))
    legend.set_axis_off()
    for x, label, filled in [(1, "Crop", True), (21, "Notch", False)]:
        legend.scatter(
            x, 1.2, s=5, facecolors="#64748B" if filled else "none", edgecolors="#64748B", lw=0.4
        )
        legend.text(x + 2, 1.2, label, fontsize=6.5, va="center")
    legend.scatter(43, 1.2, s=14, marker="D", c=INK, ec="white", lw=0.35)
    legend.text(46, 1.2, "Mean", fontsize=6.5, va="center")
    stats = diagnostic(fig, arrays)
    rule(fig, 3, 175, 57.8)
    text(fig, 2, 54.8, "c", fontsize=9, weight="bold", gid="panel_label")
    text(fig, 8, 54.8, "Prespecified spatial comparison", fontsize=7.5, weight="bold")
    text(fig, 90, 54.8, "151674 · notch · mass 0.50 · high noise · fixed before fitting")
    for i, method in enumerate(previous.baseline.SELECTED):
        center = 22 + 44 * i
        color = [design["arms"]["P/P"], design["arms"]["P/S"], INK, INK][i]
        name = ["Graph P/P", "Graph P/S", "Expression OT", "PASTE2 native"][i]
        text(fig, center, 49.5, name, fontsize=7, weight="bold", ha="center", color=color)
        score = readback["spatial_scores"][method]["identity_mass"]
        text(fig, center, 46.4, f"{score:.1%} identity mass", ha="center")
    footer(fig, design)
    return fig, strips + stats + tissue


def artist_readback(
    fig: Figure,
    arrays: dict[str, NDArray[Any]],
    readback: dict[str, Any],
    case_orders: dict[str, list[str]],
) -> dict[str, Any]:
    """Verify each displayed x coordinate and saved mean without recomputing scores."""
    result: dict[str, Any] = {"status": "PASS", "case_points": 0, "means": 0, "native_maps": {}}
    byname = {a.get_label(): a for a in fig.axes}
    for mass, tag, key in [
        ("0.75", "strip_075", "heatmap_075"),
        ("0.5", "strip_050", "heatmap_050"),
    ]:
        ax = byname[tag]
        collections = {c.get_gid(): c for c in ax.collections if isinstance(c, PathCollection)}
        crop = np.array(["_crop_" in case for case in case_orders[mass]])
        for row in range(9):
            for name, mask in [("crop", crop), ("notch", ~crop)]:
                points = collections[f"cases:{tag}:{row}:{name}"].get_offsets()
                if not np.array_equal(points[:, 0], arrays[key][row, mask] * 100):
                    raise ValueError("A case score moved along the quantitative axis.")
                result["case_points"] += len(points)
            position = collections[f"mean:{tag}:{row}"].get_offsets()[0, 0]
            if position != readback["heatmap_row_means"][mass][row] * 100:
                raise ValueError("A mean marker differs from the archived mean.")
            result["means"] += 1
    for i, method in enumerate(previous.baseline.SELECTED):
        c = {v.get_gid(): v for v in byname[f"c{i+1}"].collections}
        mask = arrays["covered_" + method]
        if not (
            np.array_equal(c["cortical_context"].get_offsets(), arrays["parent_xy"])
            and np.array_equal(c["covered_receivers"].get_offsets(), arrays["target_xy"][mask])
            and np.array_equal(c["uncovered_receivers"].get_offsets(), arrays["target_xy"][~mask])
            and np.array_equal(
                c["covered_receivers"].get_array(), arrays["fraction_" + method][mask]
            )
        ):
            raise ValueError("A spatial artist differs from its frozen array.")
        result["native_maps"][method] = {"parent": 3632, "targets": 192, "covered": int(mask.sum())}
    if result["case_points"] != 432 or result["means"] != 18:
        raise ValueError("The complete case display is required.")
    return result


def main() -> None:
    """Write an independent candidate and a compact scientific/display audit."""
    run = new_artifact_directory(ROOT, "figures", "main_controlled_dotstrip")
    (run / "qa").mkdir()
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    original = BASELINE / "render_open_controlled_figure.py"
    if previous.digest(Path(previous.__file__)) != previous.digest(original):
        raise ValueError("Spatial baseline source changed after the last review.")
    binding = json.loads((SEALED / "source_binding.json").read_text(encoding="utf-8"))
    if previous.digest(ORDER) != binding["parent_sources"][ORDER.relative_to(ROOT).as_posix()]:
        raise ValueError("Frozen case ordering manifest changed.")
    prior = json.loads((BASELINE / "source_identity.json").read_text(encoding="utf-8"))
    sources = [
        SEALED / "displayed_arrays.npz",
        SEALED / "readback.json",
        ORDER,
        previous.baseline.DESIGN,
        original,
        Path(previous.__file__),
        Path(previous.baseline.__file__),
        BASELINE / "fig_03.pdf",
    ]
    identity = {p.relative_to(ROOT).as_posix(): previous.digest(p) for p in sources}
    with np.load(sources[0], allow_pickle=False) as archive:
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
        raise ValueError("Archived numeric arrays changed.")
    readback = json.loads(sources[1].read_text(encoding="utf-8"))
    order = json.loads(ORDER.read_text(encoding="utf-8"))["metadata"]["statistics"]["all_cases"]
    case_orders = {mass: order[mass]["case_order"] for mass in ["0.75", "0.5"]}
    for mass, key in [("0.75", "heatmap_075"), ("0.5", "heatmap_050")]:
        if not np.array_equal(np.asarray(order[mass]["values"]), arrays[key]):
            raise ValueError("Stored case labels do not bind to the score array.")
    design = json.loads(previous.baseline.DESIGN.read_text(encoding="utf-8"))
    previous.baseline.set_publication_style(previous.baseline.load_profile())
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
    fig, plots = compose(arrays, readback, design, case_orders)
    old_height = previous.HEIGHT
    try:
        previous.HEIGHT = HEIGHT
        bounds = previous.text_audit(fig)
    finally:
        previous.HEIGHT = old_height
    previous.write_json(run / "qa/text_bounds.json", bounds)
    previous.write_json(
        run / "qa/artist_readback.json", artist_readback(fig, arrays, readback, case_orders)
    )
    require_matplotlib_panel_alignment(
        fig,
        axes=plots,
        panel_ids=[ax.get_label() for ax in plots],
        row_groups=[
            {"id": "strips", "panels": ["strip_075", "strip_050"]},
            {"id": "native_maps", "panels": ["c1", "c2", "c3", "c4"]},
        ],
        column_groups=[{"id": "diagnostics", "panels": ["objective", "paired"]}],
        json_out=run / "qa/panel_alignment.json",
        strict=True,
    )
    fig.savefig(run / "figure_preview.png", dpi=300, facecolor="white")
    shutil.copyfile(Path(__file__), run / Path(__file__).name)
    previous.write_json(
        run / "source_identity.json",
        {
            "sources": identity,
            "arrays": array_ids,
            "case_orders": case_orders,
            "arrays_match_baseline": True,
            "new_fits": 0,
            "new_scores": 0,
            "new_mean_computations": 0,
            "sources_unchanged": all(previous.digest(ROOT / p) == h for p, h in identity.items()),
        },
    )
    caption = ""
    (run / "caption.md").write_text(caption, encoding="utf-8")
    previous.write_json(
        run / "display_changes.json",
        {
            "baseline": BASELINE.relative_to(ROOT).as_posix(),
            "size_mm": [WIDTH, HEIGHT],
            "layout": (
                "Upper left: two dot strips; upper right: stacked diagnoses; "
                "full-width native maps below"
            ),
            "display_only": (
                "All x scores unchanged; deterministic y offsets at most 0.30 method rows"
            ),
            "summary": "Archived means only; no score aggregation or experimental rerun",
            "retained": "432 scores, 18 means, 120 diagnoses, 24 pairs, all native spatial arrays",
            "legend": (
                "Continuous same-map correctness scale, open uncovered marker, "
                "layers and common scale bar"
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
