"""Declutter controlled-result grids using frozen scores and native tissue maps."""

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


import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, TypedDict  # noqa: E402

from project_runtime import new_artifact_directory, prepare_runtime  # noqa: E402

ROOT = _FROZEN.output_root
prepare_runtime(ROOT)
SKILL = _FROZEN.package / "code/scripts/figure_qa"

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

import render_unified_controlled_figure as baseline  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

SEALED = ROOT / "runs/figures/other/main_controlled_unified_006"
WIDTH, HEIGHT = 178.0, 140.0
INK, GRAY = "#111827", "#CBD5E1"
ROW_POSITIONS = np.array([0, 1, 2, 3, 4, 5, 6.7, 7.7, 8.7])


class TextBounds(TypedDict):
    """One rendered text label and its physical bounding rectangle."""

    text: str
    bbox_mm: list[float]


def digest(path: Path) -> str:
    """Return the SHA256 of a local artifact without changing it."""
    return hashlib.sha256(_frozen_input(path).read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Write a local audit record in UTF-8."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def text(fig: Figure, x: float, y: float, label: str, **kwargs: Any) -> Text:
    """Place an annotation at physical millimeter coordinates."""
    return fig.text(
        x / WIDTH,
        y / HEIGHT,
        label,
        fontsize=kwargs.pop("fontsize", 6.5),
        va=kwargs.pop("va", "center"),
        color=kwargs.pop("color", INK),
        **kwargs,
    )


def axes(fig: Figure, box: tuple[float, float, float, float], name: str) -> Axes:
    """Create an axes from a physical plot-area rectangle, in millimeters."""
    x, y, w, h = box
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT), label=name)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=6.5, length=1.5, width=0.4, pad=1.2)
    return ax


def rule(fig: Figure, x0: float, x1: float, y: float) -> None:
    """Add a light open-layout separator without enclosing panels."""
    fig.add_artist(
        Line2D(
            [x0 / WIDTH, x1 / WIDTH],
            [y / HEIGHT, y / HEIGHT],
            transform=fig.transFigure,
            color=GRAY,
            lw=0.5,
        )
    )


def heatmap(
    fig: Figure,
    values: NDArray[Any],
    means: list[float],
    design: dict[str, Any],
    *,
    left: float,
    name: str,
    mass: str,
    row_labels: bool,
) -> tuple[Axes, Axes]:
    """Show all 216 unaggregated scores plus their already archived row means.

    Rows retain the nine-method order, columns the 24-case order. Small white
    gutters distinguish donors and method families; color remains linear 0–1.
    No statistic is recomputed and no cell receives a rounded numeric label.
    """
    width, bottom, height = 53.0, 102.0, 24.0
    cmap = LinearSegmentedColormap.from_list("identity_mass", design["positive_cmap"])
    ax = axes(fig, (left, bottom, width, height), name)
    for rows, yedges in [(slice(0, 6), np.arange(7) - 0.5), (slice(6, 9), np.arange(4) + 6.2)]:
        for offset, cols in [(0.0, slice(0, 12)), (12.5, slice(12, 24))]:
            ax.pcolormesh(
                np.arange(13) - 0.5 + offset,
                yedges,
                values[rows, cols],
                vmin=0,
                vmax=1,
                cmap=cmap,
                shading="flat",
                edgecolors="white",
                linewidth=0.18,
                rasterized=True,
            )
            ax.add_patch(
                Rectangle(
                    (offset - 0.5, float(yedges[0])),
                    12,
                    float(yedges[-1] - yedges[0]),
                    fc="none",
                    ec=GRAY,
                    lw=0.45,
                    clip_on=False,
                )
            )
    ax.set(xlim=(-0.5, 24), ylim=(9.2, -0.5))
    ax.set_axis_off()
    for center, label in zip(
        [1, 4, 7, 10, 13.5, 16.5, 19.5, 22.5], ["C/L", "C/H", "N/L", "N/H"] * 2
    ):
        ax.text(center, 9.8, label, fontsize=6.5, ha="center", va="top", clip_on=False)
    for x0, x1, donor in [(-0.5, 11.5, "151674 · Br8100"), (12, 24, "151670 · Br5595")]:
        physical_left = left + (x0 + 0.5) / 24.5 * width
        physical_right = left + (x1 + 0.5) / 24.5 * width
        rule(fig, physical_left, physical_right, 127.4)
        text(fig, (physical_left + physical_right) / 2, 129.3, donor, ha="center")
    text(
        fig,
        left + width / 2,
        133.0,
        "Transported mass " + mass,
        fontsize=7,
        weight="bold",
        ha="center",
    )
    if row_labels:
        for row, label in zip(ROW_POSITIONS, baseline.LABELS):
            ax.text(-1.6, row, label, fontsize=6.5, va="center", ha="right", clip_on=False)
        for row, arm in enumerate(["P/P", "S/P", "P/S", "S/S"]):
            ax.scatter(-7.4, row, s=5, c=design["arms"][arm], lw=0, clip_on=False)
        for lo, hi, label in [(-0.5, 5.5, "Geometry"), (6.2, 9.2, "Features")]:
            ax.plot(
                [-12.8, -13.15, -13.15, -12.8],
                [lo, lo, hi, hi],
                color="#94A3B8",
                lw=0.5,
                clip_on=False,
            )
            ax.text(
                -14.05,
                (lo + hi) / 2,
                label,
                fontsize=6.5,
                rotation=90,
                rotation_mode="anchor",
                ha="center",
                va="center",
                clip_on=False,
            )
    mean_ax = axes(fig, (left + width + 1.7, bottom, 5.0, height), name + "_means")
    mean_ax.set(xlim=(0, 1), ylim=(9.2, -0.5))
    mean_ax.set_axis_off()
    for y, value in zip(ROW_POSITIONS, means):
        mean_ax.plot([0, 1], [y, y], lw=0.4, color="#E2E8F0")
        mean_ax.plot(
            [0, value], [y, y], lw=1.1, color=design["palette"]["reference"], solid_capstyle="butt"
        )
        mean_ax.text(
            2.35, y, f"{value*100:.1f}", fontsize=6.5, ha="right", va="center", clip_on=False
        )
    text(fig, left + width + 8.0, 129.3, "Mean (%)", ha="center")
    return ax, mean_ax


def diagnostics(fig: Figure, arrays: dict[str, NDArray[Any]], design: dict[str, Any]) -> list[Axes]:
    """Display the unchanged objective classifications and paired direction counts."""
    palette = design["palette"]
    text(fig, 2, 88.5, "b", fontsize=9, weight="bold", gid="panel_label")
    text(fig, 8, 88.5, "Objective diagnostics · 24 geometries × 5 arms", fontsize=7, weight="bold")
    text(fig, 112, 88.5, "P/S − P/P · 24 paired cases", fontsize=7, weight="bold")
    for y, color, label in [
        (84.5, palette["mismatch"], "Hard competitor beats reference (28)"),
        (81.3, palette["reference"], "Reference beats returned plan (92)"),
    ]:
        fig.add_artist(
            Rectangle(
                (8 / WIDTH, (y - 0.4) / HEIGHT),
                0.9 / WIDTH,
                0.8 / HEIGHT,
                transform=fig.transFigure,
                fc=color,
                ec="none",
            )
        )
        text(fig, 10, y, label)
    obj = axes(fig, (16, 64.3, 65, 14.2), "objective")
    obj.set(
        xlim=(0, 24),
        ylim=(4.5, -0.5),
        xticks=[0, 6, 12, 18, 24],
        yticks=np.arange(5),
        yticklabels=["P/P", "S/P", "P/S", "S/S", "E/E"],
    )
    for i, (red, blue) in enumerate(arrays["mechanism_by_method"]):
        obj.barh(i, red, height=0.28, color=palette["mismatch"])
        obj.barh(i, blue, left=red, height=0.28, color=palette["reference"])
        obj.text(24.6, i, f"{red}/{blue}", fontsize=6.5, va="center", clip_on=False)
    paired = axes(fig, (121, 64.3, 47, 14.2), "paired")
    paired.set(
        xlim=(0, 24),
        ylim=(2.5, -0.5),
        xticks=[0, 6, 12, 18, 24],
        yticks=np.arange(3),
        yticklabels=["Higher", "Tied", "Lower"],
    )
    text(fig, 112, 83.0, "Identity mass · same paired cases")
    for i, (value, color) in enumerate(
        zip(arrays["paired_counts"], [palette["reference"], "#DDE4E9", palette["mismatch"]])
    ):
        paired.barh(i, value, height=0.26, color=color)
        paired.text(float(value) + 0.6, i, str(value), fontsize=6.5, va="center")
    for ax in [obj, paired]:
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_color(GRAY)
        ax.spines["bottom"].set_linewidth(0.45)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.grid(axis="x", color=GRAY, lw=0.3, ls=(0, (2, 3)))
        ax.set_xlabel("Cases", fontsize=6.5, labelpad=1.0)
    return [obj, paired]


def compose(
    arrays: dict[str, NDArray[Any]], readback: dict[str, Any], design: dict[str, Any]
) -> tuple[Figure, list[Axes]]:
    """Reuse native tissue artists and replace only their surrounding layout."""
    fig, old_axes = baseline._compose(arrays, readback, design)
    tissue = old_axes[4:]
    legend = next(ax for ax in fig.axes if ax.get_label() == "shared_legend")
    for ax in list(fig.axes):
        if ax not in tissue and ax is not legend:
            ax.remove()
    for item in list(fig.texts) + list(fig.artists):
        item.remove()
    fig.set_size_inches(WIDTH / 25.4, HEIGHT / 25.4)
    for i, ax in enumerate(tissue):
        for item in list(ax.texts):
            if item.get_gid() == "panel_label":
                item.remove()
        ax.set_position(((5 + 44 * i) / WIDTH, 8 / HEIGHT, 34 / WIDTH, (34 * 68 / 64) / HEIGHT))
    legend.set_position((7 / WIDTH, 2 / HEIGHT, 164 / WIDTH, 3.6 / HEIGHT))
    text(fig, 2, 137, "a", fontsize=9, weight="bold", gid="panel_label")
    text(
        fig, 8, 137, "Identity recovery across all 48 controlled cases", fontsize=7.5, weight="bold"
    )
    text(fig, 175, 137, "192 endpoints/side", ha="right")
    plots: list[Axes] = []
    for key, mean_key, left, mass in [
        ("heatmap_075", "0.75", 33.0, "0.75"),
        ("heatmap_050", "0.5", 109.0, "0.50"),
    ]:
        plots.extend(
            heatmap(
                fig,
                arrays[key],
                readback["heatmap_row_means"][mean_key],
                design,
                left=left,
                name=key,
                mass=mass,
                row_labels=(left == 33.0),
            )
        )
    text(fig, 5, 95.8, "C/N: crop/notch · L/H: noise 0.1/2.0 · 3 technical draws/condition")
    cmap = LinearSegmentedColormap.from_list("identity_mass", design["positive_cmap"])
    cax = axes(fig, (144, 95.5, 29, 1.35), "recovery_colorbar")
    cb = fig.colorbar(
        mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
        cax=cax,
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    cb.set_ticklabels(["0", "50", "100"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.5, length=1, width=0.4, pad=0.8)
    text(fig, 141.5, 96.0, "Identity mass (%)", ha="right")
    rule(fig, 3, 175, 91.8)
    plots.extend(diagnostics(fig, arrays, design))
    rule(fig, 3, 175, 57.8)
    text(fig, 2, 54.8, "c", fontsize=9, weight="bold", gid="panel_label")
    text(fig, 8, 54.8, "Prespecified spatial comparison", fontsize=7.5, weight="bold")
    text(fig, 90, 54.8, "151674 · notch · mass 0.50 · high noise · fixed before fitting")
    for i, method in enumerate(baseline.SELECTED):
        center = 22 + 44 * i
        name = ["Graph P/P", "Graph P/S", "Expression OT", "PASTE2 native"][i]
        color = [design["arms"]["P/P"], design["arms"]["P/S"], INK, INK][i]
        text(fig, center, 49.5, name, fontsize=7, weight="bold", ha="center", color=color)
        value = readback["spatial_scores"][method]["identity_mass"]
        text(fig, center, 46.4, f"{value:.1%} identity mass", ha="center")
    plots.extend(tissue)
    return fig, plots


def text_audit(fig: Figure) -> dict[str, Any]:
    """Measure visible text rectangles at final physical size."""
    fig.canvas.draw()
    if not isinstance(fig.canvas, FigureCanvasAgg):
        raise TypeError("Expected the local Agg backend for bounds inspection.")
    renderer = fig.canvas.get_renderer()
    rows: list[TextBounds] = []
    for item in fig.findobj(Text):
        if not isinstance(item, Text) or not item.get_visible() or not item.get_text().strip():
            continue
        if item.axes is not None and not item.axes.axison and item not in item.axes.texts:
            continue
        box = item.get_window_extent(renderer)
        if box.width and box.height:
            rows.append(
                {
                    "text": item.get_text(),
                    "bbox_mm": [
                        float(v * 25.4 / fig.dpi) for v in (box.x0, box.y0, box.x1, box.y1)
                    ],
                }
            )
    outside = [
        r
        for r in rows
        if r["bbox_mm"][0] < 0
        or r["bbox_mm"][1] < 0
        or r["bbox_mm"][2] > WIDTH
        or r["bbox_mm"][3] > HEIGHT
    ]
    clashes = []
    for i, first in enumerate(rows):
        for second in rows[i + 1 :]:
            a, b = first["bbox_mm"], second["bbox_mm"]
            dx, dy = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
            if dx > 0.03 and dy > 0.03:
                clashes.append({"first": first["text"], "second": second["text"], "mm": [dx, dy]})
    return {
        "status": "FAIL" if outside or clashes else "PASS",
        "text_count": len(rows),
        "outside": outside,
        "overlaps": clashes,
        "text_bounds": rows,
    }


def main() -> None:
    """Export a small independent review version, without copying research data."""
    run = new_artifact_directory(ROOT, "figures", "main_controlled_open")
    (run / "qa").mkdir()
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    source = Path(baseline.__file__)
    with zipfile.ZipFile(_frozen_input(SEALED / "artwork/code_and_style_snapshot.zip")) as archive:
        original = archive.read(source.relative_to(ROOT).as_posix())
    if hashlib.sha256(original).hexdigest() != digest(source):
        raise ValueError("The native-map renderer differs from the preserved baseline.")
    sources = [
        SEALED / "displayed_arrays.npz",
        SEALED / "readback.json",
        SEALED / "source_binding.json",
        SEALED / "qa/array_preservation.json",
        SEALED / "artwork/fig_03.pdf",
        baseline.DESIGN,
        source,
    ]
    identities = {p.relative_to(ROOT).as_posix(): digest(p) for p in sources}
    with np.load(_frozen_input(sources[0]), allow_pickle=False) as sealed:
        arrays = {k: sealed[k] for k in sealed.files}
    prior = json.loads(
        (_frozen_input(SEALED / "qa/array_preservation.json")).read_text(encoding="utf-8")
    )
    array_ids = {
        k: {
            "dtype": str(v.dtype),
            "shape": list(v.shape),
            "sha256_bytes": hashlib.sha256(v.tobytes()).hexdigest(),
        }
        for k, v in arrays.items()
    }
    if array_ids != prior["arrays"]:
        raise ValueError("One or more of the 23 frozen display arrays changed.")
    readback = json.loads((_frozen_input(SEALED / "readback.json")).read_text(encoding="utf-8"))
    design = json.loads(_frozen_input(baseline.DESIGN).read_text(encoding="utf-8"))
    baseline.set_publication_style(baseline.load_profile())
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
    fig, plots = compose(arrays, readback, design)
    write_json(run / "qa/text_bounds.json", text_audit(fig))
    require_matplotlib_panel_alignment(
        fig,
        axes=plots,
        panel_ids=[p.get_label() for p in plots],
        row_groups=[
            {"id": "mass_grids", "panels": ["heatmap_075", "heatmap_050"]},
            {"id": "means", "panels": ["heatmap_075_means", "heatmap_050_means"]},
            {"id": "native_maps", "panels": ["c1", "c2", "c3", "c4"]},
            {"id": "diagnostics", "panels": ["objective", "paired"]},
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
            "sources": identities,
            "arrays": array_ids,
            "arrays_match_baseline": True,
            "new_fits": 0,
            "new_scores": 0,
            "new_mean_computations": 0,
            "sources_unchanged": all(digest(ROOT / p) == h for p, h in identities.items()),
        },
    )
    caption = (
        baseline.CAPTION.replace(
            "Geometry-row cells display rounded percentages; every heatmap uses "
            "the same linear 0–100% scale.",
            "Each cell retains one saved score; numeric cell labels are omitted "
            "to reduce visual clutter. "
            "The two mass conditions share row labels and the same linear 0–100% color scale.",
        )
        .replace("b, Top,", "b, Left,")
        .replace("Bottom, the same 24", "Right, the same 24")
    )
    (run / "caption.md").write_text(caption + "\n", encoding="utf-8")
    write_json(
        run / "display_changes.json",
        {
            "baseline": SEALED.relative_to(ROOT).as_posix(),
            "size_mm": [WIDTH, HEIGHT],
            "changes": [
                "Two full 9x24 grids side by side with shared method labels",
                "No 288 rounded cell numbers; 18 saved row means remain explicit",
                "Donor and Geometry/Features gaps, thin outlines, one common linear colorbar",
                "Open layout; no nested frames, badges or large process arrows",
                "Same native tissue layers, foreground data, notch, "
                "equal map scale and one scale bar",
            ],
            "scientific_question": (
                "How do identity recovery and objective diagnostics behave "
                "under controlled missingness and count noise?"
            ),
            "evidence_chain": [
                "a: all controlled results",
                "b: objective/paired diagnostics",
                "c: prespecified spatial instance",
            ],
            "data_reuse": (
                "Existing sealed arrays/means only; archived six-method maps "
                "retain the two unshown methods"
            ),
            "method_scope": (
                "No claim of global solver convergence or "
                "independent natural anatomical validation"
            ),
        },
    )
    qa = json.loads((_frozen_input(run / "qa/text_bounds.json")).read_text(encoding="utf-8"))
    if qa["status"] != "PASS":
        print(
            json.dumps(
                {
                    "run": str(run),
                    "status": "needs_spacing",
                    "outside": qa["outside"],
                    "overlaps": qa["overlaps"],
                }
            )
        )
        plt.close(fig)
        return
    fig.savefig(run / "fig_03.pdf", dpi=450, facecolor="white")
    fig.savefig(run / "fig_03.svg", dpi=450, facecolor="white")
    for name, command in {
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
            [sys.executable, str(SKILL / command[0]), *command[1:]],
            log_path=run / "qa" / (name + ".log"),
            timeout=60,
        )
    plt.close(fig)
    print(json.dumps({"run": str(run), "status": "exported"}))


if __name__ == "__main__":
    main()
