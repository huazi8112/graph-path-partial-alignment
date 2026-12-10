# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Add traceable labels to the accepted three-panel theoretical figure only."""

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


import difflib  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

from project_runtime import new_artifact_directory, prepare_runtime  # noqa: E402

ROOT = _FROZEN.output_root
prepare_runtime(ROOT)
SKILL = _FROZEN.package / "code/scripts/figure_qa"

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import render_light_theory_figure as light  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

base = light.baseline
WIDTH, HEIGHT = 178.0, 114.0
BASELINE = ROOT / "runs/figures/other/main_theory_trace_005"


def text(fig: Figure, x: float, y: float, value: str, **kwargs: Any) -> Text:
    """Place text at final physical coordinates in millimeters."""
    if any(symbol in value for symbol in "₁₂₃∈"):
        kwargs.setdefault("fontfamily", "DejaVu Sans")
    return fig.text(
        x / WIDTH,
        y / HEIGHT,
        value,
        fontsize=kwargs.pop("fontsize", 6.5),
        color=kwargs.pop("color", base.INK),
        va=kwargs.pop("va", "center"),
        **kwargs,
    )


def inline(
    fig: Figure,
    x: float,
    y: float,
    parts: list[tuple[str, float]],
    *,
    color: str = base.INK,
    center: bool = False,
) -> None:
    """Join ordinary labels and math whose rendered subscripts meet 6.5 pt."""
    if not isinstance(fig.canvas, FigureCanvasAgg):
        raise TypeError("Expected the local Agg canvas.")
    renderer = fig.canvas.get_renderer()
    items = [text(fig, x, y, value, fontsize=size, color=color) for value, size in parts]
    widths = [item.get_window_extent(renderer).width * 25.4 / fig.dpi for item in items]
    start = x - sum(widths) / 2 if center else x
    for item, width in zip(items, widths):
        item.set_position((start / WIDTH, y / HEIGHT))
        start += width


def distance_annotation(
    fig: Figure,
    x: float,
    y: float,
    prefix: str,
    distances: list[tuple[str, str]],
    *,
    color: str = base.INK,
    center: bool = False,
) -> None:
    """Typeset stored distance labels without shrinking subscripts below 6.5 pt.

    Coordinates are physical millimeters. Distance values are supplied display
    strings; no metric is evaluated. Each variable and subscript remains a
    separate editable PDF text run, with a 1.1 pt baseline offset for X/Y.
    """
    if not isinstance(fig.canvas, FigureCanvasAgg):
        raise TypeError("Expected the local Agg canvas.")
    renderer = fig.canvas.get_renderer()
    parts = [(prefix, 6.5, 0.0, "normal")]
    for index, (subscript, value) in enumerate(distances):
        if index:
            parts.append((" vs ", 6.5, 0.0, "normal"))
        parts.extend(
            [
                ("d", 7.0, 0.0, "italic"),
                (subscript, 6.5, -1.1, "italic"),
                (" = " + value, 6.5, 0.0, "normal"),
            ]
        )
    items = [
        text(
            fig,
            x,
            y + offset * 25.4 / 72,
            value,
            fontsize=size,
            color=color,
            fontstyle=style,
            va="baseline",
        )
        for value, size, offset, style in parts
        if value
    ]
    widths = [item.get_window_extent(renderer).width * 25.4 / fig.dpi for item in items]
    start = x - sum(widths) / 2 if center else x
    for item, width in zip(items, widths):
        item.set_x(start / WIDTH)
        start += width


def line(fig: Figure, xs: list[float], ys: list[float], **kwargs: Any) -> None:
    """Draw a display annotation in millimeters, independent of data geometry."""
    fig.add_artist(
        Line2D(
            np.asarray(xs) / WIDTH,
            np.asarray(ys) / HEIGHT,
            transform=fig.transFigure,
            color=kwargs.pop("color", base.GRAY),
            lw=kwargs.pop("lw", 0.55),
            **kwargs,
        )
    )


def arrow(fig: Figure, a: tuple[float, float], b: tuple[float, float], **kwargs: Any) -> None:
    """Draw a thin evidence-flow arrow; no new scientific edges are introduced."""
    fig.add_artist(
        FancyArrowPatch(
            np.asarray(a) / [WIDTH, HEIGHT],
            np.asarray(b) / [WIDTH, HEIGHT],
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=6.5,
            lw=kwargs.pop("lw", 0.7),
            color=kwargs.pop("color", "#64748B"),
            **kwargs,
        )
    )


def compose(
    graphs: dict[str, Any],
    arrays: dict[str, np.ndarray],
    curves: dict[str, np.ndarray],
    exact: dict[str, Any],
) -> Figure:
    """Preserve the clean a/b/c architecture and add the requested four links."""
    fig = light.compose(graphs, arrays, curves, exact)
    old_height = light.HEIGHT
    axes = {ax.get_label(): (ax, ax.get_position(original=True).bounds) for ax in fig.axes}
    fig.set_size_inches(WIDTH / 25.4, HEIGHT / 25.4)
    for name, (ax, bounds) in axes.items():
        x, y, w, h = bounds
        x, y, w, h = x * WIDTH, y * old_height, w * WIDTH, h * old_height
        if name == "source_graph":
            y, h = 78.5, 20.0
        elif name == "target_graph":
            y, h = 50.2, 20.0
        elif name in {"loss_R", "loss_Q"}:
            x, y, w, h = 101, y + 6, 19, 19
        elif name in {"match_R", "match_Q", "loss_colorbar", "objective_R", "objective_Q"}:
            y += 6
        ax.set_position((x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT))

    remove_exact = {
        "a",
        "b",
        "c",
        "Fixed inputs · Theorem 1",
        "Reference versus private optimum · Theorem 1",
        "Independent shortcut family · Theorem 3",
        "Source X · 7 vertices",
        "Target Y · 6 vertices",
        "S1–S2: 2 → 3.5",
        "D1–D2: 3 → 901/300",
        "Schematic node positions",
        "Pairwise loss K",
        "Objective F · log scale",
        "F = mean of the 9 block entries",
        "k = 3 · p = 1 · unit capacities · mass = 3",
        "(2 − 3.5)² = 2.25",
        "(3 − 901/300)² = δ²",
        "0/3 shared · Selected Q",
    }
    for item in list(fig.texts):
        value = item.get_text()
        x, y = item.get_position()
        y *= old_height
        if value in remove_exact:
            item.remove()
            continue
        if value in {"R", "Q", "Minimum"} and abs(y - 31) < 1e-5:
            y = 30
        elif value == "ℓ = min(6, 2a)":
            pass
        else:
            y += 6
        if value == "3/3 shared":
            y += 1.8
        item.set_position((x, y / HEIGHT))

    for item in list(fig.artists):
        if isinstance(item, Rectangle):
            _, y = item.get_xy()
            item.set_y((y * old_height + 6) / HEIGHT)
            item.set_height(item.get_height() * old_height / HEIGHT)
        elif isinstance(item, Line2D):
            ys = np.asarray(item.get_ydata()) * old_height
            if np.allclose(ys, 31):
                ys = np.full_like(ys, 30)
            elif np.allclose(ys, 35):
                ys = np.full_like(ys, 40)
            else:
                ys += 6
            item.set_ydata(ys / HEIGHT)
        elif isinstance(item, FancyArrowPatch):
            positions = getattr(item, "_posA_posB", None)
            if positions is None:
                raise ValueError("Baseline annotation arrow has no endpoint positions.")
            a, b = [np.asarray(v) * [WIDTH, old_height] for v in positions]
            if a[0] >= 45:
                a[1] += 6
                b[1] += 6
            item.set_positions(a / [WIDTH, HEIGHT], b / [WIDTH, HEIGHT])

    text(fig, 2, 111.0, "a", fontsize=9, weight="bold", gid="panel_label")
    text(
        fig,
        8,
        110.6,
        "Counterexample inputs\n(Thm. 1)",
        fontsize=7,
        weight="bold",
        linespacing=1.05,
    )
    text(fig, 8, 105.1, "Source-only hub shortcut")
    text(fig, 26, 100.3, "Source X · 7 vertices (schematic)", fontsize=6.5, ha="center")
    text(fig, 26, 71.9, "Target Y · 6 vertices (schematic)", fontsize=6.5, ha="center")
    source, target = axes["source_graph"][0], axes["target_graph"][0]
    for item in list(source.texts):
        if item.get_text() == "2":
            item.remove()
    for item in list(target.texts):
        if item.get_text() == "3.5":
            item.remove()
    distance_annotation(fig, 26, 74.8, "S1–h–S2: ", [("X", "2")], center=True, color=base.PURPLE)
    distance_annotation(fig, 6.5, 68.0, "", [("Y", "3.5")], color=base.BLUE)
    distance_annotation(
        fig,
        2,
        47.1,
        "Shared S1–S2: ",
        [("X", "2"), ("Y", "3.5")],
    )
    distance_annotation(
        fig,
        2,
        42.6,
        "Private D1–D2: ",
        [("X", "3"), ("Y", "901/300")],
    )
    arrow(fig, (41, 87.7), (47.5, 87.7))

    text(fig, 49, 110.5, "b", fontsize=9, weight="bold", gid="panel_label")
    text(
        fig,
        55,
        110.5,
        "Edge-pair distortion flips preferred support (Thm. 1)",
        fontsize=7,
        weight="bold",
    )
    text(fig, 174, 112.5, "k = 3 · p = 1 · unit capacities · mass = 3", ha="right")
    inline(
        fig,
        110.5,
        106.0,
        [("Pairwise edge loss ", 6.5), (r"$K_{ef}=(d_X-d_Y)^2$", 9.3)],
        center=True,
    )

    for name, prefix, color, y in (("R", "e", base.BLUE, 77.2), ("Q", "q", base.CORAL, 49.2)):
        match, matrix = axes["match_" + name][0], axes["loss_" + name][0]
        index_labels = [prefix + sub for sub in "₁₂₃"]
        active_rows = np.argwhere(arrays["coupling_" + name] > 0)
        for number, (row, _) in enumerate(active_rows):
            match.text(
                0.5,
                6 - row + 0.10,
                index_labels[number],
                va="bottom",
                ha="center",
                fontsize=6.5,
                fontstyle="italic",
                color=color,
                fontfamily="DejaVu Sans",
                weight="bold" if number < 2 else "normal",
                zorder=5,
            )
        for index, value in enumerate(index_labels):
            matrix.text(
                index,
                -0.70,
                value,
                ha="center",
                va="bottom",
                fontsize=6.5,
                fontstyle="italic",
                clip_on=False,
                color=color,
                fontfamily="DejaVu Sans",
            )
            matrix.text(
                -0.70,
                index,
                value,
                ha="right",
                va="center",
                fontsize=6.5,
                fontstyle="italic",
                clip_on=False,
                color=color,
                fontfamily="DejaVu Sans",
            )
        example = "(e₁, e₂): (2 − 3.5)² = 2.25" if name == "R" else "(q₁, q₂): (3 − 901/300)² = δ²"
        text(fig, 110.5, y + 24.1, example, ha="center", color=color)
        line(
            fig,
            [112.8, 112.8],
            [y + 22.7, y + 19.0],
            color=color,
            lw=0.45,
            gid="matrix_leader_" + name,
        )

    text(
        fig,
        154.8,
        104.2,
        "Objective F (log scale)\nmean of 9 edge-pair losses",
        ha="center",
        linespacing=1.10,
    )
    line(fig, [171, 173.6, 173.6, 171], [94.7, 94.7, 66.7, 66.7], lw=0.6)
    arrow(fig, (173.6, 69.5), (173.6, 66.7), lw=0.6, color=base.GRAY)
    text(fig, 154.8, 80.6, "~2×10⁵× lower F", ha="center", fontsize=6.5, weight="bold")
    text(fig, 154.8, 77.4, "yet 0/3 vs 3/3 shared", ha="center")
    text(
        fig,
        149,
        53.9,
        "0/3 shared · Unique global optimum (Thm. 1)",
        ha="center",
        color=base.CORAL,
        bbox={"boxstyle": "round,pad=0.25,rounding_size=0.55", "fc": "#FEE2E2", "ec": "none"},
    )

    text(fig, 2, 37, "c", fontsize=9, weight="bold", gid="panel_label")
    text(
        fig,
        8,
        37,
        "When does support switch? · Separate shortcut family (Thm. 3)",
        fontsize=7.5,
        weight="bold",
    )
    text(
        fig,
        8,
        32.7,
        "Independent of a–b: varying a changes ℓ = min(6, 2a), with an exact switch at z = 1.",
    )
    text(fig, 43.5, 22.4, "vary a ∈ [2, 7] → z", ha="center")
    phase = axes["phase_curve"][0]
    phase.xaxis.set_label_coords(116.5 / WIDTH, 3.7 / HEIGHT, transform=fig.transFigure)
    colorbar = axes["loss_colorbar"][0]
    colorbar.xaxis.set_label_coords(128 / WIDTH, 46.1 / HEIGHT, transform=fig.transFigure)
    return fig


def geometry(fig: Figure) -> dict[str, Any]:
    """Measure final text bounds without weakening the inherited spacing check."""
    old = light.HEIGHT
    try:
        light.HEIGHT = HEIGHT
        return light.text_geometry(fig)
    finally:
        light.HEIGHT = old


def stroke_clearance(fig: Figure, label: Text, stroke: Line2D) -> float:
    """Measure physical clearance from a text rectangle to a rendered polyline.

    Pixel-space geometry is converted to points and includes half the stroke
    width. Negative values mean that the stroke enters the text rectangle.
    """
    if not isinstance(fig.canvas, FigureCanvasAgg):
        raise TypeError("Expected the local Agg canvas.")
    box = label.get_window_extent(fig.canvas.get_renderer())
    path = stroke.get_path().transformed(stroke.get_transform())
    if path.intersects_bbox(box, filled=False):
        return -stroke.get_linewidth() / 2
    corners = np.array([[box.x0, box.y0], [box.x0, box.y1], [box.x1, box.y0], [box.x1, box.y1]])
    distances = []
    for a, b in zip(path.vertices[:-1], path.vertices[1:]):
        delta = b - a
        length = float(np.dot(delta, delta))
        for corner in corners:
            fraction = float(np.clip(np.dot(corner - a, delta) / length, 0, 1)) if length else 0.0
            distances.append(float(np.linalg.norm(corner - (a + fraction * delta))))
        for endpoint in (a, b):
            closest = np.clip(endpoint, [box.x0, box.y0], [box.x1, box.y1])
            distances.append(float(np.linalg.norm(endpoint - closest)))
    return min(distances) * 72 / fig.dpi - stroke.get_linewidth() / 2


def line_text_audit(fig: Figure) -> dict[str, Any]:
    """Check the new edge labels, callout leaders, and phase-label clearances."""
    fig.canvas.draw()
    axes = {a.get_label(): a for a in fig.axes}
    checks: list[dict[str, Any]] = []
    for name, prefix in (("match_R", "e"), ("match_Q", "q")):
        ax: Axes = axes[name]
        labels = [t for t in ax.texts if t.get_text() in {prefix + sub for sub in "₁₂₃"}]
        for label in labels:
            for number, stroke in enumerate(ax.lines):
                checks.append(
                    {
                        "role": name,
                        "label": label.get_text(),
                        "line": number,
                        "clearance_pt": stroke_clearance(fig, label, stroke),
                    }
                )
    phase = axes["phase_curve"]
    for label in phase.texts:
        if not label.get_text().strip():
            continue
        for number, stroke in enumerate(phase.lines[:3]):
            checks.append(
                {
                    "role": "phase",
                    "label": label.get_text(),
                    "line": number,
                    "clearance_pt": stroke_clearance(fig, label, stroke),
                }
            )
    labels = [
        t
        for t in fig.findobj(Text)
        if isinstance(t, Text) and t.get_visible() and t.get_text().strip()
    ]
    for artist in fig.artists:
        if not isinstance(artist, Line2D) or not str(artist.get_gid()).startswith("matrix_leader_"):
            continue
        for label in labels:
            checks.append(
                {
                    "role": artist.get_gid(),
                    "label": label.get_text(),
                    "clearance_pt": stroke_clearance(fig, label, artist),
                }
            )
    failed = [c for c in checks if c["clearance_pt"] <= 0]
    return {
        "status": "FAIL" if failed else "PASS",
        "checks": len(checks),
        "minimum_stroke_clearance_pt": min(c["clearance_pt"] for c in checks),
        "failed": failed,
        "scope": "New edge IDs, callout leaders, and phase annotations; not full PDF collision QA",
    }


def main() -> None:
    """Render only this figure into a new small local version directory."""
    run = new_artifact_directory(ROOT, "figures", "main_theory_trace")
    (run / "qa").mkdir()
    sources = [
        BASELINE / "fig_02.pdf",
        BASELINE / Path(__file__).name,
        BASELINE / "source_identity.json",
        BASELINE / "caption.md",
        Path(light.__file__),
        Path(base.__file__),
        base.NPZ,
        base.SVG,
        base.EXACT,
        base.GRAPHS,
        base.CONFIG,
    ]
    identities = {p.relative_to(ROOT).as_posix(): light.digest(p) for p in sources}
    prior = json.loads(
        (_frozen_input(BASELINE / "source_identity.json")).read_text(encoding="utf-8")
    )
    (run / "display_changes.diff").write_text(
        "".join(
            difflib.unified_diff(
                (_frozen_input(BASELINE / Path(__file__).name))
                .read_text(encoding="utf-8")
                .splitlines(True),
                _frozen_input(Path(__file__)).read_text(encoding="utf-8").splitlines(True),
                fromfile="baseline/render_traced_theory_figure.py",
                tofile="current/render_traced_theory_figure.py",
            )
        ),
        encoding="utf-8",
    )
    with np.load(_frozen_input(base.NPZ), allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    graphs = json.loads(_frozen_input(base.GRAPHS).read_text(encoding="utf-8"))["graphs"]
    exact = json.loads(_frozen_input(base.EXACT).read_text(encoding="utf-8"))
    curves, curve_paths = base.read_curve_paths()
    array_hashes = {k: hashlib.sha256(a.tobytes()).hexdigest() for k, a in arrays.items()}
    if array_hashes != prior["array_hashes"] or curve_paths != prior["curve_paths"]:
        raise ValueError("Archived arrays or curve paths differ from the review baseline.")
    base.set_publication_style(light.PROFILE)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
        }
    )
    fig = compose(graphs, arrays, curves, exact)
    names = [
        "source_graph",
        "target_graph",
        "match_R",
        "match_Q",
        "loss_R",
        "loss_Q",
        "objective_R",
        "objective_Q",
    ]
    axes = {a.get_label(): a for a in fig.axes}
    require_matplotlib_panel_alignment(
        fig,
        axes=[axes[n] for n in names],
        panel_ids=names,
        column_groups=[
            {"id": "graphs", "panels": names[:2]},
            {"id": "matching", "panels": names[2:4]},
            {"id": "blocks", "panels": names[4:6]},
            {"id": "F_tracks", "panels": names[6:]},
        ],
        row_groups=[],
        strict=True,
        json_out=run / "qa/panel_alignment.json",
    )
    g = geometry(fig)
    line_audit = line_text_audit(fig)
    light.write_json(run / "qa/text_geometry.json", g)
    light.write_json(run / "qa/line_text_clearance.json", line_audit)
    light.write_json(run / "qa/color_mapping.json", base.color_mapping_audit(fig, arrays))
    light.write_json(run / "qa/phase_fill.json", base.phase_fill_audit(fig, curves))
    fig.savefig(run / "fig_02_preview.png", dpi=300, facecolor="white")
    light.write_json(
        run / "source_identity.json",
        {
            "inputs": identities,
            "unchanged": all(light.digest(ROOT / p) == h for p, h in identities.items()),
            "array_hashes": array_hashes,
            "arrays_match_review_baseline": array_hashes == prior["array_hashes"],
            "curves_match_review_baseline": curve_paths == prior["curve_paths"],
            "curve_paths": curve_paths,
            "F_ratio_exact_from_stored_fractions": str(
                Fraction(exact["loss_R_exact"]) / Fraction(exact["loss_Q_exact"])
            ),
            "new_objective_evaluation": False,
            "new_solver": False,
        },
    )
    if g["status"] != "PASS" or line_audit["status"] != "PASS":
        print(
            json.dumps(
                {
                    "run": str(run),
                    "status": "needs_spacing",
                    "intersections": g["text_intersections"],
                    "outside": g["outside_page"],
                }
            )
        )
        plt.close(fig)
        return
    fig.savefig(run / "fig_02.pdf", dpi=450, facecolor="white")
    fig.savefig(run / "fig_02.svg", dpi=450, facecolor="white")
    (run / "caption.md").write_text(
        "",
        encoding="utf-8",
    )
    shutil.copyfile(Path(__file__), run / Path(__file__).name)
    for name, command in {
        "pdf_text": ["audit_pdf_text.py", str(run / "fig_02.pdf"), "--min-pt", "6.5", "--json"],
        "collisions": [
            "audit_figure_collisions.py",
            str(run / "fig_02.pdf"),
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
