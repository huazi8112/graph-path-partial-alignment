"""Apply three restrained display refinements to the fixed open Fig. 2 baseline.

Read archived evidence only. This renderer never evaluates an objective or adds
the discarded landscape, compatibility, or mixture-bound panels.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

from figure_execution import run_required_check
from project_runtime import new_artifact_directory, prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
SKILL = ROOT / "code/scripts/figure_qa"
sys.path.insert(0, str(SKILL))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

import render_open_theory_figure as baseline  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

WIDTH, HEIGHT = 178.0, 108.0
BASELINE_RUN = ROOT / "runs/figures/other/main_theory_open_005"
BASELINE_SCRIPT = ROOT / "code/scripts/render_open_theory_figure.py"
PROFILE = replace(baseline.PROFILE, name="main_theory_light", max_height_mm=HEIGHT)


def digest(path: Path) -> str:
    """Return the source file identity without changing its contents."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Save a compact local provenance or display audit."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def text(fig: Figure, x: float, y: float, value: str, **kwargs: Any) -> Text:
    """Place editable text in millimeters on the final canvas."""
    return fig.text(
        x / WIDTH,
        y / HEIGHT,
        value,
        fontsize=kwargs.pop("fontsize", 6.5),
        color=kwargs.pop("color", baseline.INK),
        va="center",
        **kwargs,
    )


def objective_track(fig: Figure, name: str, y: float, value: float) -> Axes:
    """Place a short horizontal value mark on a shared true logarithmic track.

    Marker length is fixed in points; only its position encodes the archived F.
    No bar area, arbitrary positive-origin length, or new normalization is used.
    """
    if not np.isfinite(value) or value <= 0:
        raise ValueError("A logarithmic objective display requires a positive finite value.")
    color = baseline.BLUE if name == "R" else baseline.CORAL
    ax = fig.add_axes((140 / WIDTH, (y + 11.8) / HEIGHT, 30 / WIDTH, 1.8 / HEIGHT))
    ax.set_label("objective_" + name)
    ax.set_xscale("log")
    ax.set(xlim=(1e-6, 10), ylim=(-1, 1), facecolor="none")
    ax.plot([1e-6, 10], [0, 0], c="#CBD5E1", lw=0.6, zorder=1)
    ax.plot(
        [value],
        [0],
        marker="_",
        markersize=7,
        markeredgewidth=2.8,
        color=color,
        linestyle="none",
        zorder=3,
    )
    ax.yaxis.set_visible(False)
    ax.spines[:].set_visible(False)
    ax.xaxis.set_major_locator(FixedLocator([1e-6, 1e-3, 1, 10]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(
        axis="x",
        labelsize=6.5,
        length=1.5,
        width=0.4,
        pad=1.6,
        labelbottom=name == "Q",
        color="#94A3B8",
    )
    ax.set_xticklabels(["1e−6", "1e−3", "1", "10"])
    displayed = "1.534" if name == "R" else "7.407e-6"
    text(
        fig,
        154.8,
        y + 17.5,
        f"F({name}) = {displayed}",
        ha="center",
        color=color,
        fontsize=7.5,
        weight="bold",
    )
    badge = "3/3 shared" if name == "R" else "0/3 shared · Selected Q"
    text(
        fig,
        154.8,
        y + (6.0 if name == "R" else 4.7),
        badge,
        ha="center",
        color=color,
        fontsize=6.5,
        bbox={
            "boxstyle": "round,pad=0.25,rounding_size=0.55",
            "fc": "#E0F2FE" if name == "R" else "#FEE2E2",
            "ec": "none",
        },
    )
    return ax


def compose(
    graphs: dict[str, Any],
    arrays: dict[str, np.ndarray],
    curves: dict[str, np.ndarray],
    exact: dict[str, Any],
) -> Figure:
    """Keep the baseline architecture and change only the authorized three areas."""
    fig = baseline.compose(graphs, arrays, curves)
    old_height = baseline.HEIGHT
    old_axes = {ax.get_label(): (ax, ax.get_position(original=True).bounds) for ax in fig.axes}
    fig.set_size_inches(WIDTH / 25.4, HEIGHT / 25.4)

    # Maintain all original graph/matrix dimensions; remove vertical whitespace.
    for name, (ax, bounds) in old_axes.items():
        x, y, width, height = bounds
        x, y, width, height = x * WIDTH, y * old_height, width * WIDTH, height * old_height
        if name == "source_graph":
            y -= 7
        elif name in {"target_graph", "match_R", "match_Q", "loss_R", "loss_Q", "loss_colorbar"}:
            y -= 6
        elif name == "shortcut_motif":
            y, height = 7.0, 16.5
        elif name == "phase_curve":
            y, height = 9.8, 18.0
        ax.set_position((x / WIDTH, y / HEIGHT, width / WIDTH, height / HEIGHT))

    for item in list(fig.texts):
        value = item.get_text()
        if (
            value.startswith("F(")
            or value.endswith("shared identities")
            or value == "Selected: unique Q"
        ):
            item.remove()
            continue
        x, y = item.get_position()
        y *= old_height
        if (
            value in {"R", "Q", "Minimum", "c", "Independent shortcut family · Theorem 3"}
            and abs(y - 37) < 1e-5
        ):
            y = 31
        elif value == "ℓ = min(6, 2a)":
            y = 3.7
        elif y >= 107:
            y -= 7
        else:
            y -= 6
        if value == "Objective / shared mass":
            item.set_text("Objective F · log scale")
            x = 154.8 / WIDTH
        elif value == "F = mean of the 9 block entries":
            x = 154.8 / WIDTH
        item.set_position((x, y / HEIGHT))

    for artist in list(fig.artists):
        if isinstance(artist, Rectangle):
            x, y = artist.get_xy()
            artist.set_y((y * old_height - 6) / HEIGHT)
            artist.set_height(artist.get_height() * old_height / HEIGHT)
        elif isinstance(artist, Line2D):
            xs, ys = np.asarray(artist.get_xdata()), np.asarray(artist.get_ydata()) * old_height
            if np.max(xs) > 0.95 and len(xs) == 4:
                artist.remove()  # The replaced right-hand readout comparison bracket.
                continue
            artist.set_ydata((ys - 6) / HEIGHT)
        elif isinstance(artist, FancyArrowPatch):
            positions = getattr(artist, "_posA_posB", None)
            if positions is None:
                raise ValueError("The baseline display arrow has no endpoint positions.")
            start, end = positions
            a = np.asarray(start) * [WIDTH, old_height]
            b = np.asarray(end) * [WIDTH, old_height]
            if a[0] > 169:
                artist.remove()
                continue
            shift = 4 if a[0] < 45 else 6
            a[1] -= shift
            b[1] -= shift
            artist.set_positions(a / [WIDTH, HEIGHT], b / [WIDTH, HEIGHT])

    source = old_axes["source_graph"][0]
    target = old_axes["target_graph"][0]
    point_s1 = np.array([np.cos(np.deg2rad(150)), np.sin(np.deg2rad(150))])
    point_s2 = np.array([0.0, 1.0])
    source.plot(
        [point_s1[0], 0, point_s2[0]],
        [point_s1[1], 0, point_s2[1]],
        c=baseline.PURPLE,
        alpha=0.20,
        lw=5.2,
        solid_capstyle="round",
        zorder=1.5,
    )
    source.annotate(
        "2",
        xy=(-0.59, 0.34),
        xytext=(-1.32, 0.02),
        color=baseline.PURPLE,
        fontsize=6.5,
        ha="center",
        va="center",
        zorder=5,
        arrowprops={"arrowstyle": "-", "color": baseline.PURPLE, "lw": 0.45},
    )
    target.plot(
        [point_s1[0], point_s2[0]],
        [point_s1[1], point_s2[1]],
        c=baseline.BLUE,
        alpha=0.20,
        lw=5.2,
        solid_capstyle="round",
        zorder=1.5,
    )
    objective_track(fig, "R", 71.2, float(Fraction(exact["loss_R_exact"])))
    objective_track(fig, "Q", 43.2, float(Fraction(exact["loss_Q_exact"])))

    colorbar = old_axes["loss_colorbar"][0]
    colorbar.set_xlabel("Pairwise loss K (log); gray = 0", fontsize=6.5, color=baseline.INK)
    colorbar.xaxis.set_label_coords(128 / WIDTH, 40.1 / HEIGHT, transform=fig.transFigure)
    colorbar.xaxis.label.set_horizontalalignment("left")
    colorbar.xaxis.label.set_verticalalignment("center")
    phase = old_axes["phase_curve"][0]
    phase.xaxis.set_label_coords(116.5 / WIDTH, 3.7 / HEIGHT, transform=fig.transFigure)
    for item in phase.texts:
        if item.get_text().startswith("R-optimal"):
            item.set_position((0.79, 0.10))
    return fig


def text_geometry(fig: Figure) -> dict[str, Any]:
    """Check final physical text bounds and text-to-text intersections."""
    fig.canvas.draw()
    if not isinstance(fig.canvas, FigureCanvasAgg):
        raise TypeError("Expected the local Agg rendering canvas.")
    renderer = fig.canvas.get_renderer()
    rows: list[dict[str, Any]] = []
    scale = 25.4 / fig.dpi
    for item in fig.findobj(Text):
        if not isinstance(item, Text) or not item.get_visible() or not item.get_text().strip():
            continue
        box = item.get_window_extent(renderer)
        if box.width and box.height:
            rows.append(
                {
                    "text": item.get_text(),
                    "bbox_mm": [float(v * scale) for v in (box.x0, box.y0, box.x1, box.y1)],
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
    intersections = []
    for index, a in enumerate(rows):
        for b in rows[index + 1 :]:
            aa, bb = a["bbox_mm"], b["bbox_mm"]
            dx, dy = min(aa[2], bb[2]) - max(aa[0], bb[0]), min(aa[3], bb[3]) - max(aa[1], bb[1])
            if dx > 0.03 and dy > 0.03:
                intersections.append(
                    {"first": a["text"], "second": b["text"], "intersection_mm": [dx, dy]}
                )
    return {
        "status": "FAIL" if outside or intersections else "PASS",
        "text_count": len(rows),
        "outside_page": outside,
        "text_intersections": intersections,
        "text_bounds": rows,
    }


def main() -> None:
    """Render an isolated review candidate while leaving every baseline unchanged."""
    run = new_artifact_directory(ROOT, "figures", "main_theory_light")
    qa = run / "qa"
    qa.mkdir()
    sources = [
        BASELINE_SCRIPT,
        BASELINE_RUN / "fig_02/fig_02.pdf",
        baseline.NPZ,
        baseline.SVG,
        baseline.EXACT,
        baseline.GRAPHS,
        baseline.CONFIG,
    ]
    before = {p.relative_to(ROOT).as_posix(): digest(p) for p in sources}
    with np.load(baseline.NPZ, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    graphs = json.loads(baseline.GRAPHS.read_text(encoding="utf-8"))["graphs"]
    exact = json.loads(baseline.EXACT.read_text(encoding="utf-8"))
    curves, paths = baseline.read_curve_paths()
    baseline.set_publication_style(PROFILE)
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
    named = {ax.get_label(): ax for ax in fig.axes}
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
    require_matplotlib_panel_alignment(
        fig,
        axes=[named[n] for n in names],
        panel_ids=names,
        column_groups=[
            {"id": "graphs", "panels": names[:2]},
            {"id": "matching", "panels": names[2:4]},
            {"id": "blocks", "panels": names[4:6]},
            {"id": "objectives", "panels": names[6:]},
        ],
        row_groups=[],
        strict=True,
        json_out=qa / "panel_alignment.json",
    )
    geometry = text_geometry(fig)
    write_json(qa / "text_geometry.json", geometry)
    write_json(qa / "color_mapping.json", baseline.color_mapping_audit(fig, arrays))
    write_json(qa / "phase_fill.json", baseline.phase_fill_audit(fig, curves))
    fig.savefig(run / "fig_02_preview.png", dpi=300, facecolor="white")
    write_json(
        run / "display_changes.json",
        {
            "baseline": BASELINE_RUN.relative_to(ROOT).as_posix(),
            "canvas_mm": [WIDTH, HEIGHT],
            "changes": [
                "Two alpha-0.20 path underlays and source total-length label 2",
                "True-log F tracks and shared-identity capsules, replacing only right readouts",
                "Vertical whitespace reduction; graph, matching, block and curve values unchanged",
            ],
            "objective_marker_encoding": (
                "Fixed-length horizontal mark; true log position encodes exact F"
            ),
            "objective_shared_xlim": [1e-6, 10],
            "discarded_panels_included": False,
        },
    )
    if geometry["status"] != "PASS":
        print(
            json.dumps(
                {
                    "run": str(run),
                    "status": "needs_spacing",
                    "issues": geometry["text_intersections"],
                }
            )
        )
        plt.close(fig)
        return
    fig.savefig(run / "fig_02.pdf", dpi=450, facecolor="white")
    fig.savefig(run / "fig_02.svg", dpi=450, facecolor="white")
    shutil.copyfile(Path(__file__), run / "render_light_theory_figure.py")
    write_json(
        run / "source_identity.json",
        {
            "status": "PASS",
            "inputs": before,
            "source_inputs_unchanged": all(
                digest(ROOT / name) == value for name, value in before.items()
            ),
            "array_byte_hashes": {
                name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in arrays.items()
            },
            "curve_paths": paths,
            "new_scoring": False,
            "new_solver": False,
            "script_sha256": digest(Path(__file__)),
        },
    )
    for name, command in {
        "pdf_text": ["audit_pdf_text.py", str(run / "fig_02.pdf"), "--min-pt", "6.5", "--json"],
        "collisions": [
            "audit_figure_collisions.py",
            str(run / "fig_02.pdf"),
            "--json-out",
            str(qa / "collisions.json"),
        ],
        "source_validation": ["validate_figure.py", str(Path(__file__)), "--json"],
    }.items():
        run_required_check(
            [sys.executable, str(baseline.SKILL / command[0]), *command[1:]],
            log_path=qa / (name + ".log"),
            timeout=60,
        )
    plt.close(fig)
    print(json.dumps({"run": str(run), "status": "exported", "geometry": geometry["status"]}))


if __name__ == "__main__":
    main()
