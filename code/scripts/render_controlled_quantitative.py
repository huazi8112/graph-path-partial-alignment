# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Render the quantitative half of the controlled benchmark from sealed results only."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any, TypedDict

from figure_execution import run_required_check
from project_runtime import new_artifact_directory, prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

import render_controlled_review_figure as prior  # noqa: E402

sys.path.insert(0, str(prior.SKILL))
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

BASELINE = ROOT / "runs/figures/other/main_controlled_polished_001"
SEALED = prior.SEALED
WIDTH, HEIGHT = 178.0, 86.0
INK, SECONDARY, AXIS, GRID = "#111827", "#475569", "#334155", "#E2E8F0"
BLUE, LIGHT, LIGHT_EDGE, RED, NEUTRAL = ("#1F6AA5", "#6BAED6", "#3B82B6", "#D95F43", "#DCE3EA")
METHODS = [
    "Graph P/P",
    "Graph S/P",
    "Graph P/S",
    "Graph S/S",
    "Euclidean GW",
    "Row signature",
    "Expression OT",
    "Partial FGW",
    "PASTE2 native",
]
digest, write_json = prior.digest, prior.write_json


class TextBounds(TypedDict):
    """Rendered text extent in millimeters at final publication size."""

    text: str
    pt: float
    bbox_mm: list[float]


def text(fig: Figure, x: float, y: float, label: str, **kwargs: Any) -> Text:
    """Place editable text at physical millimeter coordinates, bottom-up."""
    options: dict[str, Any] = {"fontsize": 6.5, "color": INK, "va": "center"}
    options.update(kwargs)
    return fig.text(x / WIDTH, y / HEIGHT, label, **options)


def axes(fig: Figure, name: str, rect: tuple[float, float, float, float]) -> Axes:
    """Create an independent physical plotting rectangle with thin axes."""
    x, y, w, h = rect
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT), label=name)
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set(color=AXIS, linewidth=0.55)
    ax.tick_params(colors=AXIS, labelcolor=INK, labelsize=6.5, width=0.55, length=1.7, pad=1.1)
    return ax


def score_axis(
    fig: Figure,
    arrays: dict[str, NDArray[Any]],
    readback: dict[str, Any],
    methods: list[int],
    bottom: float,
    ceiling: float,
    name: str,
) -> Axes:
    """Draw all 24 scores per mass plus the archived mean; jitter affects y only.

    Bars run from zero to the stored mean, not to an uncertainty bound. Scores
    beyond the mean remain visible outside the bar. Both method groups use
    identical 6 mm row heights and identical within-method mass separation.
    """
    height = 6.0 * len(methods)
    ax = axes(fig, name, (29, bottom, 56, height))
    ax.set(xlim=(0, ceiling), ylim=(0, height), yticks=[])
    ax.set_xticks([0, 2, 4, 6, 8, 10] if ceiling == 10 else [0, 25, 50, 75, 100])
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=0.45, ls=(0, (2, 3)))
    offsets = (np.arange(24) * 11 % 24 - 11.5) / 11.5 * 0.43
    for row, method in enumerate(methods):
        middle = height - 3 - row * 6
        if row % 2 == 0:
            fig.add_artist(
                Rectangle(
                    (3.2 / WIDTH, (bottom + middle - 2.85) / HEIGHT),
                    92.1 / WIDTH,
                    5.7 / HEIGHT,
                    transform=fig.transFigure,
                    facecolor="#F8FAFC",
                    edgecolor="none",
                    zorder=-1,
                )
            )
            ax.axhspan(middle - 2.85, middle + 2.85, color="#F8FAFC", ec="none", zorder=0)
        text(fig, 26.8, bottom + middle, METHODS[method], ha="right")
        for key, mass, fill, edge, y in [
            ("heatmap_075", "0.75", BLUE, BLUE, middle + 1.05),
            ("heatmap_050", "0.5", LIGHT, LIGHT_EDGE, middle - 1.05),
        ]:
            values = arrays[key][method] * 100
            if np.any(values < 0) or np.any(values > ceiling + 64 * np.finfo(float).eps * ceiling):
                raise ValueError("A proposed scale would truncate a sealed observation.")
            mean = readback["heatmap_row_means"][mass][method] * 100
            bar = ax.barh(y, mean, height=1.65, fc=to_rgba(fill, 0.26), ec=edge, lw=0.65, zorder=2)[
                0
            ]
            bar.set_gid(f"mean_bar:{key}:{method}")
            ax.scatter(
                values,
                y + offsets,
                s=6.5,
                color=fill,
                alpha=0.58,
                lw=0,
                zorder=3,
                clip_on=False,
                gid=f"cases:{key}:{method}",
            )
            ax.scatter(
                [mean],
                [y],
                s=10,
                marker="D",
                color=edge,
                ec="white",
                lw=0.4,
                zorder=4,
                clip_on=False,
                gid=f"mean:{key}:{method}",
            )
            text(fig, 94.9, bottom + y, f"{mean:.1f}%", ha="right")
    return ax


def objective_axis(fig: Figure, arrays: dict[str, NDArray[Any]]) -> Axes:
    """Show all five saved 24-control diagnostic partitions on a separate axis."""
    ax = axes(fig, "objective", (113, 41, 62, 27))
    ax.set(xlim=(0, 24), ylim=(0, 27))
    centers = np.array([24.3, 18.9, 13.5, 8.1, 2.7])
    ax.set_yticks(centers, ["P/P", "S/P", "P/S", "S/S", "E/E"])
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.set_xticks([0, 6, 12, 18, 24])
    for i, y in enumerate(centers):
        start = 0
        for j, color in enumerate([RED, BLUE]):
            count = int(arrays["mechanism_by_method"][i, j])
            bar = ax.barh(y, count, left=start, height=2.916, color=color, ec="none", zorder=2)[0]
            bar.set_gid(f"diagnostic:{i}:{j}")
            if count:
                ax.text(
                    start + count / 2,
                    y,
                    str(count),
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white",
                    weight="bold",
                )
            start += count
        if 0 < arrays["mechanism_by_method"][i, 0] < 24:
            boundary = arrays["mechanism_by_method"][i, 0]
            ax.vlines(boundary, y - 1.458, y + 1.458, color="white", lw=0.6, zorder=3)
    ax.spines["left"].set_bounds(0, 27)
    text(fig, 144, 36.1, "Geometry–mass controls", ha="center")
    return ax


def restriction_axes(fig: Figure, arrays: dict[str, NDArray[Any]]) -> tuple[Axes, Axes]:
    """Encode counts and all 24 exact paired differences, with no shared vertical spine."""
    count_ax = axes(fig, "paired_counts", (113, 19.0, 62, 4.6))
    count_ax.set(xlim=(0, 24), ylim=(0, 4.6), xticks=[], yticks=[])
    count_ax.spines[:].set_visible(False)
    start = 0
    labels = ["Higher", "Unchanged", "Lower"]
    for i, (count, color) in enumerate(zip(arrays["paired_counts"], [BLUE, NEUTRAL, RED])):
        count = int(count)
        bar = count_ax.barh(2.3, count, left=start, height=2.916, color=color, ec="none")[0]
        bar.set_gid(f"paired_count:{i}")
        count_ax.text(
            start + count / 2,
            2.3,
            str(count),
            ha="center",
            va="center",
            fontsize=6.5,
            weight="bold",
            color=INK if i == 1 else "white",
        )
        label_x = 113 if i == 0 else 113 + (start + count / 2) / 24 * 62
        text(fig, label_x, 25, labels[i], ha="left" if i == 0 else "center")
        start += count
    delta_ax = axes(fig, "paired_delta", (113, 6.5, 62, 11.5))
    delta_ax.set(xlim=(-8, 2), ylim=(0, 11.5), yticks=[])
    delta_ax.set_xticks([-8, -4, 0, 2], ["−8", "−4", "0", "+2"])
    delta_ax.spines["left"].set_visible(False)
    delta_ax.axvline(0, color="#64748B", lw=0.55, ls=(0, (2, 2)), zorder=0)
    values = arrays["paired_delta"] * 100
    for flag, color, positions in [
        (values == 0, "#94A3B8", np.linspace(0.5, 11, 17)),
        (values < 0, RED, np.linspace(1.7, 9.8, 6)),
        (values > 0, BLUE, np.array([8.0])),
    ]:
        indices = np.flatnonzero(flag)
        if len(indices) != len(positions):
            raise ValueError("The stored 1/17/6 paired classification changed.")
        for index, y in zip(indices, positions):
            value = values[index]
            delta_ax.plot(
                [0, value], [y, y], color=color, lw=0.45, gid=f"delta_stem:{index}", zorder=1
            )
            delta_ax.scatter(
                [value],
                [y],
                s=3.0 if value == 0 else 6.5,
                color=color,
                lw=0,
                zorder=3,
                gid=f"delta:{index}",
            )
    delta_ax.text(
        values.min(),
        10.8,
        f"{values.min():.2f}".replace("-", "−"),
        fontsize=6.5,
        color=RED,
        ha="left",
        va="center",
    )
    delta_ax.text(
        values.max(),
        10.8,
        f"+{values.max():.2f}",
        fontsize=6.5,
        color=BLUE,
        ha="center",
        va="center",
    )
    text(fig, 144, 1.4, "Δ identity mass (pp)", ha="center")
    return count_ax, delta_ax


def compose(arrays: dict[str, NDArray[Any]], readback: dict[str, Any]) -> Figure:
    """Use a 54/42 two-column quantitative grid with equal method row heights."""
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
        }
    )
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), dpi=300, facecolor="white")
    text(fig, 2, 82.8, "a", fontsize=9, weight="bold")
    text(fig, 7, 82.8, "Identity recovery across 48 controlled cases", fontsize=7.4, weight="bold")
    text(fig, 7, 79.5, "192 endpoints/side · 24 cases per mass", color=SECONDARY)
    handles = [
        Patch(fc=to_rgba(BLUE, 0.26), ec=BLUE, lw=0.65, label="Mass 0.75"),
        Patch(fc=to_rgba(LIGHT, 0.26), ec=LIGHT_EDGE, lw=0.65, label="Mass 0.50"),
        Line2D([], [], marker="o", color=SECONDARY, ms=2.5, lw=0, label="Cases (n = 24)"),
        Line2D([], [], marker="D", color=INK, ms=2.5, lw=0, label="Mean"),
    ]
    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(7 / WIDTH, 76 / HEIGHT),
        ncol=4,
        frameon=False,
        fontsize=6.5,
        borderaxespad=0,
        handlelength=0.9,
        handletextpad=0.35,
        columnspacing=0.7,
        borderpad=0,
    )
    text(fig, 7, 71.4, "With expression · 0–100% scale", weight="bold")
    text(fig, 94.9, 71.4, "Mean", ha="right", color=SECONDARY)
    score_axis(fig, arrays, readback, [6, 7, 8], 50, 100, "expression")
    text(fig, 7, 45, "Coordinate-only · 0–10% scale (10× expanded)", weight="bold")
    score_axis(fig, arrays, readback, list(range(6)), 6.5, 10, "geometry")
    text(fig, 57, 1.4, "Identity mass (%)", ha="center")

    text(fig, 101, 82.8, "b", fontsize=9, weight="bold")
    text(fig, 106, 82.8, "Objective loss diagnostics", fontsize=7.4, weight="bold")
    text(fig, 106, 79.5, "5 arms × 24 geometry–mass controls", color=SECONDARY)
    for y, color, label in [
        (75.4, RED, "Feasible competitor < ref. (28)"),
        (72.2, BLUE, "Ref. < returned plan (92)"),
    ]:
        fig.add_artist(
            Rectangle(
                (106 / WIDTH, (y - 0.65) / HEIGHT),
                1.3 / WIDTH,
                1.3 / HEIGHT,
                transform=fig.transFigure,
                facecolor=color,
                ec="none",
            )
        )
        text(fig, 108.4, y, label)
    objective_axis(fig, arrays)

    text(fig, 101, 31.3, "c", fontsize=9, weight="bold")
    text(fig, 106, 31.3, "Target path restriction", fontsize=7.4, weight="bold")
    text(fig, 106, 28.3, "P/S − P/P · 24 paired controls", color=SECONDARY)
    restriction_axes(fig, arrays)
    return fig


def verify_artists(
    fig: Figure, arrays: dict[str, NDArray[Any]], readback: dict[str, Any]
) -> dict[str, Any]:
    """Read every rendered numeric position back against the frozen arrays."""
    lookup = {ax.get_label(): ax for ax in fig.axes}
    total = 0
    for name, methods in [("geometry", range(6)), ("expression", range(6, 9))]:
        points = {c.get_gid(): c for c in lookup[name].collections}
        bars = {p.get_gid(): p for p in lookup[name].patches if isinstance(p, Rectangle)}
        for key, mass in [("heatmap_075", "0.75"), ("heatmap_050", "0.5")]:
            for i in methods:
                actual = points[f"cases:{key}:{i}"].get_offsets()[:, 0]
                if not np.array_equal(actual, arrays[key][i] * 100):
                    raise ValueError("A displayed case score changed.")
                total += len(actual)
                expected = readback["heatmap_row_means"][mass][i] * 100
                if (
                    points[f"mean:{key}:{i}"].get_offsets()[0, 0] != expected
                    or bars[f"mean_bar:{key}:{i}"].get_width() != expected
                ):
                    raise ValueError("A displayed mean changed.")
    bars = {p.get_gid(): p for p in lookup["objective"].patches if isinstance(p, Rectangle)}
    for i in range(5):
        for j in range(2):
            if bars[f"diagnostic:{i}:{j}"].get_width() != arrays["mechanism_by_method"][i, j]:
                raise ValueError("An objective diagnostic count changed.")
    bars = {p.get_gid(): p for p in lookup["paired_counts"].patches if isinstance(p, Rectangle)}
    for i in range(3):
        if bars[f"paired_count:{i}"].get_width() != arrays["paired_counts"][i]:
            raise ValueError("A paired count changed.")
    dots = {p.get_gid(): p for p in lookup["paired_delta"].collections}
    stems = {p.get_gid(): p for p in lookup["paired_delta"].lines}
    for i, expected in enumerate(arrays["paired_delta"] * 100):
        if dots[f"delta:{i}"].get_offsets()[0, 0] != expected or not np.array_equal(
            stems[f"delta_stem:{i}"].get_xdata(), [0, expected]
        ):
            raise ValueError("A displayed paired difference changed.")
    if total != 432 or len(dots) != 24:
        raise ValueError("Incomplete displayed observations.")
    return {
        "status": "PASS",
        "scores": total,
        "means": 18,
        "diagnoses": 120,
        "paired_values": 24,
        "new_scores": 0,
        "spatial_panels_changed": 0,
    }


def text_bounds(fig: Figure) -> dict[str, Any]:
    """Audit visible text at the final output size; data overlays are checked separately."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    rows: list[TextBounds] = []
    for item in fig.findobj(Text):
        if not isinstance(item, Text) or not item.get_visible() or not item.get_text().strip():
            continue
        bbox = item.get_window_extent(renderer)
        if bbox.width and bbox.height:
            rows.append(
                {
                    "text": item.get_text(),
                    "pt": float(item.get_fontsize()),
                    "bbox_mm": [float(v * 25.4 / fig.dpi) for v in bbox.extents],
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
                clashes.append(
                    {"first": first["text"], "second": second["text"], "overlap_mm": [dx, dy]}
                )
    return {
        "status": "FAIL" if outside or clashes else "PASS",
        "outside": outside,
        "overlaps": clashes,
        "minimum_pt": min(r["pt"] for r in rows),
        "text_bounds": rows,
    }


def main() -> None:
    """Export a standalone review figure; never edit or copy the locked spatial artwork."""
    run = new_artifact_directory(ROOT, "figures", "main_controlled_quantitative")
    (run / "qa").mkdir()
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    identity = json.loads((BASELINE / "source_identity.json").read_text(encoding="utf-8"))
    for path, checksum in identity["sources"].items():
        if digest(ROOT / path) != checksum:
            raise ValueError("A sealed dependency changed.")
    with np.load(SEALED / "displayed_arrays.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    array_ids = {
        k: {
            "dtype": str(v.dtype),
            "shape": list(v.shape),
            "sha256_bytes": hashlib.sha256(v.tobytes()).hexdigest(),
        }
        for k, v in arrays.items()
    }
    if array_ids != identity["arrays"]:
        raise ValueError("The sealed arrays changed.")
    readback = json.loads((SEALED / "readback.json").read_text(encoding="utf-8"))
    semantic = prior.audit_review_semantics(readback, identity["case_orders"])
    write_json(run / "qa/statistical_units.json", semantic)
    spatial_before = digest(BASELINE / "fig_03.pdf")
    write_json(
        run / "design_contract.json",
        {
            "size_mm": [WIDTH, HEIGHT],
            "backend": "python",
            "archetype": "quantitative grid",
            "claim": "Controlled identity recovery, objective preference and path restriction "
            "must be evaluated as distinct outcomes.",
            "panel_roles": {
                "a": "432 case scores and 18 stored means",
                "b": "120 objective diagnoses",
                "c": "24 paired differences",
            },
            "method_row_height_mm": 6.0,
            "means": "Archived; shown to one decimal percent",
            "jitter": "Categorical y only; all quantitative x values unmodified",
            "scope": "Standalone quantitative Fig. 3; spatial artwork and manuscript untouched",
            "palette": {
                "mass_075": BLUE,
                "mass_050": LIGHT,
                "mass_050_edge": LIGHT_EDGE,
                "adverse": RED,
                "unchanged": NEUTRAL,
            },
            "layout_adjustments": [
                "6 mm equal rows to fit the exact 86 mm canvas",
                "Two-line diagnostic legend to maintain the 6.5 pt floor",
            ],
        },
    )
    fig = compose(arrays, readback)
    checks = verify_artists(fig, arrays, readback)
    write_json(run / "qa/artist_readback.json", checks)
    bounds = text_bounds(fig)
    write_json(run / "qa/text_bounds.json", bounds)
    require_matplotlib_panel_alignment(
        fig,
        axes=fig.axes,
        panel_ids=[ax.get_label() for ax in fig.axes],
        row_groups=[],
        column_groups=[
            {"id": "scores", "panels": ["expression", "geometry"]},
            {"id": "diagnostics", "panels": ["objective", "paired_counts", "paired_delta"]},
        ],
        exemptions=[
            {
                "panels": ["objective", "paired_counts", "paired_delta"],
                "checks": ["vertical-gutter"],
                "reason": (
                    "Independent b versus c titles need a larger gap than c count/delta subviews."
                ),
            }
        ],
        json_out=run / "qa/panel_alignment.json",
        strict=True,
    )
    rects = {
        ax.get_label(): np.array(ax.get_position().bounds) * [WIDTH, HEIGHT, WIDTH, HEIGHT]
        for ax in fig.axes
    }
    assert np.isclose(
        rects["expression"][1] + rects["expression"][3],
        rects["objective"][1] + rects["objective"][3],
    )
    assert np.isclose(rects["geometry"][1], rects["paired_delta"][1])
    write_json(run / "qa/outer_edges.json", {"status": "PASS", "top_mm": 68, "bottom_mm": 6.5})
    fig.savefig(run / "figure_preview.png", dpi=300, facecolor="white")
    shutil.copyfile(Path(__file__), run / Path(__file__).name)
    records = json.loads((BASELINE / "display_records.json").read_text(encoding="utf-8"))
    write_json(
        run / "display_records.json",
        {
            "diagnostic_cases": records["diagnostic_cases"],
            "paired_order": records["paired_order"],
            "row_means": readback["heatmap_row_means"],
            "delta_range_pp": records["delta_range_pp"],
        },
    )
    write_json(
        run / "source_identity.json",
        {
            **identity,
            "arrays": array_ids,
            "prior_candidate": BASELINE.relative_to(ROOT).as_posix(),
            "source_script_sha256": digest(Path(__file__)),
            "semantic_audit_script_sha256": digest(Path(prior.__file__)),
            "retained_spatial_artwork_sha256": spatial_before,
        },
    )
    if digest(BASELINE / "fig_03.pdf") != spatial_before:
        raise ValueError("The previous spatial figure changed.")
    caption = ""
    (run / "caption.md").write_text(caption, encoding="utf-8")
    if bounds["status"] != "PASS":
        print(
            json.dumps(
                {
                    "run": str(run),
                    "status": "spacing_required",
                    "outside": bounds["outside"],
                    "overlaps": bounds["overlaps"],
                }
            )
        )
        plt.close(fig)
        return
    fig.savefig(run / "fig_03.pdf", facecolor="white")
    fig.savefig(run / "fig_03.svg", facecolor="white")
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
            [sys.executable, str(prior.SKILL / args[0]), *args[1:]],
            log_path=run / "qa" / f"{name}.log",
            timeout=60,
        )
        checks[name + "_exit"] = result.returncode
    write_json(run / "qa/delivery_checks.json", checks)
    plt.close(fig)
    print(json.dumps({"run": str(run), "status": "exported", "checks": checks}))


if __name__ == "__main__":
    main()
