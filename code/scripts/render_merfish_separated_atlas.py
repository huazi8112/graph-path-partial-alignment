"""Separate MERFISH atlas context from prediction overlays; lock lower evidence panels."""

from __future__ import annotations

import io
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

from figure_execution import run_required_check
from project_runtime import prepare_runtime, project_root

prepare_runtime(project_root())

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from PIL import Image  # noqa: E402

import render_merfish_discrete_cells as previous  # noqa: E402

base = previous.base
ROOT, WIDTH, HEIGHT = base.ROOT, base.WIDTH, base.HEIGHT
BASELINE = ROOT / "runs/figures/other/main_merfish_discrete_002"
MAP_WIDTH, MAP_Y = 38.5, 82.8
MAP_X = (2.0, 42.5, 83.0, 123.5)
CELL_AREA, ATLAS_ALPHA, GRAY_ALPHA = 0.35, 0.76, 0.45
GRAY, ERROR_INK = "#B4BFC9", "#111827"
SOURCE = mpl.colors.LinearSegmentedColormap.from_list(
    "separated_source_x", ["#1D6FA5", "#E6E3DC", "#D64933"], N=257
)


def _text(fig: Figure, x: float, y: float, value: str, **kwargs: Any) -> Any:
    return base._text(fig, x, y, value, **kwargs)


def _marker(fig: Figure, x: float, y: float, color: str, marker: str = "o") -> None:
    fig.add_artist(
        Line2D(
            [x / WIDTH],
            [y / HEIGHT],
            transform=fig.transFigure,
            color=color,
            marker=marker,
            markersize=2.25,
            markeredgewidth=0.5,
            linestyle="none",
        )
    )


def _legend_row(fig: Figure, y: float, entries: list[tuple[str, str | None]]) -> None:
    """Measure labels at final size and center one compact, nonoverlapping legend row."""
    texts = [_text(fig, 0, y, label) for label, _ in entries]
    fig.canvas.draw()
    assert isinstance(fig.canvas, FigureCanvasAgg)
    widths = [t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi * 25.4 for t in texts]
    spans = [w + (2.0 if color is not None else 0.0) for w, (_, color) in zip(widths, entries)]
    gap = 3.0
    total = sum(spans) + gap * (len(entries) - 1)
    assert total < 174, f"Legend row too wide: {total} mm"
    x = (WIDTH - total) / 2
    for text, span, (_, color) in zip(texts, spans, entries):
        if color is not None:
            _marker(fig, x + 0.5, y, color)
        text.set_position(((x + (2.0 if color is not None else 0.0)) / WIDTH, y / HEIGHT))
        x += span + gap


def _map(fig: Figure, index: int, arrays: dict[str, NDArray[Any]], stats: dict[str, Any]) -> Axes:
    """Draw all observed cells and saved prediction geometry without interpolation."""
    x = MAP_X[index]
    ax = fig.add_axes(
        (x / WIDTH, MAP_Y / HEIGHT, MAP_WIDTH / WIDTH, MAP_WIDTH / HEIGHT),
        label=f"map_{'abcd'[index]}",
    )
    cells = arrays["context_display"]
    colors: NDArray[Any] | str = previous._cell_colors(arrays) if index == 0 else GRAY
    ax.scatter(
        cells[:, 0],
        cells[:, 1],
        s=CELL_AREA,
        c=colors,
        ec="none",
        lw=0,
        alpha=ATLAS_ALPHA if index == 0 else GRAY_ALPHA,
        rasterized=True,
        zorder=0.5,
        gid="observed_cells",
    )
    if index:
        j = index - 1
        points, pred, refs = (
            arrays[f"map_{j}_display"],
            arrays[f"map_{j}_prediction"],
            arrays["reference_display"],
        )
        ax.scatter(
            points[:, 0],
            points[:, 1],
            c=arrays["source_color"],
            cmap=SOURCE,
            vmin=0,
            vmax=1,
            s=4.5,
            alpha=0.95,
            ec="#F8FAFC",
            lw=0.20,
            rasterized=False,
            zorder=3,
            gid="source_barycenters",
        )
        ax.add_collection(
            LineCollection(
                np.stack([pred, refs], axis=1),
                colors=ERROR_INK,
                linewidths=0.80,
                capstyle="round",
                rasterized=False,
                zorder=4,
                gid="reference_error_vectors",
            )
        )
        ax.scatter(
            pred[:, 0],
            pred[:, 1],
            s=4.8,
            fc="white",
            ec=ERROR_INK,
            lw=0.60,
            rasterized=False,
            zorder=5,
            gid="query_predictions",
        )
        ax.scatter(
            refs[:, 0],
            refs[:, 1],
            s=4.8,
            c=ERROR_INK,
            marker="x",
            lw=0.60,
            rasterized=False,
            zorder=5,
            gid="structural_references",
        )
    low, high = np.asarray(stats["square_common_limits"])
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal", xticks=[], yticks=[])
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color("#1F2937")
        spine.set_linewidth(0.65)
    _text(fig, x, 131.1, "abcd"[index], fontsize=9, weight="bold", gid="panel_label")
    titles = ["Atlas context", "Feasible initial", "FGW 0.50", "Expression OT"]
    _text(fig, x + MAP_WIDTH / 2, 131.0, titles[index], fontsize=7.5, weight="bold", ha="center")
    if index == 0:
        first, second = "STalign transfer", "Display only"
    else:
        first = f"Mean error {stats[base.frozen.MAP_NAMES[index - 1]]['mean_error']:.4f}"
        second = (
            f"F {stats['objective_initial' if index == 1 else 'objective_selected']:.5f}"
            if index < 3
            else "Expression-only"
        )
    _text(fig, x + MAP_WIDTH / 2, 127.2, first, ha="center")
    _text(fig, x + MAP_WIDTH / 2, 124.1, second, ha="center")
    return ax


def _top(fig: Figure, arrays: dict[str, NDArray[Any]], stats: dict[str, Any]) -> list[Axes]:
    maps = [_map(fig, i, arrays, stats) for i in range(4)]
    low, high = np.asarray(stats["square_common_limits"])
    length = MAP_WIDTH * 0.1 / (high[0] - low[0])
    fig.add_artist(
        Line2D(
            [3 / WIDTH, (3 + length) / WIDTH],
            [80 / HEIGHT] * 2,
            transform=fig.transFigure,
            color=base.INK,
            lw=0.8,
            gid="shared_scale",
        )
    )
    _text(fig, 4.5 + length, 80, "0.1 frame diagonal · all maps")
    _text(fig, MAP_X[0] + MAP_WIDTH / 2, 77.3, "84,172 cells", ha="center", color=base.MUTED)
    _text(
        fig,
        MAP_X[1] + MAP_WIDTH / 2,
        77.3,
        "300 atoms · 13 references",
        ha="center",
        color=base.MUTED,
    )
    _text(
        fig,
        122.5,
        80,
        f"c vs b: objective {stats['objective_change_percent']:.1f}%; "
        f"error {stats['error_ratio']:.1f}×",
        weight="bold",
        ha="center",
    )
    _text(fig, 164.2, 127.8, "Source x", weight="bold")
    cax = fig.add_axes((164.5 / WIDTH, 104 / HEIGHT, 2 / WIDTH, 17 / HEIGHT), label="source_scale")
    cax.pcolormesh(
        [0, 1],
        np.linspace(0, 1, 257),
        np.linspace(0, 1, 256)[:, None],
        cmap=SOURCE,
        vmin=0,
        vmax=1,
        shading="flat",
        edgecolors="face",
        linewidth=0.05,
        antialiased=False,
        rasterized=False,
    )
    cax.set_axis_off()
    _text(fig, 167.5, 121, "1")
    _text(fig, 167.5, 104, "0")
    _marker(fig, 164.3, 99.2, ERROR_INK, "x")
    _text(fig, 166.0, 99.2, "Reference")
    fig.add_artist(
        Line2D(
            [163.2 / WIDTH, 165.4 / WIDTH],
            [95.2 / HEIGHT] * 2,
            transform=fig.transFigure,
            color=ERROR_INK,
            lw=0.8,
        )
    )
    fig.add_artist(
        Line2D(
            [164.3 / WIDTH],
            [95.2 / HEIGHT],
            transform=fig.transFigure,
            marker="o",
            mfc="white",
            mec=ERROR_INK,
            mew=0.6,
            ms=np.sqrt(4.8),
            linestyle="none",
        )
    )
    _text(fig, 166, 95.2, "Prediction")
    first: list[tuple[str, str | None]] = [("Atlas (a): cortex", None)]
    first += list(zip(["1", "2/3", "4", "5", "6a", "6b"], previous.LAYER_HEX))
    first += [(previous.REGION_NAMES[i], previous.REGION_HEX[i]) for i in [1, 2, 3]]
    second: list[tuple[str, str | None]] = [
        (previous.REGION_NAMES[i], previous.REGION_HEX[i]) for i in [4, 5, 6, 7, 8, 9, 10]
    ]
    _legend_row(fig, 74.2, first)
    _legend_row(fig, 71.2, second)
    return maps


def _compose(
    arrays: dict[str, NDArray[Any]], stats: dict[str, Any]
) -> tuple[Figure, list[Axes], dict[str, Any], list[list[float]]]:
    """Reuse existing lower artists byte-for-byte in geometry; replace only the upper region."""
    fig, old_axes, rendered = base.compose(arrays, stats)
    fig.set_dpi(300)
    lower = old_axes[3:]
    for ax in list(fig.axes):
        if ax not in lower:
            ax.remove()
    for text in list(fig.texts):
        if text.get_position()[1] * HEIGHT > 69.7001:
            text.remove()
    for artist in list(fig.artists):
        assert isinstance(artist, Line2D)
        if np.max(np.asarray(artist.get_ydata())) * HEIGHT > 69.7001:
            artist.remove()
    lower[1].set_yticklabels(
        [
            t.get_text().replace("FGW .50 / P2-c", "FGW 0.50 / P2-c")
            for t in lower[1].get_yticklabels()
        ]
    )
    fig.canvas.draw()
    letters = [t for t in fig.texts if t.get_gid() == "panel_label"]
    assert [t.get_text() for t in letters] == ["d", "e"]
    letter_bounds = [previous.previous._bounds_px(fig, t) for t in letters]
    for text, label in zip(letters, ["e", "f"]):
        text.set_text(label)
    maps = _top(fig, arrays, stats)
    fig.canvas.draw()
    letter_bounds += [previous.previous._bounds_px(fig, t) for t in letters]
    return fig, [*maps, *lower], rendered["data"], letter_bounds


def _verify(
    fig: Figure,
    axes: list[Axes],
    arrays: dict[str, NDArray[Any]],
    stats: dict[str, Any],
    data: dict[str, Any],
) -> dict[str, Any]:
    """Read actual coordinates, layers, scale and all unchanged lower numerical arrays."""
    fig.canvas.draw()
    for i, ax in enumerate(axes[:4]):
        assert len(ax.images) == 0 and len(ax.patches) == 0
        roles = {c.get_gid(): c for c in ax.collections}
        assert set(roles) == (
            {"observed_cells"}
            if i == 0
            else {
                "observed_cells",
                "source_barycenters",
                "reference_error_vectors",
                "query_predictions",
                "structural_references",
            }
        )
        np.testing.assert_array_equal(
            np.asarray(roles["observed_cells"].get_offsets()), arrays["context_display"]
        )
        rgb = np.asarray(roles["observed_cells"].get_facecolor())[:, :3]
        expected = previous._cell_colors(arrays) if i == 0 else np.array([mpl.colors.to_rgb(GRAY)])
        np.testing.assert_array_equal(rgb, expected)
        assert roles["observed_cells"].get_alpha() == (ATLAS_ALPHA if i == 0 else GRAY_ALPHA)
        assert [c.get_gid() for c in ax.collections if c.get_rasterized()] == ["observed_cells"]
        if i:
            j = i - 1
            for role, key in [
                ("source_barycenters", f"map_{j}_display"),
                ("query_predictions", f"map_{j}_prediction"),
                ("structural_references", "reference_display"),
            ]:
                np.testing.assert_array_equal(np.asarray(roles[role].get_offsets()), arrays[key])
            vectors = roles["reference_error_vectors"]
            assert isinstance(vectors, LineCollection)
            np.testing.assert_array_equal(
                vectors.get_segments(),
                np.stack([arrays[f"map_{j}_prediction"], arrays["reference_display"]], axis=1),
            )
            np.testing.assert_array_equal(
                np.asarray(roles["source_barycenters"].get_array()), arrays["source_color"]
            )
            assert (
                roles["source_barycenters"].get_zorder()
                < vectors.get_zorder()
                < roles["query_predictions"].get_zorder()
            )
        np.testing.assert_allclose(
            [ax.get_position().width * WIDTH, ax.get_position().height * HEIGHT],
            [MAP_WIDTH, MAP_WIDTH],
            atol=1e-10,
        )
    scale = next(a for a in fig.artists if a.get_gid() == "shared_scale")
    assert isinstance(scale, Line2D)
    low, high = np.asarray(stats["square_common_limits"])
    np.testing.assert_allclose(
        np.ptp(np.asarray(scale.get_xdata())) * WIDTH,
        MAP_WIDTH * 0.1 / (high[0] - low[0]),
        atol=1e-12,
    )
    expected_data = json.loads(
        (
            base.prior.frozen.ROOT / "runs/figures/other/main_merfish_profile_002/display_data.json"
        ).read_text(encoding="utf-8")
    )
    for key, values in data.items():
        np.testing.assert_array_equal(
            np.asarray(values, dtype=float), np.asarray(expected_data[key], dtype=float)
        )
    return {
        "status": "PASS",
        "map_width_mm": MAP_WIDTH,
        "cells_each": 84172,
        "atlas_atoms": 0,
        "prediction_atoms_each": 300,
        "references_each": 13,
        "atlas_error_vectors": 0,
        "gray_backdrop": GRAY,
        "gray_alpha": GRAY_ALPHA,
        "spatial_image_or_contour_count": 0,
        "lower_arrays": "unchanged",
        "shared_scale_frame_diagonal": 0.1,
        "cell_raster_dpi": 600,
    }


def main() -> None:
    run = base.frozen.new_artifact_directory(ROOT, "figures", "main_merfish_separated_atlas")
    (run / "qa").mkdir()
    shutil.copyfile(Path(__file__), run / Path(__file__).name)
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    binding = json.loads((BASELINE / "figure_manifest.json").read_text(encoding="utf-8"))
    assert all(base.frozen.file_digest(BASELINE / p) == v for p, v in binding["outputs"].items())
    assert (
        base.frozen.file_digest(Path(str(previous.__file__)))
        == binding["outputs"]["render_merfish_discrete_cells.py"]
    )
    arrays, stats = base.frozen._load_frozen(run)
    identity = {k: base.frozen._array_record(v) for k, v in arrays.items()}
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6.5,
            "axes.labelsize": 6.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": base.INK,
            "figure.facecolor": "white",
        }
    )
    fig, axes, data, letters = _compose(arrays, stats)
    base.frozen._write(run / "qa/artist_readback.json", _verify(fig, axes, arrays, stats, data))
    png = previous.previous._png(fig)
    (run / "figure_preview.png").write_bytes(png)
    old = np.asarray(Image.open(BASELINE / "figure_preview.png").convert("RGB"))
    new = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    rects = [[0, 69.7 / HEIGHT * fig.bbox.height, fig.bbox.width, fig.bbox.height]]
    lock = previous.previous._pixel_lock(old, new, rects, letters)
    lock["meaning"] = "All lower pixels locked except panel letters d/e becoming e/f"
    base.frozen._write(run / "qa/pixel_lock.json", lock)
    old_height = base.prior.text_qa.HEIGHT
    try:
        base.prior.text_qa.HEIGHT = HEIGHT
        bounds = base.prior.text_qa.text_bounds(fig)
    finally:
        base.prior.text_qa.HEIGHT = old_height
    base.frozen._write(run / "qa/text_bounds.json", bounds)
    if bounds["status"] != "PASS":
        print(
            json.dumps(
                {"run": str(run), "spacing": bounds["overlaps"], "outside": bounds["outside"]}
            )
        )
        plt.close(fig)
        return
    base.frozen.require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=["a", "b", "c", "d", "e", "f_mean", "f_ratio"],
        row_groups=[{"id": "spatial", "panels": ["a", "b", "c", "d"]}],
        column_groups=[],
        json_out=run / "qa/panel_alignment.json",
        strict=True,
    )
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
        proc = run_required_check(
            [sys.executable, str(base.prior.SKILL / args[0]), *args[1:]],
            log_path=run / "qa" / f"{name}.log",
            timeout=60,
        )
        checks[name] = proc.returncode
    assert identity == {k: base.frozen._array_record(v) for k, v in arrays.items()}
    assert all(
        base.frozen.file_digest(base.frozen.FROZEN / p) == h
        for p, h in base.frozen.EXPECTED.items()
    )
    base.frozen._write(
        run / "source_identity.json",
        {
            "baseline": str(BASELINE.relative_to(ROOT)),
            "baseline_outputs": binding["outputs"],
            "files": base.frozen.EXPECTED,
            "arrays": identity,
            "code": {
                str(Path(str(m.__file__)).relative_to(ROOT)): base.frozen.file_digest(
                    Path(str(m.__file__))
                )
                for m in [
                    previous,
                    previous.previous,
                    base,
                    base.frozen,
                    base.prior,
                    base.prior.text_qa,
                ]
            },
        },
    )
    base.frozen._write(
        run / "design_contract.json",
        {
            "size_mm": [WIDTH, HEIGHT],
            "map_width_mm": MAP_WIDTH,
            "cell_area_pt2": CELL_AREA,
            "atlas_alpha": ATLAS_ALPHA,
            "gray_backdrop": GRAY,
            "gray_alpha": GRAY_ALPHA,
            "source_colors": ["#1D6FA5", "#E6E3DC", "#D64933"],
            "atom_area_pt2": 4.5,
            "atom_edge_pt": 0.20,
            "error_line_pt": 0.80,
            "rasterization": "observed cells only, 600 dpi",
            "atlas_role": "Independent display panel; STalign transfer, no accuracy truth claim",
            "lower_panels": "Same graphics and numbers, letters e/f only",
            "spatial_interpolation": False,
        },
    )
    base.frozen._write(
        run / "qa/delivery_checks.json", {"data_preservation": "PASS", "tools": checks}
    )
    plt.close(fig)
    print(json.dumps({"run": str(run), "checks": checks}))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.exception("Separated-atlas rendering or QA failed")
        raise
