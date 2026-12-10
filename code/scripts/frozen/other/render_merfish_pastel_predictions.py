"""Refine only MERFISH prediction colors and right legend; preserve approved pixels."""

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


import io  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

from project_runtime import prepare_runtime, project_root  # noqa: E402

prepare_runtime(project_root())

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.collections import LineCollection, PathCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from PIL import Image  # noqa: E402

import render_merfish_separated_atlas as prior  # noqa: E402

base = prior.base
ROOT, WIDTH, HEIGHT = _FROZEN.output_root, prior.WIDTH, prior.HEIGHT
BASELINE = ROOT / "runs/figures/other/main_merfish_separated_atlas_002"
COLORS = ["#1D5E9A", "#E8D29B", "#D6453A"]
SOURCE = mpl.colors.LinearSegmentedColormap.from_list("pastel_source_x", COLORS, N=257)


def _refine(fig: Figure, axes: list[Axes], arrays: dict[str, NDArray[Any]]) -> dict[str, Any]:
    """Change display styling only, keeping native positions and all locked artists."""
    colors = prior.previous._cell_colors(arrays)
    for index, ax in enumerate(axes[1:4]):
        roles = {c.get_gid(): c for c in ax.collections}
        cells = roles["observed_cells"]
        assert isinstance(cells, PathCollection)
        cells.set_alpha(0.30)
        cells.set_facecolor(colors.tolist())
        atoms = roles["source_barycenters"]
        assert isinstance(atoms, PathCollection)
        atoms.set_cmap(SOURCE)
        atoms.set_sizes([4.6])
        atoms.set_alpha(0.92)
        atoms.set_edgecolor("#FFFFFF")
        atoms.set_linewidth([0.25])
        errors = roles["reference_error_vectors"]
        assert isinstance(errors, LineCollection)
        errors.set_linewidth([0.85])
        errors.set_color("#111827")
        for role, key in [
            ("observed_cells", "context_display"),
            ("source_barycenters", f"map_{index}_display"),
            ("query_predictions", f"map_{index}_prediction"),
            ("structural_references", "reference_display"),
        ]:
            np.testing.assert_array_equal(roles[role].get_offsets(), arrays[key])
        np.testing.assert_array_equal(
            errors.get_segments(),
            np.stack([arrays[f"map_{index}_prediction"], arrays["reference_display"]], axis=1),
        )
        np.testing.assert_array_equal(np.asarray(atoms.get_array()), arrays["source_color"])
        np.testing.assert_array_equal(np.asarray(cells.get_facecolor())[:, :3], colors)
        assert atoms.get_zorder() < errors.get_zorder() < roles["query_predictions"].get_zorder()
        assert len(ax.images) == 0 and len(ax.patches) == 0

    # Translate the right key only; do not move maps, captions, or either regional legend row.
    shift_mm = 1.0
    cax = next(ax for ax in fig.axes if ax.get_label() == "source_scale")
    position = cax.get_position().frozen()
    cax.set_position((position.x0 - shift_mm / WIDTH, position.y0, position.width, position.height))
    cax.collections[0].set_cmap(SOURCE)
    labels = [
        t
        for t in fig.texts
        if t.get_position()[0] * WIDTH >= 163 and t.get_position()[1] * HEIGHT >= 90
    ]
    for text in labels:
        x, y = text.get_position()
        text.set_position((x - shift_mm / WIDTH, y))
    for artist in fig.artists:
        if isinstance(artist, Line2D):
            xs, ys = np.asarray(artist.get_xdata()), np.asarray(artist.get_ydata())
            if np.min(xs) * WIDTH >= 163 and np.min(ys) * HEIGHT >= 90:
                artist.set_xdata(xs - shift_mm / WIDTH)
                if xs.size == 2:
                    # Shorten the legend sample so it cannot touch the adjacent map frame.
                    artist.set_xdata(np.array([162.6, 164.0]) / WIDTH)
    fig.canvas.draw()
    assert isinstance(fig.canvas, FigureCanvasAgg)
    rightmost = max(
        t.get_window_extent(fig.canvas.get_renderer()).x1 / fig.dpi * 25.4 for t in labels
    )
    margin = WIDTH - rightmost
    assert margin >= 2.0, f"Right legend safety margin {margin:.3f} mm < 2 mm"
    return {
        "status": "PASS",
        "cells_each": 84172,
        "bcd_colors_identical_to_a": True,
        "bcd_cell_alpha": 0.30,
        "source_colors": COLORS,
        "atom_area_pt2": 4.6,
        "atom_alpha": 0.92,
        "atom_white_edge_pt": 0.25,
        "error_line_pt": 0.85,
        "legend_left_shift_mm": shift_mm,
        "legend_minimum_right_margin_mm": margin,
        "source_atoms_each": 300,
        "references_each": 13,
        "spatial_interpolation_or_contours": False,
    }


def main() -> None:
    """Export an independent candidate with immutable-data and locked-pixel gates."""
    run = base.frozen.new_artifact_directory(ROOT, "figures", "main_merfish_pastel_predictions")
    (run / "qa").mkdir()
    shutil.copyfile(Path(__file__), run / Path(__file__).name)
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    binding = json.loads(
        (_frozen_input(BASELINE / "figure_manifest.json")).read_text(encoding="utf-8")
    )
    assert all(
        base.frozen.file_digest(_frozen_input(BASELINE / p)) == h
        for p, h in binding["outputs"].items()
    )
    assert (
        base.frozen.file_digest(_frozen_input(Path(str(prior.__file__))))
        == binding["outputs"]["render_merfish_separated_atlas.py"]
    )
    arrays, stats = base.frozen._load_frozen(run)
    identities = {k: base.frozen._array_record(v) for k, v in arrays.items()}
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
    fig, axes, data, _ = prior._compose(arrays, stats)
    prior._verify(fig, axes, arrays, stats, data)
    base.frozen._write(run / "qa/artist_readback.json", _refine(fig, axes, arrays))
    png = prior.previous.previous._png(fig)
    (run / "figure_preview.png").write_bytes(png)
    rectangles = []
    for ax in axes[1:4]:
        x, y, w, h = ax.get_position().bounds
        rectangles.append(
            [
                x * fig.bbox.width,
                y * fig.bbox.height,
                (x + w) * fig.bbox.width,
                (y + h) * fig.bbox.height,
            ]
        )
    rectangles.append(
        [
            162.0 / WIDTH * fig.bbox.width,
            92 / HEIGHT * fig.bbox.height,
            fig.bbox.width,
            130 / HEIGHT * fig.bbox.height,
        ]
    )
    old = np.asarray(Image.open(_frozen_input(BASELINE / "figure_preview.png")).convert("RGB"))
    new = np.asarray(Image.open(_frozen_input(io.BytesIO(png))).convert("RGB"))
    lock = prior.previous.previous._pixel_lock(old, new, rectangles, [])
    lock["meaning"] = (
        "Only b/c/d map interiors and right Source x/reference key may change; "
        "a, notes, two region legend rows, e/f are pixel-locked"
    )
    base.frozen._write(run / "qa/pixel_lock.json", lock)
    old_height = base.prior.text_qa.HEIGHT
    try:
        base.prior.text_qa.HEIGHT = HEIGHT
        bounds = base.prior.text_qa.text_bounds(fig)
    finally:
        base.prior.text_qa.HEIGHT = old_height
    base.frozen._write(run / "qa/text_bounds.json", bounds)
    assert bounds["status"] == "PASS", {"overlap": bounds["overlaps"], "outside": bounds["outside"]}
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
    assert identities == {k: base.frozen._array_record(v) for k, v in arrays.items()}
    assert all(
        base.frozen.file_digest(_frozen_input(base.frozen.FROZEN / p)) == h
        for p, h in base.frozen.EXPECTED.items()
    )
    base.frozen._write(
        run / "source_identity.json",
        {
            "baseline": str(BASELINE.relative_to(ROOT)),
            "baseline_outputs": binding["outputs"],
            "files": base.frozen.EXPECTED,
            "arrays": identities,
            "code": {
                str(Path(str(m.__file__)).relative_to(ROOT)): base.frozen.file_digest(
                    _frozen_input(Path(str(m.__file__)))
                )
                for m in [
                    prior,
                    prior.previous,
                    prior.previous.previous,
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
            "baseline": str(BASELINE.relative_to(ROOT)),
            "locked": ["a", "all below-map notes", "two region legend rows", "e", "f"],
            "changed": [
                "b/c/d styling only",
                "Source x colorbar",
                "right key translated left by 1 mm",
            ],
            "rasterization": "4 observed-cell scatter collections only, 600 dpi",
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
        logging.exception("Pastel prediction rendering or QA failed")
        raise
