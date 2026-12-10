"""Refine observed-cell texture while locking the approved Fig. 4 layout and statistics."""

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
from matplotlib.collections import LineCollection, PathCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from PIL import Image  # noqa: E402

import render_merfish_profile_evidence as base  # noqa: E402

ROOT = base.ROOT
BASELINE = ROOT / "runs/figures/other/main_merfish_profile_002"
WIDTH, HEIGHT = base.WIDTH, base.HEIGHT
CELL_AREA, CELL_ALPHA, CELL_VALUE = 0.070, 0.90, 0.82
SUPPORT_ALPHA = 0.62
ATOM_AREA, ATOM_EDGE = 4.5, 0.20
ERROR_INK = "#1F2937"
PALETTE = mpl.colors.LinearSegmentedColormap.from_list(
    "source_position_rgb", ["#2B6A94", "#F5F2EB", "#C95B5B"], N=257
)


def _source_colors() -> mpl.colors.ListedColormap:
    """RGBA ramp: center [0.4,0.6] alpha .75, smoothly increasing to .95 at tails."""
    x = np.linspace(0, 1, 257)
    rgba = PALETTE(x)
    rgba[:, 3] = 0.75 + 0.20 * np.clip((np.abs(x - 0.5) - 0.1) / 0.1, 0, 1)
    return mpl.colors.ListedColormap(rgba, name="source_position_translucent")


def _png(fig: Figure) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=300, facecolor="white")
    return buffer.getvalue()


def _bounds_px(fig: Figure, text: Any) -> list[float]:
    assert isinstance(fig.canvas, FigureCanvasAgg)
    box = text.get_window_extent(fig.canvas.get_renderer())
    return [box.x0, box.y0, box.x1, box.y1]


def _refine(
    fig: Figure,
    axes: list[Axes],
    arrays: dict[str, NDArray[Any]],
    rendered: dict[str, Any],
    nearest: NDArray[Any],
) -> dict[str, Any]:
    """Change only map artists, the existing source colorbar and one approved text label.

    All coordinates use the stored receiving frame. Cell marks have fixed area in
    pt²; neither local density nor biological intensities are recomputed. Region
    contours use only saved nearest-cell indices inside the saved support mask.
    """
    source_cmap = _source_colors()
    support = arrays["approved_support"]
    assert nearest.shape == support.shape
    assert nearest.min() >= 0 and nearest.max() < 84172
    groups = arrays["approved_groups"][nearest]
    cell_colors = np.asarray(rendered["display"]["cells"]) * CELL_VALUE
    outline_counts = {}
    for i, ax in enumerate(axes[:3]):
        ax.images[0].set_alpha(SUPPORT_ALPHA)
        roles = {c.get_gid(): c for c in ax.collections}
        cells = roles["observed_cells"]
        assert isinstance(cells, PathCollection)
        cells.set_facecolor(cell_colors.tolist())
        cells.set_sizes([CELL_AREA])
        cells.set_alpha(CELL_ALPHA)
        cells.set_zorder(0.5)
        cells.set_rasterized(True)
        # Use true nearest-label boundaries; retain the existing outer support contour.
        for group in [0, 5, 1, 4, 2]:
            field = np.ma.masked_where(~support, (groups == group).astype(float))
            outlines = ax.contour(
                field,
                levels=[0.5],
                extent=arrays["approved_extent"],
                origin="lower",
                colors=["#6F6962"],
                linewidths=0.16,
                alpha=0.50,
                zorder=0.8,
            )
            outlines.set_gid(f"atlas_outline_group_{group}")
            outline_counts[f"{'abc'[i]}_{group}"] = len(outlines.get_paths())
        atoms = roles["source_barycenters"]
        assert isinstance(atoms, PathCollection)
        atoms.set_cmap(source_cmap)
        atoms.set_alpha(None)
        atoms.set_sizes([ATOM_AREA])
        atoms.set_edgecolor("white")
        atoms.set_linewidth(ATOM_EDGE)
        vectors = roles["reference_error_vectors"]
        vectors.set_color(ERROR_INK)
        vectors.set_linewidth(0.80)
        for name in ["query_predictions", "structural_references"]:
            marker = roles[name]
            assert isinstance(marker, PathCollection)
            marker.set_sizes([4.8])
            marker.set_linewidth(0.60)
        roles["query_predictions"].set_edgecolor(ERROR_INK)
        roles["structural_references"].set_color(ERROR_INK)
    colorbar = [ax for ax in fig.axes if ax not in axes][0]
    colorbar.images[0].set_cmap(source_cmap)
    labels = [t.get_text() for t in axes[4].get_yticklabels()]
    assert labels.count("FGW .50 / P2-c") == 1
    labels[labels.index("FGW .50 / P2-c")] = "FGW 0.50 / P2-c"
    axes[4].set_yticklabels(labels)
    return {"contour_paths": outline_counts, "cell_rgb": cell_colors}


def _verify(
    fig: Figure, axes: list[Axes], arrays: dict[str, NDArray[Any]], refined: dict[str, Any]
) -> dict[str, Any]:
    fig.canvas.draw()
    for i, ax in enumerate(axes[:3]):
        roles = {c.get_gid(): c for c in ax.collections}
        for name, key in [
            ("observed_cells", "context_display"),
            ("source_barycenters", f"map_{i}_display"),
            ("query_predictions", f"map_{i}_prediction"),
            ("structural_references", "reference_display"),
        ]:
            np.testing.assert_array_equal(np.asarray(roles[name].get_offsets()), arrays[key])
        cells, atoms = roles["observed_cells"], roles["source_barycenters"]
        assert isinstance(cells, PathCollection) and isinstance(atoms, PathCollection)
        vectors = roles["reference_error_vectors"]
        assert isinstance(vectors, LineCollection)
        np.testing.assert_array_equal(np.asarray(atoms.get_array()), arrays["source_color"])
        np.testing.assert_array_equal(np.asarray(cells.get_facecolor())[:, :3], refined["cell_rgb"])
        np.testing.assert_array_equal(cells.get_sizes(), [CELL_AREA])
        np.testing.assert_array_equal(atoms.get_sizes(), [ATOM_AREA])
        np.testing.assert_array_equal(atoms.get_linewidth(), [ATOM_EDGE])
        np.testing.assert_array_equal(vectors.get_linewidth(), [0.8])
        np.testing.assert_array_equal(
            vectors.get_segments(),
            np.stack([arrays[f"map_{i}_prediction"], arrays["reference_display"]], axis=1),
        )
        assert atoms.get_zorder() < vectors.get_zorder() < roles["query_predictions"].get_zorder()
        expected = _source_colors()(np.asarray(arrays["source_color"]))
        np.testing.assert_array_equal(np.asarray(atoms.get_facecolor()), expected)
    return {
        "status": "PASS",
        "observed_cells_per_map": 84172,
        "source_atoms_per_map": 300,
        "references_per_map": 13,
        "coordinates_and_error_segments": "byte-exact values",
        "cell_area_pt2": CELL_AREA,
        "cell_alpha": CELL_ALPHA,
        "support_alpha": SUPPORT_ALPHA,
        "atom_area_pt2": ATOM_AREA,
        "atom_edge_pt": ATOM_EDGE,
        "source_alpha_range": [0.75, 0.95],
        "outline_rule": "Saved nearest-cell label boundaries inside original support only",
    }


def _pixel_lock(
    old: NDArray[Any], new: NDArray[Any], rectangles: list[list[float]], label: list[list[float]]
) -> dict[str, Any]:
    """Require identical 300-dpi RGB pixels outside map/colorbar/one-label rectangles."""
    assert old.shape == new.shape
    height, width = old.shape[:2]
    allowed = np.zeros((height, width), dtype=bool)
    for x0, y0, x1, y1 in rectangles + label:
        left, right = max(0, int(np.floor(x0)) - 2), min(width, int(np.ceil(x1)) + 2)
        top, bottom = max(0, height - int(np.ceil(y1)) - 2), min(
            height, height - int(np.floor(y0)) + 2
        )
        allowed[top:bottom, left:right] = True
    changed = np.any(old != new, axis=2)
    forbidden = int(np.sum(changed & ~allowed))
    assert forbidden == 0, f"Locked pixels changed outside authorized regions: {forbidden}"
    return {
        "status": "PASS",
        "dpi": 300,
        "canvas_pixels": [width, height],
        "changed_pixels_outside_allowed_regions": forbidden,
        "allowed_map_colorbar_rectangles_px": rectangles,
        "allowed_label_union_px": label,
        "meaning": "All d/e pixels unchanged except FGW leading-zero label; layout/legend locked",
    }


def main() -> None:
    """Export one independent candidate; fail on data or locked-region changes."""
    run = base.frozen.new_artifact_directory(ROOT, "figures", "main_merfish_cell_texture")
    (run / "qa").mkdir()
    shutil.copyfile(Path(__file__), run / Path(__file__).name)
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    baseline_script = BASELINE / "render_merfish_profile_evidence.py"
    assert base.frozen.file_digest(baseline_script) == base.frozen.file_digest(
        Path(str(base.__file__))
    )
    original_manifest = json.loads((BASELINE / "figure_manifest.json").read_text(encoding="utf-8"))
    for name, digest in original_manifest["outputs"].items():
        assert base.frozen.file_digest(BASELINE / name) == digest
    arrays, stats = base.frozen._load_frozen(run)
    identities = {k: base.frozen._array_record(v) for k, v in arrays.items()}
    with np.load(base.frozen.FROZEN / "displayed_arrays.npz", allow_pickle=False) as archive:
        nearest = archive["approved_nearest_cell_index"]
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
    fig, axes, rendered = base.compose(arrays, stats)
    base.frozen._write(
        run / "qa/baseline_artist_readback.json", base.verify(fig, axes, arrays, stats, rendered)
    )
    fig.set_dpi(300)
    fig.canvas.draw()
    original = np.asarray(Image.open(io.BytesIO(_png(fig))).convert("RGB"))
    np.testing.assert_array_equal(
        original, np.asarray(Image.open(BASELINE / "figure_preview.png").convert("RGB"))
    )
    label_before = next(t for t in axes[4].get_yticklabels() if t.get_text() == "FGW .50 / P2-c")
    allowed_labels = [_bounds_px(fig, label_before)]
    rects = [[*ax.bbox.p0, *ax.bbox.p1] for ax in axes[:3]]
    colorbar = [ax for ax in fig.axes if ax not in axes][0]
    rects.append([*colorbar.bbox.p0, *colorbar.bbox.p1])
    refined = _refine(fig, axes, arrays, rendered, nearest)
    base.frozen._write(run / "qa/artist_readback.json", _verify(fig, axes, arrays, refined))
    label_after = next(t for t in axes[4].get_yticklabels() if t.get_text() == "FGW 0.50 / P2-c")
    allowed_labels.append(_bounds_px(fig, label_after))
    png = _png(fig)
    (run / "figure_preview.png").write_bytes(png)
    current = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    base.frozen._write(
        run / "qa/pixel_lock.json", _pixel_lock(original, current, rects, allowed_labels)
    )
    old_height = base.prior.text_qa.HEIGHT
    try:
        base.prior.text_qa.HEIGHT = HEIGHT
        bounds = base.prior.text_qa.text_bounds(fig)
    finally:
        base.prior.text_qa.HEIGHT = old_height
    base.frozen._write(run / "qa/text_bounds.json", bounds)
    assert bounds["status"] == "PASS", bounds["overlaps"]
    base.frozen.require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=["a", "b", "c", "d", "e_mean", "e_ratio"],
        row_groups=[{"id": "spatial", "panels": ["a", "b", "c"]}],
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
        base.frozen.file_digest(base.frozen.FROZEN / p) == h
        for p, h in base.frozen.EXPECTED.items()
    )
    base.frozen._write(
        run / "source_identity.json",
        {
            "baseline": str(BASELINE.relative_to(ROOT)),
            "baseline_outputs": original_manifest["outputs"],
            "data_directory": str(base.frozen.FROZEN.relative_to(ROOT)),
            "data_files": base.frozen.EXPECTED,
            "arrays": identities,
            "nearest_cell_index": base.frozen._array_record(nearest),
            "code": {
                str(Path(str(m.__file__)).relative_to(ROOT)): base.frozen.file_digest(
                    Path(str(m.__file__))
                )
                for m in [base, base.frozen, base.prior, base.prior.text_qa]
            },
        },
    )
    base.frozen._write(
        run / "design_contract.json",
        {
            "size_mm": [WIDTH, HEIGHT],
            "archetype": "locked image plate plus quantification",
            "scientific_question": "Saved geometry objective versus structural-reference error",
            "change_scope": "Map texture, source colormap, error stroke, one leading zero",
            "cell_rendering": {
                "area_pt2": CELL_AREA,
                "alpha": CELL_ALPHA,
                "uniform_rgb_multiplier": CELL_VALUE,
            },
            "context_alpha": SUPPORT_ALPHA,
            "no_synthetic_texture": True,
            "quantitative_data": str((BASELINE / "display_data.json").relative_to(ROOT)),
            "statistical_panels": "Pixel locked except one method label",
            "atlas_role": "STalign transfer for display only; no independent anatomical truth",
        },
    )
    base.frozen._write(
        run / "qa/delivery_checks.json",
        {
            "data_preservation": "PASS",
            "tools": checks,
            "legend_layout_and_lower_panels": "PASS, pixel verified",
        },
    )
    plt.close(fig)
    print(json.dumps({"run": str(run), "checks": checks}))


if __name__ == "__main__":
    main()
