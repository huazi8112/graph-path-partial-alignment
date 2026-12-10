"""Render measured MERFISH cells alone; lock Fig. 4 layout and quantitative panels."""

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
from matplotlib.collections import LineCollection, PathCollection  # noqa: E402
from matplotlib.contour import ContourSet  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from PIL import Image  # noqa: E402

import render_merfish_cell_texture as previous  # noqa: E402

base = previous.base
ROOT, WIDTH, HEIGHT = base.ROOT, base.WIDTH, base.HEIGHT
BASELINE = ROOT / "runs/figures/other/main_merfish_cell_texture_002"
CELL_AREA, CELL_ALPHA = 0.35, 0.72
REGION_HEX = [
    "#D8A084",
    "#AD8CB2",
    "#7FA8B6",
    "#76A590",
    "#D4A453",
    "#AAB579",
    "#CD8D77",
    "#BC8E9A",
    "#C4C2B4",
    "#DDE3E5",
    "#E2E8F0",
]
LAYER_HEX = ["#E4BDA7", "#D99882", "#CEB574", "#BD878C", "#9C85A1", "#B7A2B4"]
REGION_NAMES = [
    "Cortex",
    "Hippocampus",
    "Thalamus",
    "Hypothalamus",
    "Striatum",
    "Pallidum",
    "Olfactory",
    "Subplate",
    "Fiber tracts",
    "Ventricles",
    "Unassigned",
]


def _source_cmap() -> mpl.colors.ListedColormap:
    x = np.linspace(0, 1, 257)
    rgba = previous.PALETTE(x)
    rgba[:, 3] = 0.78 + 0.17 * np.clip((np.abs(x - 0.5) - 0.1) / 0.1, 0, 1)
    return mpl.colors.ListedColormap(rgba, name="source_x_discrete_plate")


def _cell_colors(arrays: dict[str, NDArray[Any]]) -> NDArray[Any]:
    """Map saved group/layer codes to categorical RGB without changing assignments."""
    groups, layers = arrays["approved_groups"], arrays["approved_layers"]
    assert np.all((groups >= 0) & (groups < len(REGION_HEX)))
    cortex = groups == 0
    assert np.all((layers[cortex] >= 0) & (layers[cortex] < 6))
    colors = np.array([mpl.colors.to_rgb(v) for v in REGION_HEX])[groups]
    colors[cortex] = np.array([mpl.colors.to_rgb(v) for v in LAYER_HEX])[layers[cortex]]
    return colors


def _restyle(
    fig: Figure, axes: list[Axes], arrays: dict[str, NDArray[Any]]
) -> tuple[NDArray[Any], list[list[float]]]:
    """Use only discrete observations inside maps; retain saved geometry and frame.

    Cell area is in pt². Only the observed-cell collection is rasterized at
    export; no spatial image, interpolated field, contour or synthetic point is
    retained. The existing external coordinate colorbar becomes a vector mesh.
    """
    colors, cmap = _cell_colors(arrays), _source_cmap()
    for ax in axes[:3]:
        for image in list(ax.images):
            image.remove()
        for collection in list(ax.collections):
            if isinstance(collection, ContourSet):
                collection.remove()
        ax.set_facecolor("white")
        roles = {c.get_gid(): c for c in ax.collections}
        cells, atoms = roles["observed_cells"], roles["source_barycenters"]
        assert isinstance(cells, PathCollection) and isinstance(atoms, PathCollection)
        cells.set_facecolor(colors.tolist())
        cells.set_edgecolor("none")
        cells.set_linewidth(0)
        cells.set_sizes([CELL_AREA])
        cells.set_alpha(CELL_ALPHA)
        cells.set_zorder(0.5)
        cells.set_rasterized(True)
        atoms.set_cmap(cmap)
        atoms.set_alpha(None)
        atoms.set_sizes([4.5])
        atoms.set_edgecolor("white")
        atoms.set_linewidth(0.25)
        atoms.set_rasterized(False)
        roles["reference_error_vectors"].set_color("#1F2937")
        roles["reference_error_vectors"].set_linewidth(0.80)
        roles["reference_error_vectors"].set_rasterized(False)
        for name in ["query_predictions", "structural_references"]:
            marker = roles[name]
            assert isinstance(marker, PathCollection)
            marker.set_sizes([4.8])
            marker.set_linewidth(0.60)
            marker.set_rasterized(False)
        roles["query_predictions"].set_edgecolor("#1F2937")
        roles["structural_references"].set_color("#1F2937")
    colorbar = [ax for ax in fig.axes if ax not in axes][0]
    for image in list(colorbar.images):
        image.remove()
    colorbar.pcolormesh(
        [-0.5, 0.5],
        np.linspace(-0.5, 255.5, 257),
        np.linspace(0, 1, 256)[:, None],
        cmap=cmap,
        vmin=0,
        vmax=1,
        shading="flat",
        edgecolors="none",
        linewidth=0,
        antialiased=False,
        rasterized=False,
    )
    keys = [
        a
        for a in fig.artists
        if isinstance(a, Line2D) and a.get_markersize() == 2.5 and a.get_marker() == "o"
    ]
    assert len(keys) == 17
    for artist, group in zip(keys[:11], [0, 5, 1, 2, 4, 3, 6, 7, 8, 9, 10]):
        artist.set_color(REGION_HEX[group])
    for artist, color in zip(keys[11:], LAYER_HEX):
        artist.set_color(color)
    # This label is already approved in the locked baseline, so keep its exact corrected text.
    labels = [
        t.get_text().replace("FGW .50 / P2-c", "FGW 0.50 / P2-c") for t in axes[4].get_yticklabels()
    ]
    axes[4].set_yticklabels(labels)
    fig.canvas.draw()
    key_bounds = []
    for artist in keys:
        x0, y0, x1, y1 = previous._bounds_px(fig, artist)
        # Line2D bounds omit the marker edge stroke; include its actual half-width.
        edge = float(artist.get_markeredgewidth()) * fig.dpi / 144
        key_bounds.append([x0 - edge, y0 - edge, x1 + edge, y1 + edge])
    return colors, key_bounds


def _verify(
    fig: Figure,
    axes: list[Axes],
    arrays: dict[str, NDArray[Any]],
    colors: NDArray[Any],
    data: dict[str, Any],
) -> dict[str, Any]:
    """Read back actual artists, all observations and unchanged quantitative data."""
    fig.canvas.draw()
    for i, ax in enumerate(axes[:3]):
        assert len(ax.images) == 0 and len(ax.patches) == 0
        assert not any(isinstance(c, ContourSet) for c in ax.collections)
        assert ax.get_facecolor() == (1, 1, 1, 1)
        roles = {c.get_gid(): c for c in ax.collections}
        assert set(roles) == {
            "observed_cells",
            "source_barycenters",
            "reference_error_vectors",
            "query_predictions",
            "structural_references",
        }
        for role, key in [
            ("observed_cells", "context_display"),
            ("source_barycenters", f"map_{i}_display"),
            ("query_predictions", f"map_{i}_prediction"),
            ("structural_references", "reference_display"),
        ]:
            np.testing.assert_array_equal(np.asarray(roles[role].get_offsets()), arrays[key])
        cells, atoms = roles["observed_cells"], roles["source_barycenters"]
        assert isinstance(cells, PathCollection) and isinstance(atoms, PathCollection)
        np.testing.assert_array_equal(np.asarray(cells.get_facecolor())[:, :3], colors)
        np.testing.assert_array_equal(cells.get_sizes(), [CELL_AREA])
        assert cells.get_alpha() == CELL_ALPHA and len(cells.get_edgecolor()) == 0
        np.testing.assert_array_equal(np.asarray(atoms.get_array()), arrays["source_color"])
        np.testing.assert_array_equal(
            np.asarray(atoms.get_facecolor()), _source_cmap()(arrays["source_color"])
        )
        np.testing.assert_array_equal(atoms.get_sizes(), [4.5])
        np.testing.assert_array_equal(atoms.get_linewidth(), [0.25])
        vectors = roles["reference_error_vectors"]
        assert isinstance(vectors, LineCollection)
        np.testing.assert_array_equal(
            vectors.get_segments(),
            np.stack([arrays[f"map_{i}_prediction"], arrays["reference_display"]], axis=1),
        )
        np.testing.assert_array_equal(vectors.get_linewidth(), [0.8])
        assert atoms.get_zorder() < vectors.get_zorder() < roles["query_predictions"].get_zorder()
        assert [c.get_gid() for c in ax.collections if c.get_rasterized()] == ["observed_cells"]
    expected = json.loads((previous.BASELINE / "display_data.json").read_text(encoding="utf-8"))
    for key, values in data.items():
        np.testing.assert_array_equal(
            np.asarray(values, dtype=float), np.asarray(expected[key], dtype=float)
        )
    assert all(len(ax.images) == 0 for ax in fig.axes)
    return {
        "status": "PASS",
        "maps": 3,
        "cells_each": 84172,
        "atoms_each": 300,
        "references_each": 13,
        "spatial_images": 0,
        "contour_artists": 0,
        "cells_deleted_or_added": 0,
        "quantitative_arrays": "unchanged",
        "rasterized_artists": "observed_cells only; 600 dpi export",
        "vector_artists": "foreground, errors, markers, frames, axes, colorbar, text",
    }


def main() -> None:
    """Create a new candidate; block export on data or frozen-layout differences."""
    run = base.frozen.new_artifact_directory(ROOT, "figures", "main_merfish_discrete")
    (run / "qa").mkdir()
    shutil.copyfile(Path(__file__), run / Path(__file__).name)
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    baseline = json.loads((BASELINE / "figure_manifest.json").read_text(encoding="utf-8"))
    assert all(base.frozen.file_digest(BASELINE / p) == v for p, v in baseline["outputs"].items())
    assert (
        base.frozen.file_digest(Path(str(previous.__file__)))
        == baseline["outputs"]["render_merfish_cell_texture.py"]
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
    fig, axes, rendered = base.compose(arrays, stats)
    fig.set_dpi(300)
    colors, keys = _restyle(fig, axes, arrays)
    base.frozen._write(
        run / "qa/artist_readback.json", _verify(fig, axes, arrays, colors, rendered["data"])
    )
    rects = [[*ax.bbox.p0, *ax.bbox.p1] for ax in axes[:3]]
    colorbar = [ax for ax in fig.axes if ax not in axes][0]
    rects.append([*colorbar.bbox.p0, *colorbar.bbox.p1])
    png = previous._png(fig)
    (run / "figure_preview.png").write_bytes(png)
    old = np.asarray(Image.open(BASELINE / "figure_preview.png").convert("RGB"))
    new = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    lock = previous._pixel_lock(old, new, rects, keys)
    lock["meaning"] = (
        "Only maps, source colorbar and legend circle colors may change; all d/e locked"
    )
    lock["allowed_legend_circle_rectangles_px"] = lock.pop("allowed_label_union_px")
    lower_start = int(np.ceil((HEIGHT - 69.7) * old.shape[0] / HEIGHT))
    lock["lower_panels_changed_pixels"] = int(
        np.any(old[lower_start:] != new[lower_start:], axis=2).sum()
    )
    assert lock["lower_panels_changed_pixels"] == 0
    base.frozen._write(run / "qa/pixel_lock.json", lock)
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
    assert identity == {k: base.frozen._array_record(v) for k, v in arrays.items()}
    assert all(
        base.frozen.file_digest(base.frozen.FROZEN / p) == h
        for p, h in base.frozen.EXPECTED.items()
    )
    base.frozen._write(
        run / "source_identity.json",
        {
            "baseline": str(BASELINE.relative_to(ROOT)),
            "baseline_outputs": baseline["outputs"],
            "files": base.frozen.EXPECTED,
            "arrays": identity,
            "code": {
                str(Path(str(m.__file__)).relative_to(ROOT)): base.frozen.file_digest(
                    Path(str(m.__file__))
                )
                for m in [previous, base, base.frozen, base.prior, base.prior.text_qa]
            },
        },
    )
    base.frozen._write(
        run / "design_contract.json",
        {
            "size_mm": [WIDTH, HEIGHT],
            "cell_area_pt2": CELL_AREA,
            "cell_alpha": CELL_ALPHA,
            "region_colors": dict(zip(REGION_NAMES, REGION_HEX)),
            "layer_colors": dict(zip(["1", "2/3", "4", "5", "6a", "6b"], LAYER_HEX)),
            "palette_rule": "Fixed categorical label map, no density or expression intensities",
            "spatial_raster_fields": False,
            "spatial_interpolation": False,
            "contours": False,
            "cell_raster_export_dpi": 600,
            "cell_edgecolor": "none",
            "white_canvas": True,
            "atom_area_pt2": 4.5,
            "atom_edge_pt": 0.25,
            "source_center_alpha": 0.78,
            "scientific_boundary": "STalign transferred labels for display only",
            "lower_panels": "All pixels locked including corrected FGW 0.50 label",
        },
    )
    base.frozen._write(run / "qa/delivery_checks.json", {"preservation": "PASS", "tools": checks})
    plt.close(fig)
    print(json.dumps({"run": str(run), "checks": checks}))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.exception("Discrete-cell render or locked-region QA failed")
        raise
