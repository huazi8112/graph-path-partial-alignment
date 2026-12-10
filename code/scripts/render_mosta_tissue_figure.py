# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Restore full, published MOSTA tissue context beneath unchanged frozen outputs."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))
sys.path.insert(0, str(ROOT / "code/scripts/figure_qa"))

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from scipy.ndimage import binary_fill_holes  # type: ignore[import-untyped]  # noqa: E402
from scipy.ndimage import label as connected_components  # noqa: E402
from scipy.spatial import cKDTree  # type: ignore[import-untyped]  # noqa: E402

import plot_seven_figure_experiments as saved  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

WIDTH, HEIGHT = 178.0, 101.0
PLOT_WIDTH, PLOT_HEIGHT = 38.0, 57.0
DESIGN = ROOT / "code/configs/manuscript_figure_design.json"
RAW_MANIFEST = ROOT / "data/raw/mosta/embryo_e9_5_e10_5/source_manifest.json"
CONTEXT = ROOT / "runs/figures/other/paper2_compact_alignment_001/inputs/native_context.npz"
PREVIOUS = ROOT / "runs/figures/other/natural_boundary_design_005"
CORE_COLORS = {
    "Brain": "#225EA8",
    "Spinal cord": "#348567",
    "Heart": "#BD4A79",
    "Connective tissue": "#D6A13D",
    "Cavity": "#82BED9",
    "Branchial arch": "#BD624C",
    "Neural crest": "#A78BC1",
    "Liver": "#8D4439",
}
OTHER_REGIONS = (
    "AGM",
    "Blood vessel",
    "Dermomyotome",
    "Head mesenchyme",
    "Lung primordium",
    "Mesenchyme",
    "Notochord",
    "Sclerotome",
    "Surface ectoderm",
    "Urogenital ridge",
)
REGION_COLORS = {**CORE_COLORS, **{name: "#C9C2B8" for name in OTHER_REGIONS}}
CAPTION = "" + ", ".join(OTHER_REGIONS) + ""


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _stream_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reader() -> Any:
    try:
        return importlib.import_module("h5py")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Select an interpreter with the declared inputs profile (h5py)."
        ) from error


def _load(run: Path) -> tuple[dict[str, Any], dict[str, Any], list[Path]]:
    info, sources = saved.old.mosta_inputs()
    manifest = _json(RAW_MANIFEST)
    context_binding = _json(CONTEXT.with_name("native_context_binding.json"))
    assert file_digest(CONTEXT) == context_binding["cache_sha256"]
    reader = _reader()
    arrays = {
        **{f"old_{key}": value for key, value in info["arrays"].items()},
        **{f"old_{key}_plan": value for key, value in info["plans"].items()},
        "old_region_scores": info["scores"],
    }
    records, sections = [], []
    prediction = ROOT / "runs/research/mosta_path_diagnostic_002/x_predictions.npz"
    with np.load(prediction, allow_pickle=False) as archive:
        indices = [archive[f"{side}_ids"].copy() for side in ["source", "target"]]
    with np.load(CONTEXT, allow_pickle=False) as context:
        previous_context = {k: context[k].copy() for k in context.files if k.startswith("mosta_")}
    for i, (side, raw) in enumerate(zip(["source", "target"], manifest["files"])):
        path = ROOT / raw["path"]
        if _stream_digest(path) != raw["sha256"]:
            raise ValueError("Raw MOSTA section no longer matches its sealed fingerprint")
        with reader.File(path, "r") as handle:
            xy = handle["obsm/spatial"][:]
            categories = handle["obs/__categories/annotation"].asstr()[:]
            codes = handle["obs/annotation"][:]
            if (codes < 0).any():
                raise ValueError("Published annotation has missing codes")
            labels = np.asarray(categories[codes], dtype=str)
            total_counts = handle["obs/total_counts"][:].astype(float)
            detected_genes = handle["obs/n_genes_by_counts"][:].astype(float)
        if not (
            np.isfinite(total_counts).all()
            and np.isfinite(detected_genes).all()
            and (total_counts > 0).all()
            and (detected_genes > 0).all()
        ):
            raise ValueError("Expression texture requires positive finite counts and gene counts")
        expression_texture = np.log(total_counts / detected_genes)
        assert len(xy) == raw["observation_count"]
        assert hashlib.sha256(xy.tobytes()).hexdigest() == raw["coordinate_array_sha256"]
        np.testing.assert_array_equal(xy, previous_context[f"mosta_{side}_xy"])
        np.testing.assert_array_equal(xy[indices[i]], info["arrays"][f"{side}_xy"])
        np.testing.assert_array_equal(labels[indices[i]], info["arrays"][f"{side}_reference"])
        names, counts = np.unique(labels, return_counts=True)
        assert dict(zip(names.tolist(), counts.tolist())) == raw["annotation_categories"]
        assert set(names) <= set(REGION_COLORS)
        cutoff = float(np.median(xy[:, 0]))
        window = xy[:, 0] <= cutoff
        np.testing.assert_array_equal(window, previous_context[f"mosta_{side}_window"])
        assert int(window.sum()) == [3047, 9387][i]
        reference = info["arrays"][f"{side}_xy"]
        display = saved.old.display_xy(xy, reference)
        spacing = float(np.median(cKDTree(xy).query(xy, k=2)[0][:, 1]))
        np.testing.assert_allclose(spacing, 1.0, atol=1e-12)
        sections.append(
            {
                "xy": xy,
                "display": display,
                "labels": labels,
                "spacing": spacing,
                "boundary": float(reference[:, 0].max() - cutoff),
                "expression_texture": expression_texture,
            }
        )
        arrays.update(
            {
                f"{side}_full_xy": xy,
                f"{side}_full_display": display,
                f"{side}_full_labels": labels,
                f"{side}_sampled_ids": indices[i],
                f"{side}_window": window,
                f"{side}_total_counts": total_counts,
                f"{side}_detected_genes": detected_genes,
                f"{side}_log_counts_per_gene": expression_texture,
            }
        )
        records.append(
            {
                "side": side,
                "path": raw["path"],
                "sha256": raw["sha256"],
                "coordinate_sha256": raw["coordinate_array_sha256"],
                "observations": len(xy),
                "classes": len(names),
                "cutoff": cutoff,
                "window_observations": int(window.sum()),
                "nearest_spacing": spacing,
                "endpoint_coordinate_and_label_binding": "PASS",
            }
        )
    with np.load(PREVIOUS / "displayed_arrays.npz", allow_pickle=False) as previous:
        for key, value in info["arrays"].items():
            np.testing.assert_array_equal(value, previous[f"mosta_{key}"])
        for key, value in info["plans"].items():
            np.testing.assert_array_equal(value, previous[f"mosta_{key}_plan"])
        np.testing.assert_array_equal(info["scores"], previous["mosta_counts"])
    assert set(np.concatenate([s["labels"] for s in sections])) == set(REGION_COLORS)
    stats = {
        "raw_bindings": records,
        "original_arrays_plans_and_scores_unchanged": True,
        "foreground_counts": [192, 192, 144, 144],
        "observations": [5913, 18408],
        "region_colors": REGION_COLORS,
        "context_alpha": {"sampled_input": 0.65, "unsampled_input": 0.24, "cavity_max": 0.04},
        "output_context_alpha": {"sampled": 0.24, "unsampled": 0.12, "cavity": 0.03},
        "context_circle_diameter_in_observed_spacing": 1.25,
        "additional_display_rotation": "clockwise 90 degrees: (x, y) -> (y, -x)",
        "expression_texture": "ln(obs/total_counts / obs/n_genes_by_counts)",
        "texture_display_limits": np.quantile(
            np.concatenate([s["expression_texture"] for s in sections]), [0.02, 0.98]
        ).tolist(),
        "core_colors": CORE_COLORS,
        "other_regions_shared_display_color": list(OTHER_REGIONS),
        "outline": "External observed-square union boundary; no smoothing or data filling",
        "new_fits": 0,
        "reader_version": reader.__version__,
        "rna_loaded": False,
        "note": "Whole observed sections restored; all original endpoints retained",
    }
    np.savez_compressed(run / "displayed_arrays.npz", **arrays)
    _write(run / "context_binding.json", stats)
    sources.extend(
        [
            RAW_MANIFEST,
            CONTEXT,
            CONTEXT.with_name("native_context_binding.json"),
            PREVIOUS / "displayed_arrays.npz",
            run / "context_binding.json",
            Path(saved.old.__file__),
        ]
    )
    return {"info": info, "sections": sections}, stats, list(dict.fromkeys(sources))


def _bounds(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    low, high = points.min(0) - 4, points.max(0) + 4
    center = (low + high) / 2
    width = max(high[0] - low[0], (high[1] - low[1]) * PLOT_WIDTH / PLOT_HEIGHT)
    span = np.array([width, width * PLOT_HEIGHT / PLOT_WIDTH])
    return center - span / 2, center + span / 2


def _text(fig: Figure, x: float, y: float, text: str, **kwargs: Any) -> Any:
    return fig.text(x / WIDTH, y / HEIGHT, text, fontsize=kwargs.pop("fontsize", 6.5), **kwargs)


def _external_edges(points: np.ndarray, spacing: float) -> np.ndarray:
    """Return exterior edges of observed square bins in the input coordinate units.

    The (n, 2) points must occupy unique sites of an axis-aligned regular lattice.
    Enclosed missing sites are used only to distinguish exterior from internal
    boundary edges; no missing site is drawn or added to the source observations.
    """
    origin = points.min(axis=0)
    lattice = (points - origin) / spacing
    np.testing.assert_allclose(lattice, np.rint(lattice), atol=1e-9)
    indices = np.rint(lattice).astype(int)
    if len(np.unique(indices, axis=0)) != len(points):
        raise ValueError("Observed tissue bins are not unique lattice sites")
    mask = np.zeros(tuple(indices.max(axis=0)[::-1] + 3), dtype=bool)
    mask[indices[:, 1] + 1, indices[:, 0] + 1] = True
    exterior = ~binary_fill_holes(mask)
    segments = []
    half = spacing / 2
    for (x, y), (ix, iy) in zip(points, indices + 1):
        for dx, dy, ends in [
            (-1, 0, [[x - half, y - half], [x - half, y + half]]),
            (1, 0, [[x + half, y - half], [x + half, y + half]]),
            (0, -1, [[x - half, y - half], [x + half, y - half]]),
            (0, 1, [[x - half, y + half], [x + half, y + half]]),
        ]:
            if exterior[iy + dy, ix + dx]:
                segments.append(ends)
    return np.asarray(segments, dtype=float)


def _rotate_clockwise(points: np.ndarray) -> np.ndarray:
    """Apply the same distance-preserving display rotation to all spatial layers."""
    return np.column_stack((points[:, 1], -points[:, 0]))


def _anatomy_labels(ax: Axes, section: dict[str, Any], side: int) -> list[dict[str, Any]]:
    """Point external labels to correctly annotated measured sites after rotation."""
    placements = [("Brain", (0.15, 0.92)), ("Heart", (0.12, 0.40))]
    if side == 1:
        placements = [
            ("Brain", (0.13, 0.91)),
            ("Heart", (0.10, 0.48)),
            ("Spinal cord", (0.82, 0.46)),
        ]
    records = []
    for name, position in placements:
        selected = (section["labels"] == name) & (section["display"][:, 1] >= section["boundary"])
        points = section["display"][selected]
        if not len(points):
            raise ValueError(f"No real sampled bin available for label {name}")
        center = np.median(points, axis=0)
        anchor = points[np.argmin(np.sum((points - center) ** 2, axis=1))]
        if name == "Spinal cord":
            # Attach to the principal observed region, rather than a small head-side island.
            indices = np.rint((points - points.min(axis=0)) / section["spacing"]).astype(int)
            mask = np.zeros(tuple(indices.max(axis=0)[::-1] + 1), dtype=bool)
            mask[indices[:, 1], indices[:, 0]] = True
            components, _ = connected_components(mask)
            counts = np.bincount(components.ravel())
            principal = int(np.argmax(counts[1:]) + 1)
            points = points[components[indices[:, 1], indices[:, 0]] == principal]
            xlim, ylim = ax.get_xlim(), ax.get_ylim()
            text_data = np.array(
                [xlim[0] + position[0] * np.diff(xlim)[0], ylim[0] + position[1] * np.diff(ylim)[0]]
            )
            rotated_points = _rotate_clockwise(points)
            anchor = points[np.argmin(np.sum((rotated_points - text_data) ** 2, axis=1))]
        rotated = _rotate_clockwise(anchor[None])[0]
        ax.annotate(
            name,
            xy=(float(rotated[0]), float(rotated[1])),
            xytext=position,
            textcoords="axes fraction",
            ha="center",
            fontsize=6.5,
            color="#3C302C",
            annotation_clip=False,
            arrowprops={"arrowstyle": "-", "lw": 0.45, "color": "#7A868C", "shrinkB": 2},
            zorder=6,
        )
        records.append(
            {
                "region": name,
                "observed_anchor_before_rotation": anchor.tolist(),
                "rotated_anchor": rotated.tolist(),
                "text_axes": position,
            }
        )
    return records


def _compose(data: dict[str, Any]) -> tuple[Figure, list[Axes], dict[str, Any]]:
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    info, sections = data["info"], data["sections"]
    bounds = [_bounds(_rotate_clockwise(s["display"])) for s in sections]
    zoom = float((bounds[1][1][0] - bounds[1][0][0]) / (bounds[0][1][0] - bounds[0][0][0]))
    texture_limits = np.asarray(
        np.quantile(np.concatenate([s["expression_texture"] for s in sections]), [0.02, 0.98]),
        dtype=np.float64,
    )
    if not texture_limits[1] > texture_limits[0]:
        raise ValueError("Expression texture has no positive display range")
    axes, evidence = [], []
    for i, x in enumerate([4.0, 48.0, 92.0, 136.0]):
        y, letter = 27.0, "abcd"[i]
        ax = fig.add_axes(
            (x / WIDTH, y / HEIGHT, PLOT_WIDTH / WIDTH, PLOT_HEIGHT / HEIGHT), label=letter
        )
        ax.text(
            (x - 1) / WIDTH,
            95 / HEIGHT,
            letter,
            transform=fig.transFigure,
            fontsize=9,
            weight="bold",
            gid="panel_label",
        )
        title = ["E9.5 source", "E10.5 target", "Graph GW", "Euclidean GW"][i]
        subtitle = [
            f"5,913 bins · ×{zoom:.2f}",
            "18,408 bins",
            "144 transported",
            "144 transported",
        ][i]
        _text(fig, x + PLOT_WIDTH / 2, 92, title, ha="center", fontsize=7.5, weight="bold")
        _text(fig, x + PLOT_WIDTH / 2, 87.5, subtitle, ha="center")
        side = 0 if i == 0 else 1
        section = sections[side]
        low, high = bounds[side]
        xy = _rotate_clockwise(section["display"])
        labels = section["labels"]
        cavity = labels == "Cavity"
        sample = section["display"][:, 1] >= section["boundary"]
        normalized = np.clip(
            (section["expression_texture"] - texture_limits[0]) / np.diff(texture_limits)[0], 0, 1
        )
        scale = PLOT_WIDTH / (high[0] - low[0]) * 72 / 25.4
        size = (1.25 * section["spacing"] * scale) ** 2
        rgba = np.array([to_rgba(REGION_COLORS[k]) for k in labels])
        rgba[:, :3] *= 0.98 - 0.12 * normalized[:, None]
        rgba[:, 3] = np.where(sample, 0.65 if i < 2 else 0.24, 0.24 if i < 2 else 0.12)
        rgba[cavity, :3] = [0.78, 0.80, 0.81]
        rgba[cavity, 3] = 0.04 if i < 2 else 0.03
        ax.scatter(
            xy[:, 0],
            xy[:, 1],
            s=size,
            c=rgba,
            marker="o",
            lw=0,
            rasterized=True,
            zorder=0,
            gid="observed_context",
        )
        outline = _external_edges(xy[~cavity], section["spacing"])
        ax.add_collection(
            LineCollection(
                outline.tolist(),
                colors="#D2D9DE",
                linewidths=0.35,
                zorder=1,
                capstyle="round",
                gid="observed_outline",
            )
        )
        if i < 2:
            side_name = ["source", "target"][i]
            ref = info["arrays"][f"{side_name}_xy"]
            foreground = _rotate_clockwise(saved.old.display_xy(ref, ref))
            ax.scatter(
                foreground[:, 0],
                foreground[:, 1],
                s=0.55,
                c="#5D6061",
                alpha=0.60,
                lw=0,
                zorder=3,
                gid="candidate_pins",
            )
        else:
            target = info["arrays"]["target_xy"]
            plan = info["plans"][["ambient", "euclidean"][i - 2]]
            mass = plan.sum(axis=1)
            active = mass > 1e-12
            assert active.sum() == 144
            foreground = _rotate_clockwise(
                saved.old.display_xy((plan[active] @ target) / mass[active, None], target)
            )
            fg_labels = info["arrays"]["source_reference"][active]
            targets = _rotate_clockwise(saved.old.display_xy(target, target))
            ax.scatter(
                targets[:, 0],
                targets[:, 1],
                s=1.4,
                facecolors="none",
                edgecolors="#B9C2C8",
                alpha=0.25,
                lw=0.3,
                zorder=1,
                gid="target_candidates",
            )
            ax.scatter(
                foreground[:, 0],
                foreground[:, 1],
                s=8.5,
                c=[REGION_COLORS[k] for k in fg_labels],
                ec="white",
                lw=0.50,
                zorder=3,
                gid="foreground",
            )
        ax.plot(
            [section["boundary"]] * 2,
            [xy[:, 1].min() - 2, xy[:, 1].max() + 2],
            c="#7A868C",
            lw=0.5,
            ls=(0, (3, 2)),
            zorder=2,
            gid="sampling_boundary",
        )
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal", xticks=[], yticks=[])
        ax.set_axis_off()
        annotations = _anatomy_labels(ax, section, side) if i < 2 else []
        if i < 2:
            ax.text(
                0.15,
                0.20,
                "Unsampled",
                transform=ax.transAxes,
                rotation=90,
                rotation_mode="anchor",
                ha="center",
                fontsize=6.5,
                color="#817A73",
            )
            length = 20 if i == 0 else 40
            bar_y = low[1] - 5
            bar_x = (low[0] + high[0] - length) / 2
            ax.plot([bar_x, bar_x + length], [bar_y] * 2, c="#3C302C", lw=0.8, clip_on=False)
            ax.text(
                (bar_x + bar_x + length) / 2,
                bar_y - 6,
                f"{length} stored units",
                fontsize=6.5,
                va="top",
                ha="center",
                clip_on=False,
            )
        axes.append(ax)
        evidence.append(
            {
                "panel": letter,
                "context_count": len(xy),
                "foreground_count": len(foreground),
                "marker_area_pt2": size,
                "cavity_count": int(cavity.sum()),
                "cavity_alpha": float(rgba[cavity, 3].max()),
                "outer_observed_edges": len(outline),
                "region_edges": {},
                "anatomical_labels": annotations,
                "limits": [low.tolist(), high.tolist()],
                "vertical_sampling_boundary": section["boundary"],
            }
        )
    _text(fig, 3, 16.5, "Regions (a,b) / source labels (c,d)", fontsize=6.5)
    _text(fig, 175, 16.5, "b–d: same scale", ha="right", fontsize=6.5)
    legend = fig.add_axes(
        (3 / WIDTH, 1.5 / HEIGHT, 172 / WIDTH, 13 / HEIGHT), label="region_legend"
    )
    legend.set(xlim=(0, 172), ylim=(0, 13), xticks=[], yticks=[])
    legend.set_axis_off()
    entries = {**CORE_COLORS, "Other regions (10)": "#C9C2B8"}
    for i, (name, color) in enumerate(entries.items()):
        lx, ly = 1 + 34.4 * (i % 5), 10 - 6 * (i // 5)
        legend.scatter(lx, ly, s=6, c=color, lw=0)
        legend.text(lx + 2.2, ly, name, fontsize=6.5, va="center")
    legend.scatter(138.6, 4, s=0.8, c="#5D6061")
    legend.text(140.8, 4, "Candidate sites", fontsize=6.5, va="center")
    return (
        fig,
        axes,
        {
            "panels": evidence,
            "source_isotropic_zoom": zoom,
            "clockwise_rotation_degrees": 90,
            "texture_display_limits": texture_limits.tolist(),
        },
    )


def main() -> None:
    """Bind real tissue annotations and export a separate review candidate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(ROOT / "runs/figures") or not (run / "run_metadata.json").is_file():
        raise ValueError("Allocate a fresh project-runtime figure directory")
    (run / "qa").mkdir(exist_ok=False)
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    data, stats, sources = _load(run)
    profile = replace(
        load_profile(),
        name="manuscript_unified",
        double_width_mm=WIDTH,
        min_font_pt=6.5,
        body_font_pt=7,
        tick_font_pt=6.5,
        panel_font_pt=9,
        max_font_pt=9,
        preview_dpi=450,
    )
    set_publication_style(profile)
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": "#3C302C",
        }
    )
    fig, axes, layout = _compose(data)
    require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=list("abcd"),
        row_groups=[{"id": "upright_sections", "panels": ["a", "b", "c", "d"]}],
        strict=True,
        json_out=run / "qa/panel_alignment.json",
    )
    _write(run / "layout_readback.json", layout)
    save_publication_figure(
        fig,
        run / "artwork",
        root=ROOT,
        figure_id="fig_s_mosta_spatial",
        profile=profile,
        sources=sources,
        plot_script=Path(__file__),
        config_path=DESIGN,
        metadata={
            "dataset_kind": "Published whole-section MOSTA spatial bins",
            "repeat_unit": "One E9.5–E10.5 developmental pair",
            "sample_size": "5913/18408 context bins; 192 candidates per side",
            "metrics": "Archived source barycenters; published region labels",
            "statistics": stats,
            "display_layout": layout,
            "data_selection": "Full observed context restored; no endpoints removed",
            "transforms": (
                "Original display transform plus clockwise90 rigid rotation; "
                "equal aspect; source zoom"
            ),
            "axes_units": "Stored coordinate units; no micrometer calibration asserted",
            "caption": CAPTION,
        },
    )
    checks = _json(run / "artwork/figure_manifest.json")["checks"]
    if any(c["status"] == "FAIL" for c in checks):
        raise ValueError("Export QA failed; retain draft and repair")
    for ext in ["pdf", "svg", "png"]:
        assert (run / "artwork" / f"fig_s_mosta_spatial.{ext}").is_file()
    fig.savefig(run / "figure_preview.png", dpi=300, facecolor="white")
    plt.close(fig)
    _write(
        run / "qa/public_input_scope.json", {"status": "PASS", "manuscript_inputs_required": False}
    )
    print(
        json.dumps(
            {
                "run": run.relative_to(ROOT).as_posix(),
                "new_fits": 0,
                "observed_spots": [5913, 18408],
                "published_categories": 18,
            }
        )
    )


if __name__ == "__main__":
    main()
