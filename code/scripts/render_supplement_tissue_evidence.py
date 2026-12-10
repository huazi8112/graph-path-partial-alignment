# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Redraw S4/S8/S13 from sealed inputs; no fitting, reference scoring or adoption.

Only measured tissue scatter is rasterized. Barycentric display coordinates use
the original saved coupling and original display formula; archived landmark
predictions, errors, coverage and aggregate scores are read without rescoring.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, TypeAlias

from project_runtime import new_artifact_directory, prepare_runtime, project_root

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
    validate_figure,
)

Array: TypeAlias = NDArray[Any]
WIDTH = 178.0
INK, SECONDARY, FRAME = "#111827", "#475569", "#1F2937"
LAYER_COLORS = ["#D5827F", "#D6AD60", "#83A58C", "#8FAFBB", "#AD95AF", "#C88E7E", "#D8BCA5"]
REGION_COLORS = [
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
CORTEX_COLORS = ["#E4BDA7", "#D99882", "#CEB574", "#BD878C", "#9C85A1", "#B7A2B4"]
SOURCE_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "original_source_x", ["#1D5E9A", "#E8D29B", "#D6453A"], N=257
)
IDENTITY_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "correct_received", ["#E64B35", "#F7F4EF", "#0284C7"], N=257
)
TEAL_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "forward_coverage", ["#F5FAF8", "#B6DCD4", "#4E9A8E", "#1E6B52"], N=257
)
LOSS_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "all_reference_loss", ["#FAF7F2", "#DEB8A6", "#AF594A", "#743C39"], N=257
)
METHODS = [
    "expression_ot",
    "gw",
    "partial_fgw_025",
    "partial_fgw_050",
    "partial_fgw_075",
    "paste2_common",
    "paste2_native_model",
]
METHOD_NAMES = [
    "Expression OT",
    "GW",
    "FGW 0.25",
    "FGW 0.50",
    "FGW 0.75",
    "PASTE2 common",
    "PASTE2 native",
]
S4_METHODS = [
    "ambient_graph_gw",
    "restricted_graph_gw",
    "euclidean_gw",
    "distance_signature_ss",
    "expression_ot",
    "partial_fgw_050",
    "paste2_native",
]
S4_NAMES = [
    "Graph P/P",
    "Graph S/S",
    "Euclidean GW",
    "Row signature",
    "Expression OT",
    "Partial FGW",
    "PASTE2 native",
]
FROZEN_MERFISH = "runs/figures/other/merfish_deepst_design_020"
FROZEN_VISIUM = "runs/figures/other/controlled_scale_design_009"
S8_ARCHIVE = "runs/figures/other/paper2_seven_figure_experiments_001/publication_003/figure_05"
S13_ARCHIVE = "runs/figures/other/merfish_mass_aggregation_sensitivity_001/publication_003"
SENSITIVITY = "runs/research/merfish_mass_aggregation_sensitivity_002"


def write_json(path: Path, value: Any) -> None:
    """Write a small audit record, never a duplicate experiment array."""
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def array_record(value: Array) -> dict[str, Any]:
    """Hash exact C-order values with shape and dtype, including masks and labels."""
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest(),
    }


class Bindings:
    """Read only project-local evidence and verify historical input identities."""

    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self.arrays: dict[str, dict[str, Any]] = {}
        self.expected: dict[str, str] = {}
        self.verified: list[str] = []

    def path(self, relative: str) -> Path:
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f"Missing or out-of-project input: {relative}")
        key = path.relative_to(ROOT).as_posix()
        actual = file_digest(path)
        expected = self.expected.get(key)
        if expected is not None:
            if actual != expected:
                raise ValueError(f"Sealed hash mismatch: {key}")
            if key not in self.verified:
                self.verified.append(key)
        self.files[key] = actual
        return path

    def json(self, relative: str) -> Any:
        return json.loads(self.path(relative).read_text(encoding="utf-8"))

    def csv(self, relative: str) -> list[dict[str, str]]:
        with self.path(relative).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def npz(self, relative: str, keys: list[str] | None = None) -> dict[str, Array]:
        with np.load(self.path(relative), allow_pickle=False) as stored:
            arrays = {k: stored[k] for k in (keys or stored.files)}
        for key, value in arrays.items():
            self.arrays[relative + "::" + key] = array_record(value)
            value.setflags(write=False)
        return arrays

    def manifest(self, directory: str) -> dict[str, Any]:
        manifest = self.json(directory + "/figure_manifest.json")
        archived = set(manifest.get("archived_sources", []))
        for key, value in manifest.get("sources", {}).items():
            if key not in archived:
                self.expected[Path(key).as_posix()] = value
        return manifest

    def verify_final(self) -> None:
        for key, digest in self.files.items():
            assert file_digest(ROOT / key) == digest, key


def text(fig: Figure, x: float, y: float, value: str, **kwargs: Any) -> Any:
    """Place editable text at physical millimeter coordinates, from bottom left."""
    height = fig.get_figheight() * 25.4
    options: dict[str, Any] = {"fontsize": 6.5, "color": INK, "va": "center"}
    options.update(kwargs)
    return fig.text(x / WIDTH, y / height, value, **options)


def axes_at(fig: Figure, box: tuple[float, float, float, float]) -> Axes:
    height = fig.get_figheight() * 25.4
    x, y, w, h = box
    ax = fig.add_axes((x / WIDTH, y / height, w / WIDTH, h / height))
    ax.tick_params(labelsize=6.5, length=2, pad=2)
    return ax


def map_frame(ax: Axes, low: Array, high: Array, letter: str) -> None:
    """Keep equal, unrotated coordinates and thin four-sided frames."""
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), xticks=[], yticks=[])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Original x; shared calibrated scale")
    ax.set_ylabel("Original y; equal aspect")
    ax.xaxis.label.set_visible(False)
    ax.yaxis.label.set_visible(False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(FRAME)
        spine.set_linewidth(0.65)
    ax.text(
        0,
        1.035,
        letter,
        transform=ax.transAxes,
        fontsize=9,
        weight="bold",
        va="bottom",
        gid="panel_label",
        color=INK,
    )


def legend_row(fig: Figure, y: float, entries: list[tuple[str, str, str]]) -> None:
    """Center a measured single-row legend; entries are label/color/marker."""
    labels = [text(fig, 0, y, label) for label, _, _ in entries]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    widths = [t.get_window_extent(renderer).width / fig.dpi * 25.4 for t in labels]
    total = sum(widths) + 5.0 * len(entries) + 2 * (len(entries) - 1)
    assert total < 174, (total, entries)
    x = (WIDTH - total) / 2
    for label, width, (_, color, marker) in zip(labels, widths, entries):
        fig.add_artist(
            Line2D(
                [x / WIDTH, (x + 2) / WIDTH] if marker == "-" else [x / WIDTH],
                [y / (fig.get_figheight() * 25.4)] * (2 if marker == "-" else 1),
                transform=fig.transFigure,
                marker="None" if marker == "-" else marker,
                ms=3.3,
                mfc="none" if marker == "o" else color,
                mec=color,
                mew=0.65,
                ls="-" if marker == "-" else "none",
                lw=0.85,
                color=color,
            )
        )
        label.set_x((x + 3) / WIDTH)
        x += width + 7


def colorbar(
    fig: Figure,
    box: tuple[float, float, float, float],
    cmap: Any,
    maximum: float,
    ticks: list[float],
    label: str,
    ticklabels: list[str] | None = None,
) -> None:
    ax = axes_at(fig, box)
    bar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, maximum), cmap=cmap),
        cax=ax,
        orientation="horizontal",
        ticks=ticks,
    )
    if ticklabels:
        bar.set_ticklabels(ticklabels)
    bar.ax.tick_params(labelsize=6.5, length=1.8, pad=1)
    bar.outline.set_linewidth(0.5)  # type: ignore[operator]
    assert bar.solids is not None
    bar.solids.set_rasterized(False)
    # Overlapping same-color edges remove PDF viewer seams between vector bins.
    bar.solids.set_edgecolor("face")
    bar.solids.set_linewidth(0.6)
    bar.solids.set_antialiased(False)
    bar.set_label(label, fontsize=6.5, labelpad=1.5)
    ax.set_ylabel("Color scale")
    ax.yaxis.label.set_visible(False)


def scale_bar(ax: Axes, length: float, label: str) -> None:
    """Draw a calibrated vector scale in an empty lower-frame margin."""
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    x, y = xmin + 0.04 * (xmax - xmin), ymin + 0.055 * (ymax - ymin)
    ax.plot([x, x + length], [y, y], color=INK, lw=0.85, gid="scale_bar")
    ax.text(
        x,
        y + 0.035 * (ymax - ymin),
        label,
        fontsize=6.5,
        va="bottom",
        color=INK,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
    )


def load_background(bind: Bindings) -> tuple[dict[str, Array], Array, dict[str, Any]]:
    identity = bind.json(
        "runs/figures/other/main_merfish_pastel_predictions_004/source_identity.json"
    )
    for name, expected in identity["files"].items():
        bind.expected[FROZEN_MERFISH + "/" + name] = expected
    keys = [
        "target_cells",
        "context_display",
        "reference_display",
        "approved_groups",
        "approved_layers",
        "source_reference",
        "target_reference",
    ]
    arrays = bind.npz(FROZEN_MERFISH + "/displayed_arrays.npz", keys)
    for key, value in arrays.items():
        if key in identity["arrays"]:
            assert array_record(value)["sha256"] == identity["arrays"][key]["sha256_c_bytes"]
    assert arrays["context_display"].shape == (84172, 2)
    groups, layers = arrays["approved_groups"], arrays["approved_layers"]
    rgb = np.array([mpl.colors.to_rgb(v) for v in REGION_COLORS])[groups]
    rgb[groups == 0] = np.array([mpl.colors.to_rgb(v) for v in CORTEX_COLORS])[layers[groups == 0]]
    stats = bind.json(FROZEN_MERFISH + "/readback.json")
    return arrays, rgb, stats


def s4(bind: Bindings) -> tuple[Figure, list[Axes], dict[str, Any], str]:
    """All fourteen sealed receiver maps on complete native Visium sections."""
    manifest_path = (
        ROOT
        / "runs/figures/other/endpoint_full_baseline_figures_001"
        / "edition_003/spatial_extension/figure_manifest.json"
    )
    bind.manifest(manifest_path.parent.relative_to(ROOT).as_posix())
    for name, digest in bind.json(
        "runs/research/endpoint_full_baselines_001/prediction_seal.json"
    ).items():
        bind.expected["runs/research/endpoint_full_baselines_001/" + name] = digest
    source = "runs/quality/paper2_scientific_closure_001/endpoint_spatial_values.npz"
    maps = bind.npz(source)
    main_identity = bind.json("runs/figures/other/main_scale_evidence_016/source_identity.json")
    bind.expected.update(main_identity["bound_figure_inputs"])
    expected = main_identity.get("array_hashes", {})
    full = bind.npz(
        FROZEN_VISIUM + "/displayed_arrays.npz",
        [
            s + suffix
            for s in ["151674", "151670"]
            for suffix in ["_native_xy", "_layers", "_candidate_cut"]
        ],
    )
    for key, value in full.items():
        if key in expected:
            assert array_record(value)["sha256"] == expected[key]
    rows = bind.csv("runs/research/endpoint_full_baselines_001/comparison.csv")
    return s4_from_arrays(maps, full, rows)


def s4_from_arrays(
    maps: dict[str, Array], full: dict[str, Array], rows: list[dict[str, str]]
) -> tuple[Figure, list[Axes], dict[str, Any], str]:
    """Draw all fourteen receiver maps from numerical plans and native tissue context."""
    fig = plt.figure(figsize=(WIDTH / 25.4, 114 / 25.4), facecolor="white")
    axes, readback = [], {}
    # Identical physical scale across both sections, all native points inside.
    low, high = np.array([-2.0, -2.0]), np.array([65.5, 67.8])
    for row, (section, donor, n, cut) in enumerate(
        [("151674", "Br8100", 3632, 30), ("151670", "Br5595", 3454, 32)]
    ):
        native, layers = full[section + "_native_xy"], full[section + "_layers"]
        assert len(native) == n and full[section + "_candidate_cut"] == cut
        text(
            fig,
            3,
            110 - row * 47,
            f"{donor} · {section} · {n:,} measured spots",
            weight="bold",
            fontsize=7.5,
        )
        for col, (method, name) in enumerate(zip(S4_METHODS, S4_NAMES)):
            x, y = 3 + col * 24.7, 72 - row * 42
            ax = axes_at(fig, (x, y, 23, 23 * (high[1] - low[1]) / (high[0] - low[0])))
            key = section + "_768__" + method
            xy, covered, fraction = [maps[key + "__" + s] for s in ("xy", "covered", "fraction")]
            assert xy.shape == (768, 2) and covered.sum() == 576
            cells = ax.scatter(
                native[:, 0],
                native[:, 1],
                c=np.array(LAYER_COLORS)[layers],
                s=0.65,
                alpha=0.35,
                edgecolors="none",
                rasterized=True,
                zorder=0,
                gid="observed_tissue",
            )
            ax.scatter(
                xy[~covered, 0],
                xy[~covered, 1],
                s=1.5,
                facecolors="none",
                edgecolors="#94A3B8",
                linewidths=0.25,
                zorder=2,
                gid="uncovered_receivers",
            )
            front = ax.scatter(
                xy[covered, 0],
                xy[covered, 1],
                c=fraction[covered],
                cmap=IDENTITY_CMAP,
                vmin=0,
                vmax=1,
                s=1.6,
                edgecolors="white",
                linewidths=0.25,
                zorder=3,
                gid="covered_receivers",
            )
            ax.axvline(cut, color=SECONDARY, linestyle=(0, (3, 2)), lw=0.6, zorder=1)
            map_frame(ax, low, high, chr(97 + row * 7 + col))
            if row == 0:
                text(fig, x + 11.5, 104, name, ha="center")
            score = next(r for r in rows if r["case"] == section + "_768" and r["method"] == method)
            text(
                fig,
                x + 11.5,
                y - 2.8,
                f"I = {100 * float(score['identity_mass']):.2f}%",
                ha="center",
            )
            np.testing.assert_array_equal(cells.get_offsets(), native)
            np.testing.assert_array_equal(front.get_offsets(), xy[covered])
            np.testing.assert_array_equal(front.get_array(), fraction[covered])
            readback[key] = {
                "identity_mass": score["identity_mass"],
                "covered": int(covered.sum()),
                "native_spots": n,
                "window": cut,
                "foreground": array_record(xy),
                "fraction": array_record(fraction),
            }
            axes.append(ax)
    # Shared calibrated scale, outside tissue; no additional coordinate transforms.
    length_mm = 10 / (high[0] - low[0]) * 23
    fig.add_artist(
        Line2D(
            np.array([3, 3 + length_mm]) / WIDTH,
            np.array([23, 23]) / 114,
            transform=fig.transFigure,
            color=INK,
            lw=0.85,
        )
    )
    text(fig, 3 + length_mm + 2, 23, "10 pitches")
    text(fig, 70, 23, "Dashed: candidate window · Unsampled tissue shown beyond boundary")
    legend_row(
        fig,
        18,
        [
            (name, color, "s")
            for name, color in zip(["L1", "L2", "L3", "L4", "L5", "L6", "WM"], LAYER_COLORS)
        ]
        + [("Uncovered", "#94A3B8", "o")],
    )
    colorbar(
        fig,
        (54, 10, 70, 1.8),
        IDENTITY_CMAP,
        1,
        [0, 0.5, 1],
        "Correct-identity fraction of received mass",
        ["0%", "50%", "100%"],
    )
    caption = ""
    return fig, axes, readback, caption


def archived_prediction(
    rows: list[dict[str, str]], origin: Array, diagonal: float
) -> tuple[Array, Array, Array]:
    """Read stored coverage/prediction/error rows; no nearest-neighbor or error scoring."""
    rows = sorted(rows, key=lambda r: int(r["reference_index"]))
    assert [int(r["reference_index"]) for r in rows] == list(range(13))
    covered = np.array([r["covered"].lower() == "true" for r in rows])
    prediction = np.array(
        [json.loads(r["prediction"]) for r in rows if r["covered"].lower() == "true"]
    )
    error = np.array(
        [float(r["error_target_diagonal"]) for r in rows if r["covered"].lower() == "true"]
    )
    return covered, (prediction - origin) / diagonal, error


def merfish_data(
    bind: Bindings, which: str
) -> tuple[dict[str, Array], Array, list[dict[str, Any]], Any]:
    background, colors, context_stats = load_background(bind)
    old = bind.manifest(S8_ARCHIVE if which == "s8" else S13_ARCHIVE)
    frames = bind.json("runs/research/merfish_image_registration_001/input_bindings.json")
    target = frames["target"]
    origin = np.array([target["native_x_extent"][0], target["native_y_extent"][0]])
    diagonal = target["native_frame_diagonal"]
    maps = []
    if which == "s8":
        specifications = [(300, method) for method in METHODS if method != "paste2_common"]
        aggregate, score_rows, lookup = None, [], {}
    else:
        aggregate = bind.json(SENSITIVITY + "/sensitivity_results.json")
        score_rows = bind.csv(SENSITIVITY + "/per_reference_scores.csv")
        lookup = {(r["atoms"], r["mass"], r["method"]): r for r in aggregate["records"]}
        specifications = [(a, "partial_fgw_050") for a in [150, 300, 600]]
    for atoms, method in specifications:
        if which == "s8":
            branch = "runs/research/" + (
                "merfish_native_paste2_001"
                if method == "paste2_native_model"
                else "merfish_complete_baselines_001"
            )
            for name, digest in bind.json(branch + "/sha256_manifest.json").items():
                bind.expected[branch + "/" + name] = digest
            rows = [
                r
                for r in bind.csv(branch + "/per_landmark_results.csv")
                if r["plan_id"] == "supplied_075_" + method + "_selected"
            ]
            if not rows:
                rows = [
                    r
                    for r in bind.csv(branch + "/per_landmark_results.csv")
                    if r["track"] == "supplied_075"
                    and r["method"] == method
                    and r["kind"] == "selected"
                ]
        else:
            branch = SENSITIVITY + "/" + lookup[atoms, 0.75, method]["directory"]
            rows = [
                r
                for r in score_rows
                if int(r["atoms"]) == atoms
                and float(r["mass"]) == 0.75
                and r["method"] == method
                and r["direction"] == "forward"
            ]
        inputs = bind.npz(
            branch + "/inputs/common_inputs.npz", ["source_coordinates", "target_coordinates"]
        )
        plan = bind.npz(branch + "/cases/supplied_075_" + method + "/plans.npz", ["selected"])[
            "selected"
        ]
        source, destination = inputs["source_coordinates"], inputs["target_coordinates"]
        # Original visualization only: no optimization, reference scoring or score selection.
        masses = plan.sum(axis=1)
        active = masses > 1e-12
        positions = ((plan[active] @ destination) / masses[active, None] - origin) / diagonal
        lower, upper = (
            (source[:, 0].min(), source[:, 0].max())
            if which == "s8"
            else frames["source"]["native_x_extent"]
        )
        values = (source[active, 0] - lower) / (upper - lower)
        covered, predictions, errors = archived_prediction(rows, origin, diagonal)
        expected = (
            old["metadata"]["statistics"][method] if which == "s8" else lookup[atoms, 0.75, method]
        )
        if which == "s8":
            assert active.sum() == expected["transported_source_atoms"]
            assert covered.sum() == expected["covered_structural_queries"]
            np.testing.assert_allclose(
                errors, expected["error_target_diagonal"], rtol=0, atol=1e-15
            )
        else:
            assert covered.sum() == expected["covered_forward"]
            np.testing.assert_array_equal(
                errors, [v for v in expected["forward_errors"] if v is not None]
            )
        maps.append(
            {
                "atoms": atoms,
                "method": method,
                "active": active,
                "positions": positions,
                "color": values,
                "covered": covered,
                "predictions": predictions,
                "errors": errors,
            }
        )
    if which == "s13":
        settings = old["metadata"]["statistics"]["settings"]
        for key, field in [("loss", "forward_all_reference_loss"), ("coverage", "covered_forward")]:
            matrix = np.array(
                [
                    [lookup[a, m, method].get(field, np.nan) for a, m in settings]
                    for method in METHODS
                ]
            )
            np.testing.assert_array_equal(matrix, old["metadata"]["statistics"][key])
    return (
        background,
        colors,
        maps,
        {
            "limits": context_stats["square_common_limits"],
            "archived_statistics": old["metadata"]["statistics"],
        },
    )


def place_reference_numbers(
    ax: Axes, references: Array, atoms: Array, predictions: Array, segments: Array
) -> None:
    """Move labels only, avoiding every foreground marker and error segment."""
    fig = ax.figure
    assert fig is not None
    fig.canvas.draw()
    pixel_per_pt = fig.dpi / 72
    ref_px = ax.transData.transform(references)
    point_groups = [
        (ax.transData.transform(atoms), 1.5),
        (ref_px, 3.5),
        (ax.transData.transform(predictions), 3.0),
    ]
    paths = [MplPath(ax.transData.transform(segment)) for segment in segments]
    occupied: list[Bbox] = []
    for index, point in enumerate(ref_px):
        label = str(index + 1)
        width = (3.62 * len(label) + 1.6) * pixel_per_pt
        height = 8.5 * pixel_per_pt
        placed = False
        for radius in np.arange(6.0, 32.0, 1.0):
            if placed:
                break
            for angle in np.arange(0.0, 360.0, 15.0):
                shift = (
                    radius
                    * pixel_per_pt
                    * np.array([np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))])
                )
                center = point + shift
                box = Bbox.from_bounds(center[0] - width / 2, center[1] - height / 2, width, height)
                if not ax.bbox.contains(box.x0, box.y0) or not ax.bbox.contains(box.x1, box.y1):
                    continue
                if any(box.overlaps(other) for other in occupied):
                    continue
                if any(path.intersects_bbox(box, filled=False) for path in paths):
                    continue
                conflict = False
                for points, margin in point_groups:
                    margin *= pixel_per_pt
                    hit = (
                        (points[:, 0] > box.x0 - margin)
                        & (points[:, 0] < box.x1 + margin)
                        & (points[:, 1] > box.y0 - margin)
                        & (points[:, 1] < box.y1 + margin)
                    )
                    if np.any(hit):
                        conflict = True
                        break
                if conflict:
                    continue
                location = ax.transData.inverted().transform(center)
                if radius > 8:
                    # A fine gray callout identifies a displaced number; it is
                    # separate from the thicker black scientific error vectors.
                    direction = shift / np.linalg.norm(shift)
                    half_extent = min(
                        (width / 2 + pixel_per_pt) / max(abs(direction[0]), 1e-8),
                        (height / 2 + pixel_per_pt) / max(abs(direction[1]), 1e-8),
                    )
                    line = ax.transData.inverted().transform(
                        np.array(
                            [
                                point + direction * 3.5 * pixel_per_pt,
                                center - direction * half_extent,
                            ]
                        )
                    )
                    ax.plot(
                        line[:, 0],
                        line[:, 1],
                        color="#64748B",
                        lw=0.4,
                        zorder=2.5,
                        gid="reference_number_callout",
                    )
                ax.text(
                    float(location[0]),
                    float(location[1]),
                    label,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color=INK,
                    zorder=7,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.15},
                )
                occupied.append(box)
                placed = True
                break
        if not placed:
            raise ValueError(f"No clear label position for reference {index + 1}")


def draw_merfish_map(
    fig: Figure,
    box: tuple[float, float, float, float],
    letter: str,
    background: dict[str, Array],
    colors: Array,
    data: dict[str, Any],
    limits: Any,
    label_queries: bool = False,
) -> Axes:
    ax = axes_at(fig, box)
    xy, references = background["context_display"], background["reference_display"]
    cells = ax.scatter(
        xy[:, 0],
        xy[:, 1],
        s=0.35,
        c=colors,
        alpha=0.30,
        edgecolors="none",
        rasterized=True,
        zorder=0,
        gid="observed_tissue",
    )
    area = {150: 5.4, 300: 4.6, 600: 3.5}[data["atoms"]]
    front = ax.scatter(
        data["positions"][:, 0],
        data["positions"][:, 1],
        s=area,
        c=data["color"],
        cmap=SOURCE_CMAP,
        vmin=0,
        vmax=1,
        alpha=0.92,
        edgecolors="white",
        linewidths=0.25,
        zorder=3,
        gid="source_barycenters",
    )
    covered, predictions = data["covered"], data["predictions"]
    segments = np.stack([predictions, references[covered]], axis=1)
    errors = LineCollection(
        segments, colors=INK, linewidths=0.85, zorder=4, gid="reference_error_vectors"
    )
    ax.add_collection(errors)
    ax.scatter(
        predictions[:, 0],
        predictions[:, 1],
        s=14,
        facecolors="white",
        edgecolors="#D6453A",
        linewidths=0.7,
        zorder=5,
        gid="query_predictions",
    )
    ax.scatter(
        references[:, 0],
        references[:, 1],
        s=15,
        marker="x",
        color=INK,
        linewidths=0.7,
        zorder=6,
        gid="structural_references",
    )
    ax.scatter(
        references[~covered, 0],
        references[~covered, 1],
        s=34,
        facecolors="none",
        edgecolors="#94A3B8",
        linewidths=0.65,
        zorder=5,
        gid="uncovered_queries",
    )
    low, high = np.array(limits)
    map_frame(ax, low, high, letter)
    if label_queries:
        place_reference_numbers(ax, references, data["positions"], predictions, segments)
    np.testing.assert_array_equal(cells.get_offsets(), xy)
    np.testing.assert_array_equal(front.get_offsets(), data["positions"])
    np.testing.assert_array_equal(front.get_array(), data["color"])
    np.testing.assert_array_equal(np.asarray(errors.get_segments()), segments)
    assert len(ax.images) == 0
    assert np.all(xy >= low) and np.all(xy <= high)
    return ax


def atlas_legend(fig: Figure, top: float) -> None:
    legend_row(fig, top, [(n, c, "s") for n, c in zip(REGION_NAMES[1:6], REGION_COLORS[1:6])])
    legend_row(fig, top - 4.5, [(n, c, "s") for n, c in zip(REGION_NAMES[6:], REGION_COLORS[6:])])
    legend_row(
        fig,
        top - 9,
        [
            ("Cortex " + n, c, "s")
            for n, c in zip(["1", "2/3", "4", "5", "6a", "6b"], CORTEX_COLORS)
        ],
    )


def marker_legend(fig: Figure, y: float) -> None:
    legend_row(
        fig,
        y,
        [
            ("Target reference", INK, "x"),
            ("Covered prediction", "#D6453A", "o"),
            ("Uncovered query", "#94A3B8", "o"),
            ("Error vector", INK, "-"),
        ],
    )


def merfish(bind: Bindings, which: str) -> tuple[Figure, list[Axes], dict[str, Any], str]:
    return merfish_from_data(*merfish_data(bind, which), which)


def merfish_from_data(
    background: dict[str, Array],
    colors: Array,
    maps: list[dict[str, Any]],
    stored: dict[str, Any],
    which: str,
) -> tuple[Figure, list[Axes], dict[str, Any], str]:
    """Draw S8/S13 from explicitly supplied biological context and numerical readouts."""
    if which not in {"s8", "s13"}:
        raise ValueError("Select the S8 or S13 scientific panel definition.")
    height = 154 if which == "s8" else 166
    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4), facecolor="white")
    axes = []
    for index, data in enumerate(maps):
        col, row = index % 3, index // 3
        x, y = 3 + col * 60, (97 - row * 59 if which == "s8" else 109)
        ax = draw_merfish_map(
            fig,
            (x, y, 51, 51),
            chr(97 + index),
            background,
            colors,
            data,
            stored["limits"],
            label_queries=(which == "s8" and index == 0),
        )
        title = (
            METHOD_NAMES[METHODS.index(data["method"])]
            if which == "s8"
            else f"{data['atoms']} atoms · FGW 0.50"
        )
        text(fig, x + 5, y + 54, title, weight="bold", fontsize=7.0)
        text(
            fig,
            x + 50,
            y + 54,
            f"{data['covered'].sum()}/13 covered",
            ha="right",
        )
        axes.append(ax)
    scale_bar(axes[0], 0.1, "0.1 frame diagonal")
    if which == "s8":
        text(fig, 3, 33, "m = 0.75", weight="bold")
        marker_legend(fig, 33)
        colorbar(
            fig,
            (53, 26, 72, 1.8),
            SOURCE_CMAP,
            1,
            [0, 0.5, 1],
            "Original source x (normalized within input)",
        )
        atlas_legend(fig, 13)
    else:
        text(fig, 3, 104, "m = 0.75", weight="bold")
        marker_legend(fig, 104)
        colorbar(
            fig,
            (53, 97, 72, 1.8),
            SOURCE_CMAP,
            1,
            [0, 0.5, 1],
            "Original source x (fixed native-frame normalization)",
        )
        atlas_legend(fig, 84)
        for j, (key, cmap, maximum, title) in enumerate(
            [
                ("loss", LOSS_CMAP, 0.85, "All-13 loss"),
                ("coverage", TEAL_CMAP, 13, "Forward coverage / 13"),
            ]
        ):
            matrix = np.asarray(stored["archived_statistics"][key])
            left = 23 + j * 88
            ax = axes_at(fig, (left, 20, 62, 40.6))
            mesh = ax.pcolormesh(
                np.arange(10),
                np.arange(8),
                matrix,
                cmap=cmap,
                vmin=0,
                vmax=maximum,
                edgecolors="white",
                linewidth=0.6,
                rasterized=False,
                shading="flat",
                gid="sealed_heatmap",
            )
            ax.set(xlim=(0, 9), ylim=(7, 0), xticks=np.arange(9) + 0.5, yticks=np.arange(7) + 0.5)
            ax.set_yticklabels(METHOD_NAMES)
            ax.set_xlabel("Supplied mass within atom count")
            ax.set_ylabel("Configuration")
            ax.xaxis.label.set_visible(False)
            ax.yaxis.label.set_visible(False)
            ax.set_xticklabels(["0.50", "0.75", "1.00"] * 3)
            ax.tick_params(length=0, pad=2, labelsize=6.5)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.text(
                0,
                1.12,
                "de"[j],
                transform=ax.transAxes,
                fontsize=9,
                weight="bold",
                gid="panel_label",
            )
            text(fig, left + 5, 66, title, fontsize=7.5, weight="bold")
            for col, atoms in enumerate([150, 300, 600]):
                ax.text(
                    col * 3 + 1.5,
                    -0.25,
                    str(atoms) + " atoms",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                )
                if col:
                    ax.axvline(col * 3, color="white", lw=1)
            for row in range(7):
                for col in range(9):
                    value = matrix[row, col]
                    rgb = np.asarray(cmap(float(value) / maximum)[:3])
                    luminance = float(rgb @ np.array([0.2126, 0.7152, 0.0722]))
                    label = f"{value:.3f}" if key == "loss" else str(int(value))
                    ax.text(
                        col + 0.5,
                        row + 0.5,
                        label,
                        ha="center",
                        va="center",
                        fontsize=6.5,
                        color="white" if luminance < 0.54 else INK,
                    )
            np.testing.assert_array_equal(np.asarray(mesh.get_array()).reshape(7, 9), matrix)
            text(fig, left + 31, 14, "Supplied mass", ha="center")
            colorbar(
                fig,
                (left + 11, 9, 40, 1.8),
                cmap,
                maximum,
                [0, 0.425, 0.85] if j == 0 else [0, 6, 13],
                "All-13 loss (penalty = 1)" if j == 0 else "Covered queries",
                None if j == 0 else ["0", "6", "13"],
            )
            axes.append(ax)
    readback = {
        "context_cells": 84172,
        "rasterized_only": "observed_tissue",
        "normalization": "within input" if which == "s8" else "fixed native source frame",
        "maps": [
            {k: array_record(v) if isinstance(v, np.ndarray) else v for k, v in data.items()}
            for data in maps
        ],
        "archived_statistics": stored["archived_statistics"],
    }
    caption = f"Supplementary Fig. {which.upper()} | " + ("" if which == "s8" else "") + ""
    return fig, axes, readback, caption


def main() -> None:
    """Export fresh independent candidates, preserving every input and adopted artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure", choices=["s4", "s8", "s13", "all"], default="all")
    parser.add_argument("--figure-skill-scripts", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.figure_skill_scripts))
    from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    profile = replace(
        load_profile(),
        double_width_mm=178,
        max_height_mm=170,
        min_font_pt=6.5,
        body_font_pt=6.5,
        tick_font_pt=6.5,
        panel_font_pt=9,
        max_font_pt=10,
        preview_dpi=600,
    )
    set_publication_style(profile)
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.65,
            "text.color": INK,
            "figure.dpi": 150,
        }
    )
    figures = ["s4", "s8", "s13"] if args.figure == "all" else [args.figure]
    for which in figures:
        run = new_artifact_directory(ROOT, "figures", "supplement_" + which + "_tissue")
        handler = logging.FileHandler(run / "render.log", encoding="utf-8")
        logging.getLogger().addHandler(handler)
        bind = Bindings()
        fig, axes, data, caption = s4(bind) if which == "s4" else merfish(bind, which)
        ids = list("abcdefghijklmn" if which == "s4" else "abcdef" if which == "s8" else "abcde")
        groups = (
            [ids[:7], ids[7:]]
            if which == "s4"
            else [ids[:3], ids[3:]] if which == "s8" else [ids[:3], ids[3:]]
        )
        alignment = require_matplotlib_panel_alignment(
            fig,
            axes=axes,
            panel_ids=ids,
            require_panel_labels=True,
            strict=True,
            row_groups=[{"id": f"row_{i}", "panels": group} for i, group in enumerate(groups)],
        )
        checks = validate_figure(fig, profile)
        write_json(run / "memory_checks.json", [asdict(check) for check in checks])
        failures = [asdict(c) for c in checks if c.status == "FAIL"]
        if failures:
            raise ValueError(f"Figure pre-export validation failed: {failures}")
        write_json(run / "alignment.json", alignment)
        write_json(run / "artist_readback.json", data)
        metadata = {
            "dataset_kind": (
                "Sealed same-section controls"
                if which == "s4"
                else "Previously used MERFISH development pair"
            ),
            "repeat_unit": "Two sections/two donors" if which == "s4" else "One pair",
            "sample_size": (
                "14 maps; all 3632/3454 spots"
                if which == "s4"
                else "84172 cells per map; all 13 references; archived coverage"
            ),
            "metrics": "Archived identity/coverage/loss; no rescoring",
            "statistics": data,
            "axes_units": (
                "Native pitches"
                if which == "s4"
                else "Target frame diagonal; original source-x normalization"
            ),
            "data_selection": "All originally declared configurations",
            "transforms": "Original display-only transforms; no smoothing or rotation",
            "caption": caption,
        }
        save_publication_figure(
            fig,
            run / "artwork",
            root=ROOT,
            figure_id="fig_" + which,
            profile=profile,
            sources=[ROOT / p for p in bind.files],
            plot_script=Path(__file__),
            metadata=metadata,
        )
        for suffix in (".pdf", ".svg", ".png"):
            assert (run / "artwork" / ("fig_" + which + suffix)).is_file()
        fig.savefig(run / "figure_preview.png", dpi=300, facecolor="white")
        plt.close(fig)
        bind.verify_final()
        write_json(
            run / "source_identity.json",
            {
                "status": "PASS",
                "files": bind.files,
                "historically_verified": bind.verified,
                "arrays": bind.arrays,
                "new_fits": 0,
                "new_scores": 0,
                "copied_data_files": 0,
            },
        )
        (run / "caption.md").write_text(caption + "\n", encoding="utf-8")
        (run / "review_notes.md").write_text(
            f"# {which.upper()}",
            encoding="utf-8",
        )
        logging.info("Exported %s", run.relative_to(ROOT).as_posix())
        logging.getLogger().removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    main()
