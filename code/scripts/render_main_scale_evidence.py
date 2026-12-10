# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Draw the new main Figure 2 from sealed S3 arrays, without fitting or rescoring."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import re
import sys
import zipfile
from dataclasses import replace
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, TypeAlias, cast
from zoneinfo import ZoneInfo

from figure_execution import run_required_check
from project_runtime import new_artifact_directory, prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))
SKILL = ROOT / "code/scripts/figure_qa"
sys.path.insert(0, str(SKILL))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.collections import Collection  # noqa: E402
from matplotlib.colors import (  # noqa: E402
    Colormap,
    LinearSegmentedColormap,
    Normalize,
    to_rgba_array,
)
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.spines import Spine  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

import render_theory_perspective_figure as geometry_tools  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    load_profile,
    save_publication_figure,
    set_publication_style,
)

WIDTH, HEIGHT = 178.0, 116.0
geometry_tools.HEIGHT = HEIGHT
BODY = 6.5
INK, SECONDARY, AXIS, GRID = "#111827", "#475569", "#1F2937", "#E2E8F0"
RECOVERY, RED, CERTIFIED = "#1E6B52", "#C95B5B", "#475569"
ATTAINMENT, SYNTHETIC_INDUCED = "#D95F43", "#2A7B76"
FIXED = "#D95F43"
DESIGN_PATH = ROOT / "code/configs/manuscript_visual_unification.json"
DESIGN = json.loads(DESIGN_PATH.read_text(encoding="utf-8"))
SPATIAL_COLORS = DESIGN["correctness_cmap"]
LAYERS = DESIGN["cortical_layers"]
HEATMAP_COLORS = ["#F5FAF8", "#B6DCD4", "#4E9A8E", RECOVERY]
REVIEW_BASELINE = ROOT / "runs/figures/other/main_scale_evidence_012"
COLLECTION = ROOT / "runs/figures/other/main_figures_review_001/collection_manifest.json"
BASE = ROOT / "runs/figures/other/controlled_scale_design_009"
ENDPOINT = ROOT / "runs/research/dlpfc_endpoint_scale_002"
SMALL = ROOT / "runs/quality/bioinformatics_phase2_exposure_001"
SYNTHETIC = ROOT / "runs/research/support_geometry_validation_001"
BOUNDS = (-3.0, 67.0, -3.0, 69.0)
ARMS = ["P/S", "S/S", "E/E"]
PROFILE = replace(
    load_profile(),
    name="main_scale_evidence",
    double_width_mm=WIDTH,
    min_font_pt=6.5,
    max_font_pt=9,
    body_font_pt=6.5,
    tick_font_pt=6.5,
    panel_font_pt=9,
    line_width_pt=0.55,
    preview_dpi=450,
)
Array: TypeAlias = NDArray[Any]
REFERENCE_PALETTE = {
    "basis": "Match the adopted Fig. 3 spatial scale exactly; use the requested "
    "teal/coral/slate quantitative palette. Supersedes the 012 palette.",
    "reference": "Adopted Fig. 1/3/4; immutable 012 layout",
    "source_correction": "Adopted Fig. 3 uses #E64B35/#F7F4EF/#0284C7, not the "
    "older #C95B5B/#FCF9F4/#2B6A94 design tokens quoted in the suggestion.",
    "figure_colors": {
        "recovery": [SYNTHETIC_INDUCED, RECOVERY],
        "mismatch": [ATTAINMENT, RED],
        "certificate": CERTIFIED,
        "fixed": FIXED,
        "witness": ["#E5A93C", "#B57618"],
        "spatial": SPATIAL_COLORS,
        "heatmap": HEATMAP_COLORS,
        "layers": LAYERS,
    },
    "layer_alpha": 0.35,
    "quantitative_palette": "Teal/coral/slate; no blue data fills in b-e",
    "minimum_font_pt": 6.5,
}

CAPTION = ""


def digest(path: Path) -> str:
    """Hash a source in bounded-memory chunks without copying it."""
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read_json(path: Path) -> Any:
    """Read a local UTF-8 record."""
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    """Write a small review record, retaining full numeric precision."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def verify_visual_sources() -> dict[str, Any]:
    """Verify adopted artwork and the actual Fig. 3 configuration before recoloring."""
    archived = read_json(
        ROOT / "runs/figures/other/main_controlled_bubble_003/source_identity.json"
    )
    config_key = DESIGN_PATH.relative_to(ROOT).as_posix()
    if digest(DESIGN_PATH) != archived["sources"][config_key]:
        raise ValueError("The configuration used by adopted Fig. 3 has changed.")
    general = read_json(ROOT / "code/configs/manuscript_figure_design.json")
    if LAYERS != general["spatial"]["cortical_layer_colors"]:
        raise ValueError("The two recorded cortical-layer palettes differ.")
    files = {}
    for figure in read_json(COLLECTION)["figures"]:
        if figure["figure"] not in [1, 3, 4]:
            continue
        for record in figure["files"].values():
            if digest(ROOT / record["path"]) != record["sha256"]:
                raise ValueError(f"Adopted figure changed: {record['path']}")
            files[record["path"]] = record["sha256"]
    return {
        "status": "PASS",
        "adopted_files": files,
        "actual_fig3_config": {config_key: digest(DESIGN_PATH)},
        "correct_received_colors": SPATIAL_COLORS,
        "cortical_layers": LAYERS,
        "decision": REFERENCE_PALETTE["source_correction"],
        "layout_baseline": REVIEW_BASELINE.relative_to(ROOT).as_posix(),
    }


def load_evidence() -> tuple[dict[str, Array], dict[str, Any], dict[str, Any]]:
    """Bind archived arrays to historical hashes and exact stored readouts.

    Returns arrays, original readback and the provenance audit. No plans are fitted,
    rescored or copied. A mismatch in an archived data file raises ValueError.
    """
    manifest = read_json(BASE / "artwork/figure_manifest.json")
    verified: dict[str, str] = {}
    archived = set(manifest["archived_sources"])
    with zipfile.ZipFile(BASE / "artwork/code_and_style_snapshot.zip") as snapshot:
        for name, expected in manifest["sources"].items():
            actual = (
                hashlib.sha256(snapshot.read(name)).hexdigest()
                if name in archived
                else digest(ROOT / name)
            )
            if actual != expected:
                raise ValueError(f"Historical source hash mismatch: {name}")
            if name not in archived:
                verified[name] = actual
    for seal_name in ["input_seal.json", "prediction_seal.json", "reference_seal.json"]:
        for name, expected in read_json(ENDPOINT / seal_name).items():
            actual = verified.get(name) or digest(ROOT / name)
            if actual != expected:
                raise ValueError(f"Endpoint seal mismatch: {name}")
            verified[name] = actual
    with np.load(BASE / "displayed_arrays.npz", allow_pickle=False) as stored:
        arrays = {k: stored[k] for k in stored.files}
    readback = read_json(BASE / "readback.json")
    assert readback == manifest["metadata"]["statistics"]
    records = readback["records"]
    np.testing.assert_array_equal(arrays["selected_scores"], [r["identity_mass"] for r in records])
    np.testing.assert_array_equal(
        arrays["all_start_scores"], [r["all_start_identity_mass"] for r in records]
    )
    np.testing.assert_array_equal(
        arrays["selected_heatmap"], arrays["selected_scores"].reshape(10, 3)
    )
    large = [r for r in records if r["n"] == 768]
    np.testing.assert_array_equal(
        arrays["stored_start_matrix"], [r["all_start_identity_mass"] for r in large]
    )
    np.testing.assert_array_equal(
        arrays["objective_selected_columns"], [r["selected_start"] for r in large]
    )
    np.testing.assert_array_equal(arrays["synthetic_values"], readback["synthetic"]["values"])
    np.testing.assert_array_equal(
        arrays["synthetic_differences"], readback["synthetic"]["differences"]
    )
    assert len(records) == 30 and arrays["all_start_scores"].shape == (30, 3)
    assert int(arrays["exact_ps_witness_mask"].sum()) == 5
    with (SMALL / "matched_strata_scores.csv").open(encoding="utf-8-sig", newline="") as handle:
        small = list(csv.DictReader(handle))
    strata: dict[str, Any] = {}
    for i, (label, key) in enumerate(
        [("Fixed", "phase2a_zero_exposure"), ("Exposed", "phase2b_geometry_exposure")]
    ):
        for domain in ["A", "B"]:
            rows = [
                r
                for r in small
                if r["stratum"] == key and r["method"] == domain and r["status"] == "completed"
            ]
            hits = sum(
                abs(float(r["numerical_loss"]) - float(Fraction(r["hard_minimum_exact"]))) <= 1e-10
                for r in rows
            )
            assert [hits, len(rows)] == readback["certificate"]["per_domain_attained_total"][label][
                domain
            ]
            if domain == "B" or label == "Fixed":
                assert all(r["ref_is_unique_soft_zero"] == "True" for r in rows)
            assert arrays["certificate_percent"][i, 1] == hits / len(rows) * 100
            strata[label + "_" + domain] = {
                "attained": hits,
                "total": len(rows),
                "section_donor_pairs": sorted(set((r["section"], r["donor"]) for r in rows)),
            }
    with (SMALL / "bilinear_audit.csv").open(encoding="utf-8-sig", newline="") as handle:
        bilinear = list(csv.DictReader(handle))
    assert len(bilinear) == 20
    assert all(r["certificate_status"] == "certified_unique_global" for r in bilinear)
    independent = read_json(SMALL / "bilinear_independent_verification.json")
    assert len(independent) == 20
    assert all(Fraction(r["min_other_cross_term_lower_gap"]) > 0 for r in independent)
    for section, n, cut in [("151674", 3632, 30), ("151670", 3454, 32)]:
        native = arrays[section + "_native_xy"]
        assert native.shape == (n, 2)
        assert arrays[section + "_candidate_cut"] == cut
        np.testing.assert_array_equal(arrays[section + "_candidate_window"], native[:, 0] <= cut)
        assert np.all((native >= [-3, -3]) & (native <= [67, 69]))
        with np.load(
            ROOT / f"runs/quality/bioinformatics_phase1_001/sealed_graphs/{section}.npz"
        ) as graph:
            np.testing.assert_array_equal(native, graph["xy"])
        assert arrays[section + "_768_SS_covered"].sum() == 576
    hashes = {
        p.relative_to(ROOT).as_posix(): digest(p)
        for p in [
            BASE / "displayed_arrays.npz",
            BASE / "readback.json",
            BASE / "artwork/figure_manifest.json",
        ]
    }
    return (
        arrays,
        readback,
        {
            "status": "PASS",
            "historical_data_hashes": verified,
            "archived_code_hashes_verified": len(archived),
            "bound_figure_inputs": hashes,
            "array_hashes": {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()},
            "small_panel_sources": strata,
            "readback_equals_archived_manifest": True,
            "new_fits": 0,
            "new_plan_scores": 0,
            "large_data_copies": 0,
            "scope_correction": (
                "Only scale controls use four sections/two donors; certification spans "
                "six DLPFC sections/three donors and two mouse-brain sections."
            ),
        },
    )


def text(fig: Figure, x: float, y: float, value: str, **kwargs: Any) -> Any:
    """Place editable Arial text at physical millimetre coordinates."""
    options: dict[str, Any] = {"fontsize": BODY, "color": INK, "va": "center"}
    options.update(kwargs)
    return fig.text(x / WIDTH, y / HEIGHT, value, **options)


def axes(fig: Figure, box: tuple[float, float, float, float], name: str) -> Axes:
    """Create a plot rectangle in millimetres."""
    x, y, w, h = box
    return fig.add_axes((x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT), label=name)


def rule(fig: Figure, x: list[float], y: list[float], **kwargs: Any) -> None:
    """Draw a physical-coordinate rule without any flow arrow."""
    options: dict[str, Any] = {"color": GRID, "lw": 0.55}
    options.update(kwargs)
    fig.add_artist(
        Line2D(np.array(x) / WIDTH, np.array(y) / HEIGHT, transform=fig.transFigure, **options)
    )


def heading(fig: Figure, x: float, y: float, letter: str, title: str) -> None:
    """Use a single compact heading; sampling and interpretation details stay in the caption."""
    text(fig, x, y, letter, fontsize=9, weight="bold", color=INK)
    text(fig, x + 4.6, y, title, fontsize=7, weight="bold")


def spatial_panel(fig: Figure, arrays: dict[str, Array]) -> None:
    """Retain all native tissue observations in two equal-scale 37 mm maps."""
    heading(fig, 3, 112, "a", "768-endpoint S/S recovery (zero-loss references)")
    cmap = LinearSegmentedColormap.from_list("correct_received", SPATIAL_COLORS, 257)
    pitch_pt = 37 / 70 * 72 / 25.4
    for section, donor, x, score, color in [
        ("151674", "Br8100", 3.0, "100%", SPATIAL_COLORS[-1]),
        ("151670", "Br5595", 42.5, "0.17%", SPATIAL_COLORS[0]),
    ]:
        text(fig, x + 18.5, 107.4, f"{section} · {donor} ({score})", ha="center", color=color)
        ax = axes(fig, (x, 66, 37, 37 * 72 / 70), "map_" + section)
        native = arrays[section + "_native_xy"]
        ax.scatter(
            native[:, 0],
            native[:, 1],
            c=np.array(LAYERS)[arrays[section + "_layers"]],
            s=(pitch_pt * 0.92) ** 2,
            alpha=0.35,
            lw=0,
            rasterized=True,
            zorder=0,
        )
        prefix = section + "_768_SS_"
        xy, covered = arrays[prefix + "native_xy"], arrays[prefix + "covered"]
        size = (pitch_pt * 1.45) ** 2
        ax.scatter(
            xy[~covered, 0], xy[~covered, 1], s=size / 4, fc="none", ec="#94A3B8", lw=0.4, zorder=2
        )
        artist = ax.scatter(
            xy[covered, 0],
            xy[covered, 1],
            s=size,
            c=arrays[prefix + "fraction"][covered],
            cmap=cmap,
            vmin=0,
            vmax=1,
            ec="white",
            lw=0.25,
            zorder=3,
        )
        cut = float(arrays[section + "_candidate_cut"])
        ax.axvline(cut, color=SECONDARY, ls=(0, (3, 2)), lw=0.55, zorder=1)
        ax.text(
            (cut + 67) / 2,
            30,
            "Outside\ncandidate\nwindow",
            ha="center",
            va="center",
            fontsize=BODY,
            color=SECONDARY,
        )
        ax.set(xlim=BOUNDS[:2], ylim=BOUNDS[2:], aspect="equal", xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set(visible=True, linewidth=0.65, color=AXIS)
    color_axis = axes(fig, (80.8, 70.5, 2.2, 29), "fraction_colorbar")
    bar = fig.colorbar(artist, cax=color_axis, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0", "50", "100%"])
    bar.ax.tick_params(labelsize=BODY, pad=1, length=1.5, width=0.55)
    cast(Spine, bar.outline).set_linewidth(0.55)
    cast(Spine, bar.outline).set_edgecolor(AXIS)
    text(fig, 85, 103.4, "Correct /\nreceived", ha="center", linespacing=1.0)
    rule(fig, [3, 3 + 37 / 7], [63.8, 63.8], color=AXIS, lw=0.8)
    text(fig, 9.4, 63.8, "10 pitches")
    text(fig, 43, 63.8, "576/768 covered per map")
    text(fig, 3, 59.8, "Layers:")
    for i, name in enumerate(["L1", "L2", "L3", "L4", "L5", "L6", "WM"]):
        x = 13 + i * 7.2
        fig.add_artist(
            Line2D(
                [x / WIDTH],
                [59.8 / HEIGHT],
                transform=fig.transFigure,
                marker="o",
                ms=2.7,
                color=LAYERS[i],
                markeredgewidth=0,
            )
        )
        text(fig, x + 1.5, 59.8, name)
    fig.add_artist(
        Line2D(
            [68 / WIDTH],
            [59.8 / HEIGHT],
            transform=fig.transFigure,
            marker="o",
            ms=2.7,
            mfc="none",
            color="#94A3B8",
            mec="#94A3B8",
            mew=0.55,
        )
    )
    text(fig, 70, 59.8, "Uncovered")


def certificate_panel(fig: Figure, arrays: dict[str, Array]) -> None:
    """Display grouped vertical bars with the exact source counts at their true heights."""
    heading(fig, 94, 112, "b", "6-endpoint certification")
    ax = axes(fig, (101, 66, 31, 37 * 72 / 70), "certification")
    labels = [["32/32", "7/32"], ["20/20", "1/20"]]
    for i in range(2):
        for j, color in enumerate([CERTIFIED, ATTAINMENT]):
            x = i + (-0.17 if j == 0 else 0.17)
            value = float(arrays["certificate_percent"][i, j])
            ax.bar(x, value, width=0.31, color=color, zorder=2)
            ax.text(x, value + 2.3, labels[i][j], ha="center", va="bottom", fontsize=BODY)
    ax.set(
        xlim=(-0.55, 1.55),
        ylim=(0, 138),
        yticks=[0, 50, 100],
        xticks=[0, 1],
        xticklabels=["Fixed\nn=32", "Exposed\nn=20"],
    )
    ax.tick_params(labelsize=BODY, pad=1, length=2, width=0.55)
    ax.set_ylabel("Panels (%)", fontsize=BODY, labelpad=1)
    ax.legend(
        [Rectangle((0, 0), 1, 1, fc=CERTIFIED), Rectangle((0, 0), 1, 1, fc=ATTAINMENT)],
        ["Certified", "Attained"],
        loc="upper right",
        fontsize=BODY,
        frameon=False,
        borderaxespad=0.25,
        handlelength=0.8,
        handletextpad=0.4,
        labelspacing=0.22,
    )


def synthetic_panel(fig: Figure, arrays: dict[str, Array]) -> None:
    """Retain every pair and compress the summary into one line at the plot edge."""
    heading(fig, 137, 112, "c", "Synthetic shortcuts (n = 12)")
    text(fig, 136.7, 107.4, "9/12 up · Δ = +7/12 (p = 0.0039)")
    ax = axes(fig, (144, 66, 30, 37 * 72 / 70), "synthetic_pairs")
    values = arrays["synthetic_values"][:, :2]
    means = values.mean(axis=0)
    ax.bar([0, 1], means, width=0.72, color=["#F4D6CE", "#D3EAE5"], edgecolor="none", zorder=1)
    for i, color in enumerate([FIXED, SYNTHETIC_INDUCED]):
        ax.plot([i - 0.36, i + 0.36], [means[i]] * 2, color=color, lw=1.2, zorder=2)
    offsets = np.linspace(-0.30, 0.30, 12)
    for pair, dx in zip(values, offsets):
        tied = pair[0] == pair[1]
        ax.plot(
            [dx, 1 + dx],
            pair,
            color="#CBD5E1" if tied else SECONDARY,
            ls=(0, (2, 2)) if tied else "-",
            lw=0.55,
            zorder=3,
        )
        ax.scatter(
            [dx, 1 + dx], pair, c=[FIXED, SYNTHETIC_INDUCED], s=8, ec="white", lw=0.25, zorder=4
        )
    ax.set(
        xlim=(-0.5, 1.5),
        ylim=(-0.03, 1.1),
        xticks=[0, 1],
        xticklabels=["Fixed\n0.292", "Induced\n0.875"],
        yticks=[0, 0.5, 1],
    )
    ax.tick_params(labelsize=BODY, pad=1, length=2, width=0.55)
    ax.set_ylabel("Worst-optimum pair F1", fontsize=BODY, labelpad=1)


def heatmap(
    fig: Figure,
    box: tuple[float, float, float, float],
    name: str,
    values: Array,
    centers: Array,
    cmap: Colormap,
    norm: Normalize,
    row_height: float,
) -> Axes:
    """Draw every exact fraction in a row-grouped heatmap; only labels use percent rounding."""
    ax = axes(fig, box, name)
    ax.set(xlim=(0, 3), ylim=(0, box[3]), xticks=[], yticks=[])
    ax.set_axis_off()
    for i, y in enumerate(centers):
        for j, value in enumerate(values[i]):
            ax.add_patch(
                Rectangle(
                    (j, y - row_height / 2), 1, row_height, fc=cmap(norm(value)), ec="white", lw=0.6
                )
            )
            ax.text(
                j + 0.5,
                y,
                f"{100 * value:.1f}",
                fontsize=BODY,
                ha="center",
                va="center",
                color="white" if value > 0.55 else INK,
            )
    return ax


def bracket(fig: Figure, x: float, bottom: float, top: float, label: str) -> None:
    """Mark a row group with a fine bracket and a rotated donor/section label."""
    rule(fig, [x + 1, x, x, x + 1], [bottom, bottom, top, top], color=SECONDARY)
    text(
        fig,
        x - 1.8,
        (bottom + top) / 2,
        label,
        rotation=90,
        rotation_mode="anchor",
        ha="center",
        color=SECONDARY,
    )


def lower_panels(fig: Figure, arrays: dict[str, Array], readback: dict[str, Any]) -> None:
    """Use equal-height heatmaps and measured tight row-label brackets."""
    heading(fig, 3, 52.5, "d", "10 same-section scale panels (identity mass, %)")
    heading(fig, 94, 52.5, "e", "768-endpoint starts (3 starts × 3 arms)")
    cmap = LinearSegmentedColormap.from_list("identity_mass", HEATMAP_COLORS)
    norm = Normalize(0, 1, clip=False)
    cell_h, total_h, base_y = 3.2, 34.0, 11.0
    centers = np.array(
        [total_h - cell_h / 2 - i * cell_h - (2.0 if i >= 5 else 0) for i in range(10)]
    )
    ax = heatmap(
        fig,
        (33, base_y, 54, total_h),
        "scale_heatmap",
        arrays["selected_heatmap"],
        centers,
        cmap,
        norm,
        cell_h,
    )
    records = readback["records"][::3]
    row_labels = []
    for j, label in enumerate(ARMS):
        text(fig, 33 + (j + 0.5) * 18, 48.3, label, ha="center")
    for i, record in enumerate(records):
        y = base_y + centers[i]
        marked = record["n"] == 768
        row_labels.append(
            text(
                fig,
                31.5,
                y,
                f"{record['section']}·{record['n']}",
                ha="right",
                weight="bold" if marked else "normal",
            )
        )
        if arrays["exact_ps_witness_mask"][i, 0]:
            value = arrays["selected_heatmap"][i, 0]
            ax.scatter(
                [0.91],
                [centers[i] + 0.78],
                marker="D",
                s=9,
                c="#E5A93C" if value > 0.55 else "#B57618",
                lw=0,
                zorder=5,
            )
    fig.canvas.draw()
    renderer = getattr(fig.canvas, "get_renderer")()
    for first, last, donor in [(0, 4, "Br8100"), (5, 9, "Br5595")]:
        minimum_left = min(
            t.get_window_extent(renderer).x0 * 25.4 / fig.dpi for t in row_labels[first : last + 1]
        )
        x = minimum_left - 1.2
        # The bracket tip is 0.6 mm wide; its nearest text gap is exactly 0.6 mm.
        bottom = base_y + centers[last] - cell_h / 2
        top = base_y + centers[first] + cell_h / 2
        rule(fig, [x + 0.6, x, x, x + 0.6], [bottom, bottom, top, top], color=SECONDARY, lw=0.55)
        text(
            fig,
            x - 1.7,
            (bottom + top) / 2,
            donor,
            rotation=90,
            rotation_mode="anchor",
            ha="center",
            color=SECONDARY,
        )
    fig.add_artist(
        Line2D(
            [4 / WIDTH],
            [6.7 / HEIGHT],
            transform=fig.transFigure,
            marker="D",
            ms=3,
            color="#B57618",
            markeredgewidth=0,
        )
    )
    text(fig, 6.1, 6.7, "Exact hard competitor beats reference (P/S)")
    start_h = 32 / 6
    start_centers = np.array(
        [total_h - start_h / 2 - i * start_h - (2.0 if i >= 3 else 0) for i in range(6)]
    )
    start = heatmap(
        fig,
        (113, base_y, 50, total_h),
        "start_heatmap",
        arrays["stored_start_matrix"],
        start_centers,
        cmap,
        norm,
        start_h,
    )
    for j in range(3):
        text(fig, 113 + (j + 0.5) * 50 / 3, 48.3, f"Start {j}", ha="center")
    for i, y in enumerate(start_centers):
        text(fig, 111, base_y + y, ARMS[i % 3], ha="right")
        j = int(arrays["objective_selected_columns"][i])
        start.add_patch(
            Rectangle(
                (j + 0.035, y - start_h / 2 + 0.20),
                0.93,
                start_h - 0.40,
                fill=False,
                ec=RED,
                lw=1.4,
            )
        )
    bracket(fig, 103, base_y + start_centers[2] - start_h / 2, 45, "151674")
    bracket(fig, 103, base_y, base_y + start_centers[3] + start_h / 2, "151670")
    color_axis = axes(fig, (166, base_y, 1.8, total_h), "identity_colorbar")
    scalar = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    bar = fig.colorbar(scalar, cax=color_axis, ticks=[0, 0.5, 1])
    bar.ax.set_yticklabels(["0", "50", "100"])
    bar.ax.tick_params(labelsize=BODY, pad=1, length=1.5, width=0.55)
    cast(Spine, bar.outline).set_linewidth(0.55)
    cast(Spine, bar.outline).set_edgecolor(AXIS)
    text(fig, 167, 48.3, "Identity (%)", ha="center")
    fig.add_artist(
        Rectangle(
            (94 / WIDTH, 5.7 / HEIGHT),
            2 / WIDTH,
            2 / HEIGHT,
            transform=fig.transFigure,
            fill=False,
            ec=RED,
            lw=1.4,
        )
    )
    text(fig, 98, 6.7, "Objective-selected start (min own loss)")


def compose(arrays: dict[str, Array], readback: dict[str, Any]) -> Figure:
    """Compose the requested asymmetric five-panel, 178 × 116 mm figure."""
    set_publication_style(PROFILE)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": BODY,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": INK,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    )
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    spatial_panel(fig, arrays)
    certificate_panel(fig, arrays)
    synthetic_panel(fig, arrays)
    lower_panels(fig, arrays, readback)
    return fig


def write_review_overview(run: Path) -> None:
    """Assemble a light 2-by-2 review PNG at equal figure widths without copying source files."""
    folder = run.parent
    companions = {
        1: (folder / "workflow_deepst_design_013/workflow_preview.png", 108.0),
        3: (folder / "main_controlled_bubble_004/figure_preview.png", 145.0),
        4: (folder / "main_merfish_mass_comparison_002/figure_preview.png", 134.0),
    }
    overview = plt.figure(figsize=(183 / 25.4, 147 / 25.4), facecolor="white")
    records = []
    for number, title in [
        (1, "Workflow"),
        (2, "Controlled scale evidence — candidate"),
        (3, "Controlled experiments"),
        (4, "MERFISH diagnosis"),
    ]:
        source, height = (run / "figure_preview.png", HEIGHT) if number == 2 else companions[number]
        x, top = (3 if number in [1, 3] else 185), (282 if number < 3 else 146)
        ax = overview.add_axes((x / 366, (top - height) / 294, 178 / 366, height / 294))
        ax.imshow(plt.imread(source), interpolation="antialiased")
        ax.set_axis_off()
        overview.text(
            x / 366,
            (top + 5) / 294,
            f"Fig. {number} | {title}",
            fontsize=7,
            weight="bold",
            color=INK,
            va="bottom",
        )
        records.append(
            {
                "figure": number,
                "source": source.relative_to(ROOT).as_posix(),
                "sha256": digest(source),
                "source_width_mm": 178,
                "source_height_mm": height,
                "review_width_mm": 89,
            }
        )
    overview.savefig(run / "overview.png", dpi=300, facecolor="white")
    plt.close(overview)
    write_json(
        run / "overview_sources.json",
        {
            "status": "review_only",
            "adopted_collection_modified": False,
            "figures": records,
            "all_source_files_reused_in_place": True,
        },
    )


def record_display_exceptions(manifest_path: Path) -> None:
    """Record explicit display conventions that exceed the generic XY-plot checks.

    The shared exporter requires two axis titles on every active axes and caps
    data lines at 1 pt. Native tissue frames instead use the shared pitch bar;
    categorical labels name b/c groups and the two colorbars carry one quantity.
    The requested mean caps are 1.2 pt. These are disclosed warnings, not passes.
    """
    manifest = read_json(manifest_path)
    reasons = {
        "axis_labels": (
            "Native tissue frames use a shared pitch bar; categorical panels and "
            "one-dimensional colorbars carry explicit group or quantity labels."
        ),
        "data_line_widths": (
            "Explicit requested mean-cap exception: the two synthetic mean caps are "
            "1.2 pt; paired data lines and quantitative spines remain 0.55 pt."
        ),
    }
    for check in manifest["checks"]:
        if check["code"] in reasons and check["status"] == "FAIL":
            check["generic_check_result"] = dict(check)
            check["status"] = "WARNING"
            check["detail"] = reasons[check["code"]]
    manifest["status"] = (
        "FAIL" if any(c["status"] == "FAIL" for c in manifest["checks"]) else "WARNING"
    )
    write_json(manifest_path, manifest)


def hard_layout_audit(fig: Figure) -> dict[str, Any]:
    """Lock 012 plot geometry, enforce the approved palette and measure label clearance."""
    fig.canvas.draw()
    renderer = getattr(fig.canvas, "get_renderer")()
    named = {a.get_label(): a for a in fig.axes}
    boxes = {
        name: (np.asarray(a.get_position().bounds) * [WIDTH, HEIGHT, WIDTH, HEIGHT]).tolist()
        for name, a in named.items()
    }
    bottoms = [
        boxes[n][1] for n in ["map_151674", "map_151670", "certification", "synthetic_pairs"]
    ]
    tops = [
        boxes[n][1] + boxes[n][3]
        for n in ["map_151674", "map_151670", "certification", "synthetic_pairs"]
    ]
    rows = [t for t in fig.texts if re.fullmatch(r"151\d{3}·\d+", t.get_text())]
    brackets = []
    for artist in fig.artists:
        if isinstance(artist, Line2D):
            x, y = np.asarray(artist.get_xdata()) * WIDTH, np.asarray(artist.get_ydata()) * HEIGHT
            if len(x) == 4 and x.max() < 33 and y.max() > y.min():
                brackets.append((float(x.min()), float(x.max()), float(y.min()), float(y.max())))
    bracket_gaps: list[dict[str, Any]] = []
    for stem, tip, bottom, top in brackets:
        for label in rows:
            if bottom < label.get_position()[1] * HEIGHT < top:
                left = label.get_window_extent(renderer).x0 * 25.4 / fig.dpi
                bracket_gaps.append(
                    {
                        "label": label.get_text(),
                        "from_stem_mm": left - stem,
                        "from_tip_mm": left - tip,
                    }
                )
    rgb_values = []
    for artist in fig.findobj():
        if hasattr(artist, "get_visible") and not artist.get_visible():
            continue
        colors: list[Any] = []
        if isinstance(artist, Text):
            colors.append(artist.get_color())
        elif isinstance(artist, Line2D):
            colors.extend(
                [artist.get_color(), artist.get_markerfacecolor(), artist.get_markeredgecolor()]
            )
        elif isinstance(artist, (Patch, Collection)):
            colors.extend([artist.get_facecolor(), artist.get_edgecolor()])
        for color in colors:
            if isinstance(color, str) and color in {"none", "auto"}:
                continue
            rgba = to_rgba_array(color)
            rgb_values.extend(rgba[rgba[:, 3] > 0, :3].tolist())
    rgb = np.unique(np.round(np.asarray(rgb_values), 8), axis=0)
    solid_colors = [
        INK,
        SECONDARY,
        AXIS,
        GRID,
        RECOVERY,
        RED,
        ATTAINMENT,
        SYNTHETIC_INDUCED,
        "#F4D6CE",
        "#D3EAE5",
        "#CBD5E1",
        "#94A3B8",
        "#E5A93C",
        "#B57618",
        "black",
        "white",
        *LAYERS,
        *SPATIAL_COLORS,
        *HEATMAP_COLORS,
    ]
    spatial = LinearSegmentedColormap.from_list("spatial_check", SPATIAL_COLORS, 257)
    identity = LinearSegmentedColormap.from_list("identity_check", HEATMAP_COLORS)
    allowed = np.vstack(
        [
            to_rgba_array(solid_colors)[:, :3],
            spatial(np.linspace(0, 1, 257))[:, :3],
            identity(np.linspace(0, 1, 256))[:, :3],
        ]
    )
    unexpected = (
        np.min(np.max(np.abs(rgb[:, None, :] - allowed[None, :, :]), axis=2), axis=1) > 1e-7
    )
    original_boxes = read_json(REVIEW_BASELINE / "qa/hard_layout_checks.json")["plot_boxes_mm"]
    old_text = read_json(REVIEW_BASELINE / "qa/text_geometry.json")["text_bounds"]
    original_a = next(t["bbox_mm"][2] for t in old_text if t["text"] == "Correct / received")
    original_b = next(t["bbox_mm"][0] for t in old_text if t["text"] == "Panels (%)")
    colorbar_text = [
        *named["fraction_colorbar"].get_yticklabels(),
        next(t for t in fig.texts if t.get_text() == "Correct /\nreceived"),
    ]
    rightmost = max(t.get_window_extent(renderer).x1 for t in colorbar_text) * 25.4 / fig.dpi
    next_label = named["certification"].yaxis.label.get_window_extent(renderer).x0 * 25.4 / fig.dpi
    clearance = float(next_label - rightmost)
    lower_aligned = np.allclose(
        boxes["scale_heatmap"][1::2], boxes["start_heatmap"][1::2], atol=0.01
    )
    tests = {
        "physical_size": bool(np.allclose(fig.get_size_inches() * 25.4, [178, 116])),
        "top_row_bottoms_within_0_2_mm": max(bottoms) - min(bottoms) <= 0.2,
        "top_row_tops_within_0_2_mm": max(tops) - min(tops) <= 0.2,
        "lower_heatmaps_top_bottom_aligned": bool(lower_aligned),
        "all_ten_row_label_bracket_gaps": len(bracket_gaps) == 10
        and all(0 < x["from_tip_mm"] and x["from_stem_mm"] <= 2.5 for x in bracket_gaps),
        "all_plot_rectangles_unchanged_from_012": all(
            np.allclose(box, original_boxes[name], rtol=0, atol=1e-9) for name, box in boxes.items()
        ),
        "only_approved_palette_rgb": not bool(unexpected.any()),
        "a_to_b_text_clearance_at_least_3_mm": clearance >= 3,
        "a_to_b_clearance_increased_at_least_3_mm": clearance - (original_b - original_a) >= 3,
        "font_floor": all(
            float(t.get_fontsize()) >= 6.5
            for t in fig.findobj(Text)
            if isinstance(t, Text) and t.get_visible() and t.get_text().strip()
        ),
    }
    return {
        "status": "PASS" if all(tests.values()) else "FAIL",
        "checks": tests,
        "plot_boxes_mm": boxes,
        "bracket_gaps_mm": bracket_gaps,
        "effective_color_count": len(rgb),
        "unexpected_rgb": rgb[unexpected].tolist(),
        "a_to_b_clearance_mm": clearance,
        "a_to_b_clearance_increase_mm": clearance - (original_b - original_a),
    }


def main() -> None:
    """Allocate a review version, verify sources, render and run scoped figure QA."""
    logging.basicConfig(level=logging.WARNING)
    run = new_artifact_directory(ROOT, "figures", "main_scale_evidence")
    qa = run / "qa"
    qa.mkdir()
    write_json(run / "visual_source_identity.json", verify_visual_sources())
    arrays, readback, provenance = load_evidence()
    write_json(run / "source_identity.json", provenance)
    write_json(run / "reference_palette.json", REFERENCE_PALETTE)
    fig = compose(arrays, readback)
    named = {ax.get_label(): ax for ax in fig.axes}
    require_matplotlib_panel_alignment(
        fig,
        axes=[
            named[n]
            for n in [
                "map_151674",
                "map_151670",
                "certification",
                "synthetic_pairs",
                "scale_heatmap",
                "start_heatmap",
            ]
        ],
        panel_ids=[
            "map_151674",
            "map_151670",
            "certification",
            "synthetic_pairs",
            "scale_heatmap",
            "start_heatmap",
        ],
        row_groups=[
            {
                "id": "aligned_top",
                "panels": ["map_151674", "map_151670", "certification", "synthetic_pairs"],
            },
            {"id": "aligned_heatmaps", "panels": ["scale_heatmap", "start_heatmap"]},
        ],
        json_out=qa / "panel_alignment.json",
        strict=True,
        exemptions=[
            {
                "panels": ["scale_heatmap", "start_heatmap"],
                "checks": ["panel-width"],
                "reason": (
                    "Requested row-label and colorbar allowances create distinct matrix widths; "
                    "both data rectangles have the same top and bottom."
                ),
            },
            {
                "panels": ["map_151674", "map_151670", "certification", "synthetic_pairs"],
                "checks": ["panel-width", "horizontal-gutter"],
                "reason": (
                    "Requested two native maps plus unequal quantitative panels "
                    "share exact vertical extent."
                ),
            },
        ],
    )
    geometry_tools.HEIGHT = HEIGHT
    geometry = geometry_tools.geometry(fig)
    strokes = geometry_tools.stroke_audit(fig)
    write_json(qa / "text_geometry.json", geometry)
    write_json(qa / "stroke_clearance.json", strokes)
    hard_checks = hard_layout_audit(fig)
    write_json(qa / "hard_layout_checks.json", hard_checks)
    if any(check["status"] != "PASS" for check in [geometry, strokes, hard_checks]):
        fig.savefig(qa / "layout_diagnostic.png", dpi=300, facecolor="white")
        raise ValueError(
            "Pre-export layout gate failed; inspect the local diagnostic and QA records."
        )
    sources = [
        BASE / "displayed_arrays.npz",
        BASE / "readback.json",
        BASE / "artwork/figure_manifest.json",
        run / "reference_palette.json",
        DESIGN_PATH,
        COLLECTION,
        Path(geometry_tools.__file__),
        Path(__file__),
    ]
    manifest = save_publication_figure(
        fig,
        run / "artwork",
        root=ROOT,
        figure_id="fig_02",
        profile=PROFILE,
        sources=sources,
        plot_script=Path(__file__),
        metadata={
            "dataset_kind": "Sealed same-section technical controls and synthetic mechanism blocks",
            "repeat_unit": (
                "Scale: four sections/two donors. Certification: six DLPFC sections/"
                "three donors plus two mouse sections. Synthetic: twelve blocks."
            ),
            "sample_size": (
                "3632/3454 observed spots; 32/20 certificate panels; 12 pairs; "
                "30 scale values; 18 largest-case starts from 90 prior scores"
            ),
            "metrics": (
                "Identity mass; correct/received mass; certified-loss attainment; "
                "worst-optimum pair F1"
            ),
            "statistics": {
                "synthetic": readback["synthetic"],
                "certificate": readback["certificate"],
            },
            "data_selection": (
                "Every requested saved observation retained; original "
                "minimum-own-loss selections unchanged"
            ),
            "transforms": (
                "Native coordinates, equal aspect, shared bounds; percentage labels only; "
                "deterministic horizontal pair offsets"
            ),
            "axes_units": "Array pitches, dimensionless F1 and percentages",
            "caption": CAPTION,
            "source_verification": "../source_identity.json",
            "design": {
                "dimensions_mm": [WIDTH, HEIGHT],
                "minimum_font_pt": BODY,
                "layers": LAYERS,
                "spatial_palette": SPATIAL_COLORS,
                "spatial_palette_matches_adopted_fig3": True,
                "large_blue_data_fills_in_b_to_e": False,
                "recovery_endpoint": RECOVERY,
                "certified_and_attained": [CERTIFIED, ATTAINMENT],
                "synthetic_pair": [FIXED, SYNTHETIC_INDUCED],
                "heatmap": HEATMAP_COLORS,
                "archetype": "asymmetric mixed-modality figure",
                "claim": (
                    "Controlled geometry can alter reference compatibility, while "
                    "exact certificates do not guarantee numerical recovery."
                ),
            },
        },
    )
    record_display_exceptions(manifest)
    for required in ["fig_02.pdf", "fig_02.svg", "fig_02.png"]:
        if not (manifest.parent / required).is_file():
            raise RuntimeError(f"Required publication export is absent: {required}")
    fig.savefig(run / "figure_preview.png", dpi=300, facecolor="white")
    write_review_overview(run)
    for name, command in {
        "source_validation": [
            sys.executable,
            str(SKILL / "validate_figure.py"),
            str(Path(__file__)),
            "--json",
        ],
        "pdf_text": [
            sys.executable,
            str(SKILL / "audit_pdf_text.py"),
            str(manifest.parent / "fig_02.pdf"),
            "--min-pt",
            "6.5",
            "--json",
        ],
        "collisions": [
            sys.executable,
            str(SKILL / "audit_figure_collisions.py"),
            str(manifest.parent / "fig_02.pdf"),
            "--json-out",
            str(qa / "collisions.json"),
        ],
        "preflight": [
            sys.executable,
            str(ROOT / "code/scripts/preflight_figures.py"),
            "--manifest",
            str(manifest),
        ],
    }.items():
        run_required_check(command, log_path=qa / (name + ".log"), timeout=60)
    metadata = read_json(run / "run_metadata.json")
    metadata.update(
        {
            "status": "rendered_pending_visual_review",
            "adopted": False,
            "rendered_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
            "new_fits": 0,
            "new_scores": 0,
            "network_used": False,
        }
    )
    write_json(run / "run_metadata.json", metadata)
    plt.close(fig)
    print(
        json.dumps(
            {
                "run": run.relative_to(ROOT).as_posix(),
                "geometry": geometry["status"],
                "overlaps": geometry["overlaps"],
                "outside": geometry["outside"],
                "strokes": strokes["status"],
            }
        )
    )


if __name__ == "__main__":
    main()
