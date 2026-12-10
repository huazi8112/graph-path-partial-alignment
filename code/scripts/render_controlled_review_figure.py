# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Separate Fig. 3 scales and diagnostic questions without altering saved evidence."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import shutil
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

from figure_execution import run_required_check
from project_runtime import new_artifact_directory, prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.collections import PathCollection  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import PathPatch, Rectangle  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

import render_controlled_boxplot_figure as previous  # noqa: E402

SKILL = previous.SKILL
sys.path.insert(0, str(SKILL))
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

BASELINE = ROOT / "runs/figures/other/main_controlled_boxplot_002"
REVIEW_BASELINE = ROOT / "runs/figures/other/main_controlled_review_005"
SEALED = previous.baseline.SEALED
WIDTH, HEIGHT = 178.0, 128.0
INK, BLUE, INDIGO, RED, GRAY = (
    previous.INK,
    previous.BLUE,
    previous.INDIGO,
    previous.RED,
    previous.GRAY,
)
COUNT_BLUE = "#3984C6"
text, axes, digest, write_json = previous.text, previous.axes, previous.digest, previous.write_json


def distribution_panels(
    fig: Figure, arrays: dict[str, NDArray[Any]], readback: dict[str, Any]
) -> tuple[Axes, Axes, list[dict[str, Any]], float]:
    """Separate all 432 full-scale scores from the repeated 288 geometry scores.

    No quantile truncation or transformed score axis is used. The zoom ceiling
    is the next whole percentage point above the largest archived observation.
    """
    ax, stats = previous.grouped_boxes(fig, arrays, readback)
    ax.set_position((13 / WIDTH, 92 / HEIGHT, 98 / WIDTH, 19 / HEIGHT))
    for item in list(fig.texts):
        if item.get_text() in {
            "Coordinate-only (Geometry)",
            "With expression (Features)",
            "Boxes: median & IQR; whiskers: 1.5 IQR",
        }:
            item.remove()
    for collection in ax.collections:
        gid = str(collection.get_gid())
        if not gid.startswith(("mean:", "cases:")):
            continue
        if not isinstance(collection, PathCollection):
            raise TypeError("A mean/case point layer must be a PathCollection.")
        if gid.startswith("mean:"):
            collection.set_sizes([6.5])
        elif gid.startswith("cases:"):
            collection.set_sizes([2.4])
            collection.set_alpha(0.42)
    for patch in list(ax.patches):
        if not isinstance(patch, PathPatch):
            patch.remove()
    ax.set_facecolor("white")
    ax.set_ylim(-5, 105)
    ax.tick_params(axis="x", pad=2)
    ax.text(
        2.45,
        58,
        "Coordinate-only methods\nall scores < 10%",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#4B5563",
    )
    for legend in fig.legends:
        legend.set_bbox_to_anchor((14 / WIDTH, 116.4 / HEIGHT), transform=fig.transFigure)
    for legend in fig.legends:
        for item in legend.get_texts():
            if item.get_text() == "Cases (n = 24/box)":
                item.set_text("Cases (24/box)")
    text(fig, 13, 113.5, "All methods · 0–100%", weight="bold")
    text(fig, 13, 82.0, "Geometry detail · 0–10% (same observations)", weight="bold")
    zoom = axes(fig, (13, 65.5, 98, 13.3), "geometry_zoom")
    maximum = max(float(arrays[k][:6].max()) for k in ["heatmap_075", "heatmap_050"]) * 100
    ceiling = float(np.floor(maximum) + 1)
    zoom.set(xlim=(-0.6, 5.6), ylim=(-0.3, ceiling + 0.4), facecolor="white")
    zoom.spines["left"].set_visible(True)
    zoom.spines["left"].set(color="#CBD5E1", linewidth=0.5)
    zoom.set_yticks([0, ceiling / 2, ceiling])
    zoom.set_xticks(
        np.arange(6),
        ["Graph P/P", "Graph S/P", "Graph P/S", "Graph S/S", "Euclid. GW", "Row signature"],
    )
    zoom.tick_params(axis="x", length=0, pad=2)
    zoom.yaxis.grid(True, linestyle=(0, (2, 3)), linewidth=0.4, color="#E2E8F0")
    zoom.set_axisbelow(True)
    offsets = (np.arange(24) * 11 % 24 - 11.5) / 11.5 * 0.105
    for key, mass, color, shift in [
        ("heatmap_075", "0.75", BLUE, -0.19),
        ("heatmap_050", "0.5", INDIGO, 0.19),
    ]:
        for method in range(6):
            saved = next(s for s in stats if s["array"] == key and s["method_index"] == method)
            summary = {k: saved[k] for k in ["med", "q1", "q3", "whislo", "whishi"]}
            zoom.bxp(
                [summary],
                positions=[method + shift],
                widths=0.30,
                patch_artist=True,
                showfliers=False,
                manage_ticks=False,
                boxprops={"facecolor": to_rgba(color, 0.30), "edgecolor": color, "lw": 0.85},
                medianprops={"color": color, "lw": 1.1},
                whiskerprops={"color": color, "lw": 0.75},
                capprops={"color": color, "lw": 0.75},
            )
            zoom.scatter(
                method + shift + offsets,
                arrays[key][method] * 100,
                s=2.7,
                color=color,
                alpha=0.48,
                linewidths=0,
                zorder=3,
                gid=f"zoom:{key}:{method}",
            )
            zoom.scatter(
                method + shift,
                readback["heatmap_row_means"][mass][method] * 100,
                marker="D",
                s=6.5,
                color=color,
                ec="white",
                lw=0.3,
                zorder=5,
            )
    zoom.set_ylabel("(%)", fontsize=6.5, labelpad=3)
    return ax, zoom, stats, maximum


def diagnostic_counts(
    fig: Figure, arrays: dict[str, NDArray[Any]], readback: dict[str, Any]
) -> tuple[Axes, list[dict[str, Any]]]:
    """Aggregate all 120 archived classifications with explicit segment counts."""
    ax = axes(fig, (128, 96, 44, 16), "diagnostic_counts")
    ax.set(xlim=(0, 24), ylim=(-0.5, 4.5))
    ax.set_yticks(range(5), ["P/P", "S/P", "P/S", "S/S", "E/E"])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_xticks([0, 12, 24])
    ax.xaxis.grid(True, color="#E2E8F0", lw=0.4, ls=(0, (2, 3)))
    ax.set_axisbelow(True)
    counts = arrays["mechanism_by_method"]
    ax.barh(range(5), counts[:, 0], height=0.78, color=RED, edgecolor="none", gid="exclusion")
    ax.barh(
        range(5),
        counts[:, 1],
        left=counts[:, 0],
        height=0.78,
        color=COUNT_BLUE,
        edgecolor="none",
        gid="nonattainment",
    )
    for row, (excluded, nonatt) in enumerate(counts):
        for start, value in [(0, excluded), (excluded, nonatt)]:
            if value:
                ax.text(
                    start + value / 2,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=6.5,
                    weight="bold",
                )
    mechanism = readback["mechanism"]
    records: list[dict[str, str]] = []
    for key, classification in [
        ("hard_competitor_beats_reference", "exclusion"),
        ("known_reference_beats_return", "nonattainment"),
    ]:
        records.extend(
            {"case": case, "method": method, "classification": classification}
            for case, method in mechanism[key]
        )
    if len(records) != 120 or len({(r["case"], r["method"]) for r in records}) != 120:
        raise ValueError("The complete saved diagnostic evidence is required.")
    for i, method in enumerate(mechanism["method_order"]):
        observed = [
            sum(r["method"] == method and r["classification"] == name for r in records)
            for name in ["exclusion", "nonattainment"]
        ]
        if not np.array_equal(observed, counts[i]) or sum(observed) != 24:
            raise ValueError("Diagnostic aggregation differs from the archived counts.")
    return ax, records


def paired_rows(
    fig: Figure, arrays: dict[str, NDArray[Any]], readback: dict[str, Any]
) -> tuple[Axes, list[dict[str, Any]]]:
    """Show seven nonzero deltas individually, with all 17 exact zeros counted.

    Case numbers are positions in the complete frozen case order, not ranks.
    All 24 values remain in the source table; zero cases are explicitly aggregated.
    """
    ax = axes(fig, (128, 65.5, 44, 18.3), "paired_rows")
    paired = readback["paired_identity"]
    delta = arrays["paired_delta"]
    if not np.array_equal(delta, paired["difference_ps_minus_pp"]):
        raise ValueError("Paired differences do not match the archive.")
    order = np.argsort(-delta, kind="stable")
    tolerance = paired["tolerance"]
    values = delta[order] * 100
    labels = np.where(
        delta[order] > tolerance,
        "positive",
        np.where(delta[order] < -tolerance, "negative", "tied"),
    )
    if not np.all(delta[order][labels == "tied"] == 0):
        raise ValueError("Use tied rather than zero if any saved tie is only numerical.")
    ax.set(xlim=(-8, 2), ylim=(7.6, 0.4))
    ax.set_xticks([-8, -4, 0, 2])
    nonzero = labels != "tied"
    ax.set_yticks(np.arange(1, 8), [f"C{j + 1:02}" for j in order[nonzero]])
    ax.tick_params(axis="y", length=0)
    ax.axvline(0, color="#64748B", linewidth=0.7)
    for x in [-8, -4, 2]:
        ax.axvline(x, color="#E2E8F0", lw=0.4, ls=(0, (2, 3)), zorder=-1)
    display_rows = np.full(24, np.nan)
    display_rows[nonzero] = np.arange(1, 8)
    for label, color in [("positive", BLUE), ("negative", RED)]:
        mask = labels == label
        ax.hlines(display_rows[mask], 0, values[mask], color=color, lw=1.0)
        ax.scatter(
            values[mask],
            display_rows[mask],
            s=8.5,
            color=color,
            ec="white",
            lw=0.15,
            zorder=3,
            gid=f"paired:{label}",
        )
    text(fig, 150, 60.6, "Δ identity mass (pp)", ha="center")
    records = [
        {
            "rank": i + 1,
            "case": paired["case_order"][int(j)],
            "source_index": int(j),
            "delta_fraction": float(delta[j]),
            "display_pp": float(values[i]),
            "classification": str(labels[i]),
            "case_label": f"C{j + 1:02}",
            "display_row": int(display_rows[i]) if nonzero[i] else None,
            "display_mode": "individual" if nonzero[i] else "exact_zero_count",
        }
        for i, j in enumerate(order)
    ]
    if [
        sum(r["classification"] == label for r in records)
        for label in ["positive", "tied", "negative"]
    ] != list(arrays["paired_counts"]):
        raise ValueError("Paired direction counts differ from their frozen classification.")
    return ax, records


def compose(
    arrays: dict[str, NDArray[Any]],
    readback: dict[str, Any],
    design: dict[str, Any],
    case_orders: dict[str, list[str]],
) -> tuple[Figure, list[Axes], dict[str, Any]]:
    """Use the previous lower row verbatim; rebuild only a and b above 58 mm."""
    fig, _, _ = previous.compose(arrays, readback, design, case_orders)
    keep = {"c1", "c2", "c3", "c4", "spatial_legend", "correctness_colorbar"}
    for ax in list(fig.axes):
        if ax.get_label() not in keep:
            ax.remove()
    for legend in list(fig.legends):
        legend.remove()
    for item in list(fig.texts):
        if item.get_position()[1] * HEIGHT > 58:
            item.remove()
    for artist in list(fig.artists):
        if not isinstance(artist, Line2D) or not np.allclose(
            np.asarray(artist.get_ydata()) * HEIGHT, 57.8, rtol=0, atol=1e-12
        ):
            artist.remove()
    text(fig, 5, 124.5, "a", fontsize=9, weight="bold", gid="panel_label")
    text(
        fig, 11, 124.5, "Identity recovery across 48 controlled cases", fontsize=7.5, weight="bold"
    )
    text(fig, 11, 120.4, "24 controlled cases per mass · 192 endpoints/side")
    text(fig, 117, 124.5, "b", fontsize=9, weight="bold", gid="panel_label")
    text(fig, 123, 124.5, "Objective loss diagnostics", fontsize=7.5, weight="bold")
    for y, color, label in [
        (120.3, RED, "Competitor beats reference (28)"),
        (116.9, COUNT_BLUE, "Reference beats returned plan (92)"),
    ]:
        text(fig, 117, y, "■", color=color)
        text(fig, 120, y, label)
    text(fig, 150, 91.0, "Controls (24 per objective)", ha="center")
    text(fig, 117, 88.0, "Target restriction: P/S − P/P", fontsize=7, weight="bold")
    text(fig, 117, 85.0, "1 higher · 17 unchanged · 6 lower")
    overview, zoom, stats, maximum = distribution_panels(fig, arrays, readback)
    counts, diagnoses = diagnostic_counts(fig, arrays, readback)
    paired, differences = paired_rows(fig, arrays, readback)
    tissue = [ax for ax in fig.axes if ax.get_label() in {"c1", "c2", "c3", "c4"}]
    return (
        fig,
        [overview, zoom, counts, paired, *tissue],
        {
            "box_summaries": stats,
            "diagnostic_cases": diagnoses,
            "paired_order": differences,
            "geometry_max_percent": maximum,
            "geometry_zoom_tick_limits": [0, np.floor(maximum) + 1],
        },
    )


def check_zoom_occlusion(fig: Figure) -> dict[str, Any]:
    """Require disjoint plot areas and no repeated-detail cover of overview glyphs."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    lookup = {ax.get_label(): ax for ax in fig.axes}
    main, zoom = lookup["grouped_boxes"], lookup["geometry_zoom"]
    covered_area = zoom.get_tightbbox(renderer)
    if covered_area is None:
        raise ValueError("Cannot measure zoom bounds.")
    boxes = []
    for item in main.lines:
        boxes.append(item.get_window_extent(renderer))
    for patch in main.patches:
        if isinstance(patch, PathPatch):
            boxes.append(patch.get_window_extent(renderer))
    for collection in main.collections:
        if not isinstance(collection, PathCollection):
            continue
        for xy in collection.get_offset_transform().transform(collection.get_offsets()):
            radius = float(np.sqrt(np.max(collection.get_sizes()))) / 2 * fig.dpi / 72 + 0.5
            boxes.append(
                Bbox.from_extents(xy[0] - radius, xy[1] - radius, xy[0] + radius, xy[1] + radius)
            )
    intersections = []
    for box in boxes:
        area = Bbox.intersection(box, covered_area)
        if area is not None and area.width > 0 and area.height > 0:
            intersections.append(list(box.bounds))
    result = {
        "status": "FAIL" if intersections else "PASS",
        "data_glyphs_checked": len(boxes),
        "covered_data_glyphs": len(intersections),
        "zoom_bbox_pixels": list(covered_area.bounds),
    }
    if intersections:
        raise ValueError(f"Inset obscures {len(intersections)} main data glyphs.")
    overlap = Bbox.intersection(main.get_window_extent(renderer), zoom.get_window_extent(renderer))
    if overlap is not None and overlap.width > 0 and overlap.height > 0:
        raise ValueError("The two independently scaled plot areas overlap.")
    result["separate_plot_areas"] = True
    result["vertical_gap_mm"] = 92 - (65.5 + 13.3)
    return result


def verify_artists(
    fig: Figure, arrays: dict[str, NDArray[Any]], readback: dict[str, Any], records: dict[str, Any]
) -> dict[str, Any]:
    """Verify all original and repeated observations, diagnostic counts and paired values."""
    lookup = {ax.get_label(): ax for ax in fig.axes}
    for name, prefix, count in [("grouped_boxes", "cases", 9), ("geometry_zoom", "zoom", 6)]:
        points = {p.get_gid(): p for p in lookup[name].collections}
        for key in ["heatmap_075", "heatmap_050"]:
            for method in range(count):
                if not np.array_equal(
                    points[f"{prefix}:{key}:{method}"].get_offsets()[:, 1],
                    arrays[key][method] * 100,
                ):
                    raise ValueError("An original or repeated observation changed.")
    bars = [p for p in lookup["diagnostic_counts"].patches if isinstance(p, Rectangle)]
    if len(bars) != 10 or not np.array_equal(
        [bar.get_width() for bar in bars], arrays["mechanism_by_method"].T.reshape(-1)
    ):
        raise ValueError("The saved diagnostic counts changed.")
    paired = {c.get_gid(): c for c in lookup["paired_rows"].collections}
    for label in ["positive", "negative"]:
        wanted = [
            [r["display_pp"], r["display_row"]]
            for r in records["paired_order"]
            if r["classification"] == label
        ]
        if not np.array_equal(paired[f"paired:{label}"].get_offsets(), wanted):
            raise ValueError("A paired delta changed.")
    zero_rows = [r for r in records["paired_order"] if r["classification"] == "tied"]
    if len(zero_rows) != 17 or any(r["delta_fraction"] != 0 for r in zero_rows):
        raise ValueError("Only the 17 exactly zero differences can be aggregated.")
    for row in records["paired_order"]:
        if row["delta_fraction"] != arrays["paired_delta"][row["source_index"]]:
            raise ValueError("The complete companion must retain every exact paired value.")
    for i, spatial_method in enumerate(previous.baseline.previous.baseline.SELECTED):
        c = {v.get_gid(): v for v in lookup[f"c{i+1}"].collections}
        mask = arrays["covered_" + spatial_method]
        if not (
            np.array_equal(c["cortical_context"].get_offsets(), arrays["parent_xy"])
            and np.array_equal(c["covered_receivers"].get_offsets(), arrays["target_xy"][mask])
            and np.array_equal(c["uncovered_receivers"].get_offsets(), arrays["target_xy"][~mask])
            and np.array_equal(
                c["covered_receivers"].get_array(), arrays["fraction_" + spatial_method][mask]
            )
        ):
            raise ValueError("A locked spatial array changed.")
    means = {c.get_gid(): c for c in lookup["grouped_boxes"].collections}
    for key, mass in [("heatmap_075", "0.75"), ("heatmap_050", "0.5")]:
        for i in range(9):
            if (
                means[f"mean:{key}:{i}"].get_offsets()[0, 1]
                != readback["heatmap_row_means"][mass][i] * 100
            ):
                raise ValueError("An archived mean changed.")
    return {
        "status": "PASS",
        "unique_case_scores": 432,
        "repeated_zoom_scores": 288,
        "diagnostic_records": 120,
        "paired_differences": 24,
        "individual_nonzero_differences": 7,
        "aggregated_exact_zero_differences": 17,
        "native_maps": 4,
    }


def audit_review_semantics(
    readback: dict[str, Any], case_orders: dict[str, list[str]]
) -> dict[str, Any]:
    """Check units and diagnostic partition using saved records, without rescoring.

    Mutual exclusivity here is an observed property of these 120 records, not a
    universal logical relation between the two diagnostic statements.
    """
    data = ROOT / "runs/research/controlled_missingness_noise_001"
    paths = [
        data / "comparison.csv",
        data / "checks/exact_hard_witnesses.json",
        data / "config.json",
    ]
    binding = json.loads((SEALED / "source_binding.json").read_text(encoding="utf-8"))
    identities = {}
    for path in paths:
        key = path.relative_to(ROOT).as_posix()
        identities[key] = digest(path)
        if identities[key] != binding["parent_sources"][key]:
            raise ValueError(f"Saved semantic source changed: {key}")
    with paths[0].open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    lookup = {(r["case"], r["method"]): r for r in rows}
    witnesses = json.loads(paths[1].read_text(encoding="utf-8"))["records"]
    selected = [r for r in witnesses if float(r["delta"]) == 0.1]
    if len(lookup) != 432 or len(selected) != 120:
        raise ValueError("The archived experimental unit count changed.")
    excluded, nonattainment = set(), set()
    overlap = missing = 0
    for record in selected:
        case_key = (record["case"], record["method"])
        saved = lookup[case_key]
        hard = Fraction(record["improvement_exact"]) > Fraction(1, 10**10)
        beats_return = float(saved["identity_reference_loss"]) < float(
            saved["returned_geometric_loss"]
        )
        if hard != record["material_witness"]:
            raise ValueError("An archived hard-witness flag is inconsistent.")
        overlap += int(hard and beats_return)
        missing += int(not hard and not beats_return)
        if hard:
            if saved["objective_status"] != "REFERENCE_BEATEN":
                raise ValueError("Reference exclusion differs from the saved status.")
            excluded.add(case_key)
        if beats_return:
            if saved["objective_status"] != "RETURN_BEATEN_BY_REFERENCE":
                raise ValueError("Nonattainment differs from the saved status.")
            nonattainment.add(case_key)
    mechanism = readback["mechanism"]
    if (
        overlap
        or missing
        or excluded != {tuple(v) for v in mechanism["hard_competitor_beats_reference"]}
        or nonattainment != {tuple(v) for v in mechanism["known_reference_beats_return"]}
    ):
        raise ValueError("The saved diagnostic partition is not exhaustive and exclusive.")
    units = {}
    for mass, cases in case_orders.items():
        geometry_ids = {
            "_".join(p for p in case.split("_") if not p.startswith("d")) for case in cases
        }
        noise_counts = {
            noise: sum(f"_{noise}_" in case for case in cases) for noise in ["d010", "d200"]
        }
        if len(cases) != 24 or len(geometry_ids) != 12 or set(noise_counts.values()) != {12}:
            raise ValueError("Per-mass case composition does not match the archive.")
        units[mass] = {
            "cases": 24,
            "section_mask_draw_combinations": 12,
            "count_noise_settings": 2,
            "noise_counts": noise_counts,
        }
    return {
        "status": "PASS",
        "source_hashes": identities,
        "per_mass_units": units,
        "diagnostic_records": 120,
        "exclusion": len(excluded),
        "nonattainment": len(nonattainment),
        "both_flags": overlap,
        "neither_flag": missing,
        "partition_scope": "Observed frozen records only; not universal logical exclusivity",
        "review_text_correction": (
            "24 cases per box include two noise levels, not 24 distinct geometries"
        ),
        "ee_definition": "Euclidean GW: Euclidean distances on both source and target",
        "new_fits": 0,
        "new_scores": 0,
    }


def main() -> None:
    """Create a review-only figure and exact case-level companions without refitting."""
    run = new_artifact_directory(ROOT, "figures", "main_controlled_split")
    (run / "qa").mkdir()
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    if digest(Path(previous.__file__)) != digest(BASELINE / Path(previous.__file__).name):
        raise ValueError("The reviewed baseline source changed.")
    identity = json.loads((BASELINE / "source_identity.json").read_text(encoding="utf-8"))
    for name, saved in identity["sources"].items():
        if digest(ROOT / name) != saved:
            raise ValueError(f"A frozen dependency changed: {name}")
    with np.load(SEALED / "displayed_arrays.npz", allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    array_ids = {
        k: {
            "dtype": str(v.dtype),
            "shape": list(v.shape),
            "sha256_bytes": hashlib.sha256(v.tobytes()).hexdigest(),
        }
        for k, v in arrays.items()
    }
    if array_ids != identity["arrays"]:
        raise ValueError("The sealed numeric arrays changed.")
    readback = json.loads((SEALED / "readback.json").read_text(encoding="utf-8"))
    semantic_audit = audit_review_semantics(readback, identity["case_orders"])
    write_json(run / "qa/statistical_units_and_diagnostics.json", semantic_audit)
    style = previous.baseline.previous.baseline
    design = json.loads(style.DESIGN.read_text(encoding="utf-8"))
    style.set_publication_style(style.load_profile())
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
            "hatch.linewidth": 0.25,
        }
    )
    fig, plots, records = compose(arrays, readback, design, identity["case_orders"])
    old_records = json.loads((REVIEW_BASELINE / "display_records.json").read_text(encoding="utf-8"))
    if records["box_summaries"] != old_records["box_summaries"]:
        raise ValueError("Box summaries differ from the reviewed baseline.")
    write_json(run / "display_records.json", records)
    write_json(run / "qa/artist_readback.json", verify_artists(fig, arrays, readback, records))
    write_json(run / "qa/zoom_occlusion.json", check_zoom_occlusion(fig))
    bounds_module = previous.baseline.previous
    old_height = bounds_module.HEIGHT
    try:
        bounds_module.HEIGHT = HEIGHT
        bounds = bounds_module.text_audit(fig)
    finally:
        bounds_module.HEIGHT = old_height
    write_json(run / "qa/text_bounds.json", bounds)
    require_matplotlib_panel_alignment(
        fig,
        axes=plots,
        panel_ids=[ax.get_label() for ax in plots],
        row_groups=[{"id": "native_maps", "panels": ["c1", "c2", "c3", "c4"]}],
        column_groups=[
            {"id": "separated_scales", "panels": ["grouped_boxes", "geometry_zoom"]},
            {"id": "diagnostic_questions", "panels": ["diagnostic_counts", "paired_rows"]},
        ],
        json_out=run / "qa/panel_alignment.json",
        strict=True,
    )
    fig.savefig(run / "figure_preview.png", dpi=300, facecolor="white")
    previous.pixel_lock(run)
    shutil.copyfile(Path(__file__), run / Path(__file__).name)
    for name, rows in [
        ("diagnostic_cases.csv", records["diagnostic_cases"]),
        ("paired_differences.csv", records["paired_order"]),
    ]:
        with (run / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(
        run / "source_identity.json",
        {
            **identity,
            "baseline": BASELINE.relative_to(ROOT).as_posix(),
            "arrays": array_ids,
            "baseline_script_sha256": digest(Path(previous.__file__)),
            "visual_baseline": REVIEW_BASELINE.relative_to(ROOT).as_posix(),
            "review_baseline_source_sha256": digest(REVIEW_BASELINE / Path(__file__).name),
            "sources_unchanged": all(digest(ROOT / p) == h for p, h in identity["sources"].items()),
        },
    )
    (run / "caption.md").write_text(
        "",
        encoding="utf-8",
    )
    write_json(
        run / "display_changes.json",
        {
            "instruction": "User-approved redesign: separate scales and two diagnostic questions",
            "size_mm": [178, 128],
            "a_b_envelope_width_mm": [106, 56],
            "gap_mm": 6,
            "scope": "Only a/b; c stays pixel-identical",
            "a": (
                "Full 432 observations above; repeated 288 geometry scores on separate scale below"
            ),
            "b": ("In-segment diagnostic counts; seven nonzero effects and 17 counted zeros"),
            "detail_preservation": "All 120 diagnostic IDs in local companion, no supplement edit",
            "layout_adjustment": (
                "Reviewer coordinates adjusted to preserve font floor and c clearance"
            ),
            "count_labels": "Direct segment integers; removed redundant right-side count table",
            "new_visual_changes": "Separated full-scale and detail axes; no nested inset or guides",
            "alignment_exemption": (
                "Different statistical axes use different heights; a scales share both x edges"
            ),
            "figure_contract": {
                "question": (
                    "Does geometric objective performance imply controlled identity recovery?"
                ),
                "claim": (
                    "Low geometric recovery coexists with reference exclusion and numerical "
                    "nonattainment; target restriction is not a general remedy in these cases."
                ),
                "roles": {
                    "a": "Complete distributions and separately scaled geometry detail",
                    "b": "Objective diagnosis followed by paired recovery consequences",
                    "c": "Prespecified spatial manifestation, unchanged",
                },
                "archetype": "image plate + quant",
                "aggregation": (
                    "17 exact-zero differences counted together; all 24 case records retained"
                ),
                "data_changes": "None; archived scores, means, diagnoses and spatial arrays only",
            },
        },
    )
    if bounds["status"] != "PASS":
        print(
            json.dumps(
                {
                    "run": str(run),
                    "status": "needs_spacing",
                    "outside": bounds["outside"],
                    "overlaps": bounds["overlaps"],
                }
            )
        )
        plt.close(fig)
        return
    fig.savefig(run / "fig_03.pdf", dpi=450, facecolor="white")
    fig.savefig(run / "fig_03.svg", dpi=450, facecolor="white")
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
        run_required_check(
            [sys.executable, str(SKILL / args[0]), *args[1:]],
            log_path=run / "qa" / (name + ".log"),
            timeout=60,
        )
    plt.close(fig)
    print(json.dumps({"run": str(run), "status": "exported"}))


if __name__ == "__main__":
    main()
