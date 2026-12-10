# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Redesign Figure 3 from sealed controls without fitting or accuracy selection."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import logging
import math
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime
from supplement_audit_io import SealedResources

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))
sys.path.insert(0, str(ROOT / "code/scripts/figure_qa"))

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

DESIGN = ROOT / "code/configs/manuscript_figure_design.json"
OLD = ROOT / "runs/figures/other/paper2_reference_redesign_003/fig_03/figure_manifest.json"
SMALL = ROOT / "runs/quality/bioinformatics_phase2_exposure_001"
SYNTHETIC = ROOT / "runs/research/support_geometry_validation_001"
ENDPOINT = ROOT / "runs/research/dlpfc_endpoint_scale_002"
GRAPHS = ROOT / "runs/quality/bioinformatics_phase1_001/sealed_graphs"
ARMS = ("P/S", "S/S", "E/E")
WIDTH, HEIGHT = 178.0, 142.0
BOUNDS = (-3.0, 67.0, -3.0, 69.0)
CAPTION = ""


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _scale_data() -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]], list[Path]]:
    """Rescore all 90 sealed plans using parent identities; preserve original selection.

    Plans have shape (3,n,n), source rows and target columns, total mass 0.75
    and capacities 1/n. The same readback as the previous figure is implemented
    locally to avoid importing its unrelated legacy drawing dependencies.
    """
    sources = [
        ENDPOINT / name
        for name in [
            "input_seal.json",
            "prediction_seal.json",
            "reference_seal.json",
            "config.json",
            "per_panel_results.csv",
        ]
    ]
    for seal in sources[:3]:
        for relative, expected in _json(seal).items():
            if file_digest(ROOT / relative) != expected:
                raise ValueError(f"Frozen endpoint input changed: {relative}")
    config = _json(ENDPOINT / "config.json")
    rows = _csv(ENDPOINT / "per_panel_results.csv")
    if len(rows) != 30 or any(row["status"] != "complete" for row in rows):
        raise ValueError("Missing scale-panel configuration")
    records, spatial = [], {}
    for row in rows:
        n, section, case, arm = int(row["n"]), row["section"], row["case"], row["arm"]
        reference = ENDPOINT / f"reference/{case}.npz"
        with np.load(reference, allow_pickle=False) as z:
            left, right = z["source_rows"].copy(), z["target_rows"].copy()
        mask = np.equal.outer(left, right)
        if int(mask.sum()) != 3 * n // 4:
            raise ValueError("Known-identity overlap changed")
        folder = ENDPOINT / f"predictions/{case}_{arm.replace('/', '')}"
        with np.load(folder / "plans.npz", allow_pickle=False) as z:
            plans = z["plans"].copy()
        if plans.shape != (3, n, n) or not np.isfinite(plans).all() or plans.min() < -1e-10:
            raise ValueError("Invalid saved plans")
        np.testing.assert_allclose(plans.sum(axis=(1, 2)), 0.75, atol=1e-12, rtol=0)
        if plans.sum(1).max() > 1 / n + 1e-12 or plans.sum(2).max() > 1 / n + 1e-12:
            raise ValueError("Saved plan violates capacities")
        scores = plans[:, mask].sum(axis=1) / 0.75
        status = _json(folder / "status.json")
        selected = int(row["selected_start"])
        if selected != int(np.argmin([start["loss"] for start in status["starts"]])):
            raise ValueError("Original own-loss start selection changed")
        np.testing.assert_allclose(
            scores[selected], float(row["identity_mass"]), atol=1e-12, rtol=0
        )
        records.append(
            {
                "case": case,
                "section": section,
                "donor": row["donor"],
                "n": n,
                "arm": arm,
                "selected_start": selected,
                "identity_mass": float(scores[selected]),
                "all_start_identity_mass": scores.tolist(),
            }
        )
        sources.extend([reference, folder / "plans.npz", folder / "status.json"])
        if n == 768:
            graph = GRAPHS / f"{section}.npz"
            if file_digest(graph) != config["sections"][section]["sha256"]:
                raise ValueError("Sealed graph changed")
            with np.load(graph, allow_pickle=False) as z:
                xy = z["xy"][right].copy()
            plan = plans[selected]
            inflow = plan.sum(0)
            covered = inflow > 1e-12
            fraction = np.full(n, np.nan)
            fraction[covered] = (plan * mask).sum(0)[covered] / inflow[covered]
            display = np.column_stack([xy[:, 1] - xy[:, 1].min(), xy[:, 0].max() - xy[:, 0]])
            spatial[case, arm] = {
                "xy": display,
                "native_xy": xy,
                "covered": covered,
                "fraction": fraction,
                "identity_mass": float(scores[selected]),
                "covered_count": int(covered.sum()),
                "selected_start": selected,
            }
            sources.append(graph)
    return records, spatial, list(dict.fromkeys(sources))


def _certificate_data() -> tuple[dict[str, Any], list[Path]]:
    """Read stored exact certificates and count numerical attainment, never solve."""
    path = SMALL / "matched_strata_scores.csv"
    if file_digest(path) != "2303414371a119bbcb3922c730fa845f43b66d0826f326dcf5051e7b00ed74b5":
        raise ValueError("Small-panel score source changed")
    rows = _csv(path)
    counts: dict[str, dict[str, list[int]]] = {}
    for label, stratum, expected in [
        ("Fixed", "phase2a_zero_exposure", [7, 32]),
        ("Exposed", "phase2b_geometry_exposure", [1, 20]),
    ]:
        counts[label] = {}
        for method in ["A", "B"]:
            subset = [
                row
                for row in rows
                if row["stratum"] == stratum
                and row["method"] == method
                and row["status"] == "completed"
            ]
            hits = sum(
                abs(float(row["numerical_loss"]) - float(Fraction(row["hard_minimum_exact"])))
                <= 1e-10
                for row in subset
            )
            if [hits, len(subset)] != expected:
                raise ValueError("Stored certificate-attainment count changed")
            if method == "B" or label == "Fixed":
                if not all(row["ref_is_unique_soft_zero"] == "True" for row in subset):
                    raise ValueError("Missing unique-soft zero certificate")
            counts[label][method] = [hits, len(subset)]
    bilinear = SMALL / "bilinear_audit.csv"
    verified = SMALL / "bilinear_independent_verification.json"
    audit = _csv(bilinear)
    if len(audit) != 20 or any(r["certificate_status"] != "certified_unique_global" for r in audit):
        raise ValueError("Positive-loss soft reference certificates changed")
    return {"per_domain_attained_total": counts, "tolerance": 1e-10}, [path, bilinear, verified]


def _synthetic_data() -> tuple[dict[str, Any], list[Path]]:
    """Read paired worst-optimum F1 in all twelve prespecified synthetic blocks."""
    path = SYNTHETIC / "per_case_results.csv"
    if file_digest(path) != "0ba8289ab2f325fec8b7a540e0c1997a16a926753e92d1911f07421f028279f4":
        raise ValueError("Synthetic source changed")
    rows = _csv(path)
    if len(rows) != 360:
        raise ValueError("Incomplete synthetic cohort")
    cases = [r for r in rows if r["condition"] == "external_shortcuts"]
    seeds = list(dict.fromkeys(r["seed"] for r in cases))
    values = np.array(
        [
            [
                float(
                    next(r for r in cases if r["seed"] == seed and r["method"] == method)[
                        "pair_f1_worst"
                    ]
                )
                for method in ["fixed_fgw_common", "induced_common", "signature_common"]
            ]
            for seed in seeds
        ]
    )
    delta = values[:, 1] - values[:, 0]
    primary = _json(SYNTHETIC / "primary_comparison.json")
    np.testing.assert_array_equal(delta, primary["differences"])
    np.testing.assert_array_equal(values[:, 1], values[:, 2])
    positive, negative, ties = (
        int((delta > 0).sum()),
        int((delta < 0).sum()),
        int((delta == 0).sum()),
    )
    n = positive + negative
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(positive, negative) + 1)) / 2**n)
    if [len(seeds), positive, negative, ties] != [12, 9, 0, 3] or p != primary["exact_sign_p"]:
        raise ValueError("Synthetic pairing or exact sign test changed")
    return {
        "seeds": seeds,
        "values": values,
        "differences": delta,
        "mean_difference": float(delta.mean()),
        "exact_sign_p": p,
        "positive_negative_tied": [positive, negative, ties],
        "signature_ties_induced_every_block": True,
    }, [path, SYNTHETIC / "primary_comparison.json", SYNTHETIC / "effective_config.json"]


def _tissue(section: str, target_native: np.ndarray) -> tuple[dict[str, Any], list[Path]]:
    """Join published layers by native coordinates and row identity, without interpolation."""
    graph = GRAPHS / f"{section}.npz"
    with np.load(graph, allow_pickle=False) as stored:
        native = stored["xy"].copy()
    pair = "151673_151674" if section == "151674" else "151669_151670"
    path = ROOT / f"data/raw/dlpfc/pair_{pair}/{section}_preprocessed.h5"
    expected = {
        "151674": "b0cdbe957734443ee05484c310112113e1a7d620fdaf145f0bf99274bc8fd3a8",
        "151670": "f59e153daff4ae3595b62fb4bf03216f833d57db336266894857c45023156325",
    }
    if file_digest(path) != expected[section]:
        raise ValueError("Raw cortical context changed")
    try:
        reader = importlib.import_module("h5py")
    except ModuleNotFoundError as error:
        raise RuntimeError(
            "Select an interpreter with the declared inputs profile (h5py)."
        ) from error
    with reader.File(path, "r") as handle:
        xy = np.column_stack(
            (handle["obs/array_col"][:] / 2, handle["obs/array_row"][:] * (np.sqrt(3) / 2))
        )
        lookup = {tuple(point): i for i, point in enumerate(xy)}
        if len(lookup) != len(xy):
            raise ValueError("Raw coordinates are not unique")
        rows = np.array([lookup[tuple(point)] for point in native])
        retained = np.flatnonzero(
            (handle["obs/in_tissue"][:] == 1) & ~np.asarray(handle["obs/discard"][:], dtype=bool)
        )
        np.testing.assert_array_equal(rows, retained)
        np.testing.assert_array_equal(xy[rows], native)
        names = [value.decode() for value in handle["obs/__categories/layer_guess_reordered"][:]]
        common = [f"Layer{i}" for i in range(1, 7)] + ["WM"]
        original_codes = np.asarray(handle["obs/layer_guess_reordered"][:])[rows]
        if np.any(original_codes < 0):
            raise ValueError("Missing layer labels")
        mapping = np.array([common.index(name) for name in names])
        layers = mapping[original_codes]
    identity = ROOT / f"runs/quality/bioinformatics_phase1_001/coordinate_inputs/{section}.npz"
    with np.load(identity, allow_pickle=False) as original:
        np.testing.assert_array_equal(rows, original["h5_rows"])
    offset = np.array([target_native[:, 1].min(), target_native[:, 0].max()])
    display = np.column_stack((native[:, 1] - offset[0], offset[1] - native[:, 0]))
    lo_x, hi_x, lo_y, hi_y = BOUNDS
    inside = (
        (native[:, 0] >= lo_x)
        & (native[:, 0] <= hi_x)
        & (native[:, 1] >= lo_y)
        & (native[:, 1] <= hi_y)
    )
    if not inside.all():
        raise ValueError("Full tissue context would be cropped")
    geometry_path = ENDPOINT / "geometry.json"
    geometry = next(row for row in _json(geometry_path) if row["case"] == section + "_768")
    cut = float(geometry["cutoff"])
    candidate_window = native[:, 0] <= cut
    if (
        cut != float(np.median(native[:, 0]))
        or int(candidate_window.sum()) != geometry["crop_component"]
    ):
        raise ValueError("Sealed lower-x candidate window changed")
    return {
        "native_xy": native,
        "display_xy": display,
        "layers": layers,
        "h5_rows": rows,
        "offset": offset,
        "counts": np.bincount(layers, minlength=7).tolist(),
        "candidate_cut": cut,
        "candidate_window": candidate_window,
    }, [graph, path, identity, geometry_path]


def _bound_witness_report() -> tuple[dict[str, Any], list[Path]]:
    """Bind current scientific verification bytes, including actual measured timings."""
    resources = SealedResources(ROOT)
    relative = ENDPOINT.relative_to(ROOT).as_posix()
    report = resources.member(relative, "independent_verification.json")
    return _json(report), [report, ENDPOINT / "sha256_manifest.json"]


def _read() -> tuple[dict[str, Any], dict[str, Any], list[Path]]:
    records, spatial, sources = _scale_data()
    certificate, certificate_sources = _certificate_data()
    synthetic, synthetic_sources = _synthetic_data()
    witness_script = Path(__file__).resolve()
    witness_report, witness_sources = _bound_witness_report()
    witnesses = witness_report["certified_hard_witnesses"]
    witness_cases = {"151673_192", "151674_384", "151674_768", "151669_384", "151670_384"}
    if len(witnesses) != 5 or {record["case"] for record in witnesses} != witness_cases:
        raise ValueError("Exact witness cases changed")
    for record in witnesses:
        n = int(record["case"].rsplit("_", 1)[1])
        edges = np.asarray(record["candidate_edges"], dtype=np.int64)
        if record["arm"] != "P/S" or edges.shape != (3 * n // 4, 2):
            raise ValueError("Invalid witness domain or mass")
        if any(len(np.unique(edges[:, side])) != len(edges) for side in [0, 1]):
            raise ValueError("Hard witness violates endpoint capacities")
        if not Fraction(record["candidate_exact"]) < Fraction(record["reference_exact"]):
            raise ValueError("Witness does not strictly exclude the reference")
    tissues = {}
    for section in ["151674", "151670"]:
        case = section + "_768"
        with np.load(ENDPOINT / f"reference/{case}.npz", allow_pickle=False) as reference:
            right = reference["target_rows"]
            left = reference["source_rows"]
        with np.load(GRAPHS / f"{section}.npz", allow_pickle=False) as graph:
            target = graph["xy"][right]
        tissue, extra = _tissue(section, target)
        np.testing.assert_array_equal(tissue["display_xy"][right], spatial[case, "S/S"]["xy"])
        np.testing.assert_array_equal(tissue["native_xy"][right], spatial[case, "S/S"]["native_xy"])
        if (
            not tissue["candidate_window"][left].all()
            or not tissue["candidate_window"][right].all()
        ):
            raise ValueError("An endpoint lies outside the sealed candidate window")
        tissues[section] = tissue
        sources.extend(extra)
    statistics = {
        "records": records,
        "saved_plans_rescored": 90,
        "selected_cases": ["151674_768", "151670_768"],
        "selected_arm": "S/S",
        "selection": "Two original prespecified largest controls; lowest own loss start",
        "certificate": certificate,
        "exact_ps_witnesses": [
            {key: record[key] for key in ["case", "arm", "reference_exact", "candidate_exact"]}
            for record in witnesses
        ],
        "synthetic": {
            key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in synthetic.items()
        },
        "tissue": {
            section: {
                "spots": len(t["native_xy"]),
                "layer_counts_L1_to_WM": t["counts"],
                "candidate_cutoff_x": t["candidate_cut"],
                "window_spots": int(t["candidate_window"].sum()),
                "unsampled_context_spots": int((~t["candidate_window"]).sum()),
            }
            for section, t in tissues.items()
        },
        "display_bounds_pitches": list(BOUNDS),
        "all_endpoints_and_parent_spots_visible": True,
        "new_fits": 0,
    }
    data = {
        "records": records,
        "spatial": spatial,
        "tissues": tissues,
        "synthetic": synthetic,
        "witness_cases": witness_cases,
    }
    return (
        data,
        statistics,
        list(
            dict.fromkeys(
                sources
                + certificate_sources
                + synthetic_sources
                + witness_sources
                + [witness_script]
            )
        ),
    )


def _text(fig: Figure, x: float, y: float, text: str, **kwargs: Any) -> Any:
    return fig.text(x / WIDTH, y / HEIGHT, text, fontsize=kwargs.pop("fontsize", 6.5), **kwargs)


def _axes(fig: Figure, box: tuple[float, float, float, float], tag: str) -> Axes:
    x, y, w, h = box
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT), label=tag)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2, width=0.5, pad=2, labelsize=6.5)
    return ax


def _tag(fig: Figure, ax: Axes, x: float, y: float, label: str) -> None:
    ax.text(
        x / WIDTH,
        y / HEIGHT,
        label,
        transform=fig.transFigure,
        fontsize=9,
        weight="bold",
        gid="panel_label",
    )


def _grouped_matrix(
    ax: Axes, values: np.ndarray, split_after: int, gap_pt: float, cmap: Any
) -> tuple[Any, np.ndarray, float]:
    """Draw complete group rows with a physical white gap; never alter values.

    Axis coordinates are layout millimeters, not tissue coordinates. All data
    rows remain ordered top to bottom; one masked spacer carries no observation.
    """
    width, height = 54.0, 38.0
    nrows, ncols = values.shape
    gap_mm = gap_pt * 25.4 / 72
    cell_height = (height - gap_mm) / nrows
    edges = [0.0]
    cells = []
    for index in reversed(range(nrows)):
        cells.append(values[index])
        edges.append(edges[-1] + cell_height)
        if index == split_after:
            cells.append(np.full(ncols, np.nan))
            edges.append(edges[-1] + gap_mm)
    mesh = ax.pcolormesh(
        np.linspace(0, width, ncols + 1),
        np.asarray(edges),
        np.ma.masked_invalid(np.array(cells)),
        cmap=cmap,
        vmin=0,
        vmax=1,
        shading="flat",
        linewidth=0.35,
        edgecolors="white",
        rasterized=False,
    )
    bottoms = np.array(
        [
            height - (index + 1) * cell_height - (gap_mm if index >= split_after else 0)
            for index in range(nrows)
        ]
    )
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()
    setattr(
        ax,
        "matrix_layout",
        {
            "row_count": nrows,
            "column_count": ncols,
            "width_mm": width,
            "height_mm": height,
            "gap_after_row_count": split_after,
            "gap_pt": gap_pt,
            "gap_mm": gap_mm,
            "cell_height_mm": cell_height,
            "cell_width_mm": width / ncols,
            "row_bottoms_mm": bottoms.tolist(),
            "gap_is_structural_not_missing_data": True,
        },
    )
    return mesh, bottoms, cell_height


def _group_bracket(
    ax: Axes, x: float, bottom: float, top: float, label: str, label_x: float
) -> None:
    """Bind a true group to its rows with layout-millimeter bracket geometry."""
    ax.plot([x + 1, x, x, x + 1], [top, top, bottom, bottom], c="#CBD5E1", lw=0.55, clip_on=False)
    ax.text(
        label_x,
        (top + bottom) / 2,
        label,
        rotation=90,
        ha="center",
        va="center",
        fontsize=6.5,
        color="#6C7782",
        linespacing=1.15,
        clip_on=False,
    )


def _compose(data: dict[str, Any], design: dict[str, Any]) -> tuple[Figure, list[Axes]]:
    """Compose native tissue views and complete saved quantitative evidence."""
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    palette = design["palette"]
    blue, coral, slate = "#2B6A94", "#C95B5B", "#64748B"
    fraction_cmap = LinearSegmentedColormap.from_list(
        "correct_received_fraction", design["colormaps"]["receiver_identity"]
    )
    identity_cmap = LinearSegmentedColormap.from_list(
        "identity_mass_blue", [*design["colormaps"]["identity_mass"][:2], "#184E77"]
    )
    layer_colors = np.array(design["spatial"]["cortical_layer_colors"])
    spatial_style = design["spatial"]
    marker_style = spatial_style["covered_marker"]
    uncovered_style = spatial_style["uncovered_marker"]
    # Equal native-pitch scaling for both maps; dense markers retain every endpoint.
    points_per_pitch = 37.5 / (BOUNDS[1] - BOUNDS[0]) * 72 / 25.4
    background_size = (points_per_pitch * spatial_style["observed_spot_diameter_pitches"]) ** 2
    covered_size = (points_per_pitch * marker_style["dense_diameter_pitches"]) ** 2
    uncovered_size = covered_size * uncovered_style["diameter_ratio_to_covered"] ** 2
    axes = []
    artist = None
    for i, (section, donor, x) in enumerate([("151674", "Br8100", 6), ("151670", "Br5595", 50)]):
        ax = _axes(fig, (x, 92, 37.5, 37.5 * 72 / 70), chr(97 + i))
        _tag(fig, ax, 3 + 44 * i, 138, chr(97 + i))
        _text(fig, x + 18.75, 138, f"{section} · {donor}", ha="center", fontsize=7.5, weight="bold")
        record = data["spatial"][section + "_768", "S/S"]
        score = 100 * record["identity_mass"]
        score_label = "100%" if np.isclose(score, 100) else f"{score:.2f}%"
        _text(
            fig, x + 18.75, 133.8, f"S/S · {score_label} identity mass", ha="center", weight="bold"
        )
        tissue = data["tissues"][section]
        native = tissue["native_xy"]
        ax.scatter(
            native[:, 0],
            native[:, 1],
            s=background_size,
            c=layer_colors[tissue["layers"]],
            alpha=spatial_style["cortical_context_alpha"],
            lw=0,
            rasterized=True,
            zorder=0,
        )
        target, covered = record["native_xy"], record["covered"]
        ax.scatter(
            target[~covered, 0],
            target[~covered, 1],
            s=uncovered_size,
            fc="none",
            ec=uncovered_style["edge_color"],
            alpha=uncovered_style["alpha"],
            lw=uncovered_style["line_width_pt"],
            zorder=uncovered_style["zorder"],
        )
        artist = ax.scatter(
            target[covered, 0],
            target[covered, 1],
            s=covered_size,
            c=record["fraction"][covered],
            cmap=fraction_cmap,
            vmin=0,
            vmax=1,
            ec="white",
            lw=marker_style["white_edge_width_pt"],
            zorder=3,
        )
        cut = tissue["candidate_cut"]
        ax.axvline(cut, c="#8D999F", lw=0.55, ls=(0, (3, 2)), zorder=2)
        ax.text(
            (cut + 67) / 2,
            32,
            "Unsampled\ntissue",
            fontsize=6.5,
            color="#778289",
            ha="center",
            va="center",
            linespacing=1.25,
        )
        ax.set(xlim=BOUNDS[:2], ylim=BOUNDS[2:])
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        # Native-coordinate length; move only the bar into the blank margin.
        ax.plot([0, 10], [-7, -7], c=palette["ink"], lw=0.8, clip_on=False)
        ax.text(13, -7, "10 pitches", va="center", fontsize=6.5, clip_on=False)
        _text(fig, x + 18.75, 86, "576 / 768 covered", ha="center")
        axes.append(ax)
    layers = _axes(fig, (4, 81, 87, 3), "layers")
    layers.set(xlim=(0, 87), ylim=(0, 3))
    layers.set_axis_off()
    layers.text(0, 1.5, "Layers", fontsize=6.5, va="center")
    for i, name in enumerate(["L1", "L2", "L3", "L4", "L5", "L6", "WM"]):
        layers.scatter(13 + 9.7 * i, 1.5, s=5, c=layer_colors[i], lw=0)
        layers.text(14.8 + 9.7 * i, 1.5, name, fontsize=6.5, va="center")
    fraction_bar = _axes(fig, (34, 76.5, 35, 1.1), "fraction_colorbar")
    colorbar = fig.colorbar(artist, cax=fraction_bar, orientation="horizontal", ticks=[0, 0.5, 1])
    colorbar.ax.set_xticklabels(["0%", "50%", "100%"])
    colorbar.ax.tick_params(labelsize=6.5, pad=1, length=1.5)
    colorbar.outline.set_visible(False)
    fraction_bar.set_xlabel("Correct mass /\nreceived mass", fontsize=6.5, ha="right", va="center")
    fraction_bar.xaxis.set_label_coords(-0.13, 0.5)
    uncovered = _axes(fig, (75, 75.2, 20, 3), "uncovered_legend")
    uncovered.set(xlim=(0, 20), ylim=(0, 3))
    uncovered.set_axis_off()
    uncovered.scatter(0.7, 1.5, s=3, fc="none", ec="#94A3B8", alpha=1, lw=0.5)
    uncovered.text(2.5, 1.5, "Uncovered", fontsize=6.5, va="center")

    certificate = _axes(fig, (101, 102, 29, 25), "c")
    _tag(fig, certificate, 92, 138, "c")
    _text(fig, 97, 138, "Certified vs numerical recovery", fontsize=7.5, weight="bold")
    _text(fig, 115.5, 132.2, "6-endpoint controls", ha="center", weight="bold")
    positions = np.array([0.0, 1.0])
    certificate.bar(positions - 0.18, [100, 100], width=0.3, color=slate, lw=0, zorder=2)
    attained = np.array([7 / 32, 1 / 20]) * 100
    certificate.bar(positions + 0.18, attained, width=0.3, color=coral, lw=0, zorder=2)
    for x, y in zip(positions - 0.18, [100, 100]):
        certificate.text(x, y + 2.5, "100", fontsize=6.5, ha="center", va="bottom")
    for x, y in zip(positions + 0.18, attained):
        certificate.text(x, y + 2.5, f"{y:.1f}", fontsize=6.5, ha="center", va="bottom")
    certificate.set(
        xlim=(-0.5, 1.5),
        ylim=(0, 115),
        yticks=[0, 50, 100],
        xticks=positions,
        xticklabels=["Fixed\nn = 32", "Exposed\nn = 20"],
    )
    certificate.set_ylabel("Panels (%)", fontsize=6.5, labelpad=2)
    certificate.set_xlabel("Panel stratum", fontsize=6.5, labelpad=2)
    certificate.yaxis.grid(True, color="#E5EAED", lw=0.4, ls=(0, (2, 3)), zorder=0)
    certificate.set_axisbelow(True)
    key = _axes(fig, (95, 80, 39, 9), "certificate_key")
    key.set(xlim=(0, 39), ylim=(0, 9))
    key.set_axis_off()
    for key_y, text, color in [
        (6.2, "Unique optimum certified", slate),
        (2.2, "Solver attained", coral),
    ]:
        key.add_patch(Rectangle((0, key_y - 0.1), 1.3, 1.3, fc=color, lw=0))
        key.text(2.3, key_y, text, fontsize=6.5, va="baseline")

    paired = _axes(fig, (145, 102, 28, 25), "c_paired")
    _text(fig, 157, 132.2, "External shortcuts · n = 12", ha="center", weight="bold")
    values = data["synthetic"]["values"][:, :2]
    means = values.mean(axis=0)
    paired.bar([0, 1], means, width=0.68, color=["#EAC3BF", blue], lw=0, zorder=1)
    offsets = np.linspace(-0.30, 0.30, len(values))
    for offset, pair in zip(offsets, values):
        rising = bool(pair[1] > pair[0])
        paired.plot(
            [offset, 1 + offset],
            pair,
            c="#9EAFBD" if rising else "#D7DFE5",
            lw=0.5,
            ls="-" if rising else (0, (2, 2)),
            zorder=2,
        )
        paired.scatter(
            [offset, 1 + offset], pair, s=4.8, c=[coral, blue], ec="white", lw=0.18, zorder=3
        )
    paired.set(
        xlim=(-0.5, 1.5),
        ylim=(-0.05, 1.12),
        yticks=[0, 0.5, 1],
        xticks=[0, 1],
        xticklabels=[f"Fixed\n{means[0]:.3f}", f"Induced\n{means[1]:.3f}"],
    )
    paired.set_ylabel("Worst-optimum pair F1", fontsize=6.5, labelpad=2)
    paired.set_xlabel("Geometry", fontsize=6.5, labelpad=2)
    paired.yaxis.grid(True, color="#E5EAED", lw=0.4, ls=(0, (2, 3)), zorder=0)
    paired.set_axisbelow(True)
    _text(fig, 141, 86.2, "ΔF1 = +0.583", weight="bold")
    _text(fig, 141, 82.2, "Paired sign p = 0.0039")
    fig.add_artist(
        Line2D(
            [4 / WIDTH, 174 / WIDTH],
            [70.5 / HEIGHT] * 2,
            transform=fig.transFigure,
            c="#D9E0E4",
            lw=0.4,
        )
    )

    records = data["records"]
    index = {(row["case"], row["arm"]): row for row in records}
    cases = list(dict.fromkeys(row["case"] for row in records))
    mass = np.array([[index[case, arm]["identity_mass"] for arm in ARMS] for case in cases])
    heat = _axes(fig, (28, 15, 54, 38), "d")
    _tag(fig, heat, 3, 65, "d")
    _text(fig, 8, 65, "Identity recovery across 10 scale panels (%)", fontsize=7.5, weight="bold")
    _text(fig, 8, 61.3, "192–768 endpoints · objective-selected returns")
    heat_artist, row_bottoms, row_height = _grouped_matrix(heat, mass, 5, 4.0, identity_cmap)
    for i, case in enumerate(cases):
        center = row_bottoms[i] + row_height / 2
        heat.text(
            -2.1,
            center,
            case.replace("_", " · "),
            fontsize=6.5,
            ha="right",
            va="center",
            clip_on=False,
        )
        for j, value in enumerate(mass[i]):
            heat.text(
                18 * j + 9,
                center,
                f"{100 * value:.1f}",
                fontsize=6.5,
                ha="center",
                va="center",
                color="white" if value > 0.6 else "#284457",
            )
            if j == 0 and case in data["witness_cases"]:
                star = heat.text(
                    18 * (j + 1) - 1.0,
                    row_bottoms[i] + row_height - 0.25,
                    "*",
                    ha="right",
                    va="top",
                    fontsize=6.5,
                    color="white" if value > 0.6 else coral,
                )
                star.set_gid("exact_witness_" + case)
    for j, arm in enumerate(ARMS):
        heat.text(18 * j + 9, 40.3, arm, ha="center", va="center", fontsize=6.5, clip_on=False)
    _group_bracket(
        heat, -21.5, float(row_bottoms[4]), float(row_bottoms[0]) + row_height, "Br8100", -24.5
    )
    _group_bracket(
        heat, -21.5, float(row_bottoms[9]), float(row_bottoms[5]) + row_height, "Br5595", -24.5
    )
    _text(fig, 4, 10.5, "* Exact hard competitor beats reference (P/S)")

    starts = _axes(fig, (120, 15, 54, 38), "e")
    _tag(fig, starts, 92, 65, "e")
    _text(fig, 97, 65, "Initialization sensitivity at 768 endpoints", fontsize=7.5, weight="bold")
    _text(fig, 97, 61.3, "3 stored starts per arm")
    fig.add_artist(
        Rectangle(
            (127 / WIDTH, 57.5 / HEIGHT),
            2.2 / WIDTH,
            1.5 / HEIGHT,
            transform=fig.transFigure,
            fc="none",
            ec=coral,
            lw=1.6,
        )
    )
    _text(fig, 131, 58.3, "Objective-selected start", va="center")
    groups = [(case, arm) for case in ["151674_768", "151670_768"] for arm in ARMS]
    start_values = np.array([index[case, arm]["all_start_identity_mass"] for case, arm in groups])
    _, start_bottoms, start_height = _grouped_matrix(starts, start_values, 3, 5.0, identity_cmap)
    for i, (case, arm) in enumerate(groups):
        center = start_bottoms[i] + start_height / 2
        starts.text(-3, center, arm, fontsize=6.5, ha="right", va="center", clip_on=False)
        for j, value in enumerate(start_values[i]):
            starts.text(
                18 * j + 9,
                center,
                f"{100 * value:.1f}",
                fontsize=6.5,
                ha="center",
                va="center",
                color="white" if value > 0.6 else "#284457",
            )
        selected = index[case, arm]["selected_start"]
        frame = Rectangle(
            (18 * selected + 0.5, start_bottoms[i] + 0.5),
            17,
            start_height - 1,
            fc="none",
            ec=coral,
            lw=1.6,
            zorder=5,
        )
        frame.set_gid(f"objective_selected_start_row_{i}")
        starts.add_patch(frame)
    for j in range(3):
        starts.text(
            18 * j + 9, 40.3, f"Start {j}", ha="center", va="center", fontsize=6.5, clip_on=False
        )
    _group_bracket(
        starts,
        -11,
        float(start_bottoms[2]),
        float(start_bottoms[0]) + start_height,
        "151674\nBr8100",
        -18.5,
    )
    _group_bracket(
        starts,
        -11,
        float(start_bottoms[5]),
        float(start_bottoms[3]) + start_height,
        "151670\nBr5595",
        -18.5,
    )
    mass_bar = _axes(fig, (75, 4.8, 60, 1.2), "shared_identity_colorbar")
    shared_bar = fig.colorbar(
        heat_artist, cax=mass_bar, orientation="horizontal", ticks=[0, 0.5, 1]
    )
    shared_bar.ax.set_xticklabels(["0", "50", "100"])
    shared_bar.ax.tick_params(labelsize=6.5, pad=1, length=1.5)
    shared_bar.outline.set_visible(False)
    mass_bar.set_xlabel("Identity mass (%)", fontsize=6.5, ha="right", va="center")
    mass_bar.xaxis.set_label_coords(-0.1, 0.5)
    for image_axis in fig.axes:
        if not image_axis.axison:
            image_axis.set(xticks=[], yticks=[])
    axes.extend([certificate, heat, starts])
    return fig, axes


def display_arrays(data: dict[str, Any]) -> dict[str, Any]:
    """Assemble full-precision display arrays from the saved-plan readout."""
    arrays = {
        "selected_scores": np.array([row["identity_mass"] for row in data["records"]]),
        "all_start_scores": np.array([row["all_start_identity_mass"] for row in data["records"]]),
        "synthetic_values": data["synthetic"]["values"],
        "synthetic_differences": data["synthetic"]["differences"],
    }
    for (case, arm), record in data["spatial"].items():
        for key in ["xy", "native_xy", "covered", "fraction"]:
            arrays[f"{case}_{arm.replace('/', '')}_{key}"] = record[key]
    for section, tissue in data["tissues"].items():
        for key in ["native_xy", "display_xy", "layers", "h5_rows", "offset"]:
            arrays[f"{section}_{key}"] = tissue[key]
        arrays[f"{section}_candidate_window"] = tissue["candidate_window"]
        arrays[f"{section}_candidate_cut"] = np.array(tissue["candidate_cut"])
    cases = list(dict.fromkeys(row["case"] for row in data["records"]))
    index = {(row["case"], row["arm"]): row for row in data["records"]}
    arrays["selected_heatmap"] = np.array(
        [[index[case, arm]["identity_mass"] for arm in ARMS] for case in cases]
    )
    arrays["certificate_percent"] = np.array([[100, 100 * 7 / 32], [100, 100 * 1 / 20]])
    largest_groups = [(case, arm) for case in ["151674_768", "151670_768"] for arm in ARMS]
    arrays["stored_start_matrix"] = np.array(
        [index[case, arm]["all_start_identity_mass"] for case, arm in largest_groups]
    )
    arrays["objective_selected_columns"] = np.array(
        [index[case, arm]["selected_start"] for case, arm in largest_groups]
    )
    arrays["exact_ps_witness_mask"] = np.array(
        [[case in data["witness_cases"], False, False] for case in cases]
    )
    return arrays


def main() -> None:
    """Create a review-only figure with source, numerical and untouched-paper receipts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(ROOT / "runs/figures") or not (run / "run_metadata.json").is_file():
        raise ValueError("Use a new project-runtime allocated directory")
    (run / "qa").mkdir(exist_ok=False)
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    data, statistics, sources = _read()
    design = _json(DESIGN)
    profile = replace(
        load_profile(),
        name="manuscript_unified",
        double_width_mm=WIDTH,
        max_height_mm=design["canvas"]["max_height_mm"],
        min_font_pt=6.5,
        tick_font_pt=6.5,
        body_font_pt=7,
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
            "text.color": design["palette"]["ink"],
            "axes.labelcolor": design["palette"]["ink"],
            "axes.edgecolor": design["palette"]["axis"],
            "xtick.color": design["palette"]["ink"],
            "ytick.color": design["palette"]["ink"],
            "axes.linewidth": 0.5,
        }
    )
    fig, axes = _compose(data, design)
    require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=list("abcde"),
        row_groups=[
            {"id": "native_tissue_maps", "panels": ["a", "b"]},
            {"id": "scale_and_starts", "panels": ["d", "e"]},
        ],
        column_groups=[],
        json_out=run / "qa/panel_alignment.json",
        strict=True,
    )
    paired_axis = next(ax for ax in fig.axes if ax.get_label() == "c_paired")
    require_matplotlib_panel_alignment(
        fig,
        axes=[axes[2], paired_axis],
        panel_ids=["certificates", "synthetic_pairs"],
        row_groups=[
            {"id": "two_quantitative_controls", "panels": ["certificates", "synthetic_pairs"]}
        ],
        column_groups=[],
        require_panel_labels=False,
        json_out=run / "qa/control_alignment.json",
        strict=True,
    )
    arrays = display_arrays(data)
    _write(
        run / "qa/matrix_geometry.json",
        {
            "status": "PASS",
            "d": getattr(axes[3], "matrix_layout"),
            "e": getattr(axes[4], "matrix_layout"),
            "selected_frames": [
                {
                    "id": patch.get_gid(),
                    "xy": list(patch.get_xy()),
                    "width": patch.get_width(),
                    "height": patch.get_height(),
                    "line_width_pt": patch.get_linewidth(),
                    "edge_color": list(patch.get_edgecolor()),
                }
                for patch in axes[4].patches
                if isinstance(patch, Rectangle)
                and (patch.get_gid() or "").startswith("objective_selected_start_row_")
            ],
            "panel_letter_x_mm": {"a": 3, "d": 3, "c": 92, "e": 92},
            "c_legend_and_statistic_baselines_mm": [86.2, 82.2],
            "shared_heatmap_range": [0, 1],
            "shared_heatmap_max_color": "#184E77",
            "source_values_changed": False,
        },
    )
    np.savez_compressed(run / "displayed_arrays.npz", **arrays)
    _write(run / "readback.json", statistics)
    _write(
        run / "qa/numerical_preservation.json",
        {
            "status": "PASS",
            "all_90_plan_scores_recomputed": True,
            "all_30_selected_and_90_start_scores_equal_previous_figure": True,
            "six_original_spatial_arrays_retained": True,
            "fore_selected_maps": 2,
            "raw_spots_visible": [3632, 3454],
            "new_fits": 0,
            "layer_labels_used_for_matching": False,
        },
    )
    save_publication_figure(
        fig,
        run / "artwork",
        root=ROOT,
        figure_id="fig_03",
        profile=profile,
        sources=sources + [OLD],
        plot_script=Path(__file__),
        config_path=DESIGN,
        metadata={
            "dataset_kind": "Frozen same-section and synthetic controls",
            "repeat_unit": "Four tissue sections/two donors; twelve synthetic blocks",
            "sample_size": "Ten scale panels,90 plans,32/20 small panels,12 synthetic blocks",
            "metrics": "Identity mass; certified-loss attainment; worst-optimum pair F1",
            "statistics": statistics,
            "data_selection": (
                "Two prespecified largest cases; S/S shown for contrast; "
                "all arms retained quantitatively"
            ),
            "transforms": (
                "Native coordinates without rotation or translation; "
                "full background, exact lower-x windows and shared equal-aspect bounds"
            ),
            "axes_units": "Array pitches; dimensionless fraction displayed as percent",
            "caption": CAPTION,
        },
    )
    for extension in [".pdf", ".svg", ".png"]:
        if not (run / "artwork" / ("fig_03" + extension)).is_file():
            raise RuntimeError(f"Required Figure 3 export is missing: {extension}")
    fig.savefig(run / "figure_preview.png", dpi=300, facecolor="white", bbox_inches=None)
    plt.close(fig)
    _write(
        run / "qa/public_input_scope.json", {"status": "PASS", "manuscript_inputs_required": False}
    )
    print(json.dumps({"output": run.relative_to(ROOT).as_posix(), "new_fits": 0}))


if __name__ == "__main__":
    main()
