# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Redraw natural DLPFC outputs and baseline readouts from archived plans only."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import asdict, replace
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
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import plot_seven_figure_experiments as saved  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

WIDTH, HEIGHT = 178.0, 130.0
ARMS = ("P/P", "S/P", "P/S", "S/S")
DIRECTIONS = ("source_to_target", "target_to_source")
DESIGN = ROOT / "code/configs/manuscript_figure_design.json"
REGIONAL = ROOT / "runs/research/dlpfc_cross_section_path_intervention_001"
MOLECULAR = ROOT / "runs/research/dlpfc_path_exposed_expression_audit_001"
DECOMP = ROOT / "runs/quality/dlpfc_expression_error_decomposition_001"
STARTS = ROOT / "runs/quality/dlpfc_accuracy_readout_001"
CONTEXT = ROOT / "runs/figures/other/controlled_scale_design_008/displayed_arrays.npz"
PREVIOUS = ROOT / "runs/figures/other/paper2_reference_redesign_003/fig_06/figure_manifest.json"
CAPTION = ""


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _verify_table(path: Path) -> None:
    """Check an archived table against its unchanged local hash manifest."""
    seal = path.parent / "SHA256SUMS.txt"
    expected = dict(line.split("  ", 1)[::-1] for line in seal.read_text().splitlines())
    if expected.get(path.name) != file_digest(path):
        raise ValueError(f"Archived table changed: {path.name}")


def _load() -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray], list[Path]]:
    """Read sealed plans, score displacement, and cross-check existing expression tables."""
    readouts, info, sources = saved.old.ablation_inputs()
    old_stats = _json(PREVIOUS)["metadata"]["statistics"]
    active, centers, spatial = {}, {}, {}
    arrays: dict[str, np.ndarray] = {"target_xy": info["xy"], "source_xy": info["source_xy"]}
    for arm in ARMS:
        plan = info["plans"][arm]
        mass = plan.sum(axis=0)
        active[arm] = mass > 1e-12
        centers[arm] = np.zeros((384, 2))
        centers[arm][active[arm]] = (
            plan[:, active[arm]].T @ info["source_xy"] / mass[active[arm], None]
        )
    for arm in ARMS:
        joint = active[arm] & active["P/P"]
        displacement = np.linalg.norm(centers[arm][joint] - centers["P/P"][joint], axis=1)
        np.testing.assert_array_equal(displacement, old_stats[arm]["displacement"])
        assert int(joint.sum()) == old_stats[arm]["joint"]
        assert int(active[arm].sum()) == old_stats[arm]["covered"] == 288
        spatial[arm] = {
            "joint": joint,
            "displacement": displacement,
            "pp_only": active["P/P"] & ~active[arm],
            "arm_only": active[arm] & ~active["P/P"],
            "neither": ~active[arm] & ~active["P/P"],
        }
        for key, value in spatial[arm].items():
            arrays[arm.replace("/", "") + "_" + key] = value
        arrays[arm.replace("/", "") + "_barycenters"] = centers[arm]
    assert (
        file_digest(CONTEXT) == "bd068c809fce5410969786c1467e2afcb0dbc27b39aa3b3ed3db142cfbbd4fde"
    )
    with np.load(CONTEXT, allow_pickle=False) as stored:
        parent = stored["151670_native_xy"].copy()
        layers = stored["151670_layers"].copy()
        h5_rows = stored["151670_h5_rows"].copy()
    graph = saved.old.dlpfc.SEALED / "151670.npz"
    with np.load(graph, allow_pickle=False) as stored:
        np.testing.assert_array_equal(parent, stored["xy"])
    with np.load(REGIONAL / "reference/Br5595.npz", allow_pickle=False) as stored:
        np.testing.assert_array_equal(parent[stored["target_rows"]], info["xy"])
    cut = float(np.median(parent[:, 0]))
    assert cut == 32 and np.all(info["xy"][:, 0] <= cut) and len(parent) == 3454
    endpoint_root = ROOT / "runs/research/dlpfc_endpoint_scale_002"
    geometry_path = endpoint_root / "geometry.json"
    parent_geometry = next(r for r in _json(geometry_path) if r["case"] == "151670_384")
    assert cut == float(parent_geometry["cutoff"])
    endpoint_reference = endpoint_root / "reference/151670_384.npz"
    saved.old.verify_seal(endpoint_root, "reference_seal.json", [endpoint_reference])
    with np.load(endpoint_reference, allow_pickle=False) as original_ref:
        np.testing.assert_array_equal(parent[original_ref["source_rows"]], info["xy"])
    arrays.update(parent_xy=parent, parent_layers=layers, parent_h5_rows=h5_rows)

    regional_path = REGIONAL / "regional_scores.csv"
    _verify_table(regional_path)
    regional = [
        r
        for r in _csv(regional_path)
        if r["donor"] == "Br5595" and r["selected"] == "True" and r["arm"] in ARMS
    ]
    assert len(regional) == 8
    region_index = {(r["direction"], r["arm"]): r for r in regional}
    region_values = np.array(
        [
            [
                [
                    float(region_index[d, a][key])
                    for key in ["same_per_fixed_capacity", "coverage_per_fixed_capacity"]
                ]
                for a in ARMS
            ]
            for d in DIRECTIONS
        ]
    )
    arrays["regional_same_and_coverage"] = region_values
    for d, n in zip(DIRECTIONS, [135, 188]):
        for arm in ARMS:
            row = region_index[d, arm]
            assert int(row["qualified_endpoint_count"]) == n
            assert int(row["start"]) == int(info["records"][arm]["start"])
            np.testing.assert_allclose(
                float(row["same_mass"]) / (n / 384),
                float(row["same_per_fixed_capacity"]),
                atol=1e-12,
            )

    start_path = STARTS / "summary.csv"
    _verify_table(start_path)
    start_rows = [
        r for r in _csv(start_path) if r["donor"] == "Br5595" and r["subset"] == "exposed"
    ]
    assert start_rows == old_stats["matched_start_rows"]
    start_index = {(r["comparison"], r["query_section"]): r for r in start_rows}
    start_values = np.array(
        [
            [float(start_index[c, section]["mean_pitch"]) for section in ["151669", "151670"]]
            for c in ["paired_0", "paired_1", "paired_2", "selected"]
        ]
    )
    arrays["matched_start_mean_displacements"] = start_values
    delta = np.array([r.delta_mae for r in readouts])
    arrays["expression_delta_all_joint"] = delta
    assert delta.shape == (4, 2)
    assert int(((delta[:, 0] < 0) & (delta[:, 1] > 0)).sum()) == 2

    movement_path = DECOMP / "movement_decomposition.csv"
    score_path = MOLECULAR / "per_plan_scores.csv"
    for path in [
        movement_path,
        score_path,
        DECOMP / "verification.json",
        DECOMP / "report_crosscheck.json",
    ]:
        _verify_table(path)
    movement = [
        r
        for r in _csv(movement_path)
        if r["selected"] == "True" and r["population"] == "all_exposed" and int(r["n"]) > 0
    ]
    scores = [
        r
        for r in _csv(score_path)
        if r["selected"] == "True" and r["stratum"] == "exposed" and int(r["n"]) > 0
    ]
    assert len(movement) == 40 and len(scores) == 20
    score_index = {(r["donor"], r["direction"], r["arm"]): r for r in scores}
    movement_index = {(r["donor"], r["direction"], r["arm"], r["baseline"]): r for r in movement}
    columns = [
        (donor, direction, arm)
        for donor in ["Br8100", "Br5595"]
        for direction in DIRECTIONS
        for arm in (*ARMS, "E/E")
    ]
    contrasts = np.empty((2, 20))
    for i, baseline in enumerate(["source_median", "same_marginal_product"]):
        for j, column_key in enumerate(columns):
            score = score_index[column_key]
            record = movement_index[(*column_key, baseline)]
            value = float(score["transport_mae"]) - float(score[baseline + "_mae"])
            np.testing.assert_allclose(value, float(record["delta_mae"]), atol=1e-14)
            np.testing.assert_allclose(
                value,
                float(record["wrong_direction"])
                + float(record["overshoot"])
                - float(record["toward"]),
                atol=1e-14,
            )
            assert value > 0 and record["start"] == score["start"]
            contrasts[i, j] = value
    arrays["transport_minus_baseline_mae"] = contrasts
    sources += [
        CONTEXT,
        geometry_path,
        endpoint_reference,
        endpoint_root / "reference_seal.json",
        PREVIOUS,
        start_path,
        STARTS / "SHA256SUMS.txt",
        movement_path,
        score_path,
        DECOMP / "SHA256SUMS.txt",
        MOLECULAR / "SHA256SUMS.txt",
        DECOMP / "verification.json",
        DECOMP / "report_crosscheck.json",
        Path(saved.old.__file__),
        Path(saved.old.dlpfc.__file__),
    ]
    stats = {
        "spatial": {
            arm: {
                "covered": 288,
                "joint": int(spatial[arm]["joint"].sum()),
                "displacement": spatial[arm]["displacement"].tolist(),
            }
            for arm in ARMS
        },
        "regional_rows_both_directions": regional,
        "expression_readouts": [asdict(r) for r in readouts],
        "matched_start_rows": start_rows,
        "baseline_columns": columns,
        "baseline_contrasts": contrasts.tolist(),
        "baselines_lower_mae_counts": [20, 20],
        "prior_spatial_and_initialization_values_exactly_preserved": True,
        "observed_parent_spots": 3454,
        "layer_counts_L1_to_WM": np.bincount(layers, minlength=7).tolist(),
        "native_boundary_x": cut,
        "new_fits": 0,
    }
    return (
        {
            "info": info,
            "spatial": spatial,
            "parent": parent,
            "layers": layers,
            "cut": cut,
            "region": region_values,
            "delta": delta,
            "starts": start_values,
            "baseline": contrasts,
            "readouts": readouts,
        },
        stats,
        arrays,
        list(dict.fromkeys(sources)),
    )


def _axes(fig: Figure, bounds: tuple[float, float, float, float], label: str) -> Axes:
    x, y, width, height = bounds
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, width / WIDTH, height / HEIGHT), label=label)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=6.5, length=1.8, pad=1.5, width=0.45)
    return ax


def _text(fig: Figure, x: float, y: float, text: str, **kwargs: Any) -> Any:
    return fig.text(x / WIDTH, y / HEIGHT, text, fontsize=kwargs.pop("fontsize", 6.5), **kwargs)


def _tag(fig: Figure, ax: Axes, x: float, y: float, letter: str) -> None:
    ax.text(
        x / WIDTH,
        y / HEIGHT,
        letter,
        transform=fig.transFigure,
        fontsize=9,
        weight="bold",
        gid="panel_label",
    )


def _compose(data: dict[str, Any], design: dict[str, Any]) -> tuple[Figure, list[Axes]]:
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    style = design["spatial"]
    arm_colors = design["arms"]
    ink = design["palette"]["ink"]
    cmap = LinearSegmentedColormap.from_list(
        "native_displacement", ["#E7CFB5", *design["colormaps"]["deviation"][1:]]
    )
    layers = np.asarray(style["cortical_layer_colors"])
    axes = []
    scale = 37.5 / 70 * 72 / 25.4
    foreground = (scale * style["covered_marker"]["dense_diameter_pitches"]) ** 2
    background = (scale * style["observed_spot_diameter_pitches"]) ** 2
    for i, arm in enumerate(ARMS):
        x = 5 + i * 43
        ax = _axes(fig, (x, 86, 37.5, 37.5 * 72 / 70), "abcd"[i])
        _tag(fig, ax, 3 + 43 * i, 126, "abcd"[i])
        _text(
            fig, x + 18.75, 126, arm, ha="center", weight="bold", fontsize=8, color=arm_colors[arm]
        )
        row = data["spatial"][arm]
        _text(fig, x + 18.75, 122, f"Joint with P/P: {int(row['joint'].sum())}/384", ha="center")
        ax.scatter(
            data["parent"][:, 0],
            data["parent"][:, 1],
            s=background,
            c=layers[data["layers"]],
            alpha=0.35,
            lw=0,
            zorder=0,
            rasterized=True,
        )
        xy = data["info"]["xy"]
        for state, marker, edge, size, alpha in [
            ("neither", "o", "#B9C2C8", foreground / 4, 0.35),
            ("pp_only", "o", "#8B8A89", foreground, 0.85),
            ("arm_only", "^", "#C76C4E", foreground, 0.9),
        ]:
            ax.scatter(
                xy[row[state], 0],
                xy[row[state], 1],
                s=size,
                marker=marker,
                facecolors="none",
                edgecolors=edge,
                alpha=alpha,
                lw=0.4,
                zorder=2,
            )
        artist = ax.scatter(
            xy[row["joint"], 0],
            xy[row["joint"], 1],
            s=foreground,
            c=row["displacement"],
            cmap=cmap,
            vmin=0,
            vmax=5,
            edgecolors="#6F625A",
            lw=0.18,
            zorder=3,
        )
        # Extend the boundary 2.4 mm beyond the observed tissue, preserving x=32.
        boundary_y = [data["parent"][:, 1].min() - 4.5, data["parent"][:, 1].max() + 4.5]
        ax.plot(
            [data["cut"], data["cut"]],
            boundary_y,
            color="#87939A",
            lw=0.5,
            ls=(0, (3, 2)),
            zorder=1,
            clip_on=False,
        )
        ax.text(
            50, 30, "Unsampled\ntissue", color="#6F7A81", ha="center", va="center", fontsize=6.5
        )
        ax.set(xlim=(-3, 67), ylim=(-3, 69), aspect="equal")
        ax.set_axis_off()
        if i == 0:
            ax.plot([0, 10], [-7, -7], color=ink, lw=0.8, clip_on=False)
            ax.text(13, -7, "10 pitches", fontsize=6.5, va="center", clip_on=False)
        axes.append(ax)
    key = _axes(fig, (5, 78.7, 93, 4), "coverage_legend")
    key.set(xlim=(0, 93), ylim=(0, 4))
    key.set_axis_off()
    for x, marker, edge, label in [
        (1, "o", "#8B8A89", "P/P only"),
        (22, "^", "#C76C4E", "Arm only"),
        (44, "o", "#B9C2C8", "Neither"),
        (64, "|", "#87939A", "Sampling boundary"),
    ]:
        if marker == "|":
            key.plot([x - 0.8, x + 0.8], [2, 2], c=edge, lw=0.6, ls=(0, (2, 1)))
        else:
            key.scatter(x, 2, s=8, marker=marker, fc="none", ec=edge, lw=0.6)
        key.text(x + 2.5, 2, label, fontsize=6.5, va="center")
    layer_key = _axes(fig, (5, 74.2, 93, 3), "layer_legend")
    layer_key.set(xlim=(0, 93), ylim=(0, 3))
    layer_key.set_axis_off()
    layer_key.text(0, 1.5, "Layers", fontsize=6.5, va="center")
    for i in range(2, 7):
        x = 18 + (i - 2) * 15
        layer_key.scatter(x, 1.5, s=5, c=layers[i], lw=0)
        layer_key.text(x + 2, 1.5, "WM" if i == 6 else f"L{i+1}", fontsize=6.5, va="center")
    bar_axis = _axes(fig, (111, 80.3, 63, 1.2), "spatial_colorbar")
    bar = fig.colorbar(artist, cax=bar_axis, orientation="horizontal", ticks=[0, 2.5, 5])
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=6.5, pad=1, length=1.2)
    bar_axis.set_xlabel(
        "Source-barycenter shift from P/P (array pitches)", fontsize=6.5, ha="center", va="baseline"
    )
    bar_axis.xaxis.set_label_coords(142.5 / WIDTH, 82.7 / HEIGHT, transform=fig.transFigure)
    fig.add_artist(
        Line2D(
            [3 / WIDTH, 175 / WIDTH],
            [72.5 / HEIGHT] * 2,
            transform=fig.transFigure,
            color="#D9E0E4",
            lw=0.4,
        )
    )

    e = _axes(fig, (15, 40, 22, 21), "e")
    reverse = _axes(fig, (43, 40, 22, 21), "e_reverse")
    _tag(fig, e, 3, 68.5, "e")
    _text(fig, 8, 68.5, "Br5595 · exposed senders", weight="bold", fontsize=7.5)
    for j, ax in enumerate([e, reverse]):
        ax.set_ylabel(
            ["S→T · n = 135", "T→S · n = 188"][j],
            rotation=0,
            ha="center",
            va="baseline",
            fontsize=6.5,
        )
        ax.yaxis.set_label_coords([26, 54][j] / WIDTH, 63.5 / HEIGHT, transform=fig.transFigure)
        ax.set_xlabel("Capacity (%)", ha="center", va="baseline", fontsize=6.5)
        ax.xaxis.set_label_coords([26, 54][j] / WIDTH, 32.8 / HEIGHT, transform=fig.transFigure)
        for i, arm in enumerate(ARMS):
            ax.barh(
                i,
                data["region"][j, i, 1] * 100,
                height=0.60,
                facecolor="none",
                edgecolor="#9CA6AD",
                lw=0.6,
                zorder=2,
            )
            ax.barh(
                i,
                data["region"][j, i, 0] * 100,
                height=0.36,
                color=arm_colors[arm],
                lw=0,
                zorder=3,
            )
        ax.set(
            xlim=(0, 100),
            ylim=(3.6, -0.6),
            yticks=range(4),
            yticklabels=ARMS if j == 0 else [],
            xticks=[0, 50, 100],
        )
        ax.tick_params(axis="y", length=0)
        ax.xaxis.grid(True, color="#E8EDF0", lw=0.35, zorder=0)
        ax.set_axisbelow(True)
    _text(fig, 7, 28.6, "Solid: same-layer mass; outline: total coverage")
    axes.append(e)

    f = _axes(fig, (93, 40, 31, 21), "f")
    _tag(fig, f, 73, 68.5, "f")
    _text(fig, 78, 68.5, "Coverage-conditioned MAE", weight="bold", fontsize=7.5)
    f.set_ylabel("Exposed receivers", rotation=0, ha="center", va="baseline", fontsize=6.5)
    f.yaxis.set_label_coords(108.5 / WIDTH, 63.5 / HEIGHT, transform=fig.transFigure)
    for i, pair in enumerate(data["delta"] * 1000):
        f.plot(pair, [i, i], c="#C95B5B" if pair[0] < 0 < pair[1] else "#B9C4CC", lw=0.7, zorder=1)
        f.scatter(pair[0], i, s=10, fc="white", ec="#64748B", lw=0.7, zorder=3)
        f.scatter(pair[1], i, s=12, marker="D", c="#C95B5B", lw=0, zorder=4)
    f.axvline(0, c="#AAB6BE", lw=0.5, ls=(0, (2, 2)))
    f.set(
        xlim=(-6, 6),
        ylim=(3.6, -0.6),
        yticks=range(4),
        yticklabels=["Br8100 S→T", "Br8100 T→S", "Br5595 S→T", "Br5595 T→S"],
        xticks=[-5, 0, 5],
    )
    f.tick_params(axis="y", length=0)
    f.set_xlabel("S/S − P/P MAE (×1000)", ha="center", va="baseline", fontsize=6.5)
    f.xaxis.set_label_coords(108.5 / WIDTH, 32.8 / HEIGHT, transform=fig.transFigure)
    f.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                mfc="white",
                mec="#64748B",
                lw=0,
                markersize=2.5,
                label="All exposed",
            ),
            Line2D([], [], marker="D", c="#C95B5B", lw=0, markersize=2.5, label="Joint"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.45, -0.45),
        ncol=2,
        frameon=False,
        fontsize=6.5,
        handletextpad=0.3,
        columnspacing=0.6,
    )
    axes.append(f)

    g = _axes(fig, (145, 40, 29, 21), "g")
    _tag(fig, g, 130, 68.5, "g")
    _text(fig, 135, 68.5, "Br5595 · initialization", weight="bold", fontsize=7.5)
    _text(fig, 159.5, 64.8, "S/S vs P/P · paired starts", ha="center")
    im = g.imshow(
        data["starts"], cmap=cmap, vmin=0, vmax=14, aspect="auto", interpolation="nearest"
    )
    g.set_axis_off()
    for j, label in enumerate(["S→T", "T→S"]):
        g.text(j, -0.65, label, ha="center", va="bottom", fontsize=6.5, clip_on=False)
    for i, label in enumerate(["0 vs 0", "1 vs 1", "2 vs 2", "1 vs 0*"]):
        g.text(-0.62, i, label, ha="right", va="center", fontsize=6.5, clip_on=False)
    for i in range(4):
        for j in range(2):
            value = data["starts"][i, j]
            g.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if value > 8 else ink,
            )
    g.axvline(0.5, c="white", lw=0.6)
    for y in [0.5, 1.5, 2.5]:
        g.axhline(y, c="white", lw=0.6)
    _text(fig, 159.5, 37.8, "* Own-loss-selected arms", ha="center")
    ga = _axes(fig, (145, 34.7, 29, 1.1), "start_colorbar")
    gb = fig.colorbar(im, cax=ga, orientation="horizontal", ticks=[0, 7, 14])
    gb.outline.set_visible(False)
    gb.ax.tick_params(labelsize=6.5, pad=1, length=1.2)
    ga.set_xlabel("Mean shift (array pitches)", ha="center", va="baseline", fontsize=6.5)
    ga.xaxis.set_label_coords(159.5 / WIDTH, 27.4 / HEIGHT, transform=fig.transFigure)
    axes.append(g)

    h = _axes(fig, (15, 3.2, 159, 9.2), "h")
    _tag(fig, h, 3, 22, "h")
    _text(fig, 8, 22, "Transport − baseline MAE (standardized)", fontsize=7.5, weight="bold")
    _text(fig, 174, 22, "Both baselines lower MAE: 20/20 each", ha="right", weight="bold")
    h.set(xlim=(0, 20), ylim=(0, 2))
    h.set_axis_off()
    for group, title in enumerate(["Br8100 S→T", "Br8100 T→S", "Br5595 S→T", "Br5595 T→S"]):
        center = 15 + (group * 5 + 2.5) * 159 / 20
        _text(fig, center, 18, title, ha="center")
        for arm_index, arm in enumerate((*ARMS, "E/E")):
            col = group * 5 + arm_index
            h.text(
                col + 0.5,
                2.15,
                arm,
                color=arm_colors.get(arm, "#64748B"),
                ha="center",
                va="bottom",
                fontsize=6.5,
                clip_on=False,
            )
    for row, label in enumerate(["Median", "Product"]):
        h.text(-0.2, 1.5 - row, label, ha="right", va="center", fontsize=6.5, clip_on=False)
        for col in range(20):
            h.add_patch(Rectangle((col, 1 - row), 1, 1, fc="#FCF0EA", ec="white", lw=0.4))
            h.text(
                col + 0.5,
                1.5 - row,
                f"+{data['baseline'][row, col]:.2f}",
                ha="center",
                va="center",
                color="#814534",
                fontsize=6.5,
            )
    for x in [5, 10, 15]:
        h.axvline(x, c="white", lw=0.9)
    axes.append(h)
    for ax in fig.axes:
        if not ax.axison:
            ax.set(xticks=[], yticks=[])
    return fig, axes


def main() -> None:
    """Export a new candidate and retain exact input/plot bindings and checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(ROOT / "runs/figures") or not (run / "run_metadata.json").is_file():
        raise ValueError("Allocate a fresh project-runtime figure directory")
    (run / "qa").mkdir(exist_ok=False)
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    data, stats, arrays, sources = _load()
    design = _json(DESIGN)
    profile = replace(
        load_profile(),
        name="manuscript_unified",
        double_width_mm=WIDTH,
        max_height_mm=170,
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
        axes=axes[:4],
        panel_ids=list("abcd"),
        row_groups=[{"id": "four_native_maps", "panels": list("abcd")}],
        column_groups=[],
        strict=True,
        json_out=run / "qa/panel_alignment.json",
    )
    reverse = next(ax for ax in fig.axes if ax.get_label() == "e_reverse")
    require_matplotlib_panel_alignment(
        fig,
        axes=[axes[4], reverse],
        panel_ids=["forward", "reverse"],
        row_groups=[{"id": "regional_directions", "panels": ["forward", "reverse"]}],
        column_groups=[],
        require_panel_labels=False,
        strict=True,
        json_out=run / "qa/regional_alignment.json",
    )
    np.savez_compressed(run / "displayed_arrays.npz", **arrays)
    _write(run / "readback.json", stats)
    save_publication_figure(
        fig,
        run / "artwork",
        root=ROOT,
        figure_id="fig_06",
        profile=profile,
        sources=sources,
        plot_script=Path(__file__),
        config_path=DESIGN,
        metadata={
            "dataset_kind": "Frozen natural DLPFC cross-section pairs",
            "repeat_unit": (
                "Two exposed donor pairs; directions, arms and starts are technical contrasts"
            ),
            "sample_size": (
                "384 endpoints per section, 3454 observed context spots, "
                "20 selected baseline comparisons per comparator"
            ),
            "metrics": (
                "Barycenter displacement; regional mass/coverage; standardized expression MAE"
            ),
            "statistics": stats,
            "data_selection": (
                "Preserve all four spatial arms, both regional directions, all exposed "
                "donor-direction readouts, every stored start and both full baseline sets"
            ),
            "transforms": (
                "Native coordinates, equal scales, no sampling or rotation; display context only"
            ),
            "axes_units": "Array pitches; percentages; standardized MAE",
            "caption": CAPTION,
        },
    )
    checks = _json(run / "artwork/figure_manifest.json")["checks"]
    if any(check["status"] == "FAIL" for check in checks):
        raise ValueError("Figure export checks failed; retain draft and fix before review")
    fig.savefig(run / "figure_preview.png", dpi=300, facecolor="white", bbox_inches=None)
    plt.close(fig)
    _write(
        run / "qa/public_input_scope.json", {"status": "PASS", "manuscript_inputs_required": False}
    )
    print(
        json.dumps(
            {
                "run": run.relative_to(ROOT).as_posix(),
                "new_fits": 0,
                "baseline_comparisons_per_comparator": 20,
            }
        )
    )


if __name__ == "__main__":
    main()
