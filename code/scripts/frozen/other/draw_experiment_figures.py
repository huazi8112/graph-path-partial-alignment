"""Draw spatial transport results, seven-method comparisons and path-domain ablations."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))
from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable  # noqa: E402

HERE = _FROZEN.run_directory()
ROOT = _FROZEN.output_root
for folder in (
    "paper2_certified_workflow_007",
    "manuscript_title_free_figures_001",
    "mosta_spatial_readout_002",
    "dlpfc_spatial_readout_001",
):
    None

import draw_certified_workflow as layout  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import plot_dlpfc_spatial as dlpfc  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import plot_benchmark as benchmark  # noqa: E402
import plot_mosta_spatial as mosta  # noqa: E402
from paper2_alignment.publication_figures import file_digest, save_publication_figure  # noqa: E402

ev = layout.ev
INK, BLUE, ORANGE, GRAY = layout.INK, layout.BLUE, layout.AMBER, layout.GRAY
TEAL = "#117971"
MROOT = mosta.PROJECTION.parent
RROOT = dlpfc.REGIONAL
ARMS = ("P/P", "S/P", "P/S", "S/S")
Plate = tuple[Figure, list[Axes], list[dict[str, Any]], dict[str, Any], list[Path]]


def read_csv(path: Path) -> list[dict[str, str]]:
    with _frozen_input(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def mark(ax: Axes, letter: str) -> None:
    ax.text(
        0,
        1.07,
        letter,
        transform=ax.transAxes,
        fontsize=8.5,
        weight="bold",
        color=INK,
        gid="panel_label",
    )


def axis(fig: Figure, bounds: tuple[float, float, float, float], letter: str = "") -> Axes:
    ax = ev.region(fig, bounds)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2, pad=2, labelsize=6.3)
    if letter:
        mark(ax, letter)
    return ax


def verify_seal(base: Path, filename: str, paths: list[Path]) -> None:
    hashes = json.loads((_frozen_input(base / filename)).read_text(encoding="utf-8"))
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        expected = hashes.get(relative, hashes.get(path.name))
        if expected != file_digest(_frozen_input(path)):
            raise ValueError(f"Sealed input changed: {path.name}")


def display_xy(points: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Apply a rigid quarter turn and translation in the stored coordinate units."""
    return np.column_stack(
        (points[:, 1] - reference[:, 1].min(), reference[:, 0].max() - points[:, 0])
    )


def mosta_inputs() -> tuple[dict[str, Any], list[Path]]:
    for path, expected in mosta.EXPECTED_FILES.items():
        assert file_digest(_frozen_input(path)) == expected
    prediction = MROOT / "x_predictions.npz"
    diagnostic = MROOT / "fit_diagnostics.json"
    verify_seal(MROOT, "sha256_manifest.json", [prediction, diagnostic])
    fit = json.loads(_frozen_input(diagnostic).read_text(encoding="utf-8"))["x"]["branches"]
    with np.load(_frozen_input(mosta.PROJECTION), allow_pickle=False) as raw:
        arrays = {name: raw[name].copy() for name in raw.files}
    with np.load(_frozen_input(prediction), allow_pickle=False) as raw:
        plans = {
            name: raw[f"{name}_plans"][fit[name]["selected_start"]].copy()
            for name in ("ambient", "restricted", "euclidean")
        }
    np.testing.assert_array_equal(plans["ambient"], plans["restricted"])
    for plan in plans.values():
        assert plan.shape == (192, 192) and np.isfinite(plan).all()
        assert plan.min() >= -1e-10 and abs(plan.sum() - 0.75) < 1e-8
        assert max(plan.sum(0).max(), plan.sum(1).max()) <= 1 / 192 + 1e-8
    return {"arrays": arrays, "plans": plans, "fit": fit, "scores": mosta.aggregate()}, [
        *mosta.EXPECTED_FILES,
        prediction,
        diagnostic,
        MROOT / "sha256_manifest.json",
    ]


def region_colors(labels: np.ndarray, common: set[str], source: bool) -> list[str]:
    fallback = "Donor-only label" if source else "Recipient-only label"
    return [mosta.PALETTE[str(label) if str(label) in common else fallback] for label in labels]


def spatial_axis(ax: Axes, label: str) -> None:
    ax.set(
        xlim=(-5, 203),
        ylim=(-5, 77),
        aspect="equal",
        adjustable="box",
        xticks=[0, 100, 200],
        yticks=[0, 35, 70],
        xlabel=f"Display x (stored units)\n{label}",
        ylabel="Display y",
    )
    ax.xaxis.label.set_fontsize(6.5)
    ax.yaxis.label.set_fontsize(6.5)


def figure_two() -> Plate:
    info, sources = mosta_inputs()
    arrays, plans = info["arrays"], info["plans"]
    sx, tx = arrays["source_xy"], arrays["target_xy"]
    common = set(np.intersect1d(arrays["source_reference"], arrays["target_reference"]))
    assert len(sx) == len(tx) == 192
    fig = ev.make_figure(165)
    a = axis(fig, (8, 117, 76, 31), "a")
    b = axis(fig, (98, 117, 76, 31), "b")
    c = axis(fig, (8, 69, 76, 31), "c")
    d = axis(fig, (98, 69, 76, 31), "d")
    e = axis(fig, (22, 12, 148, 23), "e")
    for ax, points, reference, source, label in (
        (a, sx, arrays["source_reference"], True, "E9.5 source · 192 fixed endpoints"),
        (b, tx, arrays["target_reference"], False, "E10.5 target · 192 fixed endpoints"),
    ):
        xy = display_xy(points, points)
        ax.scatter(
            xy[:, 0], xy[:, 1], s=10, c=region_colors(reference, common, source), lw=0, alpha=0.95
        )
        spatial_axis(ax, label)
    counts = {}
    for ax, name, title in ((c, "ambient", "Graph GW"), (d, "euclidean", "Euclidean GW")):
        plan = plans[name]
        mass = plan.sum(axis=1)
        active = mass > 1e-12
        barycenter = (plan[active] @ tx) / mass[active, None]
        xy = display_xy(barycenter, tx)
        background = display_xy(tx, tx)
        ax.scatter(background[:, 0], background[:, 1], s=8, fc="none", ec="#CAD3D9", lw=0.45)
        ax.scatter(
            xy[:, 0],
            xy[:, 1],
            s=10,
            c=region_colors(arrays["source_reference"][active], common, True),
            lw=0,
            alpha=0.9,
        )
        counts[name] = {
            "active_sources": int(active.sum()),
            "unmatched_sources": int((~active).sum()),
            "start": info["fit"][name]["selected_start"],
        }
        spatial_axis(ax, f"{title} barycentres · {active.sum()} transported sources")
    full = layout.canvas(fig, (0, 0, 178, 165))
    for i, (name, color) in enumerate(mosta.PALETTE.items()):
        x = 6 + 43 * (i % 4)
        y = 52 - 6 * (i // 4)
        full.scatter(x, y, s=12, c=color, lw=0)
        full.text(x + 2.5, y, name, fontsize=6.1, va="center", color=INK)
    matrix = info["scores"]
    for j, (name, color) in enumerate(
        (("Graph GW", BLUE), ("Euclidean GW", ORANGE), ("Donor majority", TEAL))
    ):
        bar_x = np.arange(4) + (j - 1) * 0.22
        value = matrix[:, j, 3] / matrix[:, j, 1]
        e.bar(bar_x, value, width=0.20, color=color, label=name)
    e.set(
        xlim=(-0.55, 3.55),
        ylim=(0, 0.40),
        yticks=[0, 0.2, 0.4],
        xticks=range(4),
        xticklabels=[
            f"{name}\nn={matrix[i,0,1]}"
            for i, name in enumerate(("x, forward", "x, reverse", "y, forward", "y, reverse"))
        ],
        xlabel="Window and direction within one E9.5–E10.5 pair",
        ylabel="Common-set\nlabel agreement",
    )
    e.xaxis.label.set_fontsize(6.4)
    e.yaxis.label.set_fontsize(6.4)
    e.legend(loc="upper center", ncol=3, frameon=False, fontsize=6.2, handlelength=1.2)
    return (
        fig,
        [a, b, c, d, e],
        [{"id": "inputs", "panels": ["a", "b"]}, {"id": "transport", "panels": ["c", "d"]}],
        {
            "active_source_counts": counts,
            "regional_counts": matrix.tolist(),
            "common_receivers": [122, 117, 119, 104],
            "transport_mass": 0.75,
            "coordinate_transform": (
                "Rigid 90-degree display rotation; independent input origins; "
                "target origin for barycentres"
            ),
            "projection": "Source outgoing-mass-normalized barycentres of selected saved plans",
        },
        sources,
    )


def benchmark_inputs() -> (
    tuple[dict[str, list[float | None]], dict[str, tuple[int, int, int]], list[dict[str, str]]]
):
    matrix, counts = benchmark.scores()
    return matrix, counts, benchmark.records(benchmark.RAW)


def figure_three(
    benchmark_data: tuple[Any, ...] | None = None, input_sources: list[Path] | None = None
) -> Plate:
    matrix, counts, rows = benchmark_inputs() if benchmark_data is None else benchmark_data
    methods = list(benchmark.METHODS)
    fig = ev.make_figure(152)
    a = axis(fig, (43, 99, 54, 40), "a")
    b = axis(fig, (116, 99, 54, 40), "b")
    c = axis(fig, (32, 17, 69, 60), "c")
    d = axis(fig, (116, 25, 54, 46), "d")
    for ax, offset, title in (
        (a, 0, "Fixed panels · n = 32"),
        (b, 2, "Path-exposed panels · n = 20"),
    ):
        for i, key in enumerate(methods):
            hard, decoded = matrix[key][offset : offset + 2]
            if hard is not None and decoded is not None:
                ax.plot([hard, decoded], [i - 0.10, i + 0.10], c=GRAY, lw=0.7)
            for val, dy, marker, color in ((hard, -0.10, "o", BLUE), (decoded, 0.10, "D", ORANGE)):
                if val is None:
                    ax.text(0.04, i + dy, "N/A", color=color, fontsize=5.8, va="center")
                else:
                    ax.scatter(
                        val,
                        i + dy,
                        s=15,
                        marker=marker,
                        fc=color if marker == "o" else "white",
                        ec=color,
                        lw=0.7,
                        zorder=3,
                    )
        ax.set(
            xlim=(-0.04, 1.07),
            ylim=(6.5, -0.5),
            xticks=[0, 0.5, 1],
            yticks=range(7),
            yticklabels=list(benchmark.METHODS.values()) if ax is a else [],
            xlabel=f"Mean point-pair F1\n{title}",
            ylabel="Method",
        )
        ax.yaxis.label.set_visible(False)
        ax.xaxis.label.set_fontsize(6.5)
    handles = [
        Line2D([], [], marker="o", mfc=BLUE, mec=BLUE, ls="", ms=4, label="Exact hard"),
        Line2D([], [], marker="D", mfc="white", mec=ORANGE, ls="", ms=4, label="Solver decoded"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.62, 0.55),
        ncol=2,
        frameon=False,
        fontsize=6.3,
    )
    exposed = [r for r in rows if r["stratum"] == benchmark.GROUPS[1][1]]
    lookup = {(r["case"], r["method"]): r for r in exposed}
    cases = sorted({r["case"] for r in exposed if r["method"] == "A" and r["numerical_pair_f1"]})
    compare = ["B", "E", "H", "I"]
    delta = np.array(
        [
            [
                float(lookup[case, key]["numerical_pair_f1"])
                - float(lookup[case, "A"]["numerical_pair_f1"])
                for key in compare
            ]
            for case in cases
        ]
    )
    assert delta.shape == (20, 4)
    for j, key in enumerate(compare):
        assert (
            int((delta[:, j] > 0).sum()),
            int((delta[:, j] == 0).sum()),
            int((delta[:, j] < 0).sum()),
        ) == counts[key]
    xx, yy = np.meshgrid(range(4), range(20))
    points = c.scatter(
        xx.ravel(),
        yy.ravel(),
        c=delta.ravel(),
        s=22,
        cmap="BrBG",
        norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1),
        edgecolors=GRAY,
        lw=0.25,
    )
    c.set(
        xlim=(-0.6, 3.6),
        ylim=(19.6, -0.6),
        xticks=range(4),
        xticklabels=["Restricted\nGW", "Euclidean\nGW", "Partial\nFGW", "Native\nPASTE2"],
        yticks=range(20),
        yticklabels=cases,
        xlabel="Decoded difference from ambient graph GW",
        ylabel="Exposed panel",
    )
    c.tick_params(axis="y", labelsize=5.8, length=0, pad=2)
    c.tick_params(axis="x", labelsize=6, length=0, pad=3)
    c.xaxis.label.set_fontsize(6.2)
    c.yaxis.label.set_visible(False)
    c.spines[:].set_visible(False)
    colorbar = ev.region(fig, (40, 5.5, 48, 1.7))
    cb = fig.colorbar(points, cax=colorbar, orientation="horizontal", ticks=[-1, 0, 1])
    cb.ax.tick_params(length=1, pad=1, labelsize=5.8)
    cb.set_label("Δ point-pair F1", fontsize=6, labelpad=1)
    for row, key in enumerate(compare):
        high, tie, low = counts[key]
        y = 3 - row
        left = 0
        for value, color in ((high, TEAL), (tie, "#D6DFE4"), (low, ORANGE)):
            d.barh(y, value, left=left, height=0.42, color=color)
            if value:
                d.text(
                    left + value / 2,
                    y,
                    str(value),
                    ha="center",
                    va="center",
                    fontsize=6.4,
                    color="white" if color in (TEAL, ORANGE) else INK,
                )
            left += value
        d.text(0, y + 0.39, benchmark.METHODS[key], fontsize=6.2, color=INK)
    d.set(
        xlim=(0, 20),
        ylim=(-0.6, 3.8),
        xticks=[0, 10, 20],
        yticks=[],
        xlabel="Paired exposed panels (n = 20)",
        ylabel="Method",
    )
    d.yaxis.label.set_visible(False)
    d.xaxis.label.set_fontsize(6.2)
    legend = layout.canvas(fig, (116, 10, 57, 7))
    for x, name, color in ((0, "Higher", TEAL), (20, "Tie", "#BCCBD4"), (34, "Lower", ORANGE)):
        legend.scatter(x, 4, s=13, c=color, lw=0, clip_on=False)
        legend.text(x + 2, 4, name, va="center", fontsize=6.2, color=INK)
    return (
        fig,
        [a, b, c, d],
        [{"id": "benchmark_means", "panels": ["a", "b"]}],
        {
            "means": matrix,
            "paired_counts_higher_tie_lower": counts,
            "exposed_cases": cases,
            "paired_delta": delta.tolist(),
            "comparison_methods": compare,
            "readout_units": "32 fixed and 20 exposed same-section technical panels",
        },
        [benchmark.RAW, benchmark.MEANS] if input_sources is None else input_sources,
    )


def ablation_inputs() -> tuple[Any, dict[str, Any], list[Path]]:
    readouts = dlpfc.readouts()
    binding = RROOT / "reference/Br5595.npz"
    plan_paths = [
        RROOT / "predictions" / f"Br5595_{arm.lower().replace('/','')}" / name
        for arm in ARMS
        for name in ("plans.npz", "status.json")
    ]
    verify_seal(RROOT, "prediction_seal.json", plan_paths)
    verify_seal(RROOT, "reference_seal.json", [binding])
    with np.load(_frozen_input(binding), allow_pickle=False) as raw:
        target_rows = raw["target_rows"].copy()
        source_rows = raw["source_rows"].copy()
    graph = dlpfc.SEALED / "151670.npz"
    assert file_digest(_frozen_input(graph)) == dlpfc.SPATIAL_INPUTS[graph]
    with np.load(_frozen_input(graph), allow_pickle=False) as raw:
        xy = raw["xy"][target_rows]
    source_graph = dlpfc.SEALED / "151669.npz"
    assert file_digest(_frozen_input(source_graph)) == dlpfc.SPATIAL_INPUTS[source_graph]
    with np.load(_frozen_input(source_graph), allow_pickle=False) as raw:
        source_xy = raw["xy"][source_rows]
    regional = read_csv(RROOT / "regional_scores.csv")
    plans = {}
    records = {}
    for arm in ARMS:
        folder = RROOT / "predictions" / f"Br5595_{arm.lower().replace('/','')}"
        status = json.loads((_frozen_input(folder / "status.json")).read_text(encoding="utf-8"))
        assert status["status"] == "complete"
        winner = min(range(3), key=lambda i: status["starts"][i]["loss"])
        with np.load(_frozen_input(folder / "plans.npz"), allow_pickle=False) as raw:
            plan = raw["plans"][winner].copy()
        assert plan.shape == (384, 384) and np.isfinite(plan).all()
        assert abs(plan.sum() - 0.75) < 1e-8 and plan.min() >= -1e-8
        assert max(plan.sum(0).max(), plan.sum(1).max()) <= 1 / 384 + 1e-8
        (record,) = [
            r
            for r in regional
            if r["donor"] == "Br5595"
            and r["arm"] == arm
            and r["direction"] == "source_to_target"
            and r["selected"] == "True"
        ]
        assert int(record["start"]) == winner
        assert abs(float(record["objective"]) - status["starts"][winner]["loss"]) < 1e-12
        plans[arm] = plan
        records[arm] = record
    return (
        readouts,
        {"xy": xy, "source_xy": source_xy, "plans": plans, "records": records},
        [
            *dlpfc.INPUTS,
            binding,
            graph,
            source_graph,
            RROOT / "regional_scores.csv",
            RROOT / "prediction_seal.json",
            RROOT / "reference_seal.json",
            *plan_paths,
        ],
    )


def figure_four() -> Plate:
    readouts, info, sources = ablation_inputs()
    fig = ev.make_figure(166)
    maps = []
    coverage = {}
    mappable = None
    centers = {}
    active = {}
    distances = {}
    for arm in ARMS:
        plan = info["plans"][arm]
        mass = plan.sum(0)
        active[arm] = mass > 1e-12
        centers[arm] = np.zeros((384, 2))
        centers[arm][active[arm]] = (plan[:, active[arm]].T @ info["source_xy"]) / mass[
            active[arm], None
        ]
    for arm in ARMS:
        joint = active[arm] & active["P/P"]
        distances[arm] = np.linalg.norm(centers[arm][joint] - centers["P/P"][joint], axis=1)
    maximum = max(float(value.max(initial=0)) for value in distances.values())
    assert maximum > 0
    limit = float(np.ceil(maximum / 10) * 10)
    for i, arm in enumerate(ARMS):
        x = 10 + 42 * i
        ax = axis(fig, (x, 100, 35, 43), "abcd"[i])
        ax.set(
            xlim=(-2, 65),
            ylim=(-2, 65),
            aspect="equal",
            adjustable="box",
            xticks=[0, 30, 60],
            yticks=[0, 30, 60],
            xlabel="Native x (array pitches)",
            ylabel="Native y",
        )
        ax.xaxis.label.set_fontsize(6.3)
        ax.yaxis.label.set_fontsize(6.3)
        if i:
            ax.yaxis.label.set_visible(False)
        joint = active[arm] & active["P/P"]
        reference_only = active["P/P"] & ~active[arm]
        arm_only = active[arm] & ~active["P/P"]
        neither = ~active[arm] & ~active["P/P"]
        for mask, marker, color, fill, size in (
            (neither, "o", GRAY, GRAY, 3),
            (reference_only, "o", "#8D9FA9", "white", 8),
            (arm_only, "^", ORANGE, "white", 11),
        ):
            ax.scatter(
                info["xy"][mask, 0],
                info["xy"][mask, 1],
                s=size,
                marker=marker,
                fc=fill,
                ec=color,
                lw=0.5,
            )
        mappable = ax.scatter(
            info["xy"][joint, 0],
            info["xy"][joint, 1],
            s=8,
            c=distances[arm],
            vmin=0,
            vmax=limit,
            cmap="viridis",
            lw=0,
        )
        coverage[arm] = {
            "covered": int(active[arm].sum()),
            "common": int(joint.sum()),
            "reference_only": int(reference_only.sum()),
            "arm_only": int(arm_only.sum()),
            "neither": int(neither.sum()),
            "common_indices": np.flatnonzero(joint).tolist(),
            "barycentre_displacement": distances[arm].tolist(),
        }
        ax.text(
            0.5,
            1.02,
            f"{arm} · joint {joint.sum()}/384",
            transform=ax.transAxes,
            ha="center",
            fontsize=6.1,
            color=INK,
        )
        maps.append(ax)
    full = layout.canvas(fig, (0, 0, 178, 166))
    full.text(
        5, 155, "Br5595 · fixed 384 × 384 endpoints · transport mass 0.75", fontsize=7, color=INK
    )
    bar = ev.region(fig, (63, 89, 57, 2))
    if mappable is None:
        raise ValueError("No displacement scatter is available for the color scale.")
    cb = fig.colorbar(mappable, cax=bar, orientation="horizontal", ticks=[0, limit / 2, limit])
    cb.ax.tick_params(labelsize=6, length=1, pad=1)
    cb.set_label("Source-barycentre displacement from P/P (array pitches)", fontsize=6, labelpad=1)
    for x, y, name, marker, color, fill in (
        (8, 90, "P/P only", "o", "#8D9FA9", "white"),
        (8, 84, "Neither", "o", GRAY, GRAY),
        (139, 90, "Arm only", "^", ORANGE, "white"),
    ):
        full.scatter(x, y, s=10, marker=marker, fc=fill, ec=color, lw=0.5)
        full.text(x + 2.5, y, name, fontsize=6, va="center", color=INK)
    e = axis(fig, (27, 22, 62, 48), "e")
    f = axis(fig, (116, 22, 54, 48), "f")
    row_positions = np.arange(4)
    for i, arm in enumerate(ARMS):
        record = info["records"][arm]
        same = float(record["same_per_fixed_capacity"])
        covered = float(record["coverage_per_fixed_capacity"])
        assert 0 <= same <= covered + 1e-12 <= 1 + 1e-12
        e.barh(i, covered, height=0.55, color="#D9E2E7")
        e.barh(i, same, height=0.55, color=BLUE)
        e.text(covered + 0.02, i, f"{same:.3f} / {covered:.3f}", fontsize=6, va="center")
    e.set(
        xlim=(0, 1.05),
        ylim=(3.6, -0.6),
        xticks=[0, 0.5, 1],
        yticks=row_positions,
        yticklabels=ARMS,
        xlabel="Per eligible exposed sending capacity",
        ylabel="Path-domain arm",
    )
    e.xaxis.label.set_fontsize(6.3)
    e.yaxis.label.set_fontsize(6.3)
    full.text(27, 76, "Same-layer mass / coverage", fontsize=6.5, color=INK)
    for i, row in enumerate(readouts):
        for shift, value, color, marker in (
            (-0.10, row.delta_mae[0], TEAL, "o"),
            (0.10, row.delta_mae[1], ORANGE, "D"),
        ):
            f.scatter(
                value * 1000, i + shift, s=18, marker=marker, fc=color, ec="white", lw=0.4, zorder=3
            )
        f.plot(np.array(row.delta_mae) * 1000, [i - 0.1, i + 0.1], c=GRAY, lw=0.7)
    labels = [f"{r.donor}\n{'S→T' if r.direction=='source_to_target' else 'T→S'}" for r in readouts]
    f.set(
        ylim=(3.6, -0.6),
        yticks=row_positions,
        yticklabels=labels,
        xlabel="MAE change, S/S − P/P (× 1000)",
        ylabel="Donor and direction",
    )
    f.yaxis.label.set_visible(False)
    f.tick_params(axis="y", labelsize=5.9)
    f.xaxis.label.set_fontsize(6.2)
    f.axvline(0, c=INK, lw=0.55, ls=(0, (1, 2)))
    full.text(116, 76, "Expression transfer on frozen plans", fontsize=6.5, color=INK)
    for x, label, color in (
        (27, "Same-layer mass", BLUE),
        (65, "Covered capacity", "#A9BAC5"),
        (116, "All exposed", TEAL),
        (146, "Joint coverage", ORANGE),
    ):
        full.scatter(x, 10, s=12, c=color, lw=0)
        full.text(x + 2, 10, label, fontsize=6, va="center", color=INK)
    full.text(
        5,
        3,
        "Layers are expression-assisted · Br5292 has no sampled path exposure",
        fontsize=6.2,
        color=INK,
    )
    return (
        fig,
        [*maps, e, f],
        [{"id": "coverage_maps", "panels": list("abcd")}],
        {
            "receiving_coverage": coverage,
            "arms": info["records"],
            "molecular_readouts": [
                {
                    "donor": r.donor,
                    "direction": r.direction,
                    "exposed": r.molecular_n,
                    "joint": r.common_n,
                    "delta_mae": r.delta_mae,
                }
                for r in readouts
            ],
            "mass": 0.75,
            "per_view_candidates": 384,
            "projection": (
                "Native receiving coordinates colored by inter-plan displacement "
                "of source-coordinate barycentres on joint coverage"
            ),
        },
        sources,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edition", type=int, required=True)
    parser.add_argument("--only", type=int, choices=[2, 3, 4])
    parser.add_argument("--figure-skill-scripts", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(_FROZEN.package / "code/scripts/figure_qa"))
    from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

    captions = json.loads((_frozen_input(HERE / "captions.json")).read_text(encoding="utf-8"))
    output = HERE / f"publication_{args.edition:03}"
    output.mkdir(exist_ok=True)
    plates: list[tuple[int, Callable[..., Any]]] = [
        (2, figure_two),
        (3, figure_three),
        (4, figure_four),
    ]
    for number, draw in plates:
        if args.only is not None and args.only != number:
            continue
        fig, axes, groups, stats, sources = draw()
        ids = list("abcdef"[: len(axes)])
        audit = require_matplotlib_panel_alignment(
            fig, axes=axes, panel_ids=ids, row_groups=groups, require_panel_labels=True, strict=True
        )
        target = output / f"figure_{number:02}"
        save_publication_figure(
            fig,
            target,
            root=ROOT,
            figure_id=f"fig_{number:02}",
            profile=ev.PROFILE,
            sources=list(
                dict.fromkeys(
                    [
                        *sources,
                        HERE / "captions.json",
                        Path(layout.__file__),
                        Path(benchmark.__file__),
                        Path(mosta.__file__),
                        Path(dlpfc.__file__),
                        Path(ev.__file__),
                    ]
                )
            ),
            plot_script=Path(__file__),
            metadata={
                "dataset_kind": "Saved spatial tissue transport and technical benchmarks",
                "repeat_unit": "Natural MOSTA pair, exposed DLPFC donors or technical windows",
                "sample_size": {
                    2: "192 endpoints per section",
                    3: "32 fixed and 20 exposed panels",
                    4: "384 endpoints per section; four donor-direction readouts",
                }[number],
                "metrics": (
                    "Barycentric transport, regional agreement, point-pair F1, "
                    "coverage and expression MAE"
                ),
                "statistics": stats,
                "data_selection": "Previously adopted examples and all eligible benchmark panels",
                "transforms": (
                    "Rigid display transforms, barycentres and plot normalization " "are recorded"
                ),
                "axes_units": "Labeled coordinates and dimensionless scores",
                "caption": captions[str(number)],
            },
        )
        (target / "alignment.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        fig.savefig(output / f"figure_{number:02}_preview.png", dpi=180, facecolor="white")
        plt.close(fig)
        print(f"Figure {number} exported", flush=True)


if __name__ == "__main__":
    main()
