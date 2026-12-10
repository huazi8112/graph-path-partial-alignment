# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Reassemble theory, feasible-plan and matched-start evidence without fitting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path[:0] = [
    str(ROOT / "code/src"),
    str(ROOT / "code/scripts/frozen/other"),
]

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import plot_seven_figure_experiments as saved  # noqa: E402
from frozen.other import draw_editorial_figures as theory  # noqa: E402
from paper2_alignment.publication_figures import save_publication_figure  # noqa: E402

Plate = tuple[Figure, list[Axes], list[dict[str, Any]], dict[str, Any], list[Path]]
OLD = saved.old
INK, BLUE, RUST = OLD.INK, OLD.BLUE, OLD.ORANGE
GRAY = "#BCC8CF"
CAPTIONS = {
    2: (""),
    5: (""),
    6: (""),
}


def figure_two() -> Plate:
    ("Combine existing exact constructions without changing their " "mathematical values.")
    fig, axes, _, stats, sources = theory.figure_two(None)
    original_height = 122.0
    height = 148.0
    axes[-1].remove()
    fig.set_size_inches(178 / 25.4, height / 25.4)
    for ax in fig.axes:
        rect = ax.get_position()
        ax.set_position(
            (
                rect.x0,
                (rect.y0 * original_height + 25) / height,
                rect.width,
                rect.height * original_height / height,
            )
        )
    c = OLD.axis(fig, (18, 24, 70, 43), "c")
    d = OLD.axis(fig, (115, 24, 55, 43), "d")
    record = theory.theorem_three_inputs()
    z = np.array([float(theory.Fraction(row["z"])) for row in record["grid"]])
    c.plot(z, z**2, c=BLUE, ls="--", lw=0.8, label="R")
    c.axhline(1, c=RUST, ls=":", lw=0.8, label="Q")
    c.plot(z, np.minimum(z**2, 1), c=INK, lw=1, label="Global minimum")
    c.scatter([1], [1], s=22, fc="white", ec=INK, zorder=5)
    c.axvline(1, c=GRAY, lw=0.6, ls=":")
    c.set(
        xlim=(0, 1.5),
        ylim=(-0.04, 2.3),
        xlabel="Normalized shared residual z",
        ylabel="Objective / F(Q)",
        xticks=[0, 0.5, 1, 1.5],
    )
    c.text(0.25, 1.95, "Unique R", color=BLUE, fontsize=6.3)
    c.text(1.12, 1.95, "Unique Q", color=RUST, fontsize=6.3)
    c.annotate(
        "Soft argmin {R, Q}",
        (1, 1),
        (0.38, 1.57),
        fontsize=6.2,
        arrowprops={"arrowstyle": "-", "lw": 0.5, "color": GRAY},
    )
    c.legend(loc="upper left", bbox_to_anchor=(-0.08, 1.22), ncol=3, fontsize=6)
    alpha = np.linspace(0, 1, 301)
    bound = np.minimum.reduce([3 * alpha, 3 * (1 - alpha), np.ones(len(alpha))])
    d.fill_between(alpha, 0, bound, color="#FCF0E7")
    d.plot(alpha, bound, c=RUST, lw=1)
    d.scatter([0, 1], [0, 0], s=20, fc="white", ec=INK, zorder=5)
    d.set(
        xlim=(-0.02, 1.02),
        ylim=(-0.05, 1.12),
        xlabel="Mixture mass fraction on Q",
        ylabel="Normalized excess-loss bound",
        xticks=[0, 0.5, 1],
        yticks=[0, 0.5, 1],
    )
    fig.text(
        0.5,
        73 / height,
        f"Theorem 1: F(R) = {stats['loss_R_exact']}    F(Q) = {stats['loss_Q_exact']} > 0",
        ha="center",
        fontsize=6.6,
        color=INK,
    )
    stats["threshold_case"] = record["archived_threshold_cases"][0]
    stats["mixture_bound"] = "min(3 alpha, 3(1-alpha), 1)"
    return (
        fig,
        [*axes[:2], c, d],
        [{"id": "threshold", "panels": ["c", "d"]}],
        stats,
        [*sources, theory.TRANSITION, Path(theory.__file__)],
    )


def figure_five() -> Plate:
    ("Show the existing feasible witness and all declared quantitative " "configurations.")
    audited, sources = saved.inputs()
    ref_path = saved.REFERENCE / "per_annotation_errors.csv"
    refs = sorted(
        (r for r in saved.read_csv(ref_path) if r["model"] == "identity"),
        key=lambda r: int(r["annotation_index"]),
    )
    sr = np.array([[float(r["source_x"]), float(r["source_y"])] for r in refs])
    tr = np.array([[float(r["target_x"]), float(r["target_y"])] for r in refs])
    frame_file = saved.REFERENCE / "input_bindings.json"
    frame = json.loads(frame_file.read_text())["target"]
    origin = np.array([frame["native_x_extent"][0], frame["native_y_extent"][0]])
    diagonal = frame["native_frame_diagonal"]
    input_file = saved.COMMON / "inputs/common_inputs.npz"
    with np.load(input_file) as raw:
        sx, tx = raw["source_coordinates"], raw["target_coordinates"]
    nearest = np.argmin(((sr[:, None] - sx[None]) ** 2).sum(2), axis=1)
    source_color = (sx[:, 0] - sx[:, 0].min()) / np.ptp(sx[:, 0])
    target_xy, reference_xy = (tx - origin) / diagonal, (tr - origin) / diagonal
    bounds = np.vstack([target_xy, reference_xy])
    low, high = bounds.min(0) - 0.025, bounds.max(0) + 0.025
    fig = OLD.ev.make_figure(150)
    axes, stats = [], {}
    initial_errors = np.zeros(13)
    specifications = [
        (
            saved.COMMON / "initializations/supplied_100.npz",
            "geometry_positive",
            "Feasible initial",
        ),
        (saved.COMMON / "cases/supplied_100_partial_fgw_050/plans.npz", "selected", "FGW 0.50"),
        (saved.COMMON / "cases/supplied_100_expression_ot/plans.npz", "selected", "Expression OT"),
    ]
    for i, (path, key, name) in enumerate(specifications):
        with np.load(path) as raw:
            plan = raw[key]
        mass = plan.sum(1)
        assert abs(plan.sum() - 1) < 1e-10 and np.all(mass[nearest] > 1e-12)
        active = mass > 1e-12
        bary = plan[active] @ tx / mass[active, None]
        query = plan[nearest] @ tx / mass[nearest, None]
        error = np.linalg.norm(query - tr, axis=1) / diagonal
        if i == 0:
            initial_errors = error
            np.testing.assert_allclose(error.mean(), 0.022545440438601013, atol=1e-12)
        if i == 1:
            np.testing.assert_allclose(error.mean(), 0.19955723749503224, atol=1e-12)
        ax = OLD.axis(fig, (10 + 57 * i, 88, 47, 47), "abc"[i])
        display, prediction = (bary - origin) / diagonal, (query - origin) / diagonal
        ax.scatter(*target_xy.T, s=4, fc="none", ec=GRAY, lw=0.3)
        colors = ax.scatter(
            *display.T,
            s=5,
            c=source_color[active],
            cmap="cividis",
            vmin=0,
            vmax=1,
            lw=0,
            alpha=0.65,
        )
        for point, target in zip(prediction, reference_xy):
            ax.plot([point[0], target[0]], [point[1], target[1]], c=RUST, lw=0.55)
        ax.scatter(*prediction.T, s=13, fc="white", ec=RUST, lw=0.6, zorder=4)
        ax.scatter(*reference_xy.T, s=13, c=INK, marker="x", lw=0.6, zorder=5)
        ax.set(
            xlim=(low[0], high[0]),
            ylim=(low[1], high[1]),
            xlabel=f"{name}\nTarget x / frame diagonal",
            ylabel="Target y / frame diagonal",
            xticks=[0, 0.35, 0.7],
            yticks=[0, 0.35, 0.7],
            aspect="equal",
            adjustable="box",
        )
        ax.xaxis.label.set_size(6)
        ax.yaxis.label.set_size(6)
        stats[name] = {
            "mean_error": float(error.mean()),
            "errors": error.tolist(),
            "plan_file": path.relative_to(ROOT).as_posix(),
            "plan_key": key,
        }
        axes.append(ax)
        sources.append(path)
    bar_ax = fig.add_axes((42 / 178, 70 / 150, 94 / 178, 1.6 / 150))
    bar = fig.colorbar(colors, cax=bar_ax, orientation="horizontal", ticks=[0, 0.5, 1])
    bar.set_label("Original source x (normalized within input)", fontsize=6, labelpad=1)
    bar.ax.tick_params(labelsize=5.7, pad=1, length=1)
    rows = {(r["track"], r["method"]): r for r in audited["selected"]}
    for i, (track, n) in enumerate((("supplied_100", 13), ("supplied_075", 9))):
        ax = OLD.axis(fig, (36 + 84 * i, 18, 48, 38), "de"[i])
        indices = audited["common_sets"][track]["forward_reference_indices"]
        assert len(indices) == n
        for j, method in enumerate(saved.METHODS):
            values = np.array([rows[track, method]["forward_errors"][k] for k in indices])
            ax.scatter(values, j + np.linspace(-0.22, 0.22, n), s=7, c=BLUE, alpha=0.5, lw=0)
            ax.scatter(values.mean(), j, s=17, c=INK, marker="D", ec="white", lw=0.3, zorder=4)
        names = list(saved.NAMES)
        if i == 0:
            ax.scatter(
                initial_errors, 7 + np.linspace(-0.22, 0.22, 13), s=7, c=RUST, alpha=0.6, lw=0
            )
            ax.scatter(initial_errors.mean(), 7, s=17, c=RUST, marker="D", zorder=4)
            names.append("Feasible initial")
        ax.set(
            xlim=(-0.015, 0.62),
            ylim=(len(names) - 0.4, -0.6),
            xticks=[0, 0.2, 0.4, 0.6],
            yticks=range(len(names)),
            yticklabels=names,
            xlabel=(
                "Reference error / target diagonal\n"
                f"Mass {1 if i == 0 else .75} · common n = {n}"
            ),
        )
        ax.tick_params(axis="y", labelsize=5.9)
        ax.xaxis.label.set_size(6)
        axes.append(ax)
    fig.legend(
        handles=[
            Line2D([], [], marker="x", c=INK, lw=0, markersize=4, label="Target reference"),
            Line2D(
                [],
                [],
                marker="o",
                mfc="white",
                mec=RUST,
                c=RUST,
                lw=0.5,
                markersize=3,
                label="Query prediction and error",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=2,
        fontsize=6.2,
    )
    sources.extend([ref_path, frame_file, input_file])
    return (
        fig,
        axes,
        [{"id": "maps", "panels": list("abc")}, {"id": "errors", "panels": list("de")}],
        stats,
        sources,
    )


def figure_six() -> Plate:
    """Add every stored matched start beside the selected-arm spatial comparison."""
    readouts, info, sources = OLD.ablation_inputs()
    fig = OLD.ev.make_figure(154)
    axes, active, centers = [], {}, {}
    statistics: dict[str, Any] = {}
    for arm in OLD.ARMS:
        plan = info["plans"][arm]
        mass = plan.sum(0)
        active[arm] = mass > 1e-12
        centers[arm] = np.zeros((384, 2))
        centers[arm][active[arm]] = (
            plan[:, active[arm]].T @ info["source_xy"] / mass[active[arm], None]
        )
    maximum = max(
        float(
            np.linalg.norm(
                centers[arm][active[arm] & active["P/P"]]
                - centers["P/P"][active[arm] & active["P/P"]],
                axis=1,
            ).max()
        )
        for arm in OLD.ARMS
    )
    color_limit = float(np.ceil(maximum))
    for i, arm in enumerate(OLD.ARMS):
        ax = OLD.axis(fig, (10 + 42 * i, 93, 35, 43), "abcd"[i])
        joint = active[arm] & active["P/P"]
        displacement = np.linalg.norm(centers[arm][joint] - centers["P/P"][joint], axis=1)
        for mask, marker, color, fill, size in (
            (~active[arm] & ~active["P/P"], "o", GRAY, GRAY, 3),
            (active["P/P"] & ~active[arm], "o", "#8D9FA9", "white", 8),
            (active[arm] & ~active["P/P"], "^", RUST, "white", 11),
        ):
            ax.scatter(*info["xy"][mask].T, s=size, marker=marker, fc=fill, ec=color, lw=0.5)
        colors = ax.scatter(
            *info["xy"][joint].T,
            s=8,
            c=displacement,
            vmin=0,
            vmax=color_limit,
            cmap="viridis",
            lw=0,
        )
        ax.set(
            xlim=(-2, 65),
            ylim=(-2, 65),
            aspect="equal",
            adjustable="box",
            xticks=[0, 30, 60],
            yticks=[0, 30, 60],
            xlabel=f"{arm} · joint {joint.sum()}/384\nNative x (array pitches)",
            ylabel="Native y (array pitches)" if i == 0 else "",
        )
        ax.xaxis.label.set_size(6)
        ax.yaxis.label.set_size(6)
        statistics[arm] = {
            "covered": int(active[arm].sum()),
            "joint": int(joint.sum()),
            "displacement": displacement.tolist(),
        }
        assert int(active[arm].sum()) == 288
        axes.append(ax)
    bar_ax = fig.add_axes((55 / 178, 80 / 154, 68 / 178, 1.6 / 154))
    bar = fig.colorbar(
        colors, cax=bar_ax, orientation="horizontal", ticks=[0, color_limit / 2, color_limit]
    )
    bar.set_label("Source-barycentre displacement from P/P (array pitches)", fontsize=6, labelpad=1)
    bar.ax.tick_params(labelsize=5.8, pad=1, length=1)
    e = OLD.axis(fig, (20, 22, 37, 40), "e")
    f = OLD.axis(fig, (80, 22, 37, 40), "f")
    g = OLD.axis(fig, (139, 22, 32, 40), "g")
    for i, arm in enumerate(OLD.ARMS):
        row = info["records"][arm]
        e.barh(i, float(row["coverage_per_fixed_capacity"]), color="#D9E2E7", height=0.55)
        e.barh(i, float(row["same_per_fixed_capacity"]), color=BLUE, height=0.55)
    e.set(
        xlim=(0, 1),
        ylim=(3.6, -0.6),
        yticks=range(4),
        yticklabels=OLD.ARMS,
        xticks=[0, 0.5, 1],
        xlabel="Per eligible exposed\nsending capacity",
    )
    for i, row in enumerate(readouts):
        for shift, value, color, marker in (
            (-0.1, row.delta_mae[0], saved.TEAL, "o"),
            (0.1, row.delta_mae[1], RUST, "D"),
        ):
            f.scatter(value * 1000, i + shift, s=15, c=color, marker=marker, lw=0)
    f.axvline(0, c=GRAY, lw=0.6, ls=":")
    f.set(
        ylim=(3.6, -0.6),
        yticks=range(4),
        yticklabels=[
            f"{r.donor}\n{'S→T' if r.direction == 'source_to_target' else 'T→S'}" for r in readouts
        ],
        xlabel="Expression MAE change\nS/S − P/P (× 1000)",
    )
    path = ROOT / "runs/quality/dlpfc_accuracy_readout_001/summary.csv"
    rows = [r for r in saved.read_csv(path) if r["donor"] == "Br5595" and r["subset"] == "exposed"]
    for i, comparison in enumerate(["paired_0", "paired_1", "paired_2", "selected"]):
        chosen = [r for r in rows if r["comparison"] == comparison]
        assert len(chosen) == 2, comparison
        for r in chosen:
            forward = r["query_section"] == "151669"
            g.scatter(
                float(r["mean_pitch"]),
                i + (-0.09 if forward else 0.09),
                c=BLUE if forward else RUST,
                marker="o" if forward else "D",
                s=15,
                lw=0,
            )
    g.set(
        xlim=(-0.3, 14),
        ylim=(3.6, -0.6),
        yticks=range(4),
        yticklabels=["Start 0", "Start 1", "Start 2", "Selected"],
        xticks=[0, 7, 14],
        xlabel="Mean displacement\n(array pitches)",
    )
    for ax in (e, f, g):
        ax.tick_params(labelsize=5.8)
        ax.xaxis.label.set_size(6)
    fig.legend(
        handles=[
            Line2D([], [], c=BLUE, lw=4, label="Same-layer mass"),
            Line2D([], [], c="#D9E2E7", lw=4, label="Covered capacity"),
            Line2D([], [], marker="o", c=saved.TEAL, lw=0, markersize=3, label="All exposed (f)"),
            Line2D([], [], marker="D", c=RUST, lw=0, markersize=3, label="Joint coverage (f)"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=4,
        fontsize=5.8,
    )
    fig.legend(
        handles=[
            Line2D([], [], marker="o", c=BLUE, lw=0, markersize=3, label="S→T (g)"),
            Line2D([], [], marker="D", c=RUST, lw=0, markersize=3, label="T→S (g)"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.48),
        ncol=2,
        fontsize=5.8,
    )
    statistics["matched_start_rows"] = rows
    statistics["regional"] = info["records"]
    return (
        fig,
        [*axes, e, f, g],
        [{"id": "maps", "panels": list("abcd")}],
        statistics,
        [*sources, path],
    )


def main() -> None:
    """Export a new figure edition; historical files remain unchanged."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--edition", type=int, required=True)
    parser.add_argument("--figure-skill-scripts", type=Path, required=True)
    parser.add_argument("--only", type=int, choices=[2, 5, 6])
    args = parser.parse_args()
    sys.path.insert(0, str(args.figure_skill_scripts))
    from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

    output = args.run_directory.resolve() / f"publication_{args.edition:03}"
    output.mkdir(exist_ok=False)
    for number, draw in ((2, figure_two), (5, figure_five), (6, figure_six)):
        if args.only is not None and args.only != number:
            continue
        fig, axes, groups, stats, sources = draw()
        exemptions = (
            [
                {
                    "panels": ["c", "d"],
                    "checks": ["panel-width"],
                    "reason": (
                        "Global envelope is the wide quantitative hero; "
                        "mixture bound is narrower."
                    ),
                }
            ]
            if number == 2
            else []
        )
        alignment = require_matplotlib_panel_alignment(
            fig,
            axes=axes,
            panel_ids=list("abcd" if number == 2 else "abcde" if number == 5 else "abcdefg"),
            row_groups=groups,
            exemptions=exemptions,
            require_panel_labels=True,
            strict=True,
        )
        target = output / f"figure_{number:02}"
        save_publication_figure(
            fig,
            target,
            root=ROOT,
            figure_id=f"fig_{number:02}",
            profile=OLD.ev.PROFILE,
            sources=list(dict.fromkeys([*sources, Path(saved.__file__), Path(OLD.__file__)])),
            plot_script=Path(__file__),
            metadata={
                "dataset_kind": "Existing exact constructions and frozen tissue plans",
                "repeat_unit": (
                    "Graph constructions or already-used pairs; " "starts and landmarks are nested"
                ),
                "sample_size": "As stated in caption; no new specimens or fits",
                "metrics": "Exact loss; common-query reference errors; coverage and displacement",
                "statistics": stats,
                "data_selection": (
                    "Pre-existing witness, all declared configurations, " "all three matched starts"
                ),
                "transforms": "Declared rigid display or diagonal normalization; no fitted warping",
                "axes_units": "As labeled; MERFISH stored units have no physical calibration",
                "caption": CAPTIONS[number],
            },
        )
        (target / "alignment.json").write_text(json.dumps(alignment, indent=2) + "\n")
        (target / "display_values.json").write_text(json.dumps(stats, indent=2) + "\n")
        fig.savefig(output / f"figure_{number:02}_preview.png", dpi=180)
        plt.close(fig)
        print(
            json.dumps({"figure": number, "output": target.relative_to(ROOT).as_posix()}),
            flush=True,
        )


if __name__ == "__main__":
    main()
