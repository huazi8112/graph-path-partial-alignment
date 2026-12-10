# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Draw complete saved mass/aggregation results with fixed spatial diagnostic panels."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from paper2_alignment.publication_figures import (  # noqa: E402
    load_profile,
    save_publication_figure,
    set_publication_style,
)
from paper2_alignment.transport_landmark_evaluation import evaluate_landmarks  # noqa: E402

NAMES = [
    "Expression OT",
    "GW",
    "FGW 0.25",
    "FGW 0.50",
    "FGW 0.75",
    "PASTE2 common",
    "PASTE2 native",
]
INK, RUST, GRAY = "#193444", "#AF5425", "#BCC8CF"
WIDTH, HEIGHT = 178, 170
CAPTION = ""


def axis(fig: Figure, bounds: tuple[float, float, float, float], letter: str) -> Axes:
    """Create one measured plot area with a consistent panel-label anchor."""
    x, y, width, height = bounds
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, width / WIDTH, height / HEIGHT))
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(length=2, pad=2)
    ax.text(
        0,
        1.05,
        letter,
        transform=ax.transAxes,
        fontsize=8.5,
        weight="bold",
        color=INK,
        gid="panel_label",
    )
    return ax


def draw(run: Path) -> tuple[Figure, list[Axes], list[Path], dict[str, Any]]:
    """Use all fixed-grid records and full point clouds without choosing a winning setting."""
    if json.loads((run / "status.json").read_text())["execution"] != "COMPLETE":
        raise ValueError("Only a completed, frozen batch can be plotted.")
    cfg = json.loads((run / "effective_config.json").read_text())
    data = json.loads((run / "sensitivity_results.json").read_text())
    lookup = {(row["atoms"], row["mass"], row["method"]): row for row in data["records"]}
    frames_path = ROOT / cfg["reference_run"] / "input_bindings.json"
    frames = json.loads(frames_path.read_text())
    reference_path = ROOT / cfg["reference_run"] / "per_annotation_errors.csv"
    with reference_path.open(encoding="utf-8", newline="") as stream:
        refs = sorted(
            (r for r in csv.DictReader(stream) if r["model"] == "identity"),
            key=lambda r: int(r["annotation_index"]),
        )
    sr = np.array([[float(row["source_x"]), float(row["source_y"])] for row in refs])
    tr = np.array([[float(row["target_x"]), float(row["target_y"])] for row in refs])
    diagonal = frames["target"]["native_frame_diagonal"]
    origin = np.array([frames["target"][f"native_{name}_extent"][0] for name in ("x", "y")])
    high = np.array([frames["target"][f"native_{name}_extent"][1] for name in ("x", "y")])
    source_min, source_max = frames["source"]["native_x_extent"]
    profile = replace(
        load_profile(),
        double_width_mm=WIDTH,
        max_height_mm=HEIGHT,
        body_font_pt=6.2,
        tick_font_pt=5.8,
        panel_font_pt=8.5,
        max_font_pt=10,
        preview_dpi=600,
    )
    set_publication_style(profile)
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="white")
    axes, sources = [], [
        run / name
        for name in (
            "sensitivity_results.json",
            "effective_config.json",
            "status.json",
            "plans_frozen.json",
            "evaluation_bindings.json",
            "per_reference_scores.csv",
        )
    ]
    sources.extend([frames_path, reference_path])
    for index, atoms in enumerate(cfg["atom_counts"]):
        ax = axis(fig, (10 + 57 * index, 112, 48, 48), chr(97 + index))
        row = lookup[atoms, 0.75, "partial_fgw_050"]
        branch = run / row["directory"]
        input_path = branch / "inputs/common_inputs.npz"
        plan_path = branch / "cases/supplied_075_partial_fgw_050/plans.npz"
        with np.load(input_path, allow_pickle=False) as raw:
            x, y, a = raw["source_coordinates"], raw["target_coordinates"], raw["a"]
        with np.load(plan_path, allow_pickle=False) as raw:
            plan = raw["selected"]
        active = plan.sum(1) > cfg["row_mass_atol"]
        bary = (plan[active] @ y) / plan.sum(1)[active, None]
        background, mapped = (y - origin) / diagonal, (bary - origin) / diagonal
        ax.scatter(background[:, 0], background[:, 1], s=4, fc="none", ec=GRAY, lw=0.3)
        artist = ax.scatter(
            mapped[:, 0],
            mapped[:, 1],
            s=4.5,
            c=(x[active, 0] - source_min) / (source_max - source_min),
            cmap="cividis",
            vmin=0,
            vmax=1,
            lw=0,
            alpha=0.7,
        )
        scored = evaluate_landmarks(x, y, a, plan, sr, tr, diagonal)
        for item in scored["rows"]:
            target = (tr[item["reference_index"]] - origin) / diagonal
            ax.scatter(target[0], target[1], s=13, marker="x", c=INK, lw=0.65, zorder=5)
            if item["covered"]:
                prediction = (np.asarray(item["prediction"]) - origin) / diagonal
                ax.plot(
                    [target[0], prediction[0]],
                    [target[1], prediction[1]],
                    c=RUST,
                    lw=0.6,
                    alpha=0.85,
                )
                ax.scatter(
                    prediction[0], prediction[1], s=12, fc="white", ec=RUST, lw=0.65, zorder=4
                )
            else:
                ax.scatter(target[0], target[1], s=30, fc="none", ec=GRAY, lw=0.6, zorder=4)
        ax.set(
            xlim=(-0.02, (high[0] - origin[0]) / diagonal + 0.02),
            ylim=(-0.02, (high[1] - origin[1]) / diagonal + 0.02),
            xticks=[0, 0.35, 0.7],
            yticks=[0, 0.35, 0.7],
            xlabel=f"FGW 0.50 · {atoms} atoms · m=0.75\nTarget x / frame diagonal",
            ylabel="Target y / frame diagonal",
        )
        ax.set_aspect("equal", adjustable="box")
        axes.append(ax)
        sources.extend([input_path, plan_path])
    fig.legend(
        handles=[
            Line2D([], [], marker="x", c=INK, ls="", ms=4, label="Target reference"),
            Line2D(
                [],
                [],
                marker="o",
                c=RUST,
                mfc="white",
                lw=0.6,
                ms=3,
                label="Query prediction and error",
            ),
            Line2D([], [], marker="o", mec=GRAY, mfc="none", ls="", ms=4, label="Uncovered query"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        fontsize=6.1,
        frameon=False,
    )
    bar_ax = fig.add_axes((35 / WIDTH, 96 / HEIGHT, 108 / WIDTH, 1.8 / HEIGHT))
    bar = fig.colorbar(artist, cax=bar_ax, orientation="horizontal", ticks=[0, 0.5, 1])
    bar.set_label("Original source x (fixed native-frame normalization)", fontsize=6)
    bar.outline.set_linewidth(0.4)
    settings = [(atoms, mass) for atoms in cfg["atom_counts"] for mass in cfg["masses"]]
    loss, coverage = [], []
    for method in cfg["methods"]:
        loss.append(
            [lookup[a, m, method].get("forward_all_reference_loss", np.nan) for a, m in settings]
        )
        coverage.append([lookup[a, m, method].get("covered_forward", np.nan) for a, m in settings])
    matrices = [np.array(loss), np.array(coverage)]
    upper = max(0.05, np.ceil(np.nanmax(matrices[0]) * 20) / 20)
    for index, (matrix, cmap, maximum, label) in enumerate(
        zip(
            matrices,
            ("Blues", "Greys"),
            (upper, 13),
            ("All-13 loss (unit rejection penalty)", "Covered forward queries (of 13)"),
            strict=True,
        )
    ):
        left = 27 if index == 0 else 116
        ax = axis(fig, (left, 30, 59, 48), chr(100 + index))
        heat = ax.imshow(
            np.ma.masked_invalid(matrix),
            origin="upper",
            cmap=cmap,
            vmin=0,
            vmax=maximum,
            aspect="auto",
            interpolation="nearest",
        )
        ax.set(
            yticks=range(7),
            yticklabels=NAMES,
            xticks=range(9),
            xticklabels=[f"{a}\n{m:.2f}" for a, m in settings],
            xlabel="Atoms / supplied mass",
            ylabel="Configuration",
        )
        ax.tick_params(axis="x", length=0, labelsize=5.6)
        ax.tick_params(axis="y", length=0, labelsize=5.8)
        for i in range(7):
            for j in range(9):
                value = matrix[i, j]
                text = (
                    "NA"
                    if not np.isfinite(value)
                    else (f"{value:.3f}" if index == 0 else str(int(value)))
                )
                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    fontsize=5.5,
                    color="white" if value > 0.6 * maximum else INK,
                )
        color_ax = fig.add_axes((left / WIDTH, 12 / HEIGHT, 59 / WIDTH, 1.8 / HEIGHT))
        color = fig.colorbar(
            heat,
            cax=color_ax,
            orientation="horizontal",
            ticks=[0, maximum / 2, maximum] if index == 0 else [0, 6, 13],
        )
        color.set_label(label, fontsize=6)
        color.outline.set_linewidth(0.4)
        axes.append(ax)
    return (
        fig,
        axes,
        sources,
        {
            "loss": loss,
            "coverage": coverage,
            "settings": settings,
            "global_common_forward": data["global_common_forward_indices"],
        },
    )


def main() -> None:
    """Export a fresh figure version with all declared source fingerprints."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research-run", required=True, type=Path)
    parser.add_argument("--figure-run", required=True, type=Path)
    parser.add_argument("--edition", required=True, type=int)
    parser.add_argument("--figure-skill-scripts", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.figure_skill_scripts))
    from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

    run, figure_run = args.research_run.resolve(), args.figure_run.resolve()
    assert run.is_relative_to(ROOT / "runs/research")
    assert figure_run.is_relative_to(ROOT / "runs/figures")
    fig, axes, sources, values = draw(run)
    alignment = require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=list("abcde"),
        require_panel_labels=True,
        strict=True,
        row_groups=[
            {"id": "fixed_spatial_diagnostic", "panels": list("abc")},
            {"id": "complete_grid", "panels": list("de")},
        ],
    )
    target = figure_run / f"publication_{args.edition:03}"
    profile = replace(
        load_profile(),
        double_width_mm=WIDTH,
        max_height_mm=HEIGHT,
        body_font_pt=6.2,
        tick_font_pt=5.8,
        panel_font_pt=8.5,
        max_font_pt=10,
        preview_dpi=600,
    )
    save_publication_figure(
        fig,
        target,
        root=ROOT,
        figure_id="fig_mass_aggregation_sensitivity",
        profile=profile,
        sources=[*sources, figure_run / "figure_contract.md"],
        plot_script=Path(__file__),
        metadata={
            "dataset_kind": "One previously observed natural development pair",
            "repeat_unit": "One biological pair; nine technical settings",
            "sample_size": "63 configurations, 13 references; all cells and 483 genes",
            "metrics": "Fixed-denominator structural/rejection loss and query coverage",
            "axes_units": "Coordinates divided by native-frame diagonal; loss and query counts",
            "statistics": values,
            "caption": CAPTION,
            "transforms": "Shared target frame normalization and equal spatial aspect",
            "data_selection": "Entire 3x3x7 grid; fixed FGW0.5 at m0.75 spatial diagnostic",
        },
    )
    (target / "alignment.json").write_text(json.dumps(alignment, indent=2) + "\n", encoding="utf-8")
    fig.savefig(target / "preview.png", dpi=180)
    plt.close(fig)
    print(json.dumps({"output": str(target.relative_to(ROOT)), "alignment": "PASS"}))


if __name__ == "__main__":
    main()
