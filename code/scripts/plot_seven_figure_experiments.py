# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Plot natural baselines, structural alignments and boundaries from frozen plans."""

from __future__ import annotations

import argparse
import csv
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

from frozen.other import draw_experiment_figures as old  # noqa: E402
from paper2_alignment.publication_figures import file_digest, save_publication_figure  # noqa: E402

AUDIT = ROOT / "runs/quality/paper2_existing_experiment_audit_001"
COMMON = ROOT / "runs/research/merfish_complete_baselines_001"
NATIVE = ROOT / "runs/research/merfish_native_paste2_001"
REFERENCE = ROOT / "runs/research/merfish_image_registration_001"
METHODS = (
    "expression_ot",
    "gw",
    "partial_fgw_025",
    "partial_fgw_050",
    "partial_fgw_075",
    "paste2_common",
    "paste2_native_model",
)
NAMES = (
    "Expression OT",
    "GW",
    "FGW 0.25",
    "FGW 0.50",
    "FGW 0.75",
    "PASTE2 common",
    "PASTE2 native",
)
REGIONAL = (
    "expression_ot",
    "p10_0",
    "lac_ot",
    "paste2_common",
    "partial_fgw_025",
    "partial_fgw_050",
    "partial_fgw_075",
)
REGIONAL_NAMES = (
    "Expression OT",
    "P10-0",
    "LAC-OT",
    "PASTE2 common",
    "FGW 0.25",
    "FGW 0.50",
    "FGW 0.75",
)
INK, BLUE, ORANGE, TEAL = old.INK, old.BLUE, old.ORANGE, old.TEAL
GRAY = "#BCC8CF"
Plate = tuple[Figure, list[Axes], list[dict[str, Any]], dict[str, Any], list[Path]]

CAPTIONS = {
    "4": (""),
    "5": (""),
    "7": (""),
}


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a frozen score table without rounding values."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def inputs() -> tuple[dict[str, Any], list[Path]]:
    """Validate frozen products and retrieve the independent saved-plan audit."""
    sources = [
        AUDIT / "merfish_recomputed.json",
        AUDIT / "natural_regional_recomputed.json",
        AUDIT / "verification.json",
    ]
    expected_audit = {
        line.split("  ", 1)[1]: line.split("  ", 1)[0]
        for line in (AUDIT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    }
    for path in sources:
        assert file_digest(path) == expected_audit[path.name], path.name
    for folder in (COMMON, NATIVE):
        seal = folder / "plans_frozen.json"
        for name, expected in json.loads(seal.read_text(encoding="utf-8")).items():
            assert file_digest(folder / name) == expected, (folder.name, name)
        sources.append(seal)
    return json.loads(sources[0].read_text(encoding="utf-8")), sources


def figure_four() -> Plate:
    """Retain the historical reader; public reconstruction supplies numerical data explicitly."""
    data, sources = inputs()
    regional = json.loads((AUDIT / "natural_regional_recomputed.json").read_text(encoding="utf-8"))
    return figure_four_from_data(data, regional, sources)


def figure_four_from_data(
    data: dict[str, Any], regional: dict[str, Any], sources: list[Path]
) -> Plate:
    """Draw the adopted MERFISH/common-set and regional-baseline panel definitions."""
    rows = {(r["track"], r["method"]): r for r in data["selected"]}
    fig = old.ev.make_figure(168)
    a = old.axis(fig, (35, 99, 54, 54), "a")
    b = old.axis(fig, (119, 99, 54, 54), "b")
    c = old.axis(fig, (35, 19, 54, 48), "c")
    d = old.axis(fig, (119, 19, 54, 48), "d")
    for ax, track, n in ((a, "supplied_100", 13), (b, "supplied_075", 9)):
        indices = data["common_sets"][track]["forward_reference_indices"]
        assert len(indices) == n
        for i, method in enumerate(METHODS):
            values = np.array([rows[track, method]["forward_errors"][j] for j in indices])
            offsets = np.linspace(-0.26, 0.26, n)
            ax.scatter(values, i + offsets, s=9, c=BLUE, alpha=0.55, lw=0)
            ax.scatter(
                float(values.mean()), i, s=20, marker="D", fc=INK, ec="white", lw=0.4, zorder=4
            )
        ax.set(
            xlim=(-0.015, 0.62),
            ylim=(6.6, -0.6),
            xticks=[0, 0.2, 0.4, 0.6],
            yticks=range(7),
            yticklabels=NAMES,
            xlabel=(
                "Structural error / target diagonal\n"
                f"Mass {'1' if n == 13 else '0.75'} · common n = {n}"
            ),
        )
        ax.tick_params(axis="y", labelsize=6.1)
        ax.xaxis.label.set_size(6.1)
    first = {
        row["method"]: row["same_region_fraction"]
        for row in regional["p11_nonzero_300_cases"]
        if row["dataset"] == "dlpfc"
    }
    second = {row["method"]: row["same_region_fraction"] for row in regional["br5595"]}
    for i, method in enumerate(REGIONAL):
        c.scatter(100 * first[method], i - 0.10, s=18, c=BLUE, marker="o", lw=0)
        c.scatter(100 * second[method], i + 0.10, s=18, c=ORANGE, marker="D", lw=0)
    c.set(
        xlim=(25, 80),
        ylim=(6.6, -0.6),
        xticks=[30, 50, 70],
        yticks=range(7),
        yticklabels=REGIONAL_NAMES,
        xlabel="Same-region transported mass (%)",
    )
    c.tick_params(axis="y", labelsize=6.1)
    c.xaxis.label.set_size(6.1)
    c.legend(
        handles=[
            Line2D([], [], marker="o", color=BLUE, lw=0, markersize=3, label="Br8100"),
            Line2D([], [], marker="D", color=ORANGE, lw=0, markersize=3, label="Br5595"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.21),
        ncol=2,
        fontsize=6.1,
        frameon=False,
    )
    for i, method in enumerate(METHODS):
        row = rows["supplied_075", method]
        for direction, offset, marker, color in (
            ("forward", -0.12, "o", BLUE),
            ("reverse", 0.12, "D", TEAL),
        ):
            for j, value in enumerate(row[direction + "_errors"]):
                d.scatter(
                    j + 1,
                    i + offset,
                    s=10,
                    marker=marker,
                    fc=color if value is not None else "white",
                    ec=color if value is not None else GRAY,
                    lw=0.4,
                )
    d.set(
        xlim=(0.4, 13.6),
        ylim=(6.6, -0.6),
        xticks=[1, 4, 7, 10, 13],
        yticks=range(7),
        yticklabels=NAMES,
        xlabel="Structural reference index\nCommon forward 9 · both directions 5",
    )
    d.tick_params(axis="y", labelsize=6.1)
    d.xaxis.label.set_size(6.1)
    d.legend(
        handles=[
            Line2D([], [], marker="o", color=BLUE, lw=0, markersize=3, label="Forward"),
            Line2D([], [], marker="D", color=TEAL, lw=0, markersize=3, label="Reverse"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.21),
        ncol=2,
        fontsize=6.1,
        frameon=False,
    )
    for axis in (a, b, c, d):
        axis.set_ylabel("Configuration", fontsize=6.1)
    return (
        fig,
        [a, b, c, d],
        [
            {"id": "errors", "panels": ["a", "b"]},
            {"id": "regional_and_coverage", "panels": ["c", "d"]},
        ],
        {"selected": data["selected"], "common_sets": data["common_sets"], "regional": regional},
        sources,
    )


def figure_five() -> Plate:
    """Display full returned barycentres and every structural query on one frame."""
    audited, sources = inputs()
    with (
        np.load(
            COMMON / "cases/supplied_075_partial_fgw_050/plans.npz", allow_pickle=False
        ) as left,
        np.load(COMMON / "cases/supplied_075_paste2_common/plans.npz", allow_pickle=False) as right,
    ):
        np.testing.assert_array_equal(left["selected"], right["selected"])
    reference_file = REFERENCE / "per_annotation_errors.csv"
    refs = sorted(
        (row for row in read_csv(reference_file) if row["model"] == "identity"),
        key=lambda row: int(row["annotation_index"]),
    )
    sr = np.array([[float(row["source_x"]), float(row["source_y"])] for row in refs])
    tr = np.array([[float(row["target_x"]), float(row["target_y"])] for row in refs])
    frames = json.loads((REFERENCE / "input_bindings.json").read_text(encoding="utf-8"))
    origin = np.array(
        [frames["target"]["native_x_extent"][0], frames["target"]["native_y_extent"][0]]
    )
    diagonal = frames["target"]["native_frame_diagonal"]
    with np.load(COMMON / "inputs/common_inputs.npz", allow_pickle=False) as raw:
        sx, tx = raw["source_coordinates"], raw["target_coordinates"]
    reference_xy, target_xy = (tr - origin) / diagonal, (tx - origin) / diagonal
    bounds = np.vstack([reference_xy, target_xy])
    low, high = bounds.min(0) - 0.025, bounds.max(0) + 0.025
    source_color = (sx[:, 0] - sx[:, 0].min()) / np.ptp(sx[:, 0])
    fig = old.ev.make_figure(168)
    maps, stats = [], {}
    show = (
        "expression_ot",
        "gw",
        "partial_fgw_025",
        "partial_fgw_050",
        "partial_fgw_075",
        "paste2_native_model",
    )
    mappable = None
    by_method = {
        row["method"]: row for row in audited["selected"] if row["track"] == "supplied_075"
    }
    for index, method in enumerate(show):
        folder = NATIVE if method == "paste2_native_model" else COMMON
        case = folder / "cases" / f"supplied_075_{method}" / "plans.npz"
        with np.load(case, allow_pickle=False) as raw:
            plan = raw["selected"]
        masses = plan.sum(1)
        active = masses > 1e-12
        bary = (plan[active] @ tx) / masses[active, None]
        display = (bary - origin) / diagonal
        nearest = np.argmin(((sr[:, None] - sx[None]) ** 2).sum(2), axis=1)
        covered = masses[nearest] > 1e-12
        predicted = (plan[nearest[covered]] @ tx) / masses[nearest[covered], None]
        prediction_xy = (predicted - origin) / diagonal
        error = np.linalg.norm(predicted - tr[covered], axis=1) / diagonal
        expected = np.array(
            [value for value in by_method[method]["forward_errors"] if value is not None]
        )
        np.testing.assert_allclose(error, expected, atol=1e-11, rtol=0)
        ax = old.axis(
            fig, (10 + 57 * (index % 3), 102 - 70 * (index // 3), 48, 49), chr(97 + index)
        )
        ax.scatter(target_xy[:, 0], target_xy[:, 1], s=4, fc="none", ec=GRAY, lw=0.3, zorder=1)
        mappable = ax.scatter(
            display[:, 0],
            display[:, 1],
            s=5,
            c=source_color[active],
            cmap="cividis",
            vmin=0,
            vmax=1,
            lw=0,
            alpha=0.65,
            zorder=2,
        )
        for point, target in zip(prediction_xy, reference_xy[covered]):
            ax.plot(
                [point[0], target[0]], [point[1], target[1]], c=ORANGE, lw=0.6, alpha=0.85, zorder=3
            )
        ax.scatter(
            prediction_xy[:, 0], prediction_xy[:, 1], s=15, fc="white", ec=ORANGE, lw=0.7, zorder=4
        )
        ax.scatter(
            reference_xy[:, 0], reference_xy[:, 1], s=13, c=INK, marker="x", lw=0.65, zorder=5
        )
        ax.scatter(
            reference_xy[~covered, 0],
            reference_xy[~covered, 1],
            s=32,
            fc="none",
            ec=GRAY,
            lw=0.6,
            zorder=4,
        )
        if index == 0:
            for j, point in enumerate(reference_xy):
                ax.annotate(
                    str(j + 1),
                    point,
                    xytext=(2, 3),
                    textcoords="offset points",
                    fontsize=5.8,
                    color=INK,
                )
        name = NAMES[METHODS.index(method)]
        ax.set(
            xlim=(low[0], high[0]),
            ylim=(low[1], high[1]),
            xlabel=f"{name} · {covered.sum()}/13 queries\nTarget x / frame diagonal",
        )
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([0, 0.35, 0.7])
        ax.set_yticks([0, 0.35, 0.7])
        ax.xaxis.label.set_size(6)
        ax.set_ylabel("Target y / frame diagonal", fontsize=6.1)
        maps.append(ax)
        stats[method] = {
            "transported_source_atoms": int(active.sum()),
            "covered_structural_queries": int(covered.sum()),
            "error_target_diagonal": error.tolist(),
            "common_forward_mean": by_method[method]["common_forward_mean"],
        }
        sources.append(case)
    bar_ax = fig.add_axes((35 / 178, 15 / 168, 108 / 178, 2 / 168))
    bar = fig.colorbar(mappable, cax=bar_ax, orientation="horizontal", ticks=[0, 0.5, 1])
    bar.set_label(
        "Original source x coordinate (normalized within input)", fontsize=6.1, labelpad=1
    )
    bar.outline.set_linewidth(0.4)
    fig.legend(
        handles=[
            Line2D([], [], marker="x", color=INK, lw=0, markersize=4, label="Target reference"),
            Line2D(
                [],
                [],
                marker="o",
                mfc="white",
                mec=ORANGE,
                color=ORANGE,
                lw=0.6,
                markersize=3,
                label="Query prediction and error",
            ),
            Line2D(
                [],
                [],
                marker="o",
                mfc="none",
                mec=GRAY,
                lw=0,
                markersize=5,
                label="Uncovered query",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=3,
        fontsize=6.1,
        frameon=False,
        columnspacing=1.2,
    )
    sources.extend(
        [reference_file, REFERENCE / "input_bindings.json", COMMON / "inputs/common_inputs.npz"]
    )
    return (
        fig,
        maps,
        [
            {"id": "first_models", "panels": list("abc")},
            {"id": "remaining_models", "panels": list("def")},
        ],
        stats,
        list(dict.fromkeys(sources)),
    )


def figure_seven() -> Plate:
    """Retain complete MOSTA panels and append the frozen Xenium coverage boundary."""
    info, sources = old.mosta_inputs()
    arrays, plans = info["arrays"], info["plans"]
    sx, tx = arrays["source_xy"], arrays["target_xy"]
    common = set(np.intersect1d(arrays["source_reference"], arrays["target_reference"]))
    fig = old.ev.make_figure(170)
    a, b = [old.axis(fig, (x, 126, 76, 31), letter) for x, letter in ((8, "a"), (98, "b"))]
    c, d = [old.axis(fig, (x, 77, 76, 31), letter) for x, letter in ((8, "c"), (98, "d"))]
    e = old.axis(fig, (22, 32, 148, 23), "e")
    for ax, xy, labels, source, name in (
        (a, sx, arrays["source_reference"], True, "E9.5 source · 192 endpoints"),
        (b, tx, arrays["target_reference"], False, "E10.5 target · 192 endpoints"),
    ):
        display = old.display_xy(xy, xy)
        ax.scatter(
            display[:, 0],
            display[:, 1],
            s=10,
            c=old.region_colors(labels, common, source),
            lw=0,
            alpha=0.95,
        )
        old.spatial_axis(ax, name)
    for ax, key, title in ((c, "ambient", "Graph GW"), (d, "euclidean", "Euclidean GW")):
        plan = plans[key]
        mass = plan.sum(1)
        active = mass > 1e-12
        xy = old.display_xy((plan[active] @ tx) / mass[active, None], tx)
        background = old.display_xy(tx, tx)
        ax.scatter(background[:, 0], background[:, 1], s=8, fc="none", ec=GRAY, lw=0.45)
        ax.scatter(
            xy[:, 0],
            xy[:, 1],
            s=10,
            c=old.region_colors(arrays["source_reference"][active], common, True),
            lw=0,
            alpha=0.9,
        )
        old.spatial_axis(ax, f"{title} barycentres · {active.sum()} transported")
    canvas = old.layout.canvas(fig, (0, 0, 178, 170))
    for i, (name, color) in enumerate(old.mosta.PALETTE.items()):
        x, y = 6 + 43 * (i % 4), 66 - 6 * (i // 4)
        canvas.scatter(x, y, s=12, c=color, lw=0)
        canvas.text(x + 2.5, y, name, fontsize=6.1, va="center", color=INK)
    values = info["scores"]
    for j, (name, color) in enumerate(
        (("Graph GW", BLUE), ("Euclidean GW", ORANGE), ("Donor majority", TEAL))
    ):
        e.bar(
            np.arange(4) + (j - 1) * 0.22,
            values[:, j, 3] / values[:, j, 1],
            width=0.20,
            color=color,
            label=name,
        )
    e.set(
        xlim=(-0.55, 3.55),
        ylim=(0, 0.4),
        yticks=[0, 0.2, 0.4],
        xticks=range(4),
        xticklabels=[
            f"{name}\nn={values[i,0,1]}"
            for i, name in enumerate(("x, forward", "x, reverse", "y, forward", "y, reverse"))
        ],
        xlabel="Window and direction within one E9.5–E10.5 pair",
        ylabel="Common-set\nlabel agreement",
    )
    e.xaxis.label.set_size(6.2)
    e.yaxis.label.set_size(6.2)
    e.legend(loc="upper center", ncol=3, fontsize=6.1, frameon=False, handlelength=1.2)
    f = old.layout.canvas(fig, (8, 1, 164, 14))
    f.text(0, 13, "f", fontsize=8.5, weight="bold", color=INK)
    exposure_path = ROOT / "runs/quality/xenium_native_landmark_exposure_001/paired_coverage.csv"
    score_path = ROOT / "runs/research/xenium_exposed_landmark_scoring_001/exposed_summary.csv"
    pairs = [row for row in read_csv(exposure_path) if row["domain"] == "common_box"]
    scores = read_csv(score_path)
    assert len(pairs) == 3 and all(int(row["strict_common"]) == 0 for row in scores)
    f.text(5, 6, "Xenium · 3 reference pairs", fontsize=6.1, color=INK)
    for center, field, name, count in (
        (87, "nominal_both_sides_exposed", "Nominal", 1),
        (137, "inset_both_sides_exposed", "Inset 30 µm", 2),
    ):
        f.text(center, 11, name, ha="center", fontsize=6.1, color=INK)
        flags = [row[field] == "True" for row in pairs]
        assert sum(flags) == count
        f.scatter(
            [center - 5, center, center + 5],
            [6] * 3,
            s=12,
            c=[ORANGE if flag else GRAY for flag in flags],
            lw=0,
        )
        f.text(
            center, 1, f"{count} exposed · 0 strict common", ha="center", fontsize=6.1, color=INK
        )
    sources.extend([exposure_path, score_path])
    return (
        fig,
        [a, b, c, d, e],
        [{"id": "inputs", "panels": ["a", "b"]}, {"id": "transport", "panels": ["c", "d"]}],
        {
            "mosta_region_scores": values.tolist(),
            "xenium_exposure": pairs,
            "xenium_strict_scores": scores,
        },
        sources,
    )


def main() -> None:
    """Export an isolated edition without modifying historical figures or plans."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--edition", type=int, required=True)
    parser.add_argument("--only", type=int, choices=[4, 5, 7])
    parser.add_argument("--figure-skill-scripts", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.figure_skill_scripts))
    from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment

    run = args.run_directory.resolve()
    assert run.is_relative_to(ROOT / "runs/figures")
    output = run / f"publication_{args.edition:03}"
    output.mkdir(exist_ok=True)
    for number, draw in ((4, figure_four), (5, figure_five), (7, figure_seven)):
        if args.only is not None and number != args.only:
            continue
        fig, axes, groups, stats, sources = draw()
        letters = list("abcdef" if number == 5 else "abcde" if number == 7 else "abcd")
        alignment = require_matplotlib_panel_alignment(
            fig,
            axes=axes,
            panel_ids=letters,
            row_groups=groups,
            require_panel_labels=True,
            strict=True,
        )
        target = output / f"figure_{number:02}"
        save_publication_figure(
            fig,
            target,
            root=ROOT,
            figure_id=f"fig_{number:02}",
            profile=old.ev.PROFILE,
            sources=list(dict.fromkeys([*sources, run / "figure_contract.md", Path(old.__file__)])),
            plot_script=Path(__file__),
            metadata={
                "dataset_kind": "Frozen natural transport benchmarks and structural references",
                "repeat_unit": (
                    "Already-used natural pairs; landmarks/configurations are not"
                    " biological replicates"
                ),
                "sample_size": {
                    4: "300 atoms/spots per side; 13 structural references",
                    5: "300 target atoms, six nonduplicate configurations, 13 references",
                    7: "192 MOSTA endpoints per side and three Xenium structural references",
                }[number],
                "metrics": (
                    "Structural errors, regional transport, conditional barycentr" "es and coverage"
                ),
                "statistics": stats,
                "data_selection": (
                    "All declared configurations and references; duplicate spatia"
                    "l map retained quantitatively"
                ),
                "transforms": (
                    "Explicit rigid display or frame-diagonal normalization only;"
                    " no fitted warping"
                ),
                "axes_units": "As labeled; no micrometre inference for MERFISH",
                "caption": CAPTIONS[str(number)],
            },
        )
        (target / "alignment.json").write_text(
            json.dumps(alignment, indent=2) + "\n", encoding="utf-8"
        )
        (target / "display_values.json").write_text(
            json.dumps(stats, indent=2) + "\n", encoding="utf-8"
        )
        fig.savefig(output / f"figure_{number:02}_preview.png", dpi=180, facecolor="white")
        plt.close(fig)
        print(
            json.dumps(
                {"figure": number, "output": str(target.relative_to(ROOT)), "alignment": "PASS"}
            ),
            flush=True,
        )
    (output / "captions.json").write_text(json.dumps(CAPTIONS, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
