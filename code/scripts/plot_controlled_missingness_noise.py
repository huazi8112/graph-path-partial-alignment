# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Plot every controlled-test result plus a spatial example chosen before fitting."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from project_runtime import prepare_runtime, project_root

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

import compact_alignment_figures as layout  # noqa: E402
import plot_endpoint_full_baselines as previous  # noqa: E402
from paper2_alignment.publication_figures import save_publication_figure  # noqa: E402

RUN = ROOT / "runs/research/controlled_missingness_noise_001"
LABELS = [
    "Graph P/P",
    "Graph S/P",
    "Graph P/S",
    "Graph S/S",
    "Euclidean GW",
    "Row signature",
    "Expression OT",
    "Partial FGW",
    "PASTE2 native",
]
WIDTH = 178.0
MAIN_CAPTION = ""
LEGACY_CAPTION = ""


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read all frozen rows in their saved order without selection or rounding."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def panel(
    fig: Figure, bounds: tuple[float, float, float, float], height: float, letter: str
) -> Axes:
    """Place a labelled panel in millimetres on a fixed 178 mm canvas."""
    x, y, w, h = bounds
    ax = fig.add_axes((x / WIDTH, y / height, w / WIDTH, h / height))
    layout.OLD.mark(ax, letter)
    return ax


def main_plate() -> tuple[Any, ...]:
    """Retain all 432 scores in two grids and show the predeclared six-map example."""
    cfg = json.loads((RUN / "config.json").read_text())
    rows = read_csv(RUN / "comparison.csv")
    lookup = {(r["case"], r["method"]): r for r in rows}
    methods = cfg["methods"]
    height = 170.0
    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4))
    axes = []
    raw_scores = {}
    for pos, mass in enumerate(cfg["masses"]):
        ax = panel(fig, (32 + 72 * pos, 120, 66, 41), height, "ab"[pos])
        keys: list[str] = []
        ticks: list[int] = []
        names: list[str] = []
        for section in cfg["sections"]:
            for family in cfg["domain_families"]:
                for delta in cfg["noise_pseudocounts"]:
                    ticks.append(len(keys) + 1)
                    donor = "8100" if section == "151674" else "5595"
                    names.append(f"{family[0].upper()}{'L' if delta == .1 else 'H'}\n{donor}")
                    keys += [
                        f"{section}_{family}_m{round(mass*100):03}_d{round(delta*100):03}_r{rep}"
                        for rep in cfg["replicates"]
                    ]
        values = np.asarray(
            [
                [
                    (
                        float(lookup[k, m]["identity_mass"])
                        if lookup[k, m]["status"] == "RETURNED"
                        else np.nan
                    )
                    for k in keys
                ]
                for m in methods
            ]
        )
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("#BBBBBB")
        artist = ax.imshow(
            values,
            aspect="auto",
            vmin=0,
            vmax=1,
            cmap=cmap,
            interpolation="nearest",
            rasterized=True,
        )
        ax.set(
            xticks=ticks,
            xticklabels=names,
            yticks=np.arange(9),
            yticklabels=LABELS if pos == 0 else [],
            xlabel=f"Fixed cases · overlap/mass {mass:.2f}",
            ylabel="Configuration",
        )
        ax.tick_params(labelsize=5.2, length=0, pad=2)
        ax.xaxis.label.set_fontsize(6)
        ax.yaxis.label.set_fontsize(5.5)
        for x in np.arange(2.5, 23, 3):
            ax.axvline(x, color="white", lw=0.6)
        axes.append(ax)
        raw_scores[str(mass)] = {
            "case_order": keys,
            "method_order": methods,
            "values": values.tolist(),
        }
    cax = fig.add_axes((55 / WIDTH, 103 / height, 95 / WIDTH, 1.8 / height))
    cb = fig.colorbar(artist, cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
    cb.ax.tick_params(labelsize=5.5, length=1, pad=1)
    cb.set_label(
        "Identity mass (a,b); correct fraction of received mass (c–h)", fontsize=6, labelpad=1
    )
    case = cfg["spatial_example"].split(",")[0]
    with np.load(RUN / "cases" / case / "inputs" / (case + ".npz"), allow_pickle=False) as raw:
        xy, context = raw["target_xy"], raw["target_context_xy"]
    with np.load(RUN / "reference" / (case + ".npz"), allow_pickle=False) as raw:
        sx, ty = raw["source_ids"], raw["target_ids"]
    identity = np.equal.outer(sx, ty)
    selected = methods[:4] + ["expression_ot", "paste2_native"]
    spatial = {}
    for index, method in enumerate(selected):
        ax = panel(
            fig, (23 + 52 * (index % 3), 59 - 43 * (index // 3), 34, 31), height, "cdefgh"[index]
        )
        path = RUN / "cases" / case / "cases" / f"{case}_{method}" / "plans.npz"
        with np.load(path, allow_pickle=False) as raw:
            plan = raw["selected"]
        received = plan.sum(0)
        covered = received > 1e-12
        fraction = np.divide(
            (plan * identity).sum(0), received, out=np.zeros(len(received)), where=covered
        )
        ax.scatter(
            context[:, 0], context[:, 1], s=0.25, color="#E1E6EA", lw=0, rasterized=True, zorder=0
        )
        ax.scatter(
            xy[~covered, 0],
            xy[~covered, 1],
            s=3.2,
            facecolors="white",
            edgecolors="#9BACB7",
            lw=0.35,
            rasterized=True,
            zorder=1,
        )
        ax.scatter(
            xy[covered, 0],
            xy[covered, 1],
            s=3.5,
            c=fraction[covered],
            cmap="viridis",
            vmin=0,
            vmax=1,
            lw=0,
            rasterized=True,
            zorder=2,
        )
        score = float(lookup[case, method]["identity_mass"])
        ax.set(
            xlim=(context[:, 0].min() - 1, context[:, 0].max() + 1),
            ylim=(context[:, 1].min() - 1, context[:, 1].max() + 1),
            xticks=[0, 32, 64],
            yticks=[0, 28, 56],
            xlabel=f"{LABELS[methods.index(method)]} · I = {score:.1%}\nx (array pitches)",
            ylabel="y (pitches)",
        )
        ax.set_aspect("equal")
        ax.tick_params(labelsize=5.2, length=1, pad=1)
        ax.xaxis.label.set_fontsize(5.3)
        ax.yaxis.label.set_fontsize(5.3)
        axes.append(ax)
        spatial[method] = {
            "xy": xy.tolist(),
            "fraction": fraction.tolist(),
            "covered": covered.tolist(),
            "identity_mass": score,
        }
    groups = [
        {"id": "all_case_grids", "panels": ["a", "b"]},
        {"id": "spatial_upper", "panels": ["c", "d", "e"]},
        {"id": "spatial_lower", "panels": ["f", "g", "h"]},
    ]
    return (
        fig,
        axes,
        groups,
        {"all_cases": raw_scores, "predeclared_case": case, "spatial": spatial},
        [
            RUN / "config.json",
            RUN / "comparison.csv",
            RUN / "prediction_seal.json",
            RUN / "reference_seal.json",
        ],
    )


def retained_plate(
    benchmark_data: tuple[Any, ...] | None = None,
    benchmark_sources: list[Path] | None = None,
    endpoint_rows: list[dict[str, str]] | None = None,
    start_rows: list[dict[str, str]] | None = None,
    endpoint_sources: list[Path] | None = None,
) -> tuple[Any, ...]:
    """Combine all original unique small-panel and 768-endpoint evidence without duplication."""
    fig, axes, _, stats, sources = layout.OLD.figure_three(benchmark_data, benchmark_sources)
    before = layout.point_fingerprint(axes)
    height = 210.0
    extras = [ax for ax in fig.axes if ax not in axes]
    fig.set_size_inches(WIDTH / 25.4, height / 25.4)
    bounds: tuple[float, float, float, float]
    for ax, bounds in zip(
        axes, [(43, 170, 54, 30), (116, 170, 54, 30), (32, 81, 69, 60), (116, 89, 54, 46)]
    ):
        layout.position(ax, bounds, height)
        ax.yaxis.label.set_visible(True)
    for ax, bounds in zip(extras, [(40, 68, 48, 1.7), (116, 74, 57, 7)]):
        layout.position(ax, bounds, height)
    assert before == layout.point_fingerprint(axes)
    for legend in fig.legends:
        legend.set_bbox_to_anchor((0.62, 150 / height))
    rows = (
        previous.read_csv(previous.RUN / "comparison.csv")
        if endpoint_rows is None
        else endpoint_rows
    )
    starts = (
        previous.read_csv(previous.AUDIT / "endpoint_all_start_scores.csv")
        if start_rows is None
        else start_rows
    )
    for pos, (case, donor) in enumerate([("151674_768", "Br8100"), ("151670_768", "Br5595")]):
        ax = panel(fig, (43 + 73 * pos, 17, 54, 32), height, "ef"[pos])
        for y, method in enumerate(previous.METHODS):
            row = next(r for r in rows if r["case"] == case and r["method"] == method)
            native = [
                r
                for r in starts
                if r["case"] == case and r["method"] == method and r["plan"].startswith("native_")
            ]
            for i, record in enumerate(native):
                ax.scatter(
                    float(record["identity_mass"]),
                    y + (i - 1) * 0.13,
                    s=10,
                    facecolors="white",
                    edgecolors="#94A8B4",
                    lw=0.6,
                )
            ax.scatter(float(row["identity_mass"]), y, s=14, color=layout.OLD.BLUE, zorder=3)
        ax.set(
            xlim=(-0.04, 1.06),
            ylim=(6.5, -0.5),
            xticks=[0, 0.5, 1],
            yticks=range(7),
            yticklabels=previous.LABELS if pos == 0 else [],
            ylabel="Method",
            xlabel=f"Identity mass · {donor}\n768 endpoints",
        )
        ax.tick_params(labelsize=6)
        ax.xaxis.label.set_fontsize(6)
        axes.append(ax)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                mfc=layout.OLD.BLUE,
                mec=layout.OLD.BLUE,
                ls="",
                ms=3,
                label="Selected (e,f)",
            ),
            Line2D(
                [],
                [],
                marker="o",
                mfc="white",
                mec="#94A8B4",
                ls="",
                ms=3,
                label="Native starts (e,f)",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.62, 0.005),
        ncol=2,
        frameon=False,
        fontsize=6,
    )
    groups = [
        {"id": "original_means", "panels": ["a", "b"]},
        {"id": "largest_controls", "panels": ["e", "f"]},
    ]
    return (
        fig,
        axes,
        groups,
        {
            "original_statistics": stats,
            "original_points_unchanged": True,
            "endpoint_rows": rows,
            "all_starts": starts,
        },
        sources
        + (
            [previous.RUN / "comparison.csv", previous.AUDIT / "endpoint_all_start_scores.csv"]
            if endpoint_sources is None
            else endpoint_sources
        ),
    )


def main() -> None:
    """Render local drafts, or freeze the reviewed plots into one allocated figure batch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--figure-skill-scripts", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT):
        raise ValueError("Keep all confidential figure artifacts in the selected project")
    output.mkdir(exist_ok=True)
    sys.path.insert(0, str(args.figure_skill_scripts))
    from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.linewidth": 0.6,
        }
    )
    plates: list[tuple[str, Callable[..., Any], str]] = [
        ("controlled_main", main_plate, MAIN_CAPTION),
        ("retained_controls", retained_plate, LEGACY_CAPTION),
    ]
    for name, draw, caption in plates:
        fig, axes, groups, stats, sources = draw()
        ids = list("abcdefgh" if name == "controlled_main" else "abcdef")
        alignment = require_matplotlib_panel_alignment(
            fig, axes=axes, panel_ids=ids, row_groups=groups, require_panel_labels=True, strict=True
        )
        if args.final:
            save_publication_figure(
                fig,
                output / name,
                root=ROOT,
                figure_id="fig_" + name,
                profile=(
                    layout.OLD.ev.PROFILE
                    if name == "controlled_main"
                    else replace(
                        layout.OLD.ev.PROFILE,
                        name="bioinformatics_supplement_review",
                        max_height_mm=225,
                        submission_note=(
                            "Local A4 supplementary-review canvas; 178 mm wide, "
                            "210 mm high plus caption; not a Nature main-figure contract"
                        ),
                    )
                ),
                sources=sources + [Path(previous.__file__), Path(layout.OLD.__file__)],
                plot_script=Path(__file__),
                metadata={
                    "caption": caption,
                    "dataset_kind": (
                        "Previously developed real parent sections "
                        "with controlled count draws and masks"
                    ),
                    "repeat_unit": "Two parent sections; three seeded endpoint/count draws",
                    "sample_size": "48 cases, nine fixed configurations; 192 endpoints per view",
                    "metrics": (
                        "Complete-mass identity fraction; spatial receiving identity inflow"
                    ),
                    "statistics": stats,
                    "data_selection": (
                        "All prespecified cases; spatial example fixed before fitting"
                    ),
                    "transforms": ("Native coordinates, equal aspect, no extra predicted points"),
                    "axes_units": "Array pitches or dimensionless fraction",
                    "scope": (
                        "Controlled tests; no independent natural precision "
                        "or global convergence claim"
                    ),
                },
            )
        else:
            fig.savefig(output / (name + ".pdf"))
            fig.savefig(output / (name + ".png"), dpi=260)
        (output / (name + "_alignment.json")).write_text(json.dumps(alignment, indent=2) + "\n")
        plt.close(fig)
        print(json.dumps({"plotted": name, "final": args.final}), flush=True)


if __name__ == "__main__":
    main()
