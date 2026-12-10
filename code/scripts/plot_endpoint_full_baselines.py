# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Plot the sealed 768-endpoint extension without selecting or fitting any plan."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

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
from paper2_alignment.publication_figures import file_digest, save_publication_figure  # noqa: E402

RUN = ROOT / "runs/research/endpoint_full_baselines_001"
AUDIT = ROOT / "runs/quality/paper2_scientific_closure_001"
METHODS = json.loads(
    (ROOT / "code/configs/endpoint_full_baselines_v1.json").read_text(encoding="utf-8")
)["methods"]
LABELS = [
    "Graph P/P",
    "Graph S/S",
    "Euclidean GW",
    "Row signature",
    "Expression OT",
    "Partial FGW",
    "PASTE2 native",
]
WIDTH = 178.0

MAIN_CAPTION = ""
SPATIAL_CAPTION = ""


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a frozen plotting table, preserving all configurations and full precision."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def rect(fig: Figure, bounds: tuple[float, float, float, float], height: float) -> Axes:
    """Place a panel in fixed physical millimetres without trimming the canvas."""
    x, y, w, h = bounds
    return fig.add_axes((x / WIDTH, y / height, w / WIDTH, h / height))


def main_plate(rows: list[dict[str, str]], starts: list[dict[str, str]]) -> tuple[Any, ...]:
    """Retain the original two benchmark panels and add both complete larger panels."""
    fig, old_axes, _, old_stats, old_sources = layout.OLD.figure_three()
    kept = old_axes[:2]
    before = layout.point_fingerprint(kept)
    for ax in list(fig.axes):
        if ax not in kept:
            ax.remove()
    for legend in list(fig.legends):
        legend.remove()
    fig.set_size_inches(WIDTH / 25.4, 140 / 25.4)
    for ax, x in zip(kept, (43, 116)):
        layout.position(ax, (x, 92, 54, 35), 140)
        ax.set_ylabel("Method")
        ax.yaxis.label.set_visible(True)
    assert before == layout.point_fingerprint(kept)
    axes = list(kept)
    for pos, (case, donor) in enumerate([("151674_768", "Br8100"), ("151670_768", "Br5595")]):
        ax = rect(fig, (43 + 73 * pos, 17, 54, 44), 140)
        layout.OLD.mark(ax, "cd"[pos])
        for y, method in enumerate(METHODS):
            selected = next(r for r in rows if r["case"] == case and r["method"] == method)
            native = [
                r
                for r in starts
                if r["case"] == case and r["method"] == method and r["plan"].startswith("native_")
            ]
            for i, record in enumerate(native):
                ax.scatter(
                    float(record["identity_mass"]),
                    y + (i - 1) * 0.13,
                    s=13,
                    facecolors="white",
                    edgecolors="#94A8B4",
                    linewidths=0.65,
                    zorder=2,
                )
            ax.scatter(float(selected["identity_mass"]), y, s=16, color=layout.OLD.BLUE, zorder=3)
        ax.set(
            xlim=(-0.04, 1.06),
            ylim=(6.5, -0.5),
            xticks=[0, 0.5, 1],
            yticks=range(7),
            yticklabels=LABELS if pos == 0 else [],
            ylabel="Method",
            xlabel=f"Identity transport mass\n{donor} · 768 endpoints",
        )
        ax.tick_params(labelsize=6.1)
        ax.xaxis.label.set_fontsize(6.4)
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
                ms=3.5,
                label="Exact hard (a,b)",
            ),
            Line2D(
                [],
                [],
                marker="D",
                mfc="white",
                mec=layout.OLD.ORANGE,
                ls="",
                ms=3.5,
                label="Decoded (a,b)",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.62, 0.568),
        ncol=2,
        frameon=False,
        fontsize=6.1,
    )
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                mfc=layout.OLD.BLUE,
                mec=layout.OLD.BLUE,
                ls="",
                ms=3.5,
                label="Selected (c,d)",
            ),
            Line2D(
                [],
                [],
                marker="o",
                mfc="white",
                mec="#94A8B4",
                ls="",
                ms=3.5,
                label="Native starts (c,d)",
            ),
        ],
        loc="lower center",
        bbox_to_anchor=(0.62, 0.005),
        ncol=2,
        frameon=False,
        fontsize=6.1,
    )
    return (
        fig,
        axes,
        [
            {"id": "technical_means", "panels": ["a", "b"]},
            {"id": "endpoint_comparison", "panels": ["c", "d"]},
        ],
        {
            "original_technical_statistics": old_stats,
            "new_selected_rows": rows,
            "all_native_and_initial_scores": starts,
            "original_two_panels_coordinates_unchanged": True,
        },
        old_sources,
    )


def spatial_plate(rows: list[dict[str, str]]) -> tuple[Any, ...]:
    """Display every selected receiver, retaining uncovered nodes and observed context."""
    fig = plt.figure(figsize=(WIDTH / 25.4, 117 / 25.4))
    axes = []
    groups = []
    sources = []
    with np.load(AUDIT / "endpoint_spatial_values.npz", allow_pickle=False) as spatial:
        for row, (case, donor) in enumerate([("151674_768", "Br8100"), ("151670_768", "Br5595")]):
            graph = ROOT / f"runs/quality/bioinformatics_phase1_001/sealed_graphs/{case[:6]}.npz"
            sources.append(graph)
            with np.load(graph, allow_pickle=False) as raw:
                background = raw["xy"]
                background = background[background[:, 0] <= np.median(background[:, 0])]
            bounds = (background.min(0) - 1, background.max(0) + 1)
            ids = []
            for col, (method, label) in enumerate(zip(METHODS, LABELS)):
                letter = chr(ord("a") + row * 7 + col)
                ids.append(letter)
                ax = rect(fig, (12 + 23.5 * col, 69 - 51 * row, 19.5, 34), 117)
                layout.OLD.mark(ax, letter)
                key = case + "__" + method
                xy = spatial[key + "__xy"]
                fraction = spatial[key + "__fraction"]
                covered = spatial[key + "__covered"]
                ax.scatter(
                    background[:, 0],
                    background[:, 1],
                    s=0.25,
                    color="#DFE5E9",
                    rasterized=True,
                    zorder=0,
                )
                ax.scatter(
                    xy[~covered, 0],
                    xy[~covered, 1],
                    s=1.2,
                    facecolors="white",
                    edgecolors="#A9B9C3",
                    linewidths=0.2,
                    rasterized=True,
                    zorder=1,
                )
                artist = ax.scatter(
                    xy[covered, 0],
                    xy[covered, 1],
                    c=fraction[covered],
                    s=1.0,
                    cmap="viridis",
                    vmin=0,
                    vmax=1,
                    linewidths=0,
                    rasterized=True,
                    zorder=2,
                )
                selected = next(r for r in rows if r["case"] == case and r["method"] == method)
                ax.set(
                    xlim=(bounds[0][0], bounds[1][0]),
                    ylim=(bounds[0][1], bounds[1][1]),
                    xticks=[0, 16, 32],
                    yticks=[0, 28, 56],
                    xlabel=label + f"\nI = {100*float(selected['identity_mass']):.2f}%",
                    ylabel=f"{donor}\ny (array pitches)" if col == 0 else "y (array pitches)",
                )
                ax.set_aspect("equal")
                ax.tick_params(labelsize=5.2, length=1, pad=1)
                ax.xaxis.label.set_fontsize(5.4)
                ax.yaxis.label.set_fontsize(5.5)
                if col:
                    ax.set_yticklabels([])
                    ax.set_ylabel("y", fontsize=5.2, labelpad=1)
                axes.append(ax)
            groups.append({"id": case, "panels": ids})
    cb = fig.colorbar(
        artist, cax=rect(fig, (59, 5, 66, 1.8), 117), orientation="horizontal", ticks=[0, 0.5, 1]
    )
    cb.ax.tick_params(labelsize=5.5, length=1, pad=1)
    cb.set_label("Correct-identity fraction of received mass", fontsize=5.8, labelpad=1)
    return (
        fig,
        axes,
        groups,
        {
            "selected_rows": rows,
            "all_receiving_candidates_per_panel": 768,
            "geometry": (
                "Equal aspect; all seven methods share native window bounds within each row"
            ),
        },
        sources,
    )


def main() -> None:
    """Export two data-bound figures and run the rendered panel-alignment gate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--edition", type=int, required=True)
    parser.add_argument("--figure-skill-scripts", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.figure_skill_scripts))
    from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

    output = args.run_directory.resolve() / f"edition_{args.edition:03}"
    if not output.is_relative_to(ROOT / "runs/figures"):
        raise ValueError("Use an allocated figure directory")
    output.mkdir(exist_ok=False)
    rows = read_csv(RUN / "comparison.csv")
    starts = read_csv(AUDIT / "endpoint_all_start_scores.csv")
    receipt = json.loads((AUDIT / "endpoint_independent_verification.json").read_text())
    assert receipt["status"] == "PASS" and len(rows) == 14
    for rel, expected in json.loads((RUN / "prediction_seal.json").read_text()).items():
        assert file_digest(RUN / rel) == expected
    plt.rcParams.update({"font.family": "Arial", "svg.fonttype": "none", "pdf.fonttype": 42})
    for name, draw, caption in [
        ("main_04", lambda: main_plate(rows, starts), MAIN_CAPTION),
        ("spatial_extension", lambda: spatial_plate(rows), SPATIAL_CAPTION),
    ]:
        fig, axes, groups, stats, sources = draw()
        panel_ids = list("abcd" if name == "main_04" else "abcdefghijklmn")
        alignment = require_matplotlib_panel_alignment(
            fig,
            axes=axes,
            panel_ids=panel_ids,
            row_groups=groups,
            require_panel_labels=True,
            strict=True,
        )
        target = output / name
        save_publication_figure(
            fig,
            target,
            root=ROOT,
            figure_id="fig_" + name,
            profile=layout.OLD.ev.PROFILE,
            sources=list(
                dict.fromkeys(
                    [
                        *sources,
                        RUN / "comparison.csv",
                        RUN / "config.json",
                        AUDIT / "endpoint_all_start_scores.csv",
                        AUDIT / "endpoint_spatial_values.npz",
                        AUDIT / "endpoint_independent_verification.json",
                        Path(layout.OLD.__file__),
                    ]
                )
            ),
            plot_script=Path(__file__),
            metadata={
                "dataset_kind": "Same-section measured DLPFC technical identity controls",
                "repeat_unit": "Two previously displayed parent sections from two donors",
                "sample_size": "768 endpoints per side; 576 shared identities; 500 input genes",
                "metrics": (
                    "Identity mass, per-receiver identity inflow; original small-panel F1 separate"
                ),
                "statistics": stats,
                "data_selection": (
                    "All fourteen prospective case/configuration slots "
                    "and all native starts retained"
                ),
                "transforms": (
                    "Native coordinates, equal aspect; no fitting or added prediction points"
                ),
                "axes_units": "Array pitches or dimensionless mass fraction as labelled",
                "caption": caption,
                "scope": "Not independent natural accuracy or global nonlinear convergence",
            },
        )
        (target / "alignment.json").write_text(json.dumps(alignment, indent=2) + "\n")
        (target / "display_values.json").write_text(json.dumps(stats, indent=2) + "\n")
        fig.savefig(output / (name + "_preview.png"), dpi=300, bbox_inches=None)
        plt.close(fig)
        print(
            json.dumps({"figure": name, "output": target.relative_to(ROOT).as_posix()}), flush=True
        )


if __name__ == "__main__":
    main()
