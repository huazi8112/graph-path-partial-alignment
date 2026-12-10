# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Use source and target colors in the frozen 151674 correspondence panels."""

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
import hashlib  # noqa: E402
import json  # noqa: E402
from dataclasses import dataclass, replace  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = _FROZEN.output_root
from project_runtime import prepare_runtime  # noqa: E402

prepare_runtime(ROOT)

import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

Q = ROOT / "runs/quality"
GRAPH = Q / "bioinformatics_phase1_001/sealed_graphs/151674.npz"
ARMS = Q / "bioinformatics_experiment_closure_001/bilateral_ablation.csv"
BINDING = Q / "visium_certificate_replay_001/replay/binding.json"
REPLAY = Q / "visium_certificate_replay_001/expected_reconstruction.json"
FROZEN_DIGESTS = {
    GRAPH: "1ac9ea947fbd0202c615cc0624fe434a30564915c153b3b06a456560771d1665",
    ARMS: "736be014658a8937ba21db8aaa6bccd4fd07f43c1ec28a5f8b72817817ef867e",
    BINDING: "becd614e800361567071c1819c5bde83f711746719071eb419d41ed5dada3940",
    REPLAY: "88494bc6482c2f364172c111882379c085f335362f49948e4c55391dcefcb5d8",
}
ARM_ORDER = ("P/P", "S/P", "P/S", "S/S")
CASE = "151674_curve"
WIDTH, HEIGHT = 178, 94
PROFILE = replace(load_profile(), double_width_mm=WIDTH, body_font_pt=7, tick_font_pt=6)
FIGURE_ID = "fig_visium_alignment_readout"
INK, RULE = "#1B2934", "#CFD8DD"
SOURCE, SOURCE_FILL, TARGET = "#006DA8", "#D9EFF8", "#79509A"
MATCH, WRONG, DROPPED = "#193743", "#BC4B12", "#923550"
WINDOW, SPOTS = "#EEF7FA", "#CAD6DD"
DROP_LABELS = {
    ("source", 1876): (6.5, 4.0),
    ("target", 1517): (7.0, 3.7),
    ("target", 1360): (-7.5, 4.2),
}


@dataclass(frozen=True)
class SavedPanel:
    """Frozen array-pitch coordinates, graph-row identities and certified plans."""

    xy: NDArray[np.float64]
    source: tuple[int, ...]
    target: tuple[int, ...]
    reference: tuple[int, ...]
    competitor: tuple[int, ...]
    cases: tuple[str, ...]
    arm_rows: dict[tuple[str, str], dict[str, str]]

    def physical_pairs(self, edges: tuple[int, ...]) -> list[tuple[int, int]]:
        """Map the archived 8i+j transport indices to original graph row identities."""
        width = len(self.target)
        return [(self.source[edge // width], self.target[edge % width]) for edge in edges]

    def rejected_reference(self, edges: tuple[int, ...]) -> tuple[set[int], set[int]]:
        """Identify shared source and target rows that do not carry mass in the plan."""
        shared = set(self.source) & set(self.target)
        pairs = self.physical_pairs(edges)
        return shared - {i for i, _ in pairs}, shared - {j for _, j in pairs}


def read_inputs() -> SavedPanel:
    """Bind coordinate and certificate order using saved arrays and exact records."""
    for path, expected in FROZEN_DIGESTS.items():
        if file_digest(_frozen_input(path)) != expected:
            raise ValueError(f"Frozen input changed: {path.name}")
    with np.load(_frozen_input(GRAPH)) as graph:
        xy = np.asarray(graph["xy"], dtype=np.float64)
    binding = json.loads(_frozen_input(BINDING).read_text(encoding="utf-8"))
    if hashlib.sha256(xy.tobytes(order="C")).hexdigest() != binding["graph_arrays"]["xy"]:
        raise ValueError("Coordinate order differs from the reconstructed certificate inputs.")
    replay = json.loads(_frozen_input(REPLAY).read_text(encoding="utf-8"))
    with _frozen_input(ARMS).open(encoding="utf-8", newline="") as stream:
        raw = list(csv.DictReader(stream))
    cases = tuple(dict.fromkeys(row["case"] for row in raw))
    lookup = {(row["case"], row["arm"]): row for row in raw}
    assert len(raw) == len(lookup) == len(cases) * len(ARM_ORDER) == 32
    assert set(lookup) == {(case, arm) for case in cases for arm in ARM_ORDER}
    reference = tuple(replay["reference_edges"])
    assert reference == tuple(sorted(8 * i + j for i, j in binding["endpoints"]["reference"]))
    for arm in ARM_ORDER:
        row = lookup[CASE, arm]
        checked = replay["four_arms"][arm]
        assert json.loads(row["best_hard_edge_ids"]) == checked["soft_optimum_edge_sets"]
        assert row["soft_status"] == checked["soft_status"]
        for field in ("reference_exact", "best_hard_exact"):
            assert Fraction(row[field]) == Fraction(checked[field])
    r, w = reference, tuple(replay["four_arms"]["P/S"]["soft_optimum_edge_sets"][0])
    assert r == (2, 11, 21, 33) and w == (6, 15, 21, 57)
    assert [(a, lookup[CASE, a]["soft_status"]) for a in ARM_ORDER] == [
        ("P/P", "unique_zero_soft"),
        ("S/P", "certified_unique_soft"),
        ("P/S", "unique_zero_soft"),
        ("S/S", "multiple_zero_soft"),
    ]
    source = tuple(binding["endpoints"]["source_graph_rows"])
    target = tuple(binding["endpoints"]["target_graph_rows"])
    assert len(set(source)) == len(source) == len(set(target)) == len(target) == 8
    assert min(*source, *target) >= 0 and max(*source, *target) < len(xy)
    panel = SavedPanel(xy, source, target, r, w, cases, lookup)
    assert set(panel.physical_pairs(r)) == {(i, i) for i in set(source) & set(target)}
    assert len(set(r) & set(w)) == 1
    assert panel.rejected_reference(w) == ({1876}, {1360, 1517})
    assert len({i for i, _ in panel.physical_pairs(w)}) == 4
    assert len({j for _, j in panel.physical_pairs(w)}) == 4
    return panel


def map_positions(ax: Axes, panel: SavedPanel, edges: tuple[int, ...]) -> None:
    """Overlay the two views in their shared native array frame with directed plan edges."""
    xy = panel.xy
    split = float(np.median(xy[:, 0]))
    ax.axvspan(0, split, facecolor=WINDOW, edgecolor="none", zorder=-1)
    ax.scatter(xy[:, 0], xy[:, 1], s=1.05, c=SPOTS, linewidths=0, zorder=0, rasterized=True)
    ax.axvline(split, color="#6E8D9C", linestyle=(0, (2, 2)), lw=0.7)
    by_side = (
        (panel.target, "s", 28, TARGET, "none"),
        (panel.source, "o", 15, SOURCE, SOURCE_FILL),
    )
    for rows, symbol, size, stroke, fill in by_side:
        coordinates = xy[list(rows)]
        ax.scatter(
            coordinates[:, 0],
            coordinates[:, 1],
            marker=symbol,
            s=size,
            facecolors=fill,
            edgecolors=stroke,
            lw=0.86,
            zorder=4,
        )
    for source, target in panel.physical_pairs(edges):
        if source == target:
            sx, sy = xy[source]
            ax.scatter(sx, sy, marker="o", s=8, color=MATCH, lw=0, zorder=6)
            continue
        ax.annotate(
            "",
            xy=tuple(xy[target]),
            xytext=tuple(xy[source]),
            arrowprops={
                "arrowstyle": "-|>",
                "color": WRONG,
                "lw": 0.95,
                "mutation_scale": 8,
                "shrinkA": 0 if np.linalg.norm(xy[target] - xy[source]) < 4 else 2,
                "shrinkB": 0 if np.linalg.norm(xy[target] - xy[source]) < 4 else 2,
            },
            zorder=5,
        )
    for side, rejected in zip(("source", "target"), panel.rejected_reference(edges), strict=True):
        for row in sorted(rejected):
            x, y = xy[row]
            dx, dy = DROP_LABELS[side, row]
            ax.annotate(
                "S−" if side == "source" else "T−",
                xy=(x, y),
                xytext=(x + dx, y + dy),
                ha="center",
                va="center",
                fontsize=6.4,
                color=DROPPED,
                weight="bold",
                arrowprops={"arrowstyle": "-", "color": DROPPED, "lw": 0.55, "shrinkB": 2.6},
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
                zorder=7,
            )
    ax.set(
        xlim=(0, 61),
        ylim=(-2, 68),
        aspect="equal",
        xlabel="x (array pitch)",
        ylabel="y (array pitch)",
        xticks=[0, 20, 40, 60],
        yticks=[0, 20, 40, 60],
    )
    ax.tick_params(length=2, width=0.6, pad=2)
    for edge in ("top", "right"):
        ax.spines[edge].set_visible(False)


def text(ax: Axes, x: float, y: float, label: str, *, bold: bool = False) -> None:
    """Set a fixed-position centered label in figure millimeters."""
    ax.text(x, y, label, ha="center", va="center", weight="bold" if bold else "normal")


def panel_letter(ax: Axes, x: float, y: float, label: str) -> None:
    """Apply the project’s typographic role for lowercase panel letters."""
    ax.text(
        x, y, label, fontsize=PROFILE.panel_font_pt, weight="bold", gid="panel_label", va="center"
    )


def cohort_table(ax: Axes, panel: SavedPanel) -> None:
    """Retain every frozen four-arm window and the reference status under each arm."""
    categories = {"R": "#E1EFF5", "Tie": "#F5EAD3", "Out": "#F1CBBB"}
    columns = [139.0, 149.6, 160.2, 170.8]
    for x, arm in zip(columns, ARM_ORDER, strict=True):
        text(ax, x, 82.3, arm, bold=True)
    for i, case in enumerate(panel.cases):
        y = 75.8 - 4.95 * i
        label = case.replace("_curve", "").replace("section_", "Mouse S")
        ax.text(
            132.3,
            y,
            label,
            ha="right",
            va="center",
            fontsize=6.2,
            weight="bold" if case == CASE else "normal",
        )
        for x, arm in zip(columns, ARM_ORDER, strict=True):
            row = panel.arm_rows[case, arm]
            if row["reference_hard_optimal"] == "True":
                status = "R" if int(row["hard_minimizers"]) == 1 else "Tie"
            else:
                status = "Out"
            ax.add_patch(Rectangle((x - 4.9, y - 2.1), 9.8, 4.2, fc=categories[status], ec="none"))
            text(ax, x, y, status, bold=case == CASE)
    ax.text(130, 34.5, "R  Unique reference   •   Tie  Includes R", fontsize=6.2)
    ax.text(130, 30.7, "Out  Excludes the reference", fontsize=6.2)


def objective_table(ax: Axes, panel: SavedPanel) -> None:
    """Show the exact-certificate classifications and the original loss display scale."""
    cols = (66, 96, 126, 156)
    rows = [panel.arm_rows[CASE, arm] for arm in ARM_ORDER]
    ax.plot([3, 175], [18.7, 18.7], color=RULE, lw=0.7)
    panel_letter(ax, 3.2, 15.2, "d")
    ax.text(8, 15.2, "151674", weight="bold", va="center")
    for x, arm, row, solution in zip(
        cols, ARM_ORDER, rows, ("{R}", "{R}", "{W}", "{R,W}"), strict=True
    ):
        text(ax, x, 15.2, arm, bold=True)
        for y, metric in ((11.0, "reference_exact"), (7.1, "best_hard_exact")):
            text(ax, x, y, f"{float(Fraction(row[metric]) * 10000):.3f}")
        text(ax, x, 3.3, solution, bold=True)
    for y, name in [
        (11.0, "Reference loss ×10,000"),
        (7.1, "Soft minimum ×10,000"),
        (3.3, "Complete soft argmin"),
    ]:
        ax.text(8, y, name, fontsize=6.5, va="center")


def render(panel: SavedPanel) -> Figure:
    """Place the spatial pair maps, cohort status and objective certificates on one figure."""
    set_publication_style(PROFILE)
    plt.rcParams["text.color"] = INK
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="white")
    canvas = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(0, HEIGHT), frameon=False)
    canvas.set_xticks([])
    canvas.set_yticks([])
    canvas.set_axis_off()
    for x, letter, name, edges in (
        (9.0, "a", r"$P/P$: $R$", panel.reference),
        (67.0, "b", r"$P/S$: $W$", panel.competitor),
    ):
        panel_letter(canvas, x - 6.0, 90.0, letter)
        axis = fig.add_axes([x / WIDTH, 36 / HEIGHT, 45 / WIDTH, 51 / HEIGHT])
        map_positions(axis, panel, edges)
        hit = len(set(edges) & set(panel.reference))
        text(canvas, x + 22, 25.9, f"{name}  ·  {hit}/4 pairs", bold=True)
    panel_letter(canvas, 118.0, 90.0, "c")
    cohort_table(canvas, panel)
    canvas.scatter(4.6, 21.2, s=16, marker="o", facecolors=SOURCE_FILL, edgecolors=SOURCE, lw=0.86)
    canvas.text(7.1, 21.2, "Source", fontsize=6.25, va="center")
    canvas.scatter(19.4, 21.2, s=18, marker="s", facecolors="none", edgecolors=TARGET, lw=0.86)
    canvas.text(21.6, 21.2, "Target", fontsize=6.25, va="center")
    canvas.scatter(33.9, 21.2, s=9, color=MATCH, lw=0)
    canvas.text(36.3, 21.2, "Identity pair", fontsize=6.25, va="center")
    canvas.annotate(
        "",
        xy=(60, 21.2),
        xytext=(54, 21.2),
        arrowprops={"arrowstyle": "-|>", "lw": 0.75, "color": WRONG},
    )
    canvas.text(61.4, 21.2, "Mismatched pair", fontsize=6.25, va="center")
    canvas.text(85, 21.2, "S− / T−", color=DROPPED, weight="bold", fontsize=6.25, va="center")
    canvas.text(96, 21.2, "Shared source / target with zero mass", fontsize=6.25, va="center")
    canvas.add_patch(Rectangle((142.5, 20.1), 4.8, 2.2, fc=WINDOW, ec="#6E8D9C", lw=0.6))
    canvas.text(149, 21.2, "Lower-x window", fontsize=6.25, va="center")
    objective_table(canvas, panel)
    return fig


def main() -> None:
    """Export the integrated Figure 5 and its coordinate-to-plan provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    panel = read_inputs()
    rejects = panel.rejected_reference(panel.competitor)
    metadata = {
        "dataset_kind": "technical same-section Visium coordinate construction",
        "repeat_unit": "constructed window on a measured section",
        "sample_size": len(panel.cases),
        "metrics": ["certified optimizer set", "exact objective", "reference pairs and support"],
        "statistics": {
            "source_graph_rows": list(panel.source),
            "target_graph_rows": list(panel.target),
            "reference_physical_pairs": panel.physical_pairs(panel.reference),
            "competitor_physical_pairs": panel.physical_pairs(panel.competitor),
            "rejected_shared_source_graph_rows": sorted(rejects[0]),
            "rejected_shared_target_graph_rows": sorted(rejects[1]),
            "soft_argmin": ["{R}", "{R}", "{W}", "{R,W}"],
            "reference_pair_overlap": {"R": 4, "W": 1, "denominator": 4},
        },
        "data_selection": "151674 is the already illustrated frozen four-arm example",
        "transforms": (
            "Equal native coordinate scaling in both maps. Only the pale spot backdrop is "
            "rasterized at the preview dpi. Correspondences and annotations remain vector."
        ),
        "axes_units": "Visium array pitches; normalized squared distortion ×10,000",
        "caption": (""),
    }
    metadata["color_encoding"] = {
        "source_circle": SOURCE,
        "target_square": TARGET,
        "identity_dot": MATCH,
        "wrong_arrow": WRONG,
        "zero_mass_label": DROPPED,
        "lower_x_window": WINDOW,
    }
    figure = render(panel)
    manifest = save_publication_figure(
        figure,
        output,
        root=ROOT,
        figure_id=FIGURE_ID,
        profile=PROFILE,
        sources=list(FROZEN_DIGESTS),
        plot_script=Path(__file__),
        metadata=metadata,
    )
    plt.close(figure)
    if json.loads(_frozen_input(manifest).read_text(encoding="utf-8"))["status"] == "FAIL":
        raise ValueError(f"Figure preflight failed. See {manifest}")


if __name__ == "__main__":
    main()
