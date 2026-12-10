"""Show where the frozen MOSTA label projections are scored and retain all regional counts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from project_runtime import prepare_runtime, project_root

ROOT = project_root()
sys.path[:0] = [str(ROOT / "code/scripts"), str(ROOT / "code/src")]

prepare_runtime(ROOT)

import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

RUNS = ROOT / "runs/research"
DIAGNOSTIC = RUNS / "mosta_path_diagnostic_002"
PROJECTION = DIAGNOSTIC / "x_annotation_projection.npz"
INDEPENDENT = DIAGNOSTIC / "independent_verification.json"
COUNTS = RUNS / "mosta_region_validation_001/region_scores.csv"
EXPECTED_FILES = {
    PROJECTION: "c6b46471d0b56f4ef2d8df6aab1c73926c33b66f63284d0feab8a9398318ea79",
    INDEPENDENT: "641cb013e62b3cc773bc1d5d5f355d5645aab87255dc3d85de5da2b7b786562c",
    COUNTS: "57aabcdaa41510f42939f3c8226e68e500d230f4ba86ef5e9176b7fcbaa74375",
}
METHODS = ("ambient", "euclidean", "donor_majority")
PALETTE = {
    "Brain": "#0072B2",
    "Branchial arch": "#C65418",
    "Cavity": "#55AADB",
    "Connective tissue": "#DE9A15",
    "Heart": "#BD528F",
    "Recipient-only label": "#648873",
    "Donor-only label": "#72569A",
}
GROUPS = tuple((axis, way) for axis in ("x", "y") for way in ("forward", "backward"))
REGION_LABELS = ("x, E9.5→E10.5", "x, E10.5→E9.5", "y, E9.5→E10.5", "y, E10.5→E9.5")
INK, GRAY = "#263742", "#ADB8C0"
WIDTH, HEIGHT = 178, 109
PROFILE = replace(load_profile(), double_width_mm=WIDTH, body_font_pt=6.5)
FIGURE_ID = "fig_mosta_regional_agreement"
CAPTION = ""


def panel_mark(ax: Axes, letter: str) -> None:
    """Use the manuscript panel lettering convention."""
    ax.text(
        0.0,
        1.09,
        letter,
        transform=ax.transAxes,
        fontsize=PROFILE.panel_font_pt,
        weight="bold",
        gid="panel_label",
    )


def aggregate() -> NDArray[np.int64]:
    """Recover the previously published figure values on all four common-scoring sets."""
    totals: dict[tuple[str, str, str], NDArray[np.int64]] = defaultdict(
        lambda: np.zeros(4, dtype=np.int64)
    )
    with COUNTS.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["axis"], row["direction"], row["method"])
            totals[key] += [
                int(row["recipient_n"]),
                int(row["common"]),
                int(row["common"]) if int(row["donor_n"]) else 0,
                int(row["correct"]),
            ]
    matrix = np.asarray([[totals[a, d, m] for m in METHODS] for a, d in GROUPS], dtype=np.int64)
    np.testing.assert_array_equal(matrix[:, :, :3], np.broadcast_to(matrix[:, :1, :3], (4, 3, 3)))
    np.testing.assert_array_equal(
        matrix[:, :, 3], ((9, 11, 23), (7, 9, 24), (22, 31, 36), (21, 19, 23))
    )
    np.testing.assert_array_equal(matrix[:, 0, 1:3], ((122, 83), (117, 76), (119, 84), (104, 64)))
    for axis, direction in GROUPS:
        np.testing.assert_array_equal(
            totals[axis, direction, "ambient"], totals[axis, direction, "restricted"]
        )
    return matrix


def spatial_maps(fig: Figure, score: NDArray[np.int64]) -> None:
    """Render three views of the exact x-forward common recipient mask (n=122)."""
    with np.load(PROJECTION, allow_pickle=False) as data:
        xy = data["target_xy"]
        common = data["forward_common_mask"]
        ref = data["target_reference"]
        graph = data["forward_ambient_predicted_labels"]
        euclidean = data["forward_euclidean_predicted_labels"]
        graph_restricted = data["forward_restricted_predicted_labels"]
        accepted = np.logical_and.reduce(
            [
                data[f"forward_{branch}_accepted"]
                for branch in ("ambient", "restricted", "euclidean")
            ]
        )
        np.testing.assert_array_equal(accepted, common)
        np.testing.assert_array_equal(graph[common], graph_restricted[common])
        shared = np.intersect1d(ref, data["source_reference"])
    assert set(shared) == set(tuple(PALETTE)[:5])
    assert len(xy) == int(score[0, 0, 0]) and common.sum() == int(score[0, 0, 1])
    assert np.count_nonzero(graph[common] == ref[common]) == int(score[0, 0, 3])
    assert np.count_nonzero(euclidean[common] == ref[common]) == int(score[0, 1, 3])
    mapped = np.column_stack((xy[:, 1] - xy[:, 1].min(), xy[:, 0].max() - xy[:, 0]))
    original_distances = np.sum((xy[:, None] - xy[None, :]) ** 2, axis=2)
    np.testing.assert_array_equal(
        np.sum((mapped[:, None] - mapped[None, :]) ** 2, axis=2), original_distances
    )
    for x, mark, name, values, fallback in zip(
        (0.095, 0.397, 0.699),
        "abc",
        ("Published labels", "Graph GW projection", "Euclidean GW projection"),
        (ref, graph, euclidean),
        ("Recipient-only label", "Donor-only label", "Donor-only label"),
        strict=True,
    ):
        ax = fig.add_axes((x, 0.72, 0.266, 0.236))
        ax.scatter(
            mapped[~common, 0],
            mapped[~common, 1],
            marker="o",
            s=8,
            facecolors="none",
            edgecolors=GRAY,
            lw=0.53,
        )
        colors = [PALETTE[str(v) if v in shared else fallback] for v in values[common]]
        ax.scatter(mapped[common, 0], mapped[common, 1], marker="o", s=12, c=colors, linewidths=0)
        ax.set(
            aspect="equal",
            adjustable="box",
            xlim=(-5, 203),
            ylim=(-5, 77),
            xlabel=f"Display x (stored units)\n{name}",
            ylabel="Display y",
        )
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(length=2, width=0.6, pad=2)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if mark != "a":
            ax.yaxis.label.set_visible(False)
        panel_mark(ax, mark)
    markers = [
        Line2D(
            [],
            [],
            marker="o",
            markerfacecolor=color,
            markeredgecolor=color,
            markersize=4.1,
            linestyle="",
            label=label,
        )
        for label, color in PALETTE.items()
    ]
    markers.append(
        Line2D(
            [],
            [],
            marker="o",
            markerfacecolor="none",
            markeredgecolor=GRAY,
            markersize=4.0,
            linestyle="",
            label="Outside common set",
        )
    )
    fig.legend(
        handles=markers,
        loc="center",
        bbox_to_anchor=(0.5, 0.625),
        ncol=4,
        frameon=False,
        columnspacing=1.05,
        handletextpad=0.35,
    )


def regional_summary(fig: Figure, matrix: NDArray[np.int64]) -> None:
    """Retain all four coverage and baseline comparisons in matched row order."""
    left = fig.add_axes((0.19, 0.16, 0.33, 0.338))
    right = fig.add_axes((0.625, 0.16, 0.336, 0.338))
    y = np.arange(4)
    full, common, labels_present = matrix[:, 0, :3].T
    for values, color, label in zip(
        (full, common, labels_present),
        ("#EBEEF0", "#B9CDD9", "#53768A"),
        ("All recipients", "Common covered", "Label in donor"),
        strict=True,
    ):
        left.barh(y, values, color=color, height=0.6, label=label)
    for row, intersection, possible in zip(y, common, labels_present, strict=True):
        left.text(possible - 4, row, str(possible), va="center", ha="right", color="white")
        left.text(intersection + 3, row, str(intersection), va="center")
    for index, (name, color) in enumerate(
        zip(
            ("Graph GW", "Euclidean GW", "Donor majority"),
            ("#0072B2", "#D55E00", "#60676C"),
            strict=True,
        )
    ):
        offsets = y + (index - 1) * 0.211
        right.barh(offsets, matrix[:, index, 3], height=0.19, color=color, label=name)
        for row, correct in zip(offsets, matrix[:, index, 3], strict=True):
            right.text(correct + 0.5, row, str(correct), va="center")
    left.set(
        yticks=y,
        yticklabels=REGION_LABELS,
        xlabel="Recipient endpoints",
        ylabel="Window and direction",
        xlim=(0, 200),
    )
    right.set(
        yticks=[],
        xlabel="Correct labels on the common set",
        ylabel="Same window and direction",
        xlim=(0, 43),
    )
    right.yaxis.label.set_visible(False)
    for ax, letter in ((left, "d"), (right, "e")):
        ax.set_ylim(3.55, -0.55)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2, width=0.6, pad=2)
        ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
        panel_mark(ax, letter)
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(-0.04, -0.25),
            ncol=3,
            frameon=False,
            columnspacing=0.72,
            handletextpad=0.36,
        )


def main() -> None:
    """Draw the full figure and preserve the equal-coordinate and count checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    for path, expected in EXPECTED_FILES.items():
        if file_digest(path) != expected:
            raise ValueError(f"Frozen input changed: {path.name}")
    replay = json.loads(INDEPENDENT.read_text(encoding="utf-8"))
    assert (
        replay["identical_path_tables_count"] == 4 and replay["identical_graph_branch_starts"] == 6
    )
    matrix = aggregate()
    set_publication_style(PROFILE)
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="white")
    spatial_maps(fig, matrix)
    regional_summary(fig, matrix)
    manifest = save_publication_figure(
        fig,
        output,
        root=ROOT,
        figure_id=FIGURE_ID,
        profile=PROFILE,
        sources=list(EXPECTED_FILES),
        plot_script=Path(__file__),
        metadata={
            "dataset_kind": "natural MOSTA developmental pair",
            "repeat_unit": "native adjacent developmental stages (one pair)",
            "sample_size": 1,
            "metrics": ["literal label matches", "common covered endpoints"],
            "statistics": {"aggregation": matrix.tolist(), "spatial_piece_scored_n": 122},
            "data_selection": "First listed frozen comparison (x window, E9.5 to E10.5).",
            "transforms": (
                "Rigid rotation and translation in a–c with equal axes. "
                "Labels pooled only for display."
            ),
            "axes_units": "stored coordinate units in a–c and endpoint counts in d–e",
            "caption": CAPTION,
        },
    )
    plt.close(fig)
    if json.loads(manifest.read_text(encoding="utf-8"))["status"] == "FAIL":
        raise ValueError(f"Figure preflight failed. See {manifest}.")


if __name__ == "__main__":
    main()
