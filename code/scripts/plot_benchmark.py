"""Redraw the frozen seven-method benchmark as aligned scores and paired contrasts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import replace
from decimal import ROUND_HALF_UP, Decimal
from math import fsum, isclose
from pathlib import Path

from project_runtime import prepare_runtime, project_root

ROOT = project_root()
sys.path[:0] = [str(ROOT / "code/scripts"), str(ROOT / "code/src")]

prepare_runtime(ROOT)

from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator  # noqa: E402

from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

RAW = ROOT / "runs/quality/bioinformatics_phase2_exposure_001/matched_strata_scores.csv"
MEANS = (
    ROOT / "runs/quality/bioinformatics_layout_009/figures/technical_baselines/plotted_scores.csv"
)
EXPECTED = {
    RAW: "2303414371a119bbcb3922c730fa845f43b66d0826f326dcf5051e7b00ed74b5",
    MEANS: "62b24d013a79919c5b60678eee366bba0a533f0e7837856fc114d89af062b965",
}
METHODS = {
    "A": "Ambient graph GW",
    "B": "Restricted graph GW",
    "E": "Euclidean GW",
    "F": "Distance signature",
    "G": "Expression-only OT",
    "H": "Partial FGW",
    "I": "Native PASTE2",
}
GROUPS = (
    ("Fixed (32)", "phase2a_zero_exposure", 32),
    ("Exposed (20)", "phase2b_geometry_exposure", 20),
)
DECODED = {
    "B": (0, 20, 0),
    "E": (3, 13, 4),
    "H": (12, 7, 1),
    "I": (9, 8, 3),
}
INK, MUTED, GRID = "#21313E", "#526573", "#D8E2E8"
HIGHER, LOWER = "#0072B2", "#BC4B12"
WIDTH_MM, HEIGHT_MM = 178, 81
PROFILE = replace(load_profile(), double_width_mm=WIDTH_MM)
FIGURE_ID = "fig_baseline_comparison"
CAPTION = ""


def records(path: Path) -> list[dict[str, str]]:
    """Read a frozen benchmark CSV."""
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def scores() -> tuple[dict[str, list[float | None]], dict[str, tuple[int, int, int]]]:
    """Verify the means and compare each scored panel with the ambient plan."""
    for path, expected in EXPECTED.items():
        if file_digest(path) != expected:
            raise ValueError(f"Frozen score source differs: {path.name}.")
    mean_table = {
        (r["method"], r["stratum"], r["readout"]): float(r["mean_pair_f1"]) for r in records(MEANS)
    }
    raw = records(RAW)
    matrix: dict[str, list[float | None]] = {}
    for key, name in METHODS.items():
        line = []
        for group, stratum, n in GROUPS:
            for plan, field in (("Hard", "hard_worst_pair_f1"), ("Decoded", "numerical_pair_f1")):
                values = {
                    r["case"]: float(r[field])
                    for r in raw
                    if r["method"] == key and r["stratum"] == stratum and r[field]
                }
                want = mean_table.get((name, group, plan))
                if values:
                    mean = fsum(values.values()) / len(values)
                    assert (
                        len(values) == n
                        and want is not None
                        and isclose(mean, want, abs_tol=1e-12, rel_tol=0.0)
                    )
                else:
                    assert want is None
                line.append(want)
        matrix[key] = line

    decoded: dict[str, dict[str, float]] = {}
    for key in ("A", *DECODED):
        decoded[key] = {
            r["case"]: float(r["numerical_pair_f1"])
            for r in raw
            if r["method"] == key and r["stratum"] == GROUPS[1][1] and r["numerical_pair_f1"]
        }
    ambient = decoded["A"]
    counts = {}
    for key in DECODED:
        comparison = decoded[key]
        assert ambient.keys() == comparison.keys() and len(ambient) == 20
        diffs = [comparison[case] - ambient[case] for case in ambient]
        counts[key] = (
            sum(value > 0 for value in diffs),
            sum(value == 0 for value in diffs),
            sum(value < 0 for value in diffs),
        )
    assert counts == DECODED
    return matrix, counts


def readable_cell_text(rgb: tuple[float, float, float, float]) -> str:
    """Choose white or near-black by relative contrast on the computed heatmap color."""
    linear = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in rgb[:3]]
    lightness = sum(a * b for a, b in zip(linear, (0.2126, 0.7152, 0.0722), strict=True))
    return "white" if 1.05 / (lightness + 0.05) > (lightness + 0.05) / 0.05 else "#111820"


def render(
    matrix: dict[str, list[float | None]], counts: dict[str, tuple[int, int, int]]
) -> Figure:
    """Place the precise scores and paired count contrasts in a common method row order."""
    set_publication_style(PROFILE)
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor="white")
    left = fig.add_axes((0.23, 0.25, 0.34, 0.64))
    right = fig.add_axes((0.638, 0.25, 0.315, 0.64), sharey=left)
    coordinates = (0.0, 1.0, 2.17, 3.17)
    left.set(xlim=(-0.51, 3.68), ylim=(6.52, -0.52), xlabel="Mean point-pair F1", ylabel="Method")
    left.yaxis.label.set_visible(False)
    left.set_xticks(coordinates, ("Exact\nhard", "Solver-\ndecoded") * 2)
    left.set_yticks(range(len(METHODS)), METHODS.values())
    left.tick_params(length=0, pad=3)
    left.xaxis.set_label_coords(0.5, -0.245)
    left.spines[:].set_visible(False)
    palette = plt.get_cmap("Blues")
    for y, key in enumerate(METHODS):
        for x, value in zip(coordinates, matrix[key], strict=True):
            background = "#F2F4F6" if value is None else palette(0.20 + 0.74 * value)
            left.add_patch(
                Rectangle(
                    (x - 0.474, y - 0.422), 0.948, 0.844, facecolor=background, edgecolor="none"
                )
            )
            label = (
                "—"
                if value is None
                else str(Decimal(str(value)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
            )
            left.text(
                x,
                y,
                label,
                ha="center",
                va="center",
                fontsize=6.8,
                color=(
                    readable_cell_text(palette(0.20 + 0.74 * value)) if value is not None else INK
                ),
            )
    for x, label in ((0.5, "Fixed panels (32)"), (2.67, "Path-exposed panels (20)")):
        left.text(
            x, -0.155, label, transform=left.get_xaxis_transform(), ha="center", weight="bold"
        )
    left.text(
        -0.36,
        1.10,
        "a",
        transform=left.transAxes,
        fontsize=8,
        weight="bold",
        gid="panel_label",
        color=INK,
    )

    right.set(xlim=(-5.5, 16.2), xlabel="Paired exposed panels", ylabel="Method")
    right.yaxis.label.set_visible(False)
    right.tick_params(axis="y", length=0, labelleft=False)
    right.tick_params(axis="x", length=2, pad=2)
    right.xaxis.set_major_locator(FixedLocator([-5, 0, 5, 10]))
    right.set_xticklabels(["5", "0", "5", "10"])
    right.xaxis.set_label_coords(0.425, -0.245)
    right.spines[["top", "left", "right"]].set_visible(False)
    right.spines["bottom"].set_bounds(-5, 12)
    right.axvline(0, lw=0.66, color="#7A8A96", zorder=1)
    right.axvline(13.0, lw=0.62, color=GRID)
    right.text(
        0,
        1.10,
        "b",
        transform=right.transAxes,
        fontsize=8,
        weight="bold",
        gid="panel_label",
        color=INK,
    )
    for position, name, color in (
        (-2.7, "Lower", LOWER),
        (5.4, "Higher", HIGHER),
        (14.6, "Tied", MUTED),
    ):
        right.text(
            position,
            -0.155,
            name,
            transform=right.get_xaxis_transform(),
            color=color,
            ha="center",
            weight="bold",
        )
    for y, key in enumerate(METHODS):
        if key not in counts:
            continue
        higher, tied, lower = counts[key]
        if higher:
            right.barh(y, higher, height=0.60, color=HIGHER, zorder=2)
        if lower:
            right.barh(y, -lower, height=0.60, color=LOWER, zorder=2)
        for signed, count, color in ((-lower, lower, LOWER), (higher, higher, HIGHER)):
            if count:
                offset = -0.34 if signed < 0 else 0.34
                right.text(
                    signed + offset,
                    y,
                    str(count),
                    va="center",
                    ha="right" if signed < 0 else "left",
                    fontsize=6.5,
                    color=color,
                )
        right.add_patch(Rectangle((13.53, y - 0.30), 2.14, 0.6, fc="#E9EFF2", ec="none"))
        right.text(14.6, y, str(tied), va="center", ha="center", color=INK, fontsize=6.6)
    return fig


def main() -> None:
    """Export publication vectors, readable preview and source-scored data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    matrix, counts = scores()
    fig = render(matrix, counts)
    manifest = save_publication_figure(
        fig,
        output,
        root=ROOT,
        figure_id=FIGURE_ID,
        profile=PROFILE,
        sources=list(EXPECTED),
        plot_script=Path(__file__),
        metadata={
            "dataset_kind": "same-section technical panels",
            "repeat_unit": "technical window; parent sections repeat",
            "sample_size": "32 fixed and 20 path-exposed panels",
            "metrics": ["mean point-pair F1", "paired decoded counts"],
            "statistics": {"means": matrix, "paired_higher_tied_lower": counts},
            "data_selection": "Same frozen panels, solver readouts and comparator for all tests.",
            "transforms": "Lower comparison counts are plotted to the left of zero.",
            "axes_units": "F1 and exposed technical panel counts",
            "caption": CAPTION,
        },
    )
    plt.close(fig)
    if json.loads(manifest.read_text(encoding="utf-8"))["status"] == "FAIL":
        raise ValueError(f"Figure preflight failed: {manifest}")


if __name__ == "__main__":
    main()
