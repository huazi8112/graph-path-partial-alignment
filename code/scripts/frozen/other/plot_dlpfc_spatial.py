# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Plot the independently verified DLPFC natural-section contrasts in Supplementary S16."""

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
import math  # noqa: E402
from dataclasses import asdict, dataclass, replace  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = _FROZEN.output_root
from project_runtime import prepare_runtime  # noqa: E402

prepare_runtime(ROOT)

import numpy as np  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator  # noqa: E402

from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

REGIONAL = ROOT / "runs/research/dlpfc_cross_section_path_intervention_001"
MOLECULAR = ROOT / "runs/research/dlpfc_path_exposed_expression_audit_001"
REPLAY = ROOT / "runs/quality/bioinformatics_s16_replay_002"
REGIONAL_TABLE = REGIONAL / "selected_contrasts.csv"
MOLECULAR_TABLE = MOLECULAR / "paired_scores.csv"
GEOMETRY = REGIONAL / "geometry.json"
RECEIPT = REPLAY / "verification.json"
INPUTS = (REGIONAL_TABLE, MOLECULAR_TABLE, GEOMETRY, RECEIPT, REPLAY / "binding.json")

SEALED = ROOT / "runs/quality/bioinformatics_phase1_001/sealed_graphs"
BR5595_ROWS = REGIONAL / "reference/Br5595.npz"
ENDPOINT_SCORES = MOLECULAR / "selected_endpoint_errors.npz"
DECOMPOSITION = MOLECULAR / "coverage_decomposition.csv"
SPATIAL_INPUTS = {
    BR5595_ROWS: "f0c36c8924e60a24c71466983acc4e5b3e16ad79f71423a6b68f38f2f61ef087",
    ENDPOINT_SCORES: "46d29bda55f469c22f76db98a83a5bf02d1640390b4aae5c3746379efd0921c0",
    DECOMPOSITION: "a7e6b2a0bdce29c21a7d710487bf6da490eba5e3daa13ed2fbb7d36535b159fb",
    SEALED / "151669.npz": "28d309bf87ed1a56d9b103408db4bd0dd2b2087a00ead95dc4897cdd8aca3096",
    SEALED / "151670.npz": "475e593925c6946f4ff2a6f3bd4a94517290144a19d54c7f5f7c4137afd52fa9",
}
DIRECTIONS = ("source_to_target", "target_to_source")
DONORS = ("Br8100", "Br5595", "Br5292")
WIDTH_MM, HEIGHT_MM = 178, 131
PROFILE = replace(load_profile(), double_width_mm=WIDTH_MM)
FIGURE_ID = "fig_dlpfc_donor_contrasts"
PP, SS = "#006BA6", "#B64C0D"
ALL, COMMON = "#006F66", "#795192"
INK, MUTED, RULE = "#21303A", "#475762", "#CBD4DA"


@dataclass(frozen=True)
class Readout:
    """One direction within a donor pair, with fractions and scaled MAE kept in source units."""

    donor: str
    direction: str
    region_n: int
    same_layer: tuple[float, float]
    region_coverage: tuple[float, float]
    molecular_n: int
    common_n: int
    delta_mae: tuple[float, float]


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read the named sealed result table."""
    with _frozen_input(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def readouts() -> list[Readout]:
    """Validate denominators, input identity, scoring strata and the no-exposure donor."""
    for table in (*INPUTS, REGIONAL / "SHA256SUMS.txt", MOLECULAR / "SHA256SUMS.txt"):
        if not table.is_file():
            raise FileNotFoundError(table)
    for folder, items in (
        (REGIONAL, (REGIONAL_TABLE, GEOMETRY)),
        (MOLECULAR, (MOLECULAR_TABLE,)),
        (REPLAY, (RECEIPT, REPLAY / "binding.json")),
    ):
        checks: dict[str, str] = {}
        for line in (
            (_frozen_input(folder / "SHA256SUMS.txt")).read_text(encoding="utf-8").splitlines()
        ):
            expected, relative = line.split("  ", 1)
            checks[relative] = expected
        for path in items:
            if checks.get(path.name) != file_digest(_frozen_input(path)):
                raise ValueError(f"Frozen source differs: {path.name}")

    replay = json.loads(_frozen_input(RECEIPT).read_text(encoding="utf-8"))
    if replay["numeric_display"] != {"regional_table_rows": 4, "molecular_table_rows": 4}:
        raise ValueError("The replay did not verify both S16 readouts.")
    if not replay["regional"]["br5292_four_graph_arms_same_start_equal_entrywise"]:
        raise ValueError("The graph no-exposure control failed.")

    regional_rows = read_csv(REGIONAL_TABLE)
    molecular_rows = read_csv(MOLECULAR_TABLE)
    regional = {(row["donor"], row["direction"]): row for row in regional_rows}
    molecular = {(row["donor"], row["direction"], row["stratum"]): row for row in molecular_rows}
    if len(regional_rows) != len(regional) or len(molecular_rows) != len(molecular):
        raise ValueError("Unexpected duplicate donor-direction rows.")
    profiles = {
        item["case"]: item
        for item in json.loads(_frozen_input(GEOMETRY).read_text(encoding="utf-8"))
    }

    results = []
    for donor in DONORS:
        for direction in DIRECTIONS:
            label, total, common = (
                regional[donor, direction],
                molecular[donor, direction, "exposed"],
                molecular[donor, direction, "common_exposed"],
            )
            region_n, total_n, common_n = (
                int(label["eligible_exposed_count"]),
                int(total["n"]),
                int(common["n"]),
            )
            sender, receiver = (
                ("source", "target") if direction == "source_to_target" else ("target", "source")
            )
            if (
                region_n > profiles[donor][f"{sender}_exposed"]
                or total_n != profiles[donor][f"{receiver}_exposed"]
                or common_n > min(int(total["pp_covered"]), int(total["ss_covered"]))
            ):
                raise ValueError(f"Inconsistent denominators for {donor} {direction}.")
            if donor == "Br5292":
                if any((region_n, total_n, common_n)) or any(
                    row["delta_ss_minus_pp"] for row in (total, common)
                ):
                    raise ValueError("Expected an undefined exposed comparison for Br5292.")
                continue
            if not 0 < common_n <= total_n or not region_n:
                raise ValueError(f"Empty exposed readout for {donor} {direction}.")
            same = float(label["same_pp"]), float(label["same_ss"])
            coverage = float(label["coverage_pp"]), float(label["coverage_ss"])
            delta = float(total["delta_ss_minus_pp"]), float(common["delta_ss_minus_pp"])
            if not all(0 <= score <= 1 for score in (*same, *coverage)):
                raise ValueError("Regional outputs must be fractions.")
            for row in (total, common):
                delta_expected = float(row["ss_transport_mae"]) - float(row["pp_transport_mae"])
                if not math.isclose(float(row["delta_ss_minus_pp"]), delta_expected, abs_tol=1e-12):
                    raise ValueError("The scored MAE contrast differs from the plan scores.")
            results.append(
                Readout(donor, direction, region_n, same, coverage, total_n, common_n, delta)
            )

    reversals = sum(row.delta_mae[0] < 0 < row.delta_mae[1] for row in results)
    if len(results) != 4 or reversals != 2:
        raise ValueError("Unexpected donor-direction count or sign pattern.")
    return results


def pair(ax: Axes, y: float, values: tuple[float, float], colors: tuple[str, str]) -> None:
    """Show both values when they coincide by displacing the markers vertically."""
    ax.plot(values, [y + 0.10, y - 0.10], color="#8999A3", lw=0.82, zorder=2)
    for value, offset, color, marker in zip(values, (0.10, -0.10), colors, ("o", "D"), strict=True):
        ax.plot(
            value,
            y + offset,
            marker=marker,
            markersize=4.3,
            markerfacecolor=color if marker == "o" else "white",
            markeredgecolor=color,
            markeredgewidth=1.05,
            linestyle="none",
            zorder=3,
        )


def style_axis(
    ax: Axes, xlim: tuple[float, float], ticks: list[int], xlabel: str, letter: str
) -> None:
    """Apply shared categorical geometry and a linear x-axis with displayed units."""
    ax.set(xlim=xlim, ylim=(-0.5, 3.75), xlabel=xlabel, ylabel="Donor and direction")
    ax.yaxis.label.set_visible(False)
    ax.set_yticks([])
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.tick_params(axis="x", length=2.3, width=0.6, pad=2)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.axhline(1.5, color=RULE, lw=0.65, zorder=0)
    ax.text(
        0,
        1.14,
        letter,
        transform=ax.transAxes,
        fontsize=PROFILE.panel_font_pt,
        fontweight="bold",
        gid="panel_label",
    )


def legend(fig: Figure, x: float, colors: tuple[str, str], labels: tuple[str, str]) -> None:
    """Key both conditions by color and marker shape."""
    markers = [
        Line2D(
            [0],
            [0],
            marker=marker,
            color=color,
            markeredgewidth=1.05,
            markerfacecolor=color if marker == "o" else "white",
            markersize=4.4,
            linestyle="none",
        )
        for color, marker in zip(colors, ("o", "D"), strict=True)
    ]
    fig.legend(
        markers,
        labels,
        loc="center left",
        bbox_to_anchor=(x, 0.10),
        ncol=2,
        frameon=False,
        handletextpad=0.45,
        columnspacing=1.25,
        borderaxespad=0.0,
        fontsize=6.45,
    )


def spatial_maps(fig: Figure, rows: list[Readout]) -> dict[str, list[int]]:
    """Link all exposed Br5595 receiving endpoints to their frozen coverage subset."""
    for path, expected in SPATIAL_INPUTS.items():
        if file_digest(_frozen_input(path)) != expected:
            raise ValueError(f"Spatial source changed: {path.name}")
    counts = {
        (row["direction"], row["coverage_subset"]): int(row["count"])
        for row in read_csv(DECOMPOSITION)
        if row["donor"] == "Br5595"
    }
    styles = (
        ("covered_by_both", "Both plans", ALL, "o", 9),
        ("covered_only_by_pp", "P/P only", PP, "s", 12),
        ("covered_only_by_ss", "S/S only", SS, "^", 15),
        ("uncovered_by_both", "Neither", "#59626B", "D", 11),
    )
    saved_counts: dict[str, list[int]] = {}
    with (
        np.load(_frozen_input(BR5595_ROWS), allow_pickle=False) as bind,
        np.load(_frozen_input(ENDPOINT_SCORES), allow_pickle=False) as saved,
    ):
        for x, mark, side, section, direction in (
            (0.16, "a", "target", "151670", "source_to_target"),
            (0.55, "b", "source", "151669", "target_to_source"),
        ):
            (row,) = [row for row in rows if row.donor == "Br5595" and row.direction == direction]
            prefix = f"Br5595_{direction}"
            exposed = saved[f"{prefix}_exposed"]
            np.testing.assert_array_equal(exposed, bind[f"{side}_exposed"])
            with np.load(_frozen_input(SEALED / f"{section}.npz"), allow_pickle=False) as graph:
                xy = graph["xy"]
                fixed = xy[bind[f"{side}_rows"]]
            assert len(np.unique(bind[f"{side}_rows"])) == len(fixed) == 384
            pp, ss = saved[f"{prefix}_pp_covered"], saved[f"{prefix}_ss_covered"]
            masks = (pp & ss, pp & ~ss, ~pp & ss, ~pp & ~ss)
            ax = fig.add_axes((x, 0.59, 0.30, 0.325))
            ax.scatter(xy[:, 0], xy[:, 1], s=0.83, c="#DCE3E7", linewidths=0, rasterized=True)
            panel_counts = []
            for mask, (key, _, color, marker, size) in zip(masks, styles, strict=True):
                subset = exposed & mask
                count = int(np.count_nonzero(subset))
                assert count == counts[direction, key]
                panel_counts.append(count)
                ax.scatter(
                    fixed[subset, 0],
                    fixed[subset, 1],
                    s=size,
                    marker=marker,
                    facecolors="white" if key == "uncovered_by_both" else color,
                    edgecolors=color,
                    lw=0.51,
                    zorder=3,
                )
            assert panel_counts[0] == row.common_n and sum(panel_counts) == row.molecular_n
            saved_counts[direction] = panel_counts
            to_arrow = "S→T" if side == "target" else "T→S"
            ax.set(
                aspect="equal",
                adjustable="box",
                xlim=(-2, 65.5),
                ylim=(-2, 62),
                xticks=[0, 20, 40, 60],
                yticks=[0, 20, 40, 60],
                xlabel="Native x (array pitch)",
                ylabel="Native y (array pitch)",
            )
            ax.text(
                0.04,
                1.055,
                f"Br5595   {section} receiving ({to_arrow})",
                fontsize=6.5,
                transform=ax.transAxes,
            )
            ax.text(
                -0.115,
                1.055,
                mark,
                fontsize=PROFILE.panel_font_pt,
                weight="bold",
                transform=ax.transAxes,
                gid="panel_label",
            )
            ax.tick_params(length=2.3, width=0.6, pad=2)
            for boundary in ("top", "right"):
                ax.spines[boundary].set_visible(False)

    markers = [
        Line2D(
            [],
            [],
            marker=marker,
            linestyle="",
            markersize=4.0,
            markeredgewidth=0.65,
            markerfacecolor="white" if key == "uncovered_by_both" else color,
            markeredgecolor=color,
            label=label,
        )
        for key, label, color, marker, _ in styles
    ]
    markers.append(
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markersize=3.5,
            markerfacecolor="#DCE3E7",
            markeredgecolor="none",
            label="Native spot backdrop",
        )
    )
    fig.legend(
        handles=markers,
        loc="center",
        bbox_to_anchor=(0.5, 0.515),
        ncol=5,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    return saved_counts


def render(rows: list[Readout]) -> tuple[Figure, dict[str, list[int]]]:
    """Show regional same-layer transport, transport coverage and molecular paired MAE."""
    set_publication_style(PROFILE)
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor="white")
    saved_counts = spatial_maps(fig, rows)
    y0, height = 0.22, 0.196
    region = fig.add_axes((0.17, y0, 0.21, height))
    coverage = fig.add_axes((0.42, y0, 0.20, height))
    molecular = fig.add_axes((0.69, y0, 0.195, height))
    style_axis(region, (-5, 70), [0, 20, 40, 60], "Same-layer mass (%)", "c")
    style_axis(coverage, (65, 80), [65, 70, 75, 80], "Transport coverage (%)", "d")
    style_axis(molecular, (-5.7, 5.7), [-5, 0, 5], "MAE change × 1000 (S/S − P/P)", "e")
    region.yaxis.label.set_visible(True)
    region.yaxis.set_label_coords(-0.44, 1.14)
    region.yaxis.label.set_rotation(0)
    region.yaxis.label.set_horizontalalignment("center")
    region.yaxis.label.set_verticalalignment("baseline")
    molecular.axvline(0, color="#6D808B", ls=(0, (2, 2)), lw=0.75, zorder=1)
    overall_label = region.get_yaxis_transform()
    count_label = molecular.get_yaxis_transform()
    molecular.text(
        1.16,
        3.72,
        "Common /\nexposed",
        transform=count_label,
        ha="center",
        va="bottom",
        fontsize=6.15,
        linespacing=1.1,
        color=MUTED,
    )
    for y, row in zip((3, 2, 1, 0), rows, strict=True):
        direction = "S→T" if row.direction == "source_to_target" else "T→S"
        region.text(
            -0.12,
            y,
            f"{row.donor}  {direction}",
            transform=overall_label,
            ha="right",
            va="center",
            color=INK,
        )
        pair(region, y, (100 * row.same_layer[0], 100 * row.same_layer[1]), (PP, SS))
        pair(coverage, y, (100 * row.region_coverage[0], 100 * row.region_coverage[1]), (PP, SS))
        pair(molecular, y, (1000 * row.delta_mae[0], 1000 * row.delta_mae[1]), (ALL, COMMON))
        molecular.text(
            1.16,
            y,
            f"{row.common_n}/{row.molecular_n}",
            transform=count_label,
            ha="center",
            va="center",
            fontsize=6.45,
            color=INK,
        )
    legend(fig, 0.17, (PP, SS), ("Full domains (P/P)", "Both restricted (S/S)"))
    legend(fig, 0.61, (ALL, COMMON), ("All exposed", "Common coverage"))
    fig.text(
        0.04,
        0.033,
        "Br5292 had no exposed endpoints. The graph plans agreed at matched starts.",
        fontsize=6.5,
        color=MUTED,
        va="center",
    )
    return fig, saved_counts


CAPTION = ""


def main() -> None:
    """Export the full-resolution figure with data checks and reproducible metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    rows = readouts()
    figure, saved_counts = render(rows)
    metadata = {
        "dataset_kind": "adjacent natural DLPFC Visium sections",
        "repeat_unit": "one adjacent slice pair per donor",
        "sample_size": 3,
        "metrics": ["same-layer mass", "transport coverage", "standardized expression MAE change"],
        "statistics": {
            "directional_readouts": [asdict(row) for row in rows],
            "donors_with_exposure": 2,
            "spatial_br5595_common_full_only_restricted_only_neither": saved_counts,
            "no_exposure_control": "Br5292",
            "anatomical_landmark_error": "unmeasured",
        },
        "data_selection": "The four pre-existing exposed donor-direction rows in S16.",
        "transforms": (
            "Regional fractions ×100. Molecular paired errors ×1000 for display. "
            "Vertical offsets separate categorical marks. Native scales are equal in both maps."
        ),
        "axes_units": "percent of eligible exposed capacity and 1e-3 standardized MAE",
        "caption": CAPTION,
    }
    manifest = save_publication_figure(
        figure,
        output,
        root=ROOT,
        figure_id=FIGURE_ID,
        profile=PROFILE,
        sources=[*INPUTS, *SPATIAL_INPUTS],
        plot_script=Path(__file__),
        metadata=metadata,
    )
    plt.close(figure)
    if json.loads(_frozen_input(manifest).read_text(encoding="utf-8"))["status"] == "FAIL":
        raise ValueError(f"Figure preflight failed: {manifest}")


if __name__ == "__main__":
    main()
