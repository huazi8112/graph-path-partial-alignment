# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Combine frozen regional scores and path/coverage counts without per-point plots."""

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
import os  # noqa: E402
from collections import defaultdict  # noqa: E402
from io import BytesIO  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402
from zipfile import ZipFile  # noqa: E402

ROOT = _FROZEN.output_root
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".local/matplotlib"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

RUNS = ROOT / "runs/research"
REGIONS = RUNS / "mosta_region_validation_001"
EXPOSURE = RUNS / "xenium_serial_path_exposure_001"
SCORES = RUNS / "xenium_serial_external_validation_001"
REPLAY = ROOT / "runs/quality/mosta_source_replay_001"
ARCHIVE = REPLAY / "supplementary_data_candidate.zip"
METHODS = ("ambient", "euclidean", "donor_majority")
LABELS = ("Graph GW", "Euclidean GW", "Donor majority")
COLORS = ("#0072B2", "#D55E00", "#60676C")
DIRECTIONS = ("forward", "backward")
GROUPS = tuple((axis, way) for axis in ("x", "y") for way in DIRECTIONS)
REGION_LABELS = ("x, E9.5 to E10.5", "x, E10.5 to E9.5", "y, E9.5 to E10.5", "y, E10.5 to E9.5")


def _assert_file(path: Path, digest: str) -> Path:
    if file_digest(_frozen_input(path)) != digest:
        raise ValueError(f"Frozen source differs: {path.name}")
    return path


def _recorded_file(directory: Path, name: str) -> tuple[Path, Path]:
    manifest = directory / "sha256_manifest.json"
    if manifest.is_file():
        mapping = json.loads(_frozen_input(manifest).read_text(encoding="utf-8"))
    else:
        manifest = directory / "sha256_manifest.txt"
        mapping = {
            filename: digest
            for digest, filename in (
                line.split(maxsplit=1)
                for line in _frozen_input(manifest).read_text(encoding="utf-8").splitlines()
            )
        }
    return _assert_file(directory / name, mapping[name]), manifest


def _csv(path: Path) -> list[dict[str, str]]:
    with _frozen_input(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _panel(axis: Axes, mark: str) -> None:
    axis.text(
        -0.13, 1.02, mark, transform=axis.transAxes, weight="bold", fontsize=8, gid="panel_label"
    )


def _main_mosta(output: Path) -> None:
    source, manifest = _recorded_file(REGIONS, "region_scores.csv")
    counts: dict[tuple[str, str, str], np.ndarray] = defaultdict(lambda: np.zeros(4, dtype=int))
    for row in _csv(source):
        key = (row["axis"], row["direction"], row["method"])
        counts[key] += [
            int(row["recipient_n"]),
            int(row["common"]),
            int(row["common"]) if int(row["donor_n"]) else 0,
            int(row["correct"]),
        ]
    rows = np.array([[counts[axis, way, method] for method in METHODS] for axis, way in GROUPS])
    np.testing.assert_array_equal(
        rows[:, :, :3], np.broadcast_to(rows[:, :1, :3], rows[:, :, :3].shape)
    )
    np.testing.assert_array_equal(
        rows[:, :, 3], ((9, 11, 23), (7, 9, 24), (22, 31, 36), (21, 19, 23))
    )
    np.testing.assert_array_equal(rows[:, 0, 1:3], ((122, 83), (117, 76), (119, 84), (104, 64)))
    for axis, way in GROUPS:
        np.testing.assert_array_equal(counts[axis, way, "ambient"], counts[axis, way, "restricted"])
    fig, (left, right) = plt.subplots(1, 2, figsize=(183 / 25.4, 70 / 25.4), sharey=True)
    fig.subplots_adjust(left=0.17, right=0.978, top=0.84, bottom=0.16, wspace=0.33)
    positions = np.arange(4)
    denominator, common, eligible = rows[:, 0, :3].T
    left.barh(positions, denominator, color="#EBEEF0", height=0.6, label="All recipients")
    left.barh(positions, common, color="#B9CDD9", height=0.6, label="Common covered")
    left.barh(positions, eligible, color="#55798B", height=0.6, label="Label present in donor")
    for y, intersection, possible in zip(positions, common, eligible, strict=True):
        left.text(possible - 4, y, str(possible), va="center", ha="right", color="white")
        left.text(intersection + 3, y, str(intersection), va="center")
    for i, (label, color) in enumerate(zip(LABELS, COLORS, strict=True)):
        right.barh(positions + (i - 1) * 0.21, rows[:, i, 3], height=0.19, label=label, color=color)
        for y, correct in zip(positions + (i - 1) * 0.21, rows[:, i, 3], strict=True):
            right.text(correct + 0.6, y, str(correct), va="center")
    left.set(
        yticks=positions,
        yticklabels=REGION_LABELS,
        xlabel="Recipient endpoints",
        ylabel="Window and projection direction",
        xlim=(0, 200),
    )
    left.invert_yaxis()
    right.set(
        xlabel="Correct labels on the common set", ylabel="Corresponding comparison", xlim=(0, 43)
    )
    for mark, panel in zip("ab", (left, right), strict=True):
        _panel(panel, mark)
        panel.legend(loc="lower left", bbox_to_anchor=(0.0, 1.08), ncols=3, frameon=False)
    _export(
        fig,
        output,
        "fig_mosta_regional_agreement",
        [source, manifest],
        "one MOSTA developmental pair",
        "",
    )


def _supplement_mosta(output: Path) -> None:
    source, manifest = _recorded_file(REGIONS, "start_scores.csv")
    rows = {
        (r["axis"], r["direction"], r["method"], int(r["start"])): r
        for r in _csv(source)
        if r["scope"] == "all_starts" and r["start"] != "selected"
    }
    fig, axes = plt.subplots(2, 2, figsize=(183 / 25.4, 92 / 25.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.12, right=0.985, bottom=0.20, top=0.89, wspace=0.25, hspace=0.47)
    for i, ((axis, way), ax) in enumerate(zip(GROUPS, axes.flat, strict=True)):
        (n,) = {
            int(rows[axis, way, method, start]["covered"])
            for method in METHODS
            for start in range(3)
        }
        for method, label, color, marker in zip(
            METHODS, LABELS, COLORS, ("o", "s", "^"), strict=True
        ):
            values = [int(rows[axis, way, method, start]["correct"]) for start in range(3)]
            if method == "ambient":
                assert values == [
                    int(rows[axis, way, "restricted", start]["correct"]) for start in range(3)
                ]
            ax.plot(range(3), values, label=label, color=color, marker=marker, linewidth=1.0)
        ax.set(xticks=[0, 1, 2], ylim=(0, 45), yticks=[0, 10, 20, 30, 40], xlim=(-0.16, 2.16))
        ax.text(0.01, 1.02, f"{REGION_LABELS[i]}   (common n = {n})", transform=ax.transAxes)
        _panel(ax, "abcd"[i])
    for ax in axes.flat:
        ax.set(xlabel="Saved start index", ylabel="Correct region labels")
        ax.tick_params(labelbottom=True, labelleft=True)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.025), ncols=3, frameon=False
    )
    _export(
        fig,
        output,
        "fig_mosta_common_recipient_starts",
        [source, manifest],
        "one MOSTA developmental pair",
        "",
    )


def _xenium(output: Path) -> None:
    paths, path_manifest = _recorded_file(EXPOSURE, "geometry_results.json")
    scores, score_manifest = _recorded_file(SCORES, "independent_structural_scores.json")
    geometry = json.loads(_frozen_input(paths).read_text(encoding="utf-8"))
    landmarks = json.loads(_frozen_input(scores).read_text(encoding="utf-8"))
    receipt = REPLAY / "verification.json"
    digest = json.loads(_frozen_input(receipt).read_text(encoding="utf-8"))["candidate_sha256"]
    with ZipFile(_frozen_input(_assert_file(ARCHIVE, digest))) as bundle:
        with ZipFile(_frozen_input(BytesIO(bundle.read("natural_readout.zip")))) as exposed_archive:
            text = exposed_archive.read("xenium/exposed_summary.csv").decode()
    exposed = {(r["domain"], r["direction"]): r for r in csv.DictReader(text.splitlines())}
    fig, _, _ = xenium_from_data(geometry, landmarks, exposed)
    _export(
        fig,
        output,
        "fig_xenium_exposure_coverage_counts",
        [paths, path_manifest, scores, score_manifest, ARCHIVE, receipt],
        "one Xenium specimen with two serial sections",
        "",
    )


def xenium_from_data(
    geometry: dict[str, Any],
    landmarks: dict[str, Any],
    exposed: dict[tuple[str, str], dict[str, Any]],
) -> tuple[Figure, list[Axes], dict[str, Any]]:
    """Draw the adopted S11 count panels from explicit numerical summaries."""
    sections = ["Rep1", "Rep2"]
    panels = [geometry["sections"][k]["panel"] for k in sections]
    assert [p["pairs"] for p in panels] == [18336, 18336]
    assert landmarks["structures"] == 3 and landmarks["strict_radius_um"] == 30
    strict = [
        len(landmarks["strict_nearest_atom"][d]["common_landmark_indices"])
        for d in ("forward", "reverse")
    ]
    coarse = [
        len(landmarks["coarse_interpolation"][d]["common_landmark_ids"])
        for d in ("forward", "reverse")
    ]
    spec = [
        ("Nominal", [p["nominal_longer"] for p in panels]),
        ("30 µm inset", [p["inward_longer"] for p in panels]),
    ]
    assert (
        spec[0][1] == [1, 3] and spec[1][1] == [102, 149] and strict == [0, 0] and coarse == [3, 2]
    )
    fig, axes = plt.subplots(1, 3, figsize=(183 / 25.4, 68 / 25.4))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.82, bottom=0.19, wspace=0.47)
    labels = ("Rep1 to Rep2", "Rep2 to Rep1")
    _bars(axes[0], sections, spec, "", (0, 177), "Longer pairs (of 18,336)")
    _bars(
        axes[1],
        labels,
        [("Strict", strict), ("Coarse", coarse)],
        "/3",
        (0, 3.55),
        "Common landmark queries",
    )
    third = axes[2]
    keys = [
        ("nominal", "forward"),
        ("nominal", "reverse"),
        ("inset", "forward"),
        ("inset", "reverse"),
    ]
    subset = [exposed[key] for key in keys]
    for x, record in enumerate(subset):
        n = int(record["exposed"])
        q = int(record["strict_common"])
        assert int(record["registered"]) == 3 and q == 0 and not record["strict_mean_error_um"]
        third.bar(
            x, n, width=0.60, color="#ABB8C0", label="Bilaterally exposed" if x == 0 else None
        )
        third.plot(
            x, q, "o", color="#D55E00", clip_on=False, label="Strict common" if x == 0 else None
        )
        third.text(x, n + 0.10, f"{n}/3", ha="center")
        third.text(x, 0.16, f"{q}/{n}", ha="center")
    third.set(
        ylim=(0, 3.55),
        yticks=[0, 1, 2, 3],
        xticks=range(4),
        xticklabels=["Nominal\n1 to 2", "Nominal\n2 to 1", "Inset\n1 to 2", "Inset\n2 to 1"],
        xlabel="Boundary and direction",
        ylabel="Exposed landmark queries",
    )
    for key, ax in zip("abc", axes, strict=True):
        _panel(ax, key)
        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0.0, 1.07),
            ncols=2,
            frameon=False,
            handlelength=1.1,
            columnspacing=0.9,
        )
    return (
        fig,
        list(axes),
        {
            "nominal_longer": spec[0][1],
            "inset_longer": spec[1][1],
            "strict": strict,
            "coarse": coarse,
            "exposed_by_domain_direction": [dict(exposed[key]) for key in keys],
        },
    )


def _bars(
    ax: Axes,
    ticks: list[str] | tuple[str, ...],
    series: list[tuple[str, list[int]]],
    suffix: str,
    limits: tuple[float, float],
    ylabel: str,
) -> None:
    for i, ((label, values), color) in enumerate(zip(series, ("#74818A", "#0072B2"), strict=True)):
        positions = np.arange(len(ticks)) + (i - 0.5) * 0.34
        ax.bar(positions, values, color=color, width=0.28, label=label)
        for x, value in zip(positions, values, strict=True):
            ax.annotate(
                f"{value}{suffix}",
                (x, value),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
            )
    ax.set(
        ylim=limits,
        xticks=range(len(ticks)),
        xticklabels=ticks,
        ylabel=ylabel,
        xlabel="Query direction" if suffix else "Section",
    )
    if suffix:
        ax.set_yticks(range(4))


def _export(
    fig: Figure, output: Path, figure_id: str, sources: list[Path], unit: str, caption: str
) -> None:
    save_publication_figure(
        fig,
        output / figure_id,
        root=ROOT,
        figure_id=figure_id,
        profile=load_profile(),
        sources=sources,
        plot_script=Path(__file__),
        metadata={
            "dataset_kind": "spatial transcriptomics",
            "repeat_unit": unit,
            "sample_size": 1,
            "metrics": "aggregate counts on the published analysis domains",
            "statistics": "descriptive count comparisons",
            "data_selection": "every archived group relevant to the named readout",
            "transforms": "sum within recorded classes or count stored coverage flags",
            "axes_units": "counts; ratios with printed denominators",
            "caption": caption,
        },
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Existing version directory")
    args = parser.parse_args()
    set_publication_style(load_profile())
    _main_mosta(args.output)
    _supplement_mosta(args.output)
    _xenium(args.output)
