# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Render MOSTA and Xenium evaluation boundaries from frozen scores and plans."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))
sys.path.insert(0, str(ROOT / "code/scripts/figure_qa"))

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

import plot_seven_figure_experiments as saved  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

WIDTH, HEIGHT = 178.0, 108.0
DESIGN = ROOT / "code/configs/manuscript_figure_design.json"
PREVIOUS = ROOT / "runs/figures/other/paper2_reference_redesign_003/fig_07"
MOSTA = ROOT / "runs/research/mosta_region_validation_001"
EXPOSURE = ROOT / "runs/quality/xenium_native_landmark_exposure_001"
COVERAGE = ROOT / "runs/research/xenium_exposed_landmark_scoring_001"
FEATURES = ROOT / "runs/quality/xenium_observed_feature_transfer_001"
MEDIAN = ROOT / "runs/research/xenium_median_error_audit_001"
CONTEXT = ROOT / "runs/figures/other/paper2_compact_alignment_001/inputs/native_context.npz"
METHODS = ("ambient", "euclidean", "donor_majority")
METHOD_NAMES = ("Graph", "Euclidean", "Majority")
METHOD_COLORS = ("#6F95B4", "#D99A65", "#92A774")
PROJECTIONS = (("x", "forward"), ("x", "backward"), ("y", "forward"), ("y", "backward"))
ROW_NAMES = ("x S→T", "x T→S", "y S→T", "y T→S")
FEATURE_NAMES = ("nucleus_area_um2", "transcripts_per_um2")
CAPTION = ""
SUPP_CAPTION = ""


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _load() -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray], list[Path]]:
    info, sources = saved.old.mosta_inputs()
    old = _json(PREVIOUS / "figure_manifest.json")
    for relative, digest in old["sources"].items():
        if relative.startswith("runs/"):
            assert file_digest(ROOT / relative) == digest, relative
    scores = np.asarray(info["scores"], dtype=int)
    np.testing.assert_array_equal(scores, old["metadata"]["statistics"]["mosta_region_scores"])
    region_rows = _csv(MOSTA / "region_scores.csv")
    macro = np.empty((4, 3))
    for i, (window, direction) in enumerate(PROJECTIONS):
        for j, method in enumerate(METHODS):
            group = [
                r
                for r in region_rows
                if (r["axis"], r["direction"], r["method"]) == (window, direction, method)
            ]
            assert group
            assert sum(int(r["common"]) for r in group) == scores[i, j, 1]
            assert sum(int(r["correct"]) for r in group) == scores[i, j, 3]
            assert sum(int(r["common"]) for r in group if int(r["donor_n"]) > 0) == scores[i, j, 2]
            recalls = [int(r["correct"]) / int(r["common"]) for r in group if int(r["common"]) > 0]
            assert len(recalls) == [11, 10, 9, 5][i]
            macro[i, j] = np.mean(recalls) * 100
    literal = scores[:, :, 3] / scores[:, :, 1] * 100
    assert (literal[:, 2] > literal[:, :2].max(axis=1)).all()
    assert (macro[2:, 1] > macro[2:, [0, 2]].max(axis=1)).all()

    exposure_rows = [
        r for r in _csv(EXPOSURE / "paired_coverage.csv") if r["domain"] == "common_box"
    ]
    assert exposure_rows == old["metadata"]["statistics"]["xenium_exposure"]
    assert [r["pair_key"] for r in exposure_rows] == ["0", "1", "2"]
    flags = np.array(
        [
            [r[field] == "True" for r in exposure_rows]
            for field in ["nominal_both_sides_exposed", "inset_both_sides_exposed"]
        ]
    )
    np.testing.assert_array_equal(flags.sum(axis=1), [1, 2])
    coverage_rows = _csv(COVERAGE / "exposed_summary.csv")
    assert coverage_rows == old["metadata"]["statistics"]["xenium_strict_scores"]
    coverage = np.array(
        [
            [int(r[k]) for k in ["registered", "exposed", "strict_common", "coarse_common"]]
            for domain in ["nominal", "inset"]
            for direction in ["forward", "reverse"]
            for r in coverage_rows
            if r["domain"] == domain and r["direction"] == direction
        ]
    )
    np.testing.assert_array_equal(
        coverage, [[3, 1, 0, 1], [3, 1, 0, 1], [3, 2, 0, 2], [3, 2, 0, 1]]
    )
    feature_csv = FEATURES / "paired_mae.csv"
    median_check = _json(MEDIAN / "summary.json")
    assert file_digest(feature_csv) == median_check["input_hashes"]["paired_mae.csv"]
    feature_rows = _csv(feature_csv)
    feature_values, feature_ids, selected_values = [], [], []
    for feature in FEATURE_NAMES:
        registered = [
            r
            for r in feature_rows
            if r["feature"] == feature
            and r["stratum"] == "exposed"
            and r["start"] in ["0", "1", "2"]
        ]
        group = [r for r in registered if int(r["common"]) > 0]
        empty = [
            [r["roi"], r["query_section"], r["start"]] for r in registered if int(r["common"]) == 0
        ]
        assert len(registered) == 24 and len(group) == 21
        assert empty == median_check["results"][feature]["same_start"]["excluded"]
        values = np.array([[float(r["donor_median_mae"]), float(r["nominal_mae"])] for r in group])
        assert (values[:, 1] > values[:, 0]).all()
        feature_values.append(values)
        feature_ids.append(
            [[int(r[k]) for k in ["roi", "query_section", "start", "common"]] for r in group]
        )
        selected = [
            r
            for r in feature_rows
            if r["feature"] == feature
            and r["stratum"] == "exposed"
            and r["start"] == "selected"
            and int(r["common"]) > 0
        ]
        selected_array = np.array(
            [[float(r["donor_median_mae"]), float(r["nominal_mae"])] for r in selected]
        )
        assert len(selected) == 7 and (selected_array[:, 1] > selected_array[:, 0]).all()
        selected_values.append(selected_array)

    with np.load(CONTEXT, allow_pickle=False) as archive:
        contexts = [
            archive[f"mosta_{side}_xy"][archive[f"mosta_{side}_window"]]
            for side in ["source", "target"]
        ]
    assert [len(c) for c in contexts] == [3047, 9387]
    arrays = {
        "mosta_counts": scores,
        "mosta_literal_percent": literal,
        "mosta_macro_recall_percent": macro,
        "xenium_bilateral_exposure": flags,
        "xenium_coverage": coverage,
        "xenium_feature_mae": np.asarray(feature_values),
        "xenium_feature_ids": np.asarray(feature_ids),
        "xenium_selected_feature_mae": np.asarray(selected_values),
        "mosta_source_context": contexts[0],
        "mosta_target_context": contexts[1],
        **{f"mosta_{k}": v for k, v in info["arrays"].items()},
        **{f"mosta_{k}_plan": v for k, v in info["plans"].items()},
    }
    stats = {
        "old_mosta_counts_exactly_preserved": scores.tolist(),
        "macro_recall_percent": macro.tolist(),
        "recipient_classes": [11, 10, 9, 5],
        "exposure_rows": exposure_rows,
        "coverage_rows": coverage_rows,
        "feature_rows_including_empty_and_selected": feature_rows,
        "matched_start_baseline_wins": [21, 21],
        "selected_start_baseline_wins": [7, 7],
        "empty_matched_conditions": empty,
        "new_fits": 0,
        "distance_changes": 0,
        "distance_comparisons": 73344,
        "spatial_destination": (
            "Supplementary candidate; all points and original transforms retained"
        ),
    }
    sources.extend(
        [
            PREVIOUS / "figure_manifest.json",
            EXPOSURE / "paired_coverage.csv",
            COVERAGE / "exposed_summary.csv",
            feature_csv,
            FEATURES / "protocol.md",
            MEDIAN / "summary.json",
            CONTEXT,
            CONTEXT.with_name("native_context_binding.json"),
            MOSTA / "protocol.md",
            Path(saved.old.__file__),
        ]
    )
    return (
        {"arrays": arrays, "info": info, "contexts": contexts},
        stats,
        arrays,
        list(dict.fromkeys(sources)),
    )


def _axis(fig: Figure, bounds: tuple[float, float, float, float], label: str) -> Axes:
    width, height = fig.get_size_inches() * 25.4
    x, y, w, h = bounds
    ax = fig.add_axes((x / width, y / height, w / width, h / height), label=label)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=6.5, width=0.45, length=1.6, pad=1.5)
    return ax


def _text(fig: Figure, x: float, y: float, text: str, **kwargs: Any) -> Any:
    width, height = fig.get_size_inches() * 25.4
    return fig.text(x / width, y / height, text, fontsize=kwargs.pop("fontsize", 6.5), **kwargs)


def _tag(fig: Figure, ax: Axes, x: float, y: float, text: str) -> None:
    width, height = fig.get_size_inches() * 25.4
    ax.text(
        x / width,
        y / height,
        text,
        transform=fig.transFigure,
        fontsize=9,
        weight="bold",
        gid="panel_label",
    )


def _main_figure(data: dict[str, Any], design: dict[str, Any]) -> Figure:
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4))
    arr = data["arrays"]
    rust, ink = design["palette"]["mismatch"], design["palette"]["ink"]
    a = _axis(fig, (24, 66, 33, 26), "a")
    _tag(fig, a, 3, 103, "a")
    _text(fig, 8, 103, "MOSTA · regional labels", weight="bold", fontsize=7.5)
    _text(fig, 3, 98, "Literal agreement (%)")
    cmap = LinearSegmentedColormap.from_list(
        "regional_agreement", design["colormaps"]["identity_mass"]
    )
    image = a.imshow(
        arr["mosta_literal_percent"],
        cmap=cmap,
        vmin=0,
        vmax=40,
        interpolation="nearest",
        aspect="auto",
    )
    a.set_axis_off()
    for j, name in enumerate(["Graph", "Euclid.", "Majority"]):
        a.text(
            j,
            -0.68,
            name,
            fontsize=6.5,
            ha="center",
            va="bottom",
            color=METHOD_COLORS[j],
            clip_on=False,
        )
    for i, name in enumerate(ROW_NAMES):
        common, eligible = arr["mosta_counts"][i, 0, 1:3]
        a.text(
            -0.62,
            i,
            f"{name}\n{eligible}/{common}",
            ha="right",
            va="center",
            fontsize=6.5,
            clip_on=False,
        )
        for j in range(3):
            value = arr["mosta_literal_percent"][i, j]
            a.text(
                j,
                i,
                f"{value:.1f}",
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if value > 20 else ink,
            )
    for x in [0.5, 1.5]:
        a.axvline(x, c="white", lw=0.6)
    for y in [0.5, 1.5, 2.5]:
        a.axhline(y, c="white", lw=0.6)
    cbax = _axis(fig, (24, 61.5, 33, 1.1), "agreement_colorbar")
    cb = fig.colorbar(image, cax=cbax, orientation="horizontal", ticks=[0, 20, 40])
    cb.outline.set_visible(False)
    cbax.set_xlabel("Agreement (%)", fontsize=6.5)
    cbax.xaxis.set_label_coords(12 / WIDTH, 61.5 / HEIGHT, transform=fig.transFigure)
    _text(fig, 3, 55.8, "Fractions: eligible / common")

    al = _axis(fig, (24, 21, 33, 26), "a_balanced")
    _text(fig, 3, 51.5, "Class-balanced recall (%)")
    for j, (name, color, marker) in enumerate(zip(METHOD_NAMES, METHOD_COLORS, ["o", "s", "D"])):
        al.scatter(
            arr["mosta_macro_recall_percent"][:, j],
            np.arange(4) + (j - 1) * 0.19,
            s=10,
            c=color,
            marker=marker,
            edgecolors="white",
            lw=0.25,
            label=name,
            zorder=3,
        )
    al.set(
        xlim=(0, 35),
        ylim=(3.5, -0.5),
        yticks=range(4),
        yticklabels=ROW_NAMES,
        xticks=[0, 10, 20, 30],
        xlabel="Recall (%)",
    )
    al.tick_params(axis="y", length=0)
    al.set_ylabel("Window · direction", rotation=0, ha="left", va="baseline", fontsize=6.5)
    al.yaxis.set_label_coords(3 / WIDTH, 47.8 / HEIGHT, transform=fig.transFigure)
    al.xaxis.grid(True, color="#E9EDF0", lw=0.35)
    al.set_axisbelow(True)
    al.legend(
        loc="upper center",
        bbox_to_anchor=(0.22, -0.33),
        ncol=3,
        frameon=False,
        fontsize=6.5,
        handletextpad=0.2,
        columnspacing=0.4,
    )
    _text(fig, 3, 3.5, "0 / 73,344 path distances changed")

    b = _axis(fig, (86, 82, 31, 11), "b")
    _tag(fig, b, 63, 103, "b")
    _text(fig, 68, 103, "Xenium · coverage", weight="bold", fontsize=7.5)
    _text(fig, 64, 98, "1. Bilateral path exposure")
    b.set(xlim=(0, 3), ylim=(0, 2))
    b.set_axis_off()
    for j in range(3):
        b.text(j + 0.5, 2.12, f"L{j}", ha="center", fontsize=6.5, clip_on=False)
    for i, name in enumerate(["Nominal", "Inset 30 µm"]):
        b.text(-0.12, 1.5 - i, name, ha="right", va="center", fontsize=6.5, clip_on=False)
        for j in range(3):
            flag = bool(arr["xenium_bilateral_exposure"][i, j])
            b.add_patch(
                Rectangle((j, 1 - i), 1, 1, fc=rust if flag else "#EEF0F1", ec="white", lw=0.6)
            )
            b.text(
                j + 0.5,
                1.5 - i,
                str(int(flag)),
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if flag else "#899399",
            )
    _text(fig, 100, 77.5, "Nominal 1/3 · Inset 2/3", ha="center")
    _text(fig, 100, 71, "3 registered structural pairs", ha="center", color="#6F7A81")
    bc = _axis(fig, (86, 35, 31, 24), "b_coverage")
    _text(fig, 64, 65, "2. Common coverage / exposed")
    bc.set(xlim=(0, 2), ylim=(0, 4))
    bc.set_axis_off()
    for j, name in enumerate(["Strict", "Coarse"]):
        bc.text(j + 0.5, 4.15, name, ha="center", fontsize=6.5, clip_on=False)
    for i, name in enumerate(["Nom. S→T", "Nom. T→S", "Inset S→T", "Inset T→S"]):
        bc.text(-0.1, 3.5 - i, name, ha="right", va="center", fontsize=6.5, clip_on=False)
        for j in range(2):
            n = arr["xenium_coverage"][i, j + 2]
            denominator = arr["xenium_coverage"][i, 1]
            bc.add_patch(
                Rectangle(
                    (j, 3 - i), 1, 1, fc="#F5E2DC" if j == 0 else "#EBF0E7", ec="white", lw=0.6
                )
            )
            bc.text(
                j + 0.5,
                3.5 - i,
                f"{n}/{denominator}",
                ha="center",
                va="center",
                fontsize=6.5,
                color=rust if j == 0 else ink,
                weight="bold" if j == 0 else "normal",
            )
    _text(fig, 91, 29, "Local radius: 30 µm", ha="center")
    _text(fig, 91, 20.5, "3. Strict error: undefined", ha="center", color=rust, weight="bold")
    _text(fig, 91, 13.8, "Coarse interpolation does not", ha="center", color="#6F7A81")
    _text(fig, 91, 10.3, "establish local coverage", ha="center", color="#6F7A81")

    for i, (y, limit, ticks, title, unit) in enumerate(
        [
            (62, 50, [0, 25, 50], "Nuclear area", "µm²"),
            (16, 0.8, [0, 0.4, 0.8], "Transcript density", "transcripts/µm²"),
        ]
    ):
        ax = _axis(fig, (140, y, 33, 33), "c" if i == 0 else "c_density")
        if i == 0:
            _tag(fig, ax, 123, 103, "c")
            _text(fig, 128, 103, "Xenium · prediction", weight="bold", fontsize=7.5)
        _text(fig, 156.5, y + 35, title, ha="center")
        values = arr["xenium_feature_mae"][i]
        ax.plot([0, limit], [0, limit], c="#98A5AE", lw=0.6, ls=(0, (3, 2)), zorder=1)
        ax.scatter(values[:, 0], values[:, 1], s=12, c=rust, ec="white", lw=0.25, zorder=3)
        ax.set(
            xlim=(0, limit),
            ylim=(0, limit),
            xticks=ticks,
            yticks=ticks,
            aspect="equal",
            xlabel=(
                f"Median baseline MAE ({unit})" if i == 0 else f"Median baseline MAE\n({unit})"
            ),
            ylabel=f"Transport MAE\n({unit})",
        )
        ax.text(
            0.95,
            0.08,
            "Transport worse: 21/21",
            transform=ax.transAxes,
            ha="right",
            color=rust,
            fontsize=6.5,
        )
    _text(fig, 151, 3.5, "21 technical comparisons per feature", ha="center")
    return fig


def _supplement_figure(data: dict[str, Any]) -> Figure:
    fig = plt.figure(figsize=(178 / 25.4, 112 / 25.4))
    info = data["info"]
    source, target = info["arrays"]["source_xy"], info["arrays"]["target_xy"]
    common = set(
        np.intersect1d(info["arrays"]["source_reference"], info["arrays"]["target_reference"])
    )
    category_colors = dict(
        zip(
            saved.old.mosta.PALETTE,
            ["#2B6A94", "#C76C4E", "#88B4CB", "#D4A24F", "#B46E95", "#92A774", "#9F8AB5"],
        )
    )

    def colors(labels: np.ndarray, is_source: bool) -> list[str]:
        fallback = "Donor-only label" if is_source else "Recipient-only label"
        return [category_colors[str(v) if str(v) in common else fallback] for v in labels]

    contexts = [saved.old.display_xy(c, ref) for c, ref in zip(data["contexts"], [source, target])]
    source_low, source_high = contexts[0].min(0) - 2, contexts[0].max(0) + 2
    center = (source_low + source_high) / 2
    width = max(source_high[0] - source_low[0], (source_high[1] - source_low[1]) * 208 / 82)
    span = np.array([width, width * 82 / 208])
    source_low, source_high = center - span / 2, center + span / 2
    for i, (x, y, letter) in enumerate([(8, 70, "a"), (98, 70, "b"), (8, 24, "c"), (98, 24, "d")]):
        ax = _axis(fig, (x, y, 76, 31), letter)
        _tag(fig, ax, x - 5, y + 35, letter)
        title = [
            f"E9.5 source · zoom ×{208 / width:.2f}",
            "E10.5 target",
            "Graph GW · 144 transported",
            "Euclidean GW · 144 transported",
        ][i]
        _text(fig, x + 38, y + 35, title, ha="center", fontsize=7.5, weight="bold")
        context = contexts[0 if i == 0 else 1]
        ax.scatter(
            context[:, 0],
            context[:, 1],
            s=0.7,
            c="#B8C3CC",
            alpha=0.35,
            lw=0,
            rasterized=True,
            zorder=0,
        )
        if i < 2:
            xy = saved.old.display_xy([source, target][i], [source, target][i])
            labels = info["arrays"][["source_reference", "target_reference"][i]]
            ax.scatter(
                xy[:, 0], xy[:, 1], s=9, c=colors(labels, i == 0), ec="white", lw=0.25, zorder=3
            )
        else:
            plan = info["plans"][["ambient", "euclidean"][i - 2]]
            mass = plan.sum(1)
            active = mass > 1e-12
            assert active.sum() == 144
            xy = saved.old.display_xy((plan[active] @ target) / mass[active, None], target)
            base = saved.old.display_xy(target, target)
            ax.scatter(
                base[:, 0],
                base[:, 1],
                s=9 / 4,
                fc="none",
                ec="#B9C2C8",
                alpha=0.35,
                lw=0.4,
                zorder=1,
            )
            ax.scatter(
                xy[:, 0],
                xy[:, 1],
                s=9,
                c=colors(info["arrays"]["source_reference"][active], True),
                ec="white",
                lw=0.25,
                zorder=3,
            )
        low, high = (source_low, source_high) if i == 0 else ([-5, -5], [203, 77])
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal")
        ax.set_axis_off()
        bar_length = 20 if i == 0 else 40
        ax.plot([0, bar_length], [-5 if i == 0 else -10] * 2, c="#3C302C", lw=0.7, clip_on=False)
        ax.text(
            bar_length + 3,
            -5 if i == 0 else -10,
            f"{bar_length} stored units",
            va="center",
            fontsize=6.5,
            clip_on=False,
        )
    legend = _axis(fig, (5, 2, 168, 12), "legend")
    legend.set(xlim=(0, 168), ylim=(0, 12))
    legend.set_axis_off()
    for i, (name, color) in enumerate(category_colors.items()):
        x, y = 3 + 42 * (i % 4), 9 - 5 * (i // 4)
        legend.scatter(x, y, s=8, c=color, ec="white", lw=0.25)
        legend.text(x + 2.5, y, name, va="center", fontsize=6.5)
    return fig


def main() -> None:
    """Export one main candidate and retain displaced spatial panels in a supplement."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(ROOT / "runs/figures") or not (run / "run_metadata.json").is_file():
        raise ValueError("Allocate a new project-runtime figure directory")
    (run / "qa").mkdir(exist_ok=False)
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    data, stats, arrays, sources = _load()
    design = _json(DESIGN)
    profile = replace(
        load_profile(),
        name="manuscript_unified",
        double_width_mm=178,
        min_font_pt=6.5,
        body_font_pt=7,
        tick_font_pt=6.5,
        panel_font_pt=9,
        max_font_pt=9,
        preview_dpi=450,
    )
    set_publication_style(profile)
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": design["palette"]["ink"],
            "axes.labelcolor": design["palette"]["ink"],
            "axes.edgecolor": design["palette"]["axis"],
            "axes.linewidth": 0.5,
            "xtick.color": design["palette"]["ink"],
            "ytick.color": design["palette"]["ink"],
        }
    )
    np.savez_compressed(run / "displayed_arrays.npz", **arrays)
    _write(run / "readback.json", stats)
    for figure_id, fig, subdir, caption in [
        ("fig_07", _main_figure(data, design), "artwork", CAPTION),
        ("fig_s_mosta_spatial", _supplement_figure(data), "supplement", SUPP_CAPTION),
    ]:
        for ax in fig.axes:
            if not ax.axison:
                ax.set(xticks=[], yticks=[])
        if figure_id == "fig_07":
            axes = [
                ax for ax in fig.axes if ax.get_label() in ["a", "a_balanced", "c", "c_density"]
            ]
            rows = []
            columns = [
                {"id": "regional_summaries", "panels": ["a", "a_balanced"]},
                {"id": "feature_units", "panels": ["c", "c_density"]},
            ]
        else:
            axes = fig.axes[:4]
            rows = [{"id": "inputs", "panels": ["a", "b"]}, {"id": "outputs", "panels": ["c", "d"]}]
            columns = [{"id": "left", "panels": ["a", "c"]}, {"id": "right", "panels": ["b", "d"]}]
        require_matplotlib_panel_alignment(
            fig,
            axes=axes,
            panel_ids=[ax.get_label() for ax in axes],
            row_groups=rows,
            column_groups=columns,
            require_panel_labels=False,
            strict=True,
            json_out=run / f"qa/{figure_id}_alignment.json",
        )
        save_publication_figure(
            fig,
            run / subdir,
            root=ROOT,
            figure_id=figure_id,
            profile=profile,
            sources=sources,
            plot_script=Path(__file__),
            config_path=DESIGN,
            metadata={
                "dataset_kind": "Frozen MOSTA and Xenium natural readouts",
                "repeat_unit": (
                    "One developmental pair and one serial specimen; technical contrasts"
                ),
                "sample_size": (
                    "All four MOSTA projections, three landmarks and "
                    "21 matched conditions per feature"
                ),
                "metrics": (
                    "Regional agreement, class-balanced recall, exposed coverage, feature MAE"
                ),
                "statistics": stats,
                "data_selection": "Frozen scores only; empty conditions retained in readback",
                "transforms": (
                    "Main statistics unchanged; supplementary original "
                    "rigid display transform retained"
                ),
                "axes_units": "Percent; counts; µm²; transcripts/µm²; stored spatial units",
                "caption": caption,
            },
        )
        manifest = _json(run / subdir / "figure_manifest.json")
        if any(c["status"] == "FAIL" for c in manifest["checks"]):
            raise ValueError(f"Export QA failed for {figure_id}; preserve candidate and repair")
        for extension in ["pdf", "svg", "png"]:
            assert (run / subdir / f"{figure_id}.{extension}").is_file()
        fig.savefig(run / f"{figure_id}_preview.png", dpi=300, facecolor="white")
        plt.close(fig)
    _write(
        run / "qa/public_input_scope.json", {"status": "PASS", "manuscript_inputs_required": False}
    )
    print(
        json.dumps(
            {"run": run.relative_to(ROOT).as_posix(), "new_fits": 0, "main_size_mm": [178, 108]}
        )
    )


if __name__ == "__main__":
    main()
