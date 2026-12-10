"""Frozen MERFISH evidence as anatomical maps, ordered error profiles and mean shifts."""

from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PathCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from numpy.typing import NDArray

import render_merfish_compact_evidence as prior
from figure_execution import run_required_check

frozen = prior.frozen
ROOT = frozen.ROOT
WIDTH, HEIGHT = 178.0, 134.0
INK, MUTED = "#111827", "#475569"
BLUE, TEAL, CORAL = "#0077B6", "#4E9A8E", "#D95F43"
ALPHA = 0.76
SATURATION_GAIN, VALUE_GAIN = 1.55, 0.94
SOURCE = mpl.colors.LinearSegmentedColormap.from_list(
    "isolated_source_coordinate", [BLUE, "#F8FAFC", "#DC2626"], N=257
)
ORDER = [0, 3, 5, 4, 2, 1]
METHOD_LABELS = [
    "Feasible initial",
    "Expression OT",
    "FGW .50 / P2-c",
    "PASTE2 native",
    "FGW 0.75",
    "FGW 0.25",
    "GW",
]


def _text(fig: Figure, x: float, y: float, value: str, **kwargs: Any) -> Any:
    return fig.text(
        x / WIDTH,
        y / HEIGHT,
        value,
        fontsize=kwargs.pop("fontsize", 6.5),
        color=kwargs.pop("color", INK),
        va=kwargs.pop("va", "center"),
        **kwargs,
    )


def _axis(fig: Figure, x: float, y: float, w: float, h: float, label: str) -> Axes:
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT), label=label)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(width=0.6, length=2, pad=2, labelsize=6.5, colors=INK)
    ax.set_facecolor("white")
    return ax


def _deepen(colors: NDArray[Any]) -> NDArray[Any]:
    """Uniform categorical display transform; preserve hue, label identity and alpha mask."""
    out = np.array(colors, dtype=float, copy=True)
    hsv = mpl.colors.rgb_to_hsv(out[..., :3])
    hsv[..., 1] = np.minimum(hsv[..., 1] * SATURATION_GAIN, 0.95)
    hsv[..., 2] *= VALUE_GAIN
    out[..., :3] = mpl.colors.hsv_to_rgb(hsv)
    return out


def _spatial(
    arrays: dict[str, NDArray[Any]], stats: dict[str, Any]
) -> tuple[Figure, list[Axes], dict[str, NDArray[Any]]]:
    old_height = prior.HEIGHT
    try:
        prior.HEIGHT = HEIGHT
        fig, maps, _ = prior._spatial_plate(arrays, stats)
    finally:
        prior.HEIGHT = old_height
    for text in fig.texts:
        x, y = text.get_position()
        text.set_position((x, y + 6 / HEIGHT))
    for artist in fig.artists:
        if isinstance(artist, Line2D):
            artist.set_ydata(np.asarray(artist.get_ydata()) + 6 / HEIGHT)
    for ax in fig.axes:
        r = ax.get_position()
        ax.set_position((r.x0, r.y0 + 6 / HEIGHT, r.width, r.height))
    display = {
        "rgba": _deepen(arrays["approved_rgba"]),
        "cells": _deepen(arrays["approved_colors"]),
    }
    for ax in maps:
        ax.images[0].set_data(display["rgba"])
        ax.images[0].set_alpha(ALPHA)
        roles = {c.get_gid(): c for c in ax.collections}
        roles["observed_cells"].set_facecolor(display["cells"].tolist())
        roles["observed_cells"].set_alpha(ALPHA)
        roles["source_barycenters"].set_cmap(SOURCE)
        roles["source_barycenters"].set_edgecolor("white")
        roles["source_barycenters"].set_linewidth(0.45)
        roles["reference_error_vectors"].set_color(INK)
        roles["reference_error_vectors"].set_alpha(1.0)
        roles["reference_error_vectors"].set_linewidth(0.85)
        roles["query_predictions"].set_edgecolor(INK)
        roles["structural_references"].set_color(INK)
    [ax for ax in fig.axes if ax not in maps][0].images[0].set_cmap(SOURCE)
    region_order = [0, 5, 1, 2, 4, 3, 6, 7, 8, 9, 10]
    keys = [
        a
        for a in fig.artists
        if isinstance(a, Line2D) and a.get_markersize() == 2.5 and a.get_marker() == "o"
    ]
    assert len(keys) == 17
    for artist, group in zip(keys[:11], region_order):
        artist.set_color(display["cells"][np.flatnonzero(arrays["approved_groups"] == group)[0]])
    for layer, artist in enumerate(keys[11:]):
        artist.set_color(display["cells"][np.flatnonzero(arrays["approved_layers"] == layer)[0]])
    return fig, maps, display


def _data(arrays: dict[str, NDArray[Any]], stats: dict[str, Any]) -> dict[str, Any]:
    full = arrays["supplied_100_common_errors"]
    fgw = full[3]
    order = np.argsort(-fgw, kind="stable")
    geometry = full[[1, 2, 3, 4, 5]]
    low, high = geometry.min(axis=0), geometry.max(axis=0)
    reads = {(r["track"], r["method"]): r for r in stats["original_selected_readouts"]}
    m1 = np.asarray(
        [
            stats["Feasible initial"]["mean_error"],
            *[reads["supplied_100", frozen.METHODS[i]]["common_forward_mean"] for i in ORDER],
        ]
    )
    m075 = np.asarray(
        [np.nan, *[reads["supplied_075", frozen.METHODS[i]]["common_forward_mean"] for i in ORDER]]
    )
    coverage = np.asarray([-1, *arrays["supplied_075_coverage"][ORDER]])
    assert coverage.tolist() == [-1, 10, 11, 11, 11, 11, 10]
    assert np.all(np.diff(fgw[order]) <= 0)
    return {
        "order": order,
        "geometry_min": low[order],
        "geometry_max": high[order],
        "geometry_profiles": geometry[:, order],
        "fgw": fgw[order],
        "expression": full[0, order],
        "initial": arrays["map_0_errors"][order],
        "common": arrays["supplied_075_indices"],
        "mean_m1": m1,
        "mean_m075": m075,
        "coverage": coverage,
    }


def _profile(fig: Figure, data: dict[str, Any]) -> Axes:
    _text(fig, 2, 66, "d", fontsize=9, weight="bold", gid="panel_label")
    _text(fig, 9, 66, "Per-landmark error profile", fontsize=7.5, weight="bold")
    _text(fig, 11, 62.4, "Mass 1 · n = 13 · ordered by FGW 0.50")
    ax = _axis(fig, 11, 12, 94, 45, "d")
    x = np.arange(13)
    ax.fill_between(
        x,
        data["geometry_min"],
        data["geometry_max"],
        facecolor="#FDE2DC",
        alpha=0.65,
        lw=0,
        zorder=1,
        gid="geometry_envelope",
    )
    for key, color, marker, size in [
        ("fgw", CORAL, "o", 3.2),
        ("expression", BLUE, "^", 3.6),
        ("initial", TEAL, "D", 3.0),
    ]:
        ax.plot(
            x,
            data[key],
            color=color,
            marker=marker,
            ms=size,
            lw=0.9,
            mec="white",
            mew=0.3,
            zorder=3,
            gid="profile_" + key,
        )
    labels = [f"L{i + 1}" + ("*" if i in data["common"] else "") for i in data["order"]]
    ax.set(
        xlim=(-0.4, 12.4),
        ylim=(0, 0.55),
        xticks=x,
        xticklabels=labels,
        yticks=[0, 0.1, 0.2, 0.3, 0.4, 0.5],
        ylabel="Landmark error (frame diagonal)",
    )
    ax.yaxis.label.set_fontsize(6.5)
    ax.yaxis.labelpad = 2
    ax.tick_params(axis="x", length=2)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E2E8F0", lw=0.45, ls=(0, (2, 3)))
    ax.legend(
        handles=[
            Patch(fc="#FDE2DC", alpha=0.65, ec="none", label="5 geometry configs: min–max"),
            Line2D([], [], color=CORAL, marker="o", ms=3.0, lw=0.9, label="FGW 0.50"),
            Line2D([], [], color=BLUE, marker="^", ms=3.2, lw=0.9, label="Expression OT"),
            Line2D([], [], color=TEAL, marker="D", ms=2.8, lw=0.9, label="Feasible initial"),
        ],
        loc="upper right",
        frameon=False,
        fontsize=6.5,
        handlelength=1.4,
        handletextpad=0.5,
        labelspacing=0.5,
        borderaxespad=0.5,
    )
    _text(fig, 11, 5.8, "Landmarks ordered by FGW 0.50 error")
    _text(fig, 11, 2.3, "* In Mass 0.75 common forward set (9)", color=MUTED)
    return ax


def _mean_shift(fig: Figure, data: dict[str, Any]) -> Axes:
    _text(fig, 110, 66, "e", fontsize=9, weight="bold", gid="panel_label")
    _text(fig, 116, 66, "Mean error shift & coverage", fontsize=7.5, weight="bold")
    _text(fig, 112, 62.4, "Mass 1 → 0.75 · separate common sets")
    for x, label, color in [(117, "M1 (13)", TEAL), (142, "M0.75 (9)", CORAL)]:
        fig.add_artist(
            Line2D(
                [x / WIDTH],
                [59.3 / HEIGHT],
                transform=fig.transFigure,
                marker="o",
                markersize=3.0,
                color=color,
                linestyle="none",
            )
        )
        _text(fig, x + 2.2, 59.3, label)
    _text(fig, 176.5, 59.3, "Cov.", ha="right", weight="bold")
    ax = _axis(fig, 134, 35, 31, 22, "e_mean")
    rows = np.arange(7)
    for row in range(1, 7):
        ax.plot(
            [data["mean_m1"][row], data["mean_m075"][row]],
            [row, row],
            c="#94A3B8",
            lw=0.65,
            zorder=1,
            gid=f"mean_link_{row}",
        )
    ax.scatter(data["mean_m1"], rows, c=TEAL, s=15, lw=0.3, ec="white", zorder=2, gid="mean_m1")
    ax.scatter(
        data["mean_m075"][1:],
        rows[1:],
        c=CORAL,
        s=15,
        lw=0.3,
        ec="white",
        zorder=3,
        gid="mean_m075",
    )
    for row, value in enumerate(data["coverage"]):
        y = 35 + (6.5 - row) / 7 * 22
        _text(fig, 176.5, y, "—" if value < 0 else f"{value}/13", ha="right")
    ax.set(
        xlim=(0, 0.30),
        ylim=(6.5, -0.5),
        yticks=rows,
        yticklabels=METHOD_LABELS,
        xticks=[0, 0.1, 0.2, 0.3],
        xticklabels=["0.0", "0.1", "0.2", "0.3"],
    )
    ax.tick_params(axis="y", length=0, pad=2)
    ax.spines["left"].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E2E8F0", lw=0.45, ls=(0, (2, 3)))
    return ax


def _ratio(fig: Figure, stats: dict[str, Any]) -> Axes:
    _text(fig, 112, 28.5, "Objective–error divergence", fontsize=7.2, weight="bold")
    _text(fig, 146, 24.9, "FGW 0.50 vs initial (= 1×)", ha="center")
    ax = _axis(fig, 128, 12, 47, 9, "e_ratio")
    ratios = [stats["objective_selected"] / stats["objective_initial"], stats["error_ratio"]]
    for y, value, color in zip([1, 0], ratios, [TEAL, CORAL]):
        ax.barh(y, value, height=0.48, color=color, edgecolor="none")
    ax.axvline(1, color="#64748B", lw=0.65, ls=(0, (2, 2)), zorder=3)
    ax.text(
        ratios[0] + 0.45,
        1,
        f"{ratios[0]:.2f}× ({stats['objective_change_percent']:.1f}%)",
        fontsize=6.5,
        va="center",
    )
    ax.text(
        ratios[1] - 0.15,
        0,
        f"{ratios[1]:.1f}×",
        fontsize=6.5,
        va="center",
        ha="right",
        color="white",
        weight="bold",
    )
    ax.set(
        xlim=(0, 10),
        ylim=(-0.6, 1.6),
        yticks=[1, 0],
        yticklabels=["Objective", "Error"],
        xticks=[0, 1, 5, 10],
        xticklabels=["0", "1", "5", "10×"],
    )
    ax.tick_params(axis="y", length=0)
    common = stats["common_sets"]["supplied_075"]
    assert len(common["forward_reference_indices"]) == 9
    assert len(common["bidirectional_reference_indices"]) == 5
    _text(fig, 112, 5.2, "M0.75 common intersection: 9 fwd · 5 bidir.", color=MUTED)
    return ax


def compose(
    arrays: dict[str, NDArray[Any]], stats: dict[str, Any]
) -> tuple[Figure, list[Axes], dict[str, Any]]:
    """Compose only the requested profile-based candidate; no bubble-table drawing is imported."""
    fig, maps, display = _spatial(arrays, stats)
    fig.add_artist(
        Line2D(
            [2 / WIDTH, 176 / WIDTH],
            [69.7 / HEIGHT] * 2,
            transform=fig.transFigure,
            color="#CBD5E1",
            lw=0.5,
        )
    )
    data = _data(arrays, stats)
    profile = _profile(fig, data)
    mean = _mean_shift(fig, data)
    ratio = _ratio(fig, stats)
    return fig, [*maps, profile, mean, ratio], {"display": display, "data": data}


def verify(
    fig: Figure,
    axes: list[Axes],
    arrays: dict[str, NDArray[Any]],
    stats: dict[str, Any],
    rendered: dict[str, Any],
) -> dict[str, Any]:
    for i, ax in enumerate(axes[:3]):
        roles = {a.get_gid(): a for a in ax.collections}
        np.testing.assert_array_equal(
            np.asarray(ax.images[0].get_array()), rendered["display"]["rgba"]
        )
        assert ax.images[0].get_alpha() == ALPHA and roles["observed_cells"].get_alpha() == ALPHA
        for role, key in [
            ("observed_cells", "context_display"),
            ("source_barycenters", f"map_{i}_display"),
            ("query_predictions", f"map_{i}_prediction"),
            ("structural_references", "reference_display"),
        ]:
            np.testing.assert_array_equal(np.asarray(roles[role].get_offsets()), arrays[key])
        points, vectors = roles["source_barycenters"], roles["reference_error_vectors"]
        assert isinstance(points, PathCollection) and isinstance(vectors, LineCollection)
        np.testing.assert_array_equal(np.asarray(points.get_array()), arrays["source_color"])
        np.testing.assert_array_equal(
            vectors.get_segments(),
            np.stack([arrays[f"map_{i}_prediction"], arrays["reference_display"]], axis=1),
        )
        assert points.get_zorder() < vectors.get_zorder() < roles["query_predictions"].get_zorder()
        np.testing.assert_array_equal(points.get_linewidth(), [0.45])
        np.testing.assert_array_equal(vectors.get_linewidth(), [0.85])
    data = rendered["data"]
    lines = {a.get_gid(): a for a in axes[3].lines}
    for key in ["fgw", "expression", "initial"]:
        np.testing.assert_array_equal(lines["profile_" + key].get_ydata(), data[key])
    geometry = arrays["supplied_100_common_errors"][[1, 2, 3, 4, 5]][:, data["order"]]
    np.testing.assert_array_equal(data["geometry_min"], geometry.min(axis=0))
    np.testing.assert_array_equal(data["geometry_max"], geometry.max(axis=0))
    band = [c for c in axes[3].collections if c.get_gid() == "geometry_envelope"][0]
    vertices = np.asarray(band.get_paths()[0].vertices)
    for j in range(13):
        yy = vertices[np.isclose(vertices[:, 0], j), 1]
        np.testing.assert_array_equal(
            [yy.min(), yy.max()], [data["geometry_min"][j], data["geometry_max"][j]]
        )
    mean_points = {c.get_gid(): c for c in axes[4].collections}
    np.testing.assert_array_equal(
        np.asarray(mean_points["mean_m1"].get_offsets())[:, 0], data["mean_m1"]
    )
    np.testing.assert_array_equal(
        np.asarray(mean_points["mean_m075"].get_offsets())[:, 0], data["mean_m075"][1:]
    )
    ratios = [p.get_width() for p in axes[5].patches if isinstance(p, Rectangle)]
    np.testing.assert_array_equal(
        ratios, [stats["objective_selected"] / stats["objective_initial"], stats["error_ratio"]]
    )
    np.testing.assert_array_equal(
        rendered["display"]["rgba"][..., 3], arrays["approved_rgba"][..., 3]
    )
    fig.canvas.draw()
    assert abs(axes[3].get_position().y1 - axes[4].get_position().y1) * HEIGHT < 0.01
    assert abs(axes[3].get_position().y0 - axes[5].get_position().y0) * HEIGHT < 0.01
    return {
        "status": "PASS",
        "spatial_cells_each": 84172,
        "atoms_each": 300,
        "error_vectors_each": 13,
        "profile_landmarks": 13,
        "geometry_configurations": 5,
        "ordered_landmark_ids": (data["order"] + 1).tolist(),
        "common_landmark_ids": (data["common"] + 1).tolist(),
        "mean_values": 13,
        "coverage": data["coverage"].tolist(),
        "envelope": "Observed per-landmark min/max, not a confidence interval",
        "palette": "Saturation ×1.55 capped at .95; HSV value ×.94; original hue and mask retained",
        "opacity_each_context_layer": ALPHA,
    }


def main() -> None:
    """Render an independent, source-bound review without changing prior figures."""
    run = frozen.new_artifact_directory(ROOT, "figures", "main_merfish_profile")
    (run / "qa").mkdir()
    shutil.copyfile(Path(__file__), run / Path(__file__).name)
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    arrays, stats = frozen._load_frozen(run)
    identity = {k: frozen._array_record(v) for k, v in arrays.items()}
    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6.5,
            "axes.labelsize": 6.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": INK,
            "figure.facecolor": "white",
        }
    )
    frozen._write(
        run / "design_contract.json",
        {
            "size_mm": [WIDTH, HEIGHT],
            "backend": "python",
            "archetype": "spatial + ordered profiles",
            "question": "Where do saved geometric plans incur structural-reference error?",
            "panels": {
                "a": "initial witness",
                "b": "selected FGW",
                "c": "expression control",
                "d": "ordered per-reference profiles and observed geometry range",
                "e": "means on distinct common sets, partial coverage and objective divergence",
            },
            "no_bubble_or_boxplot": True,
            "envelope": "min/max over five geometry configurations, not CI",
            "sort": "Descending saved FGW .50 full-mass error; stable ties",
            "scope": (
                "One development pair; transferred atlas is display context, "
                "not independent truth"
            ),
        },
    )
    fig, axes, rendered = compose(arrays, stats)
    check = verify(fig, axes, arrays, stats, rendered)
    frozen._write(run / "qa/artist_readback.json", check)
    data = rendered["data"]
    frozen._write(
        run / "display_data.json",
        {
            **{k: v.tolist() for k, v in data.items()},
            "mean_m075": [None if np.isnan(v) else float(v) for v in data["mean_m075"]],
        },
    )
    old_height = prior.text_qa.HEIGHT
    try:
        prior.text_qa.HEIGHT = HEIGHT
        bounds = prior.text_qa.text_bounds(fig)
    finally:
        prior.text_qa.HEIGHT = old_height
    frozen._write(run / "qa/text_bounds.json", bounds)
    frozen.require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=["a", "b", "c", "d", "e_mean", "e_ratio"],
        row_groups=[{"id": "spatial", "panels": ["a", "b", "c"]}],
        column_groups=[],
        json_out=run / "qa/panel_alignment.json",
        strict=True,
    )
    frozen._write(
        run / "source_identity.json",
        {
            "files": frozen.EXPECTED,
            "arrays": identity,
            "frozen_directory": str(frozen.FROZEN.relative_to(ROOT)),
            "script_sha256": frozen.file_digest(Path(__file__)),
            "helpers": {
                str(Path(str(m.__file__)).relative_to(ROOT)): frozen.file_digest(
                    Path(str(m.__file__))
                )
                for m in (frozen, prior, prior.text_qa)
            },
        },
    )
    fig.savefig(run / "figure_preview.png", dpi=300, facecolor="white")
    if bounds["status"] != "PASS":
        print(
            json.dumps(
                {
                    "run": str(run),
                    "status": "spacing_required",
                    "overlaps": bounds["overlaps"],
                    "outside": bounds["outside"],
                }
            )
        )
        plt.close(fig)
        return
    fig.savefig(run / "fig_04.pdf", dpi=600, facecolor="white")
    fig.savefig(run / "fig_04.svg", dpi=600, facecolor="white")
    checks = {}
    for name, args in {
        "pdf_text": ["audit_pdf_text.py", str(run / "fig_04.pdf"), "--min-pt", "6.5", "--json"],
        "collisions": [
            "audit_figure_collisions.py",
            str(run / "fig_04.pdf"),
            "--json-out",
            str(run / "qa/collisions.json"),
        ],
        "source_validation": ["validate_figure.py", str(Path(__file__)), "--json"],
    }.items():
        result = run_required_check(
            [sys.executable, str(prior.SKILL / args[0]), *args[1:]],
            log_path=run / "qa" / f"{name}.log",
            timeout=60,
        )
        checks[name] = result.returncode
    assert identity == {k: frozen._array_record(v) for k, v in arrays.items()}
    assert all(frozen.file_digest(frozen.FROZEN / p) == h for p, h in frozen.EXPECTED.items())
    frozen._write(
        run / "qa/delivery_checks.json", {"input_array_preservation": "PASS", "tools": checks}
    )
    plt.close(fig)
    print(json.dumps({"run": str(run), "status": "exported", "checks": checks}))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logging.exception("Rendering or QA failed; preserve version for diagnosis")
        raise
