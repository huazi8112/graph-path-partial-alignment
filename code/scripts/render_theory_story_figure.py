# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Compose exact theoretical evidence as a connected, schematic-led comparison."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

# The frozen renderer initializes local runtime paths before the audit imports.
# isort: off
import redesign_theory_figure as frozen

# isort: on

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (
    file_digest,
    save_publication_figure,
    set_publication_style,
)

ROOT = frozen.ROOT
WIDTH, HEIGHT = 178.0, 125.0
INK, TEAL, RUST = frozen.INK, frozen.TEAL, frozen.RUST
SAGE, PURPLE = frozen.CERTIFICATE, frozen.BOUND
AMBER, GRAY = "#D99A65", "#A7988E"
# A 9.3 pt equation keeps its 70%-scale scripts above the 6.5 pt glyph floor.
PROFILE = replace(frozen.PROFILE, double_width_mm=WIDTH, max_font_pt=9.3, preview_dpi=600)
CAPTION = ""
SUPPORT_CAPTION = ""


def _text(fig: Figure, x: float, y: float, text: str, **kwargs: Any) -> None:
    fig.text(
        x / WIDTH,
        y / HEIGHT,
        text,
        fontsize=kwargs.pop("fontsize", 6.5),
        color=kwargs.pop("color", INK),
        **kwargs,
    )


def _arrow(fig: Figure, start: tuple[float, float], end: tuple[float, float]) -> None:
    fig.add_artist(
        FancyArrowPatch(
            np.array(start) / [WIDTH, HEIGHT],
            np.array(end) / [WIDTH, HEIGHT],
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=8,
            lw=0.7,
            color=GRAY,
            zorder=4,
        )
    )


def _group(fig: Figure, x: float, y: float, w: float, h: float) -> None:
    fig.add_artist(
        FancyBboxPatch(
            (x / WIDTH, y / HEIGHT),
            w / WIDTH,
            h / HEIGHT,
            transform=fig.transFigure,
            boxstyle="round,pad=0.003,rounding_size=0.012",
            fc="none",
            ec="#8FA696",
            ls=(0, (4, 3)),
            lw=0.6,
            zorder=-1,
        )
    )


def _graph(fig: Figure, graph: dict[str, Any], y: float, name: str) -> Axes:
    ax = fig.add_axes((7 / WIDTH, y / HEIGHT, 34 / WIDTH, 22 / HEIGHT), label=name)
    ax.set(xlim=(-1.65, 1.65), ylim=(-1.5, 1.5), aspect="equal", xticks=[], yticks=[])
    ax.set_axis_off()
    positions = {
        v: np.array([np.cos(t), np.sin(t)])
        for v, t in zip(
            ["S1", "S2", "S3", "D3", "D2", "D1"], np.deg2rad([150, 90, 30, -30, -90, -150])
        )
    }
    positions["h"] = np.zeros(2)
    for u, v, _ in graph["direct_edges"]:
        points = np.array([positions[u], positions[v]])
        pair = frozenset((u, v))
        shared_pairs = (
            {frozenset(("S1", "h")), frozenset(("S2", "h"))}
            if "h" in graph["vertices"]
            else {frozenset(("S1", "S2"))}
        )
        highlight = pair in shared_pairs
        other_hub = pair == frozenset(("h", "S3"))
        private = pair == frozenset(("D1", "D2"))
        ax.plot(
            *points.T,
            color=TEAL if highlight else "#88B4AA" if other_hub else RUST if private else "#DEDCD7",
            lw=1.0 if highlight or private else 0.7 if other_hub else 0.3,
            zorder=2 if highlight or private or other_hub else 1,
        )
    weight_labels = (
        [(-0.48, 0.16, "1"), (0.15, 0.48, "1"), (0.49, 0.16, "1")]
        if "h" in graph["vertices"]
        else [(-0.48, 0.91, "3.5")]
    )
    for label_x, label_y, value in weight_labels:
        ax.text(
            label_x,
            label_y,
            value,
            color=TEAL,
            fontsize=6.5,
            ha="center",
            va="center",
            zorder=5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.2},
        )
    for v in graph["vertices"]:
        xy = positions[v]
        color = TEAL if v.startswith("S") else PURPLE if v == "h" else AMBER
        marker = "o" if v.startswith("S") else "D" if v == "h" else "s"
        ax.scatter(xy[0], xy[1], s=20, marker=marker, fc=color, ec="white", lw=0.35, zorder=3)
        label_xy = xy * 1.27 if v != "h" else xy + [0.17, -0.05]
        ax.text(label_xy[0], label_xy[1], v, fontsize=6.5, ha="center", va="center", color=INK)
    return ax


def _matching(fig: Figure, plan: np.ndarray, y: float, color: str, name: str) -> Axes:
    ax = fig.add_axes((51 / WIDTH, y / HEIGHT, 33 / WIDTH, 21 / HEIGHT), label=name)
    ax.set(xlim=(-0.65, 1.65), ylim=(-0.5, 6.8), xticks=[], yticks=[])
    ax.set_axis_off()
    for side, count in [(0, 7), (1, 6)]:
        for i in range(count):
            node = f"S{i+1}" if i < 3 else f"D{i-2}" if i < 6 else "h"
            active = bool(plan[i].sum()) if side == 0 else bool(plan[:, i].sum())
            ax.scatter(
                side,
                6 - i,
                s=13,
                marker="o" if i < 3 else "s" if i < 6 else "D",
                fc=color if active else "white",
                ec=color if active else "#B9B6AF",
                lw=0.45,
                zorder=3,
            )
            ax.text(
                side + (-0.16 if side == 0 else 0.16),
                6 - i,
                node,
                ha="right" if side == 0 else "left",
                va="center",
                fontsize=6.5,
                color=INK,
            )
    for i, j in np.argwhere(plan > 0):
        ax.plot([0, 1], [6 - i, 6 - j], color=color, lw=0.9, zorder=2)
    return ax


def compose(saved: dict[str, Any], transition: dict[str, Any], data: dict[str, Any]) -> Figure:
    """Use shared inputs and linked comparison lanes, with a separate-family extension."""
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="white")
    _text(
        fig,
        4,
        121,
        "a–b | Theorem 1 · fixed graph family · k = 3 · p = 1 · unit capacities · mass = 3",
        fontsize=7,
    )
    fig.add_artist(
        plt.Line2D(
            [4 / WIDTH, 174 / WIDTH],
            [39 / HEIGHT, 39 / HEIGHT],
            transform=fig.transFigure,
            color="#DADDD6",
            lw=0.6,
            ls=(0, (4, 3)),
        )
    )
    for y, color in [(75, "#F1F6F3"), (46, "#FCF3EE")]:
        fig.add_artist(
            Rectangle(
                (49 / WIDTH, y / HEIGHT),
                124 / WIDTH,
                25 / HEIGHT,
                transform=fig.transFigure,
                fc=color,
                ec="none",
                zorder=-2,
            )
        )
    for x, y, letter, title in [
        (5, 112, "a", "Fixed inputs"),
        (47, 112, "b", "Reference versus objective-selected match"),
        (5, 35, "c", "How a shortcut changes the optimum · separate family (Theorem 3)"),
    ]:
        _text(fig, x, y, letter, fontsize=9, weight="bold", gid="panel_label")
        _text(fig, x + 5, y, title, fontsize=7, weight="bold")
    _text(fig, 24, 106, "Source X · 7 vertices", ha="center", fontsize=7)
    _graph(fig, saved["graphs"]["source"], 82, "source_graph")
    _text(fig, 24, 80, "Target Y · 6 vertices", ha="center", fontsize=7)
    _graph(fig, saved["graphs"]["target"], 56, "target_graph")
    _text(fig, 6, 52, "S1–S2: 2 → 3.5", color=TEAL)
    _text(fig, 6, 48, "D1–D2: 3 → 901/300", color=RUST)
    _text(fig, 6, 44, "Schematic node positions")
    # A common input bus supplies both candidate correspondences.
    for xs, ys in [([38, 44], [93, 93]), ([38, 44], [67, 67]), ([44, 44], [58.5, 93])]:
        fig.add_artist(
            plt.Line2D(
                np.array(xs) / WIDTH,
                np.array(ys) / HEIGHT,
                transform=fig.transFigure,
                color=GRAY,
                lw=0.7,
            )
        )
    for branch_y in [87.5, 58.5]:
        _arrow(fig, (44, branch_y), (50, branch_y))
    for heading_x, title in [
        (67.5, "Matching X → Y"),
        (109.5, "Pairwise loss K"),
        (148, "Objective / shared mass"),
    ]:
        _text(fig, heading_x, 106, title, ha="center", fontsize=7)
    _text(fig, 148, 102, "F = mean of the nine losses", ha="center")
    cmap = LinearSegmentedColormap.from_list(
        "approved_cost", frozen.STYLE["colormaps"]["theory_loss"]
    )
    cmap.set_bad(frozen.PALE_GRAY)
    norm = LogNorm(data["delta2"], 16)
    for i, (name, color, y, objective, shared) in enumerate(
        [("R", TEAL, 77, "1.534", 3), ("Q", RUST, 48, "7.407e-6", 0)]
    ):
        _text(
            fig,
            51,
            y + 23,
            "R · Shared reference" if i == 0 else "Q · Unique private optimum",
            color=color,
            fontsize=7,
            weight="bold",
        )
        match_ax = _matching(fig, data["plans"][name], y, color, "match_" + name)
        ax = fig.add_axes((99 / WIDTH, y / HEIGHT, 21 / WIDTH, 21 / HEIGHT), label="loss_" + name)
        block = data["loss"][i * 3 : i * 3 + 3, i * 3 : i * 3 + 3]
        ax.imshow(np.ma.masked_equal(block, 0), cmap=cmap, norm=norm, interpolation="nearest")
        ax.set(xticks=[], yticks=[])
        ax.set_axis_off()
        for row in range(3):
            for col in range(3):
                value = block[row, col]
                label = "0" if value == 0 else f"{value:.2f}" if i == 0 else "δ²"
                rgb = cmap(norm(value))[:3] if value else (1, 1, 1)
                contrast = np.dot(rgb, [0.2126, 0.7152, 0.0722])
                ax.text(
                    col,
                    row,
                    label,
                    ha="center",
                    va="center",
                    fontsize=6.5,
                    color="white" if contrast < 0.48 else INK,
                )
        # Two transport edges determine one pairwise-loss entry; mark that exact entry.
        ax.add_patch(Rectangle((0.5, -0.5), 1, 1, fc="none", ec=color, lw=1.0, zorder=4))
        selected = np.flatnonzero(data["plans"][name].sum(axis=1))[:2]
        node_y = y + 21 * (6 - selected + 0.5) / 7.3
        bracket_top, bracket_bottom = float(node_y[0] + 0.6), float(node_y[1] - 0.6)
        bracket_mid = float(node_y.mean())
        fig.add_artist(
            plt.Line2D(
                np.array([81, 82, 82, 81]) / WIDTH,
                np.array([bracket_top, bracket_top, bracket_bottom, bracket_bottom]) / HEIGHT,
                transform=fig.transFigure,
                color=color,
                lw=0.65,
            )
        )
        fig.add_artist(
            plt.Line2D(
                np.array([82, 94, 94, 109.5, 109.5]) / WIDTH,
                np.array([bracket_mid, bracket_mid, y + 21.7, y + 21.7, y + 21]) / HEIGHT,
                transform=fig.transFigure,
                color=color,
                lw=0.65,
            )
        )
        _text(
            fig,
            109.5,
            y + 23,
            "(2 − 3.5)² = 2.25" if i == 0 else "(3 − 901/300)² = δ²",
            ha="center",
            color=color,
        )
        match_ax.set_gid("loss_example_" + name)
        _arrow(fig, (122, y + 10.5), (133, y + 10.5))
        _text(
            fig,
            149,
            y + 14,
            "F(" + name + ") = " + objective,
            ha="center",
            color=color,
            weight="bold",
            fontsize=7,
        )
        _text(
            fig,
            149,
            y + 7,
            f"{shared}/3 shared identities",
            ha="center",
            color=color,
            fontsize=7,
            weight="bold",
        )
    # Readouts are compared directly, not presented as two detached endpoints.
    fig.add_artist(
        plt.Line2D(
            np.array([169.5, 172, 172, 169.5]) / WIDTH,
            np.array([94, 94, 54, 54]) / HEIGHT,
            transform=fig.transFigure,
            color=GRAY,
            lw=0.7,
            gid="comparison_bracket",
        )
    )
    _arrow(fig, (169.5, 54), (169.5, 49.4))
    _text(fig, 149, 49, "Selected: Q", color=RUST, ha="center", weight="bold")
    _text(
        fig,
        149,
        73.2,
        "Lower objective; no shared identity",
        ha="center",
        fontsize=6.5,
    )
    bar_ax = fig.add_axes((99 / WIDTH, 42.6 / HEIGHT, 21 / WIDTH, 1.2 / HEIGHT))
    bar_ax.imshow(np.linspace(0, 1, 256)[None, :], cmap=cmap, aspect="auto")
    bar_ax.set_axis_off()
    _text(fig, 49, 42.6, "δ² = 1/90000 ≈ 1.11e-5")
    _text(fig, 123, 42.6, "Full 42×42 K: δ²–16 (log); gray = 0")
    # This lower construction is explicitly a different graph family.
    motif = fig.add_axes((7 / WIDTH, 9 / HEIGHT, 29 / WIDTH, 18 / HEIGHT), label="shortcut_motif")
    motif.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    motif.set_axis_off()
    pts = np.array([[0.12, 0.75], [0.88, 0.75], [0.5, 0.15]])
    motif.add_patch(
        FancyArrowPatch(
            pts[0], pts[1], connectionstyle="arc3,rad=-.4", arrowstyle="-", color=PURPLE, lw=0.9
        )
    )
    motif.plot(pts[[0, 2, 1], 0], pts[[0, 2, 1], 1], color=TEAL, lw=0.9)
    for point, label in zip(pts, ["S1", "S2", "h"]):
        motif.scatter(point[0], point[1], s=18, fc="white", ec=TEAL, zorder=3)
        offset = (-1.5, -3.5) if label == "S1" else (1.5, -3.5) if label == "S2" else (0, -4)
        motif.annotate(
            label,
            xy=point,
            xytext=offset,
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=6.5,
            color=INK,
        )
    motif.text(0.5, 1.12, "6", ha="center", fontsize=6.5, color=PURPLE)
    motif.text(0.23, 0.43, "a", fontsize=6.5, color=TEAL)
    motif.text(0.73, 0.43, "a", fontsize=6.5, color=TEAL)
    _text(fig, 21.5, 4.3, "ℓ = min(6, 2a)", ha="center", fontsize=7)
    _arrow(fig, (38, 18), (47, 18))
    phase = fig.add_axes((57 / WIDTH, 11.5 / HEIGHT, 62 / WIDTH, 17 / HEIGHT), label="phase_curve")
    z = np.array([float(Fraction(row["z"])) for row in transition["grid"]])
    phase.plot(z, z * z, c=TEAL, lw=0.8, ls="--", label="R")
    phase.axhline(1, c=RUST, lw=0.8, ls=":", label="Q")
    phase.plot(z, np.minimum(z * z, 1), c=INK, lw=1, label="Minimum")
    phase.scatter([1], [1], s=15, fc="white", ec=INK, zorder=5)
    phase.axvline(1, c=GRAY, lw=0.5, ls=":")
    phase.set(
        xlim=(0, 1.5),
        ylim=(-0.03, 2.3),
        xticks=[0, 0.5, 1, 1.5],
        yticks=[0, 1, 2],
        xlabel=r"$z=(6^p-\ell^p)/\sqrt{U_p}$",
        ylabel="F / F(Q)",
    )
    phase.tick_params(labelsize=6.5, length=2, pad=1)
    phase.xaxis.label.set_size(9.3)
    phase.yaxis.label.set_size(6.5)
    phase.xaxis.labelpad = 1
    phase.yaxis.labelpad = 2
    phase.spines[["top", "right"]].set_visible(False)
    phase.text(0.22, 1.4, "R only", color=TEAL, fontsize=6.5)
    phase.text(1.16, 0.42, "Q only", color=RUST, fontsize=6.5)
    phase.annotate(
        "{R, Q}",
        xy=(1, 1),
        xytext=(0.68, 1.8),
        fontsize=6.5,
        color=INK,
        arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.5},
    )
    phase.legend(
        loc="upper left",
        bbox_to_anchor=(0, 1.31),
        ncol=3,
        fontsize=6.5,
        frameon=False,
        handlelength=1.3,
        columnspacing=0.8,
    )
    _arrow(fig, (122, 18), (132, 18))
    _text(fig, 151, 28, "Optimal support", ha="center", fontsize=7, weight="bold")
    for y, text, color in [
        (22, "z < 1     R", TEAL),
        (16, "z = 1   {R, Q}", INK),
        (10, "z > 1     Q", RUST),
    ]:
        _text(fig, 151, y, text, ha="center", color=color, fontsize=7)
    _text(fig, 151, 4.3, "At z = 1: no interior mixture", ha="center", color=PURPLE)
    return fig


def supporting(data: dict[str, Any]) -> Figure:
    """Retain the complete matrix and certificates outside the main reading path."""
    fig = plt.figure(figsize=(178 / 25.4, 78 / 25.4), facecolor="white")
    cmap = LinearSegmentedColormap.from_list("loss", frozen.STYLE["colormaps"]["theory_loss"])
    cmap.set_bad(frozen.PALE_GRAY)
    positions = [(18, 22, 47, 47), (79, 24, 30, 30), (129, 24, 39, 30)]
    axes = [
        fig.add_axes((x / 178, y / 78, w / 178, h / 78), label=name)
        for (x, y, w, h), name in zip(positions, ["full_loss", "compatibility", "mixture"])
    ]
    artist = axes[0].imshow(
        np.ma.masked_equal(data["loss"], 0),
        cmap=cmap,
        norm=LogNorm(data["delta2"], 16),
        interpolation="nearest",
    )
    axes[0].set(
        xticks=[1, 4, 23.5],
        yticks=[1, 4, 23.5],
        xticklabels=["R", "Q", "Other36"],
        yticklabels=["R", "Q", "Other36"],
        xlabel="Candidate f",
        ylabel="Candidate e",
    )
    cax = fig.add_axes((18 / 178, 10 / 78, 47 / 178, 2 / 78))
    bar = fig.colorbar(artist, cax=cax, orientation="horizontal")
    bar.set_ticks([data["delta2"], 0.001, 0.1, 16])
    bar.set_ticklabels(["1.11e-5", "1e-3", "0.1", "16"])
    bar.ax.minorticks_off()
    bar.ax.tick_params(labelsize=6.5, pad=1, length=1)
    bar.set_label("Pairwise loss K · log scale", fontsize=6.5, labelpad=1)
    axes[1].imshow(data["adjacency"], cmap=ListedColormap(["#FAFAF7", SAGE]), vmin=0, vmax=1)
    axes[1].set(
        xticks=[1, 5.5],
        yticks=[1, 5.5],
        xticklabels=["Q(3)", "Pairs(6)"],
        yticklabels=["Q(3)", "Pairs(6)"],
        xlabel="Edge f",
        ylabel="Edge e",
    )
    alpha = np.linspace(0, 1, 301)
    bound = np.minimum.reduce([3 * alpha, 3 * (1 - alpha), np.ones(301)])
    axes[2].fill_between(alpha, 0, bound, color=frozen.BOUND_FILL)
    axes[2].plot(alpha, bound, c=PURPLE, lw=0.9)
    axes[2].set(
        xlim=(0, 1),
        ylim=(0, 1.12),
        xticks=[0, 0.5, 1],
        yticks=[0, 1],
        xlabel="Mixture fraction α",
        ylabel="Normalized excess bound",
    )
    for ax in axes:
        ax.tick_params(labelsize=6.5, length=2, pad=2)
        ax.xaxis.label.set_size(6.5)
        ax.yaxis.label.set_size(6.5)
        ax.spines[["top", "right"]].set_visible(False)
    for x, title in [
        (18, "a  Complete K · Theorem 1"),
        (79, "b  Floor compatibility"),
        (129, "c  Mixture bound"),
    ]:
        fig.text(x / 178, 73 / 78, title, fontsize=7, color=INK, weight="bold")
    fig.text(94 / 178, 61 / 78, "K = δ²; 33 other isolates", ha="center", fontsize=6.5, color=INK)
    fig.text(
        148 / 178, 61 / 78, "Separate family · Theorem 3", ha="center", fontsize=6.5, color=INK
    )
    return fig


def verify_explanatory_links(saved: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    """Verify annotated paths and selected loss entries with frozen rational values."""
    distances: dict[str, dict[tuple[str, str], Fraction]] = {}
    edges: dict[str, dict[tuple[str, str], Fraction]] = {}
    for side in ("source", "target"):
        graph = saved["graphs"][side]
        for target, key in ((distances, "ambient_distances"), (edges, "direct_edges")):
            pairs = {(u, v): Fraction(w) for u, v, w in graph[key]}
            pairs.update({(v, u): w for (u, v), w in list(pairs.items())})
            target[side] = pairs
    shortcut = edges["source"]["S1", "h"] + edges["source"]["h", "S2"]
    assert all(edges["source"]["h", vertex] == 1 for vertex in ("S1", "S2", "S3"))
    assert shortcut == distances["source"]["S1", "S2"] == 2
    assert edges["target"]["S1", "S2"] == distances["target"]["S1", "S2"] == Fraction(7, 2)
    for side, expected in (("source", Fraction(3)), ("target", Fraction(901, 300))):
        assert edges[side]["D1", "D2"] == distances[side]["D1", "D2"] == expected
    losses = {}
    for name, prefix, offset in (("R", "S", 0), ("Q", "D", 3)):
        pair = (prefix + "1", prefix + "2")
        loss = (distances["source"][pair] - distances["target"][pair]) ** 2
        assert loss == data["exact"][offset][offset + 1]
        losses[name] = str(loss)
    assert losses == {"R": "9/4", "Q": "1/90000"}
    return {"status": "PASS", "source_shortcut": str(shortcut), "example_losses": losses}


def main() -> None:
    """Export one immutable review version and its supporting evidence plate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run.resolve()
    assert run.is_relative_to(ROOT / "runs/figures") and (run / "run_metadata.json").is_file()
    (run / "qa").mkdir(exist_ok=False)
    set_publication_style(PROFILE)
    plt.rcParams.update(
        {"font.family": "Arial", "font.size": 6.5, "pdf.fonttype": 42, "svg.fonttype": "none"}
    )
    saved, transition, stats = frozen._load_records()
    data = frozen._matrix_data(saved)
    (run / "qa/explanatory_links.json").write_text(
        json.dumps(verify_explanatory_links(saved, data), indent=2), encoding="utf-8"
    )
    original = file_digest(frozen.OLD_FIGURE)
    np.savez_compressed(
        run / "displayed_arrays.npz",
        K=data["loss"],
        coupling_R=data["plans"]["R"],
        coupling_Q=data["plans"]["Q"],
        active_compatibility=data["adjacency"],
    )
    (run / "exact_readback.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    for figure_id, fig, caption in [
        ("fig_02", compose(saved, transition, data), CAPTION),
        ("fig_02_support", supporting(data), SUPPORT_CAPTION),
    ]:
        by_name = {ax.get_label(): ax for ax in fig.axes}
        if figure_id == "fig_02":
            names = ["source_graph", "target_graph", "match_R", "match_Q", "loss_R", "loss_Q"]
            require_matplotlib_panel_alignment(
                fig,
                axes=[by_name[n] for n in names],
                panel_ids=names,
                column_groups=[
                    {"id": "input_graphs", "panels": names[:2]},
                    {"id": "correspondences", "panels": names[2:4]},
                    {"id": "blocks", "panels": names[4:]},
                ],
                row_groups=[],
                strict=True,
                json_out=run / "qa/panel_alignment.json",
            )
        else:
            names = ["compatibility", "mixture"]
            require_matplotlib_panel_alignment(
                fig,
                axes=[by_name[n] for n in names],
                panel_ids=names,
                row_groups=[{"id": "certificates", "panels": names}],
                column_groups=[],
                exemptions=[
                    {
                        "panels": names,
                        "checks": ["panel-width"],
                        "reason": (
                            "Square adjacency and wide analytic curve have different data aspects; "
                            "height and baseline are shared."
                        ),
                    }
                ],
                strict=True,
                json_out=run / "qa/support_panel_alignment.json",
            )
        manifest = save_publication_figure(
            fig,
            run / figure_id,
            root=ROOT,
            figure_id=figure_id,
            profile=PROFILE,
            sources=[
                frozen.THEOREM,
                frozen.TRANSITION,
                frozen.DESIGN,
                frozen.OLD_FIGURE,
                Path(frozen.__file__),
            ],
            plot_script=Path(__file__),
            config_path=frozen.DESIGN,
            metadata={
                "caption": caption,
                "statistics": stats,
                "dataset_kind": "Exact analytic constructions",
                "repeat_unit": "Two distinct graph families",
                "sample_size": "k=3, p=1",
                "metrics": "Frozen normalized objectives and shared-label mass",
                "axes_units": "Schematic nodes; losses and analytic normalized quantities",
                "transforms": "Schematic placement only; original arrays and formulas unchanged",
                "data_selection": (
                    "Main matching and two blocks; full K/certificate/bound on supporting plate"
                ),
            },
        )
        checks = json.loads(manifest.read_text(encoding="utf-8"))["checks"]
        assert not any(row["status"] == "FAIL" for row in checks), checks
        fig.savefig(run / (figure_id + "_preview.png"), dpi=300, facecolor="white")
        plt.close(fig)
    assert file_digest(frozen.OLD_FIGURE) == original
    print(json.dumps({"run": run.relative_to(ROOT).as_posix(), "new_fits": 0}))


if __name__ == "__main__":
    main()
