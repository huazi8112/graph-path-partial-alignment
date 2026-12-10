# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Redraw the two sealed theoretical examples as a matrix-led review candidate."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from dataclasses import replace
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))
sys.path.insert(0, str(ROOT / "code/scripts/figure_qa"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

DESIGN = ROOT / "code/configs/manuscript_figure_design.json"
STYLE = json.loads(DESIGN.read_text(encoding="utf-8"))
INK = STYLE["palette"]["ink"]
TEAL = STYLE["palette"]["reference"]
RUST = STYLE["palette"]["mismatch"]
GRAY = "#A7988E"
RULE = "#DFDDD8"
CERTIFICATE = STYLE["theory_figure"]["certificate"]
BOUND = STYLE["theory_figure"]["analytic_bound"]
BOUND_FILL = STYLE["theory_figure"]["analytic_fill"]
PALE_GRAY = "#F1F1EE"
WIDTH, HEIGHT = 178.0, 156.0
THEOREM = ROOT / "runs/figures/p05/p05_theorem1_construction_002/fig_p05_theorem1_construction.json"
TRANSITION = (
    ROOT
    / "runs/quality/submission_revision_001/figures/figure_03/p05_exact_support_transition.json"
)
CANONICAL = ROOT / "runs/quality/paper2_figure_integration_003/manuscript/source"
OLD_FIGURE = CANONICAL / "figures/redesigned/fig_02.pdf"
PROFILE = replace(
    load_profile(),
    name="manuscript_unified",
    min_font_pt=6.5,
    double_width_mm=WIDTH,
    body_font_pt=7,
    tick_font_pt=6.5,
    panel_font_pt=9,
    max_font_pt=9,
    preview_dpi=600,
)
CAPTION = ""
ALT_TEXT = ""


def _text(ax: Axes, x: float, y: float, value: str, **kwargs: Any) -> None:
    kwargs.setdefault("fontsize", 6.5)
    kwargs.setdefault("color", INK)
    kwargs.setdefault("va", "center")
    ax.text(x, y, value, **kwargs)


def _panel(fig: Figure, bounds: tuple[float, float, float, float], label: str) -> Axes:
    x, y, w, h = bounds
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT), label=label)
    ax.set(xlim=(0, w), ylim=(0, h), xticks=[], yticks=[])
    ax.set_axis_off()
    item = ax.text(
        0,
        1 + 1.5 / h,
        label,
        transform=ax.transAxes,
        color=INK,
        fontsize=8.5,
        fontweight="bold",
        va="bottom",
    )
    item.set_gid("panel_label")
    return ax


def _load_records() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    expected = {
        THEOREM: "7ea66f2e2860438f469ee7795a3bfc76ad97eca9d7e841dda55532e8d6c89211",
        TRANSITION: "974aa655242721174df7a69c1d27749b043d268c84e31b1435baa46cb9205eef",
    }
    for path, digest in expected.items():
        if file_digest(path) != digest:
            raise ValueError(f"Frozen input identity changed: {path.name}")
    saved = json.loads(THEOREM.read_text(encoding="utf-8"))
    transition = json.loads(TRANSITION.read_text(encoding="utf-8"))
    distances = {}
    for side, graph in saved["graphs"].items():
        values = {(i, j): Fraction(v) for i, j, v in graph["ambient_distances"]}
        values |= {(j, i): v for (i, j), v in values.copy().items()}
        values |= {(i, i): Fraction(0) for i in graph["vertices"]}
        distances[side] = values
    candidates = list(
        product(saved["graphs"]["source"]["vertices"], saved["graphs"]["target"]["vertices"])
    )
    links: dict[tuple[str, str], set[tuple[str, str]]] = {e: set() for e in candidates}
    delta = Fraction(saved["delta"])
    for e, f in combinations(candidates, 2):
        residual = abs(distances["source"][e[0], f[0]] - distances["target"][e[1], f[1]])
        if residual < delta:
            raise ValueError("The archived loss floor no longer holds.")
        if residual == delta:
            links[e].add(f)
            links[f].add(e)
    isolates = [e for e, neighbors in links.items() if not neighbors]
    core = [e for e, neighbors in links.items() if len(neighbors) == 2]
    pairs = sorted({tuple(sorted((e, next(iter(v))))) for e, v in links.items() if len(v) == 1})
    loss_r = sum(
        (distances["source"][f"S{i}", f"S{j}"] - distances["target"][f"S{i}", f"S{j}"]) ** 2
        for i, j in ((1, 2), (1, 3), (2, 3))
    ) * Fraction(2, 9)
    if (
        len(isolates) != 33
        or len(pairs) != 3
        or set(core) != {(f"D{i}", f"D{i}") for i in (1, 2, 3)}
    ):
        raise ValueError("The exact compatibility classification differs from the adopted figure.")
    if loss_r != Fraction(4969, 3240) or Fraction(saved["private_plan_loss"]) != Fraction(
        1, 135000
    ):
        raise ValueError("The adopted exact objective values changed.")
    for row in transition["grid"]:
        z = Fraction(row["z"])
        if (
            Fraction(row["shared_loss_over_E"]) != z**2
            or Fraction(row["private_loss_over_E"]) != 1
            or Fraction(row["optimum_loss_over_E"]) != min(z**2, 1)
        ):
            raise ValueError("The analytic curve disagrees with the frozen exact grid.")
    stats = {
        "status": "PASS",
        "candidate_count": len(candidates),
        "isolate_count": len(isolates),
        "transpose_pairs": pairs,
        "unique_three_clique": core,
        "all_floor_neighbors": {str(k): sorted(v) for k, v in links.items()},
        "loss_R_exact": str(loss_r),
        "loss_Q_exact": saved["private_plan_loss"],
        "threshold_case": transition["archived_threshold_cases"][0],
        "mixture_bound": "min(3 alpha, 3(1-alpha), 1)",
        "new_experiments": False,
    }
    return saved, transition, stats


def _matrix_data(saved: dict[str, Any]) -> dict[str, Any]:
    """Re-express the sealed rational costs; do not optimize or change inputs."""
    distances = {}
    for side in ("source", "target"):
        graph = saved["graphs"][side]
        values = {(u, v): Fraction(w) for u, v, w in graph["ambient_distances"]}
        values |= {(v, u): w for (u, v), w in values.copy().items()}
        values |= {(u, u): Fraction(0) for u in graph["vertices"]}
        distances[side] = values
    r = [(f"S{i}", f"S{i}") for i in (1, 2, 3)]
    q = [(f"D{i}", f"D{i}") for i in (1, 2, 3)]
    original = list(
        product(saved["graphs"]["source"]["vertices"], saved["graphs"]["target"]["vertices"])
    )
    order = r + q + [e for e in original if e not in r + q]
    exact = [
        [(distances["source"][a, c] - distances["target"][b, d]) ** 2 for c, d in order]
        for a, b in order
    ]
    loss = np.array([[float(v) for v in row] for row in exact])
    delta2 = Fraction(saved["delta"]) ** 2
    if min(v for row in exact for v in row if v) != delta2 or np.count_nonzero(loss == 0) != 42:
        raise ValueError("The complete loss array differs from the sealed construction.")
    for indices, expected in ((range(3), Fraction(4969, 3240)), (range(3, 6), Fraction(1, 135000))):
        if sum(exact[i][j] for i in indices for j in indices) / 9 != expected:
            raise ValueError("The enlarged block mean does not equal its adopted objective.")
    plans = {}
    for name, edges in (("R", r), ("Q", q)):
        plan = np.zeros((7, 6))
        for u, v in edges:
            plan[
                saved["graphs"]["source"]["vertices"].index(u),
                saved["graphs"]["target"]["vertices"].index(v),
            ] = 1
        if plan.sum() != 3 or plan.max() != 1 or np.any(plan.sum(0) > 1) or np.any(plan.sum(1) > 1):
            raise ValueError("A displayed coupling violates the adopted mass/capacities.")
        plans[name] = plan
    pairs = [
        (("D1", "D2"), ("D2", "D1")),
        (("D1", "D3"), ("D3", "D1")),
        (("D2", "D3"), ("D3", "D2")),
    ]
    active = q + [e for pair in pairs for e in pair]
    active_indices = [order.index(e) for e in active]
    adjacency = np.array(
        [[int(exact[i][j] == delta2) for j in active_indices] for i in active_indices]
    )
    if sorted(adjacency.sum(1).tolist()) != [1] * 6 + [2] * 3:
        raise ValueError("The compressed compatibility matrix changed its exact degrees.")
    return {
        "order": order,
        "exact": exact,
        "loss": loss,
        "plans": plans,
        "adjacency": adjacency,
        "active_order": active,
        "delta2": float(delta2),
    }


def _axes(fig: Figure, bounds: tuple[float, float, float, float], label: str) -> Axes:
    x, y, w, h = bounds
    ax = fig.add_axes((x / WIDTH, y / HEIGHT, w / WIDTH, h / HEIGHT), label=label)
    ax.tick_params(labelsize=6.5, length=2, pad=2, colors=INK)
    for spine in ax.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color(INK)
    return ax


def _loss_map(fig: Figure, data: dict[str, Any], norm: LogNorm, cmap: Any) -> Axes:
    ax = _axes(fig, (15, 88, 54, 54), "full_loss")
    masked = np.ma.masked_equal(data["loss"], 0)
    artist = ax.imshow(masked, cmap=cmap, norm=norm, interpolation="nearest", origin="upper")
    ax.set(
        xticks=[1, 4, 23.5],
        yticks=[1, 4, 23.5],
        xticklabels=["R", "Q", "Other 36"],
        yticklabels=["R", "Q", "Other 36"],
    )
    ax.set_xlabel("Candidate edge f", fontsize=6.5, labelpad=3)
    ax.set_ylabel("Candidate edge e", fontsize=6.5, labelpad=3)
    for xy, color in (((-0.5, -0.5), TEAL), ((2.5, 2.5), RUST)):
        ax.add_patch(Rectangle(xy, 3, 3, fc="none", ec=color, lw=1.0))
    for edge in (2.5, 5.5):
        ax.axvline(edge, c="white", lw=0.35, alpha=0.7)
        ax.axhline(edge, c="white", lw=0.35, alpha=0.7)
    bar_ax = _axes(fig, (15, 79.0, 54, 2.4), "loss_scale")
    bar = fig.colorbar(artist, cax=bar_ax, orientation="horizontal")
    bar.set_ticks([data["delta2"], 1e-3, 0.1, 16])
    bar.set_ticklabels(["1.11e-5", "1e-3", "0.1", "16"])
    bar.ax.minorticks_off()
    bar.ax.tick_params(labelsize=6.5, length=1.5, pad=1.5)
    bar.set_label("Pairwise loss K · log scale", fontsize=6.5, labelpad=1)
    return ax


def _blocks(fig: Figure, data: dict[str, Any], norm: LogNorm, cmap: Any) -> list[Axes]:
    axes = []
    for x, offset, name, color, loss_label in (
        (96, 0, "R", TEAL, "F(R) = 1.534"),
        (137, 3, "Q", RUST, "F(Q) = 7.407e-6"),
    ):
        ax = _axes(fig, (x, 114, 26, 26), f"block_{name}")
        values = data["loss"][offset : offset + 3, offset : offset + 3]
        ax.imshow(np.ma.masked_equal(values, 0), cmap=cmap, norm=norm, interpolation="nearest")
        for i, j in product(range(3), repeat=2):
            value = values[i, j]
            label = "0" if not value else (f"{value:.2f}" if name == "R" else "1.11e-5")
            rgb = cmap(norm(value))[:3] if value else (1, 1, 1)
            luminance = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=6.5,
                color="white" if luminance < 0.48 else INK,
            )
        ax.set(
            xticks=[0, 1, 2],
            yticks=[0, 1, 2],
            xticklabels=["1", "2", "3"],
            yticklabels=["1", "2", "3"],
        )
        ax.xaxis.tick_top()
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(0.8)
        ax.set_xlabel(f"f in {name}", fontsize=6.5, labelpad=3, color=color)
        ax.set_ylabel(f"e in {name}", fontsize=6.5, labelpad=2, color=color)
        fig.text(
            (x + 13) / WIDTH,
            106 / HEIGHT,
            loss_label,
            ha="center",
            va="center",
            fontsize=7.0,
            color=color,
            fontweight="bold",
        )
        axes.append(ax)
    return axes


def _couplings(fig: Figure, data: dict[str, Any], saved: dict[str, Any]) -> list[Axes]:
    axes = []
    for x, name, color, shared in ((96, "R", TEAL, 3), (137, "Q", RUST, 0)):
        ax = _axes(fig, (x, 66, 24, 28), f"coupling_{name}")
        values = data["plans"][name]
        ax.imshow(
            values, cmap=ListedColormap(["#FAFAF7", color]), vmin=0, vmax=1, interpolation="nearest"
        )
        ax.set(
            xticks=range(6),
            yticks=range(7),
            xticklabels=saved["graphs"]["target"]["vertices"],
            yticklabels=saved["graphs"]["source"]["vertices"],
        )
        ax.tick_params(length=0, pad=1.7, labelsize=6.5)
        for i, j in product(range(7), range(6)):
            if values[i, j]:
                ax.text(j, i, "1", ha="center", va="center", fontsize=6.5, color="white")
        for v in np.arange(-0.5, 7, 1):
            ax.axhline(v, color=RULE, lw=0.25)
        for v in np.arange(-0.5, 6, 1):
            ax.axvline(v, color=RULE, lw=0.25)
        ax.axhline(2.5, c=GRAY, lw=0.55)
        ax.axvline(2.5, c=GRAY, lw=0.55)
        ax.axhline(5.5, c=GRAY, lw=0.45, ls=":")
        ax.set_xlabel("Target", fontsize=6.5, labelpad=1.5)
        ax.set_ylabel("Source", fontsize=6.5, labelpad=1.5)
        fig.text(
            (x + 12) / WIDTH,
            97 / HEIGHT,
            f"{name} coupling",
            ha="center",
            va="center",
            fontsize=6.5,
            color=color,
        )
        fig.text(
            (x + 12) / WIDTH,
            55.4 / HEIGHT,
            f"Shared mass: {shared}/3",
            ha="center",
            va="center",
            fontsize=6.5,
            color=color,
            fontweight="bold",
        )
        axes.append(ax)
    return axes


def _phase(fig: Figure, transition: dict[str, Any]) -> Axes:
    ax = _axes(fig, (15, 10, 68, 21), "phase_curve")
    z = np.array([float(Fraction(row["z"])) for row in transition["grid"]])
    ax.plot(z, z**2, c=TEAL, lw=0.8, ls="--", label="R")
    ax.axhline(1, c=RUST, lw=0.8, ls=":", label="Q")
    ax.plot(z, np.minimum(z**2, 1), c=INK, lw=1, label="Minimum")
    ax.axvline(1, c=GRAY, lw=0.5, ls=":")
    ax.scatter([1], [1], s=17, fc="white", ec=INK, zorder=5)
    ax.set(xlim=(0, 1.5), ylim=(-0.03, 2.3), xticks=[0, 0.5, 1, 1.5], yticks=[0, 1, 2])
    ax.set_xlabel("Normalized residual z", fontsize=6.5, labelpad=2)
    ax.set_ylabel("F / F(Q)", fontsize=6.5, labelpad=2)
    ax.text(0.17, 1.7, "Unique R", c=TEAL, fontsize=6.5)
    ax.text(1.07, 0.55, "Unique Q", c=RUST, fontsize=6.5)
    ax.annotate(
        "{R, Q}",
        (1, 1),
        (0.57, 1.65),
        fontsize=6.5,
        color=INK,
        arrowprops={"arrowstyle": "-", "lw": 0.45, "color": GRAY},
    )
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0.48, 1.35),
        ncol=3,
        fontsize=6.5,
        frameon=False,
        handlelength=1.3,
        columnspacing=0.8,
    )
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def _mixture(fig: Figure) -> Axes:
    ax = _axes(fig, (113, 10, 55, 21), "mixture_curve")
    alpha = np.linspace(0, 1, 301)
    bound = np.minimum.reduce([3 * alpha, 3 * (1 - alpha), np.ones(len(alpha))])
    ax.fill_between(alpha, 0, bound, color=BOUND_FILL)
    ax.plot(alpha, bound, c=BOUND, lw=0.8)
    ax.scatter([0, 1], [0, 0], s=10, fc="white", ec=INK, zorder=5)
    ax.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.12), xticks=[0, 0.5, 1], yticks=[0, 1])
    ax.set_xlabel("Mixture fraction α", fontsize=6.5, labelpad=2)
    ax.set_ylabel("Excess bound", fontsize=6.5, labelpad=2)
    ax.text(0.5, 0.42, "Interior > 0", ha="center", fontsize=6.5, color=BOUND)
    ax.text(0.5, 0.70, "At z = 1", transform=ax.transAxes, ha="center", fontsize=6.5, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def _compatibility(fig: Figure, data: dict[str, Any]) -> Axes:
    ax = _axes(fig, (15, 47, 20, 20), "floor_compatibility")
    ax.imshow(
        data["adjacency"],
        cmap=ListedColormap(["#FAFAF7", CERTIFICATE]),
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )
    ax.set(
        xticks=[1, 5.5],
        yticks=[1, 5.5],
        xticklabels=["Q (3)", "Pairs (6)"],
        yticklabels=["Q (3)", "Pairs (6)"],
    )
    ax.set_xlabel("Edge f", fontsize=6.5, labelpad=1.5)
    ax.set_ylabel("Edge e", fontsize=6.5, labelpad=1.5)
    ax.add_patch(Rectangle((-0.5, -0.5), 3, 3, fc="none", ec=RUST, lw=0.8))
    ax.axvline(2.5, c=GRAY, lw=0.4)
    ax.axhline(2.5, c=GRAY, lw=0.4)
    fig.text(
        43 / WIDTH,
        63 / HEIGHT,
        "K = δ²",
        ha="left",
        va="center",
        fontsize=6.5,
        color=INK,
    )
    return ax


def _compose(
    saved: dict[str, Any], transition: dict[str, Any], data: dict[str, Any]
) -> tuple[Figure, list[Axes]]:
    set_publication_style(PROFILE)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "text.color": INK,
            "axes.labelcolor": INK,
        }
    )
    fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor="white")
    cmap = LinearSegmentedColormap.from_list("theory_loss", STYLE["colormaps"]["theory_loss"])
    cmap.set_bad(PALE_GRAY)
    norm = LogNorm(vmin=data["delta2"], vmax=16)
    full = _loss_map(fig, data, norm, cmap)
    blocks = _blocks(fig, data, norm, cmap)
    couplings = _couplings(fig, data, saved)
    compatibility = _compatibility(fig, data)
    phase = _phase(fig, transition)
    mixture = _mixture(fig)
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)

    def label(x: float, y: float, value: str, **kwargs: Any) -> None:
        fig.text(
            x / WIDTH,
            y / HEIGHT,
            value,
            fontsize=kwargs.pop("fontsize", 6.5),
            color=kwargs.pop("color", INK),
            **kwargs,
        )

    label(8, 151, "Fixed graph family · Theorem 1", fontsize=7.5, weight="bold")
    label(91, 151, "R · Shared reference", color=TEAL)
    label(139, 151, "Q · Private optimum", color=RUST)
    for x, y, letter, title in [
        (8, 145, "a", "Complete loss array"),
        (85, 145, "b", "Within-support losses"),
        (85, 101, "c", "Complete transport support"),
        (8, 70, "d", "Exact compatibility"),
        (8, 34, "e", "Support switch"),
        (104, 34, "f", "Mixture exclusion"),
    ]:
        label(x, y, letter, fontsize=9, weight="bold", gid="panel_label")
        label(x + 7, y, title, fontsize=7, weight="bold")
    label(43, 58.5, "Unique 3-clique: Q", color=RUST)
    label(43, 54, "3 transpose pairs")
    label(43, 49.5, "+33 isolated candidates")
    label(43, 45, "42 candidates in total")
    # Zero is outside the logarithmic color scale, so mark it explicitly.
    fig.add_artist(
        Rectangle((72 / WIDTH, 82 / HEIGHT), 2 / WIDTH, 1.7 / HEIGHT, fc=PALE_GRAY, ec=RULE, lw=0.4)
    )
    label(75, 82.1, "K = 0", fontsize=6.5)
    fig.add_artist(Line2D([8 / WIDTH, 170 / WIDTH], [40.5 / HEIGHT] * 2, c=RULE, lw=0.6))
    label(8, 37.5, "Variable-shortcut family · Theorem 3", fontsize=7, color=GRAY)
    return fig, [full, *blocks, *couplings, compatibility, phase, mixture]


def main() -> None:
    """Export one new local review candidate; never replace the adopted paper figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or new_artifact_directory(ROOT, "figures", "figure_two_redesign")
    output = output.resolve()
    if not output.is_relative_to(ROOT / "runs/figures"):
        raise ValueError("Review output must remain in this project's figure versions.")
    if not (output / "run_metadata.json").is_file() or (output / "figure_02").exists():
        raise ValueError("Output needs a fresh project_runtime allocation.")
    logging.basicConfig(filename=output / "render.log", level=logging.INFO, encoding="utf-8")
    saved, transition, stats = _load_records()
    old_digest = file_digest(OLD_FIGURE)
    data = _matrix_data(saved)
    fig, axes = _compose(saved, transition, data)
    by_name = {ax.get_label(): ax for ax in fig.axes}
    comparable_names = [
        "block_R",
        "block_Q",
        "coupling_R",
        "coupling_Q",
        "phase_curve",
        "mixture_curve",
    ]
    require_matplotlib_panel_alignment(
        fig,
        axes=[by_name[n] for n in comparable_names],
        panel_ids=comparable_names,
        row_groups=[
            {"id": "loss_blocks", "panels": ["block_R", "block_Q"]},
            {"id": "complete_couplings", "panels": ["coupling_R", "coupling_Q"]},
            {"id": "analytic", "panels": ["phase_curve", "mixture_curve"]},
        ],
        column_groups=[],
        exemptions=[
            {
                "panels": ["phase_curve"],
                "checks": ["panel-width"],
                "reason": (
                    "Phase plot includes a three-curve comparison; "
                    "the mixture panel is narrower."
                ),
            }
        ],
        json_out=output / "comparable_plot_alignment.json",
        strict=True,
    )
    with (output / "pairwise_loss_exact.csv").open("w", encoding="utf-8", newline="") as stream:
        loss_writer = csv.writer(stream)
        labels = [f"{u}->{v}" for u, v in data["order"]]
        loss_writer.writerow(["candidate"] + labels)
        for label, row in zip(labels, data["exact"]):
            loss_writer.writerow([label] + [str(value) for value in row])
    np.savez_compressed(
        output / "displayed_arrays.npz",
        K=data["loss"],
        coupling_R=data["plans"]["R"],
        coupling_Q=data["plans"]["Q"],
        active_compatibility=data["adjacency"],
    )
    stats["matrix_row_column_order"] = data["order"]
    stats["active_compatibility_order"] = data["active_order"]
    stats["displayed_K_entries"] = 1764
    stats["diagonal_zeros"] = 42
    stats["shared_mass_R"] = 3
    stats["shared_mass_Q"] = 0
    geometry = {ax.get_label(): list(ax.get_position().bounds) for ax in fig.axes}
    (output / "rendered_plot_geometry.json").write_text(
        json.dumps(
            {
                "axes": geometry,
                "note": (
                    "Matched loss blocks and couplings have equal plot areas; "
                    "the complete loss matrix uses the identical log color scale."
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with (output / "exact_transition.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(transition["grid"][0]))
        writer.writeheader()
        writer.writerows(transition["grid"])
    with (output / "mixture_bound.csv").open("w", encoding="utf-8", newline="") as stream:
        writer2 = csv.writer(stream)
        writer2.writerow(["alpha", "normalized_lower_bound"])
        for alpha in np.linspace(0, 1, 301):
            writer2.writerow([repr(float(alpha)), repr(float(min(3 * alpha, 3 * (1 - alpha), 1)))])
    (output / "exact_values.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    manifest = save_publication_figure(
        fig,
        output / "figure_02",
        root=ROOT,
        figure_id="fig_02",
        profile=PROFILE,
        sources=[THEOREM, TRANSITION, OLD_FIGURE, CANONICAL / "manuscript.tex", DESIGN],
        config_path=DESIGN,
        plot_script=Path(__file__),
        metadata={
            "caption": CAPTION,
            "alt_text": ALT_TEXT,
            "dataset_kind": "Exact analytic illustrations, not new empirical experiments",
            "repeat_unit": "Two distinct deterministic graph families",
            "sample_size": "Illustrated k=3,p=1; full parameter scope belongs to formal proofs",
            "metrics": (
                "Archived exact losses, compatibility graph and analytic " "normalized lower bound"
            ),
            "statistics": stats,
            "data_selection": (
                "All 1764 K entries and both complete 7-by-6 couplings retained; "
                "floor graph shown as all 9 active candidates plus 33 declared isolates"
            ),
            "transforms": (""),
            "axes_units": (
                "Schematic graph positions; dimensionless objective/F(Q), "
                "residual z and normalized analytic bound"
            ),
            "review_status": "Awaiting author visual review; adopted manuscript unchanged",
            "old_figure_sha256": old_digest,
        },
        include_tiff=True,
    )
    if any(row["status"] == "FAIL" for row in json.loads(manifest.read_text())["checks"]):
        raise ValueError("Export checks failed; preserve candidate for repair")
    fig.savefig(output / "review_preview.png", dpi=300, facecolor="white", bbox_inches=None)
    plt.close(fig)
    if file_digest(OLD_FIGURE) != old_digest:
        raise ValueError("The adopted figure was unexpectedly modified.")
    logging.info("Candidate exported with unchanged archived scientific values.")
    print(json.dumps({"output": str(output), "manifest": str(manifest)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
