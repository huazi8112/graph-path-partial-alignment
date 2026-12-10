"""Draw the complete five-matrix workflow control from numerical distance/plan inputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

STYLE = json.loads(
    (ROOT / "code/configs/manuscript_figure_design.json").read_text(encoding="utf-8")
)
INK, BLUE, RUST = (STYLE["palette"][key] for key in ("ink", "reference", "mismatch"))
RULE = "#DFDDD8"
WIDTH = 178.0


def _panel(fig: Figure, bounds: tuple[float, float, float, float], label: str) -> Axes:
    x, y, w, h = bounds
    ax = fig.add_axes(
        (x / WIDTH, y / (fig.get_figheight() * 25.4), w / WIDTH, h / (fig.get_figheight() * 25.4)),
        label=label,
    )
    ax.set(xlim=(0, w), ylim=(0, h), xticks=[], yticks=[])
    ax.set_axis_off()
    item = ax.text(
        0,
        1 + 1.5 / h,
        label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        color=INK,
        va="bottom",
    )
    item.set_gid("panel_label")
    return ax


def _axes(fig: Figure, bounds: tuple[float, float, float, float], label: str) -> Axes:
    x, y, w, h = bounds
    ax = fig.add_axes(
        (x / WIDTH, y / (fig.get_figheight() * 25.4), w / WIDTH, h / (fig.get_figheight() * 25.4)),
        label=label,
    )
    ax.tick_params(labelsize=6, length=2, pad=1.8, colors=INK)
    for spine in ax.spines.values():
        spine.set_color(INK)
        spine.set_linewidth(0.6)
    return ax


def _compose_control(data: dict[str, Any]) -> tuple[Figure, list[Axes], list[Axes]]:
    height = 78.0
    fig = plt.figure(figsize=(WIDTH / 25.4, height / 25.4), facecolor="white")
    positions = [8, 43, 78, 113, 148]
    roots = [_panel(fig, (x, 18, 24, 47), label) for x, label in zip(positions, "abcde")]
    matrices = [data["cp"], data["cs"], data["delta"], data["plans"][0], data["plans"][1]]
    names = [
        "control_target_P",
        "control_target_S",
        "control_delta",
        "control_coupling_PP",
        "control_coupling_PS",
    ]
    roles = ["CY · P", "CY · S", "ΔdY (pitches)", "P/P · min F = 0", "P/S · min F = 0"]
    vmax = max(float(data["cp"].max()), float(data["cs"].max()))
    axes = []
    distance_artist = None
    mass_artist = None
    delta_artist = None
    for index, (x, matrix, name, role) in enumerate(zip(positions, matrices, names, roles)):
        ax = _axes(fig, (x, 32, 24, 24), name)
        artist = ax.imshow(
            matrix,
            cmap="cividis" if index < 2 else "Blues",
            vmin=0,
            vmax=vmax if index < 2 else 1,
            interpolation="nearest",
        )
        ax.set(xticks=[0, 3, 7], yticks=[0, 3, 7], xticklabels=[1, 4, 8], yticklabels=[1, 4, 8])
        ax.set_xlabel("j′" if index < 3 else "Target j", fontsize=6.0, labelpad=1.5)
        ax.set_ylabel("j" if index < 3 else "Source i", fontsize=6.0, labelpad=1.5)
        if index < 2:
            distance_artist = artist
        elif index == 2:
            delta_artist = artist
        else:
            mass_artist = artist
        if index == 1:
            for i, j in zip(*np.nonzero(data["changed"]), strict=True):
                ax.add_patch(
                    Rectangle((j - 0.47, i - 0.47), 0.94, 0.94, fc="none", ec=RUST, lw=0.65)
                )
        if index >= 2:
            for i, j in zip(*np.nonzero(matrix > 1e-12), strict=True):
                ax.text(j, i, "1", ha="center", va="center", fontsize=6.0, color="white")
        if index >= 3:
            for v in np.arange(-0.5, 8, 1):
                ax.axhline(v, c=RULE, lw=0.25)
                ax.axvline(v, c=RULE, lw=0.25)
            for edge in data["reference"]:
                i, j = divmod(edge, 8)
                ax.add_patch(
                    Rectangle(
                        (j - 0.43, i - 0.43), 0.86, 0.86, fc="none", ec=BLUE, lw=0.65, ls="--"
                    )
                )
            for i, j in zip(*np.nonzero(matrix), strict=True):
                if 8 * i + j not in data["reference"]:
                    ax.add_patch(
                        Rectangle((j - 0.45, i - 0.45), 0.9, 0.9, fc="none", ec=RUST, lw=0.8)
                    )
            fig.text(
                (x + 12) / WIDTH,
                21.5 / height,
                "4/4 known pairs" if index == 3 else "1/4 known pairs",
                ha="center",
                va="center",
                fontsize=6.2,
                color=BLUE if index == 3 else RUST,
            )
        fig.text(
            (x + 12) / WIDTH,
            61 / height,
            role,
            ha="center",
            va="center",
            fontsize=6.1,
            color=BLUE if index in (0, 3) else RUST if index in (1, 4) else INK,
        )
        axes.append(ax)
    if distance_artist is None or mass_artist is None or delta_artist is None:
        raise ValueError("The companion control must retain all five complete matrices.")
    for x, width, artist, label, ticks in (
        (8, 59, distance_artist, "Normalized distance", [0, vmax]),
        (78, 24, delta_artist, "Pitch increase", [0, 1]),
        (113, 59, mass_artist, "Transport mass", [0, 1]),
    ):
        cax = _axes(fig, (x, 12, width, 2.2), f"control_scale_{x}")
        bar = fig.colorbar(artist, cax=cax, orientation="horizontal", ticks=ticks)
        bar.ax.tick_params(labelsize=6, length=1.5, pad=1.5)
        bar.set_label(label, fontsize=6.0, labelpad=1)
        if x == 8:
            bar.set_ticklabels(["0", f"{vmax:.2f}"])
    fig.text(
        8 / WIDTH,
        74 / height,
        "Fixed endpoints · common scale 26.5 · unit capacities · mass = 4 · p = 1",
        fontsize=6.1,
        color=INK,
        va="center",
    )
    return fig, roots, axes
