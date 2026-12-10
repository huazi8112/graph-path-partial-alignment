# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Restyle all adopted plots and rebuild the assessment workflow from frozen inputs."""

from __future__ import annotations

import argparse
import colorsys
import hashlib
import importlib.util
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable
from unittest.mock import patch

from project_runtime import prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))
SKILL = ROOT / "code/scripts/figure_qa"
sys.path.insert(0, str(SKILL))

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.collections import Collection, PathCollection  # noqa: E402
from matplotlib.colors import (  # noqa: E402
    Colormap,
    LinearSegmentedColormap,
    ListedColormap,
    to_hex,
    to_rgba,
)
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from pypdf import PdfReader, PdfWriter  # noqa: E402

import compact_alignment_figures as compact  # noqa: E402
import plot_controlled_missingness_noise as noise  # noqa: E402
import plot_endpoint_alignment as endpoint  # noqa: E402
import plot_endpoint_full_baselines as extension  # noqa: E402
import plot_mass_aggregation_sensitivity as sensitivity  # noqa: E402
import redesign_theory_figure as theory  # noqa: E402
import redesign_workflow_figure as workflow  # noqa: E402
from draw_reference_workflow import compose as reference_workflow  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

LOG = logging.getLogger(__name__)
SOURCE = ROOT / "runs/quality/paper2_figure_integration_003/manuscript/source"
CONTEXT = ROOT / "runs/figures/other/paper2_compact_alignment_001/inputs/native_context.npz"
W, H = 178.0, 168.0
INK = "#3C302C"
WINE = "#C65D55"
ORANGE = "#D48357"
GOLD = "#D99A65"
ROSE = "#AE596B"
TAUPE = "#A28D7B"
RULE = "#CDC2BA"
PALE = "#FBF6F1"
WARM = LinearSegmentedColormap.from_list(
    "paper_identity", ["#EDC9AF", "#E49D75", "#D37160", "#A94D49"]
)
COST = LinearSegmentedColormap.from_list(
    "paper_reference_cost", ["#356F6B", "#609C85", "#D5C298", "#F5E5CC"]
)
MASS = LinearSegmentedColormap.from_list("paper_reference_mass", ["#FFFFFF", "#A087B3"])
GREYS = LinearSegmentedColormap.from_list("paper_reference_neutral", ["#FAF8F5", "#6B5C52"])
DISPLACEMENT = LinearSegmentedColormap.from_list(
    "paper_displacement", ["#68A09B", "#C9BBA3", "#D8A278", "#B85B68"]
)
SOURCE_POSITION = LinearSegmentedColormap.from_list(
    "paper_source_position", ["#AE596B", "#D699A0", "#E4C7A4", "#879C66"]
)

EXACT_COLORS = {
    "#193444": INK,
    "#263F4C": INK,
    "#1A303C": INK,
    "#1A638B": WINE,
    "#146F9C": "#A087B3",
    "#0072B2": WINE,
    "#C25A22": ORANGE,
    "#D55E00": ORANGE,
    "#AF5425": ORANGE,
    "#167D78": GOLD,
    "#009E73": GOLD,
    "#117971": "#87A079",
    "#56B4E9": "#88A6BE",
    "#E69F00": "#D3A45D",
    "#C65418": "#C47C40",
    "#55AADB": "#88A6BE",
    "#DE9A15": "#CDA24F",
    "#BD528F": "#A24457",
    "#648873": "#8D9D75",
    "#72569A": "#A18AB2",
    "#CC79A7": ROSE,
    "#BCC8CF": "#CCC1B7",
    "#BDC9D0": "#CCC1B7",
    "#AEB8C0": "#D9D0C7",
    "#B8C3CC": "#D8CEC3",
    "#8EA2AE": TAUPE,
    "#D8E1E6": RULE,
    "#EBF4F8": "#F8E6DF",
    "#FCF0E8": "#FAEFE4",
    "#F1F4F6": "#ECE4DC",
}


def _json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _warm_color(value: Any) -> tuple[float, float, float, float]:
    """Map a categorical color without modifying its alpha or any numerical mark."""
    rgba = to_rgba(value)
    if rgba[3] == 0:
        return rgba
    key = to_hex(rgba, keep_alpha=False).upper()
    if key in EXACT_COLORS:
        return (*to_rgba(EXACT_COLORS[key])[:3], rgba[3])
    hue, light, saturation = colorsys.rgb_to_hls(*rgba[:3])
    if light >= 0.995:
        return rgba
    if saturation < 0.18:
        rgb = colorsys.hls_to_rgb(0.075, light, 0.065)
    else:
        # Discrete input families retain a single reproducible output color each.
        if 0.17 <= hue < 0.45:
            warm_hue = 0.075
        elif 0.45 <= hue < 0.67:
            warm_hue = 0.01
        elif 0.67 <= hue < 0.88:
            warm_hue = 0.96
        else:
            warm_hue = 0.045 if hue < 0.17 else 0.97
        rgb = colorsys.hls_to_rgb(warm_hue, min(light, 0.79), min(saturation, 0.82))
    return (*rgb, rgba[3])


def _array_digest(values: Any) -> str:
    arr = np.ma.asarray(values)
    return hashlib.sha256(
        np.ascontiguousarray(arr.data).tobytes()
        + np.ascontiguousarray(np.ma.getmaskarray(arr)).tobytes()
        + str(arr.shape).encode()
    ).hexdigest()


def _numerical_fingerprint(fig: Figure) -> list[dict[str, Any]]:
    """Bind plotted coordinates, scalar values, axis limits and normalization."""
    rows = []
    for ax in fig.axes:
        row: dict[str, Any] = {
            "limits": [list(ax.get_xlim()), list(ax.get_ylim())],
            "scales": [ax.get_xscale(), ax.get_yscale()],
            "lines": [_array_digest(line.get_xydata()) for line in ax.lines],
            "collections": [],
            "images": [],
        }
        for item in ax.collections:
            value: dict[str, Any] = {"type": type(item).__name__}
            if isinstance(item, PathCollection):
                value["offsets"] = _array_digest(item.get_offsets())
                value["sizes"] = _array_digest(item.get_sizes())
            if item.get_array() is not None:
                value["scalar_array"] = _array_digest(item.get_array())
                value["clim"] = list(item.get_clim())
            row["collections"].append(value)
        for image in ax.images:
            row["images"].append(
                {"array": _array_digest(image.get_array()), "clim": list(image.get_clim())}
            )
        rows.append(row)
    return rows


def _restyle(fig: Figure, name: str) -> dict[str, Any]:
    """Change palette only; assert that all plotted numerical content is retained."""
    fig.canvas.draw()
    before = _numerical_fingerprint(fig)
    mapped: dict[str, str] = {}

    def color(value: Any) -> tuple[float, float, float, float]:
        result = _warm_color(value)
        mapped[to_hex(to_rgba(value), keep_alpha=True)] = to_hex(result, keep_alpha=True)
        return result

    for ax in fig.axes:
        scalars: list[Any] = [*ax.images, *ax.collections]
        for scalar in scalars:
            if scalar.get_array() is None:
                continue
            cmap_name = scalar.get_cmap().name.lower()
            cmap: Colormap = GREYS if "grey" in cmap_name or "gray" in cmap_name else WARM
            if name == "fig_02":
                cmap = COST
            if name == "fig_06":
                cmap = DISPLACEMENT
            if name in ["fig_05", "fig_s05"] or (name == "fig_s07" and "cividis" in cmap_name):
                cmap = SOURCE_POSITION
            if "blue" in cmap_name or "mass" in cmap_name:
                cmap = MASS
            if len(getattr(scalar.get_cmap(), "colors", [])) == 2 and "from_list" in cmap_name:
                cmap = ListedColormap(["#FFFFFF", INK])
            replacement = cmap.copy()
            replacement.set_bad("#ECE4DC")
            scalar.set_cmap(replacement)
    for item in fig.findobj():
        if isinstance(item, Text):
            item.set_color(color(item.get_color()))
        elif isinstance(item, Line2D):
            item.set_color(color(item.get_color()))
            if item.get_markerfacecolor() != "auto":
                item.set_markerfacecolor(color(item.get_markerfacecolor()))
            if item.get_markeredgecolor() != "auto":
                item.set_markeredgecolor(color(item.get_markeredgecolor()))
        elif isinstance(item, Patch):
            item.set_facecolor(color(item.get_facecolor()))
            item.set_edgecolor(color(item.get_edgecolor()))
        elif isinstance(item, Collection) and item.get_array() is None:
            if len(item.get_facecolor()):
                item.set_facecolor([color(v) for v in item.get_facecolor()])
            if len(item.get_edgecolor()):
                item.set_edgecolor([color(v) for v in item.get_edgecolor()])
    fig.canvas.draw()
    after = _numerical_fingerprint(fig)
    if before != after:
        raise ValueError("A palette-only restyle changed numerical marks or normalization")
    if name == "fig_02":
        # Keep the colorbar caption clear of the analytic-panel divider.
        for artist in fig.artists:
            if isinstance(artist, Line2D) and np.allclose(artist.get_ydata(), 40.5 / theory.HEIGHT):
                artist.set_ydata([39.2 / theory.HEIGHT, 39.2 / theory.HEIGHT])
    return {"numerical_marks_unchanged": True, "color_mapping": mapped, "axes": before}


def _panel(fig: Figure, box: tuple[float, float, float, float], tag: str, title: str) -> Axes:
    x, y, width, height = box
    ax = fig.add_axes((x / W, y / H, width / W, height / H), label=tag)
    ax.set(xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()
    ax.add_patch(
        FancyBboxPatch(
            (0.1, 0.1),
            width - 0.2,
            height - 0.2,
            boxstyle="round,pad=0,rounding_size=1.2",
            fc="white",
            ec=RULE,
            lw=0.65,
        )
    )
    ax.text(2, height - 2.3, tag, fontsize=8, weight="bold", va="top", color=INK, gid="panel_label")
    ax.text(7, height - 2.5, title, fontsize=7, weight="bold", va="top", color=INK)
    return ax


def _arrow(ax: Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    ax.add_patch(
        FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8, lw=1, color=ORANGE)
    )


def _matrix(
    ax: Axes, values: np.ndarray, box: tuple[float, float, float], vmax: float, cmap: Any = WARM
) -> None:
    x, y, size = box
    side = size / len(values)
    for i in range(len(values)):
        for j in range(values.shape[1]):
            ax.add_patch(
                Rectangle(
                    (x + j * side, y + (len(values) - 1 - i) * side),
                    side,
                    side,
                    fc=cmap(float(values[i, j]) / vmax),
                    ec="white",
                    lw=0.08,
                )
            )
    ax.add_patch(Rectangle((x, y), size, size, fill=False, ec=RULE, lw=0.45))


class _Captured(Exception):
    """Stop an existing renderer immediately before its publication export."""


def _capture(module: Any, draw: Callable[[], None]) -> tuple[Any, ...]:
    result: dict[str, Any] = {}

    def intercept(fig: Figure, target: Path, **kwargs: Any) -> None:
        result.update(fig=fig, metadata=kwargs["metadata"], sources=kwargs["sources"])
        raise _Captured()

    with patch.object(module, "save_publication_figure", intercept):
        try:
            draw()
        except _Captured:
            pass
    if not result:
        raise RuntimeError("The existing renderer did not reach its export boundary")
    fig = result["fig"]
    axes = [ax for ax in fig.axes if any(t.get_gid() == "panel_label" for t in ax.texts)]
    return fig, axes, [], result["metadata"].get("statistics"), result["sources"]


def _caption_map() -> dict[str, str]:
    import re

    result = {}
    for kind in ["manuscript", "supplement"]:
        text = (SOURCE / f"{kind}.tex").read_text(encoding="utf-8")
        for index, block in enumerate(
            re.findall(r"\\begin\{figure\*?\}.*?\\end\{figure\*?\}", text, re.S), 1
        ):
            position = block.find(r"\caption{") + len(r"\caption{")
            depth, end = 1, position
            while depth:
                depth += (block[end] == "{") - (block[end] == "}")
                end += 1
            result[f"fig_{index:02}" if kind == "manuscript" else f"fig_s{index:02}"] = block[
                position : end - 1
            ]
    return result


def _all_plates(run: Path, data: dict[str, Any]) -> Any:
    saved, transition, statistics = theory._load_records()
    fig, axes = theory._compose(saved, transition, theory._matrix_data(saved))
    yield "fig_02", (fig, axes, [], statistics, [theory.THEOREM, theory.TRANSITION])
    arguments = argparse.Namespace(run_directory=run, edition=1, figure_skill_scripts=SKILL)
    with patch.object(argparse.ArgumentParser, "parse_args", return_value=arguments):
        plate = _capture(endpoint, endpoint.main)
    yield "fig_03", plate
    yield "fig_04", noise.main_plate()
    for number, original, tighter in [
        (5, compact.baseline.figure_five, compact.compact_five),
        (6, compact.baseline.figure_six, compact.compact_six),
        (7, compact.SAVED.figure_seven, compact.compact_seven),
    ]:
        plate, changes = tighter(original(), CONTEXT)
        yield f"fig_{number:02}", plate
    rows = extension.read_csv(extension.RUN / "comparison.csv")
    yield "fig_s01", extension.spatial_plate(rows)
    yield "fig_s02", noise.retained_plate()
    editorial = compact.baseline.theory
    plate = editorial.figure_four(editorial.archived.read_inputs())
    yield "fig_s03", plate
    yield "fig_s04", compact.SAVED.figure_four()
    yield "fig_s05", compact.SAVED.figure_five()
    module_path = (
        ROOT / "runs/figures/other/natural_aggregate_diagnostics_001/plot_aggregate_diagnostics.py"
    )
    spec = importlib.util.spec_from_file_location("aggregate_diagnostics", module_path)
    assert spec and spec.loader
    aggregate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aggregate)
    yield "fig_s06", _capture(aggregate, lambda: aggregate._xenium(run))
    fig, axes, sources, stats = sensitivity.draw(
        ROOT / "runs/research/merfish_mass_aggregation_sensitivity_002"
    )
    yield "fig_s07", (fig, axes, [], stats, sources)
    fig, axes, _ = workflow._compose_control(data)
    yield "fig_s08", (fig, axes, [], {}, [workflow.GRAPH, workflow.DISTANCES, workflow.BINDING])


def _audit_alignment(fig: Figure, axes: list[Axes], name: str, target: Path) -> None:
    groups: dict[str, Any] = {
        "fig_02": [["d", "e", "f"]],
        "fig_03": [list("abc"), list("def")],
        "fig_04": [["a", "b"], list("cde"), list("fgh")],
        "fig_05": [list("abc"), list("de")],
        "fig_06": [list("abcd")],
        "fig_07": [list("cd")],
        "fig_s01": [list("abcdefg"), list("hijklmn")],
        "fig_s02": [["a", "b"], ["e", "f"]],
        "fig_s03": [["a", "b"], ["c", "d"]],
        "fig_s04": [["a", "b"], ["c", "d"]],
        "fig_s05": [list("abc"), list("def")],
        "fig_s06": [["a", "b", "c"]],
        "fig_s07": [list("abc"), list("de")],
        "fig_s08": [list("abcde")],
    }
    ids = list("abcdefghijklmnopqrstuvwxyz"[: len(axes)])
    exemptions = []
    if name in ["fig_s02", "fig_s04"]:
        exemptions = [
            {
                "panels": ids,
                "checks": ["panel-width"],
                "reason": (
                    "Inherited evidence panels use unequal widths for longer category labels."
                ),
            }
        ]
    if name == "fig_02":
        exemptions = [
            {
                "panels": ["d"],
                "checks": ["panel-width"],
                "reason": "The switch plot is intentionally wider than the two certificate panels.",
            }
        ]
    require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=ids,
        column_groups=[],
        row_groups=[{"id": f"comparable_{i}", "panels": g} for i, g in enumerate(groups[name])],
        exemptions=exemptions,
        json_out=target,
        strict=True,
        require_panel_labels=True,
    )


def main() -> None:
    """Create an isolated warm review set; no source, plan or manuscript is overwritten."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to(ROOT / "runs/figures") or not (run / "run_metadata.json").is_file():
        raise ValueError("Use an existing fresh project_runtime figure allocation")
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    (run / "qa").mkdir(exist_ok=False)
    old_graphics = sorted((SOURCE / "figures").rglob("*.pdf"))
    baseline = {p.relative_to(ROOT).as_posix(): file_digest(p) for p in old_graphics}
    _json(run / "source_baseline.json", baseline)
    (run / "figure_contract.md").write_text(
        "",
        encoding="utf-8",
    )
    config = json.loads((ROOT / "code/configs/figure_style.json").read_text())
    config["warm_redesign"] = {
        "ink": INK,
        "wine": WINE,
        "orange": ORANGE,
        "gold": GOLD,
        "sequential": [to_hex(WARM(x)) for x in np.linspace(0, 1, 5)],
    }
    _json(run / "warm_style.json", config)
    set_publication_style(theory.PROFILE)
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none"})
    data, stats, sources = workflow._load()
    figure, axes = reference_workflow(data, COST, MASS)
    require_matplotlib_panel_alignment(
        figure,
        axes=axes,
        panel_ids=list("abcdefg"),
        row_groups=[
            {"id": "inputs", "panels": ["a", "b"]},
            {"id": "matching_outputs", "panels": ["d", "e"]},
            {"id": "outputs_evaluation", "panels": ["f", "g"]},
        ],
        column_groups=[],
        json_out=run / "qa/fig_01_alignment.json",
        strict=True,
        require_panel_labels=True,
    )
    captions = _caption_map()
    captions["fig_01"] = ""
    entries: list[tuple[str, Any]] = [("fig_01", (figure, axes, [], stats, sources))]
    outputs = []
    plates = iter(entries)
    import itertools

    for name, plate in itertools.chain(plates, _all_plates(run, data)):
        fig, panels, _, statistics, inputs = plate
        preservation = {"scope": "Workflow rebuilt; quantitative miniatures bound to sealed arrays"}
        if name != "fig_01":
            preservation = _restyle(fig, name)
            _audit_alignment(fig, panels, name, run / f"qa/{name}_alignment.json")
        # The same palette is applied to every model; marker sizes and visual weights are retained.
        profile = replace(
            load_profile(),
            double_width_mm=float(fig.get_figwidth() * 25.4),
            max_height_mm=max(170.0, float(fig.get_figheight() * 25.4)),
            max_font_pt=10,
            preview_dpi=450,
        )
        inputs = [
            p
            for p in dict.fromkeys(
                [
                    *inputs,
                    CONTEXT,
                    run / "warm_style.json",
                    run / "figure_contract.md",
                    ROOT / "code/scripts/draw_reference_workflow.py",
                ]
            )
            if p.is_file()
        ]
        out = run / name
        manifest = save_publication_figure(
            fig,
            out,
            root=ROOT,
            figure_id=name,
            profile=profile,
            sources=inputs,
            plot_script=Path(__file__),
            config_path=run / "warm_style.json",
            metadata={
                "dataset_kind": "Frozen exact constructions and tissue alignment readouts",
                "repeat_unit": (
                    "Original constructions or tissue pairs; starts and references are nested"
                ),
                "sample_size": "All original points, configurations and failed or uncovered cases "
                "retained",
                "metrics": "Original identity, loss, coverage, reference and feature readouts",
                "statistics": statistics,
                "data_selection": "No new exclusions or fitting",
                "transforms": "Original numerical geometry and normalization; warm palette only "
                "except schematic layout",
                "axes_units": "As labelled; original units and scalar limits retained",
                "caption": captions[name],
                "visual_changes": preservation,
            },
        )
        _json(out / "preservation_checks.json", preservation)
        for suffix in (".svg", ".pdf", ".png"):
            if not (out / (name + suffix)).is_file():
                raise RuntimeError(f"Required figure export is missing: {suffix}")
        fig.savefig(out / "review.png", dpi=300, facecolor="white", bbox_inches=None)
        outputs.append(
            {
                "id": name,
                "manifest": manifest.relative_to(ROOT).as_posix(),
                "pdf": (out / f"{name}.pdf").relative_to(run).as_posix(),
            }
        )
        plt.close(fig)
        _json(run / "completed_figures.json", outputs)
        print(json.dumps({"figure": name, "status": "rendered"}), flush=True)
    writer = PdfWriter()
    for row in outputs:
        writer.append(PdfReader(run / row["pdf"]))
    with (run / "all_figures_review.pdf").open("wb") as stream:
        writer.write(stream)
    assert all(file_digest(ROOT / key) == value for key, value in baseline.items())
    _json(run / "qa/old_figures_unchanged.json", {"status": "PASS", "files": baseline})
    print(json.dumps({"status": "complete", "figures": len(outputs), "new_fits": 0}), flush=True)


if __name__ == "__main__":
    main()
