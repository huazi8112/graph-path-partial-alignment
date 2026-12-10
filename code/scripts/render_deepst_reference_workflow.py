# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Read frozen figure arrays and archived vector paths; export one review candidate.

No shortest-path, objective scoring, clique enumeration, optimization, or experimental
statistics are executed here. SVG path vertices are identified in the frozen coordinate
array; all subsequent paths use those original full-precision coordinates.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from project_runtime import new_artifact_directory, prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))
sys.path.insert(0, str(ROOT / "code/scripts/figure_qa"))

import matplotlib as mpl  # noqa: E402

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

import draw_deepst_reference_workflow as drawing  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    file_digest,
    load_profile,
    save_publication_figure,
    set_publication_style,
)

BASE = ROOT / "runs/figures/other/workflow_reference_012"
PREVIOUS = ROOT / "runs/figures/other/workflow_open_design_004"
CONFIG = ROOT / "code/configs/workflow_deepst_trial.json"
FROZEN: dict[str, str] = json.loads(CONFIG.read_text(encoding="utf-8"))["frozen_sources"]
CAPTION = ""


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _array_record(array: np.ndarray) -> dict[str, Any]:
    return {
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256_bytes": hashlib.sha256(array.tobytes(order="C")).hexdigest(),
    }


def _numbers(svg_path: str) -> np.ndarray:
    if re.sub(r"[-+0-9.eE\sML]", "", svg_path):
        raise ValueError("Archived route contains unsupported SVG commands")
    return np.array(
        [float(x) for x in re.findall(r"[-+]?(?:\d*\.)?\d+(?:[eE][-+]?\d+)?", svg_path)]
    ).reshape(-1, 2)


def _read_paths(xy: np.ndarray, run: Path) -> tuple[dict[str, np.ndarray], float]:
    """Read existing SVG polylines, matching vertices to original coordinate rows.

    Six-decimal SVG display positions are inverted using the hashed renderer's
    known affine transform. Unique coordinate identity must hold within 2e-6
    pitches; the output uses original NPZ floats, not rounded SVG coordinates.
    This does not calculate or select a shortest path.
    """
    svg = ET.parse(PREVIOUS / "artwork/fig_01.svg").getroot()
    elements = list(svg.iter("{http://www.w3.org/2000/svg}path"))
    paths, ids, tolerances = {}, {}, {}
    for key, color, origin in [("P", "#2b6a94", [65, 83]), ("S", "#c95b5b", [90, 83])]:
        candidates = [
            e
            for e in elements
            if f"stroke: {color}" in e.get("style", "")
            and "stroke-width: 0.85" in e.get("style", "")
            and e.get("d", "").count("L") > 10
        ]
        if len(candidates) != 1:
            raise ValueError("Archived route is not uniquely identified")
        positions = _numbers(candidates[0].attrib["d"]) * 25.4 / 72
        positions[:, 1] = 112 - positions[:, 1]
        native = (positions - origin) / 0.29
        row_ids, errors = [], []
        for point in native:
            matches = np.flatnonzero(np.max(np.abs(xy - point), axis=1) < 2e-6)
            if len(matches) != 1:
                raise ValueError("SVG vertex does not identify one frozen observation")
            row_ids.append(int(matches[0]))
            errors.append(float(np.max(np.abs(xy[matches[0]] - point))))
        ids[key] = row_ids
        paths[key] = xy[np.array(row_ids)].copy()
        tolerances[key] = max(errors)
    bounds = [
        e
        for e in elements
        if "stroke: #889497" in e.get("style", "") and "stroke-width: 0.45" in e.get("style", "")
    ]
    if len(bounds) != 2:
        raise ValueError("Archived domain boundary is ambiguous")
    boundary_svg = (_numbers(bounds[0].attrib["d"])[0, 0] * 25.4 / 72 - 65) / 0.29
    xs = np.unique(xy[:, 0])
    match = xs[np.abs(xs - boundary_svg) < 2e-6]
    if len(match) != 1:
        raise ValueError("Archived boundary has no unique native coordinate")
    boundary = float(match[0])
    np.savez_compressed(
        run / "archived_path_vertices.npz",
        path_p=paths["P"],
        path_s=paths["S"],
        rows_p=np.array(ids["P"]),
        rows_s=np.array(ids["S"]),
    )
    _write(
        run / "qa/path_readback.json",
        {
            "status": "PASS",
            "source": (PREVIOUS / "artwork/fig_01.svg").relative_to(ROOT).as_posix(),
            "method": (
                "Read archived vector vertices, identify frozen NPZ rows; " "no path search"
            ),
            "row_ids": ids,
            "max_svg_inverse_rounding_error_pitches": tolerances,
            "boundary_pitches": boundary,
            "path_lengths_source": "workflow_reference_012/readback.json",
            "path_lengths_recomputed": False,
        },
    )
    return paths, boundary


def _read_data(run: Path) -> dict[str, Any]:
    for name, expected in FROZEN.items():
        if file_digest(ROOT / name) != expected:
            raise ValueError(f"Frozen source changed: {name}")
    _write(run / "qa/input_hashes.json", {"status": "PASS", "sha256": FROZEN})
    with np.load(BASE / "displayed_arrays.npz", allow_pickle=False) as z:
        data = {key: z[key].copy() for key in z.files}
    with np.load(BASE / "tissue_context.npz", allow_pickle=False) as z:
        data.update(xy=z["native_xy"].copy(), layer_codes=z["layer_codes"].copy())
    data["stats"] = json.loads((BASE / "readback.json").read_text(encoding="utf-8"))
    binding = json.loads(
        (ROOT / "runs/quality/visium_certificate_replay_001/replay/binding.json").read_text(
            encoding="utf-8"
        )
    )
    data["source"] = np.array(binding["endpoints"]["source_graph_rows"])
    data["target"] = np.array(binding["endpoints"]["target_graph_rows"])
    graph_path = ROOT / "runs/quality/bioinformatics_phase1_001/sealed_graphs/151674.npz"
    with np.load(graph_path, allow_pickle=False) as z:
        np.testing.assert_array_equal(data["xy"], z["xy"])
        rows = np.repeat(np.arange(len(data["xy"])), np.diff(z["indptr"]))
        cols = z["indices"]
        pairs = np.column_stack((rows[rows < cols], cols[rows < cols]))
    data["graph_segments"] = data["xy"][pairs]
    data["paths"], data["boundary"] = _read_paths(data["xy"], run)
    # Archive copies preserve every original value and unused historical array.
    for name in ["displayed_arrays.npz", "tissue_context.npz", "readback.json"]:
        shutil.copyfile(BASE / name, run / name)
    return data


def main() -> None:
    """Export to a fresh version; no existing figure, manuscript or result is replaced."""
    run = new_artifact_directory(ROOT, "figures", "workflow_deepst_design")
    (run / "qa").mkdir()
    logging.basicConfig(filename=run / "render.log", level=logging.INFO, encoding="utf-8")
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    data = _read_data(run)
    style = json.loads(CONFIG.read_text(encoding="utf-8"))
    profile = replace(
        load_profile(),
        double_width_mm=178,
        max_height_mm=122,
        min_font_pt=6.5,
        body_font_pt=6.5,
        tick_font_pt=6.5,
        panel_font_pt=10,
        max_font_pt=10,
        preview_dpi=450,
    )
    set_publication_style(profile)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "hatch.linewidth": 0.22,
            "axes.linewidth": 0.5,
            "legend.frameon": False,
        }
    )
    fig, panels, subs = drawing.compose(data, style)
    integrity = {}
    with np.load(BASE / "displayed_arrays.npz", allow_pickle=False) as source:
        for name in source.files:
            assert _array_record(source[name]) == _array_record(data[name])
            integrity[name] = _array_record(data[name])
    with np.load(run / "tissue_context.npz", allow_pickle=False) as retained:
        with np.load(BASE / "tissue_context.npz", allow_pickle=False) as source:
            for name in source.files:
                assert _array_record(source[name]) == _array_record(retained[name])
                integrity[f"tissue/{name}"] = _array_record(retained[name])
    _write(run / "qa/array_integrity.json", {"status": "PASS", "arrays": integrity})
    require_matplotlib_panel_alignment(
        fig,
        axes=panels,
        panel_ids=list("abc"),
        column_groups=[],
        row_groups=[{"id": "top_modules", "panels": ["a", "b"]}],
        exemptions=[
            {
                "panels": ["a", "b"],
                "checks": ["panel-width"],
                "reason": "User-specified one-third inputs and two-thirds intervention",
            }
        ],
        json_out=run / "qa/panel_alignment.json",
        require_panel_labels=True,
        strict=True,
    )
    require_matplotlib_panel_alignment(
        fig,
        axes=subs,
        panel_ids=[f"c{i}" for i in range(1, 5)],
        column_groups=[],
        row_groups=[{"id": "four_workflow_units", "panels": [f"c{i}" for i in range(1, 5)]}],
        exemptions=[
            {
                "panels": [f"c{i}" for i in range(1, 5)],
                "checks": ["panel-width"],
                "reason": "Distinct objects need unequal widths; heights and gutters fixed",
            }
        ],
        json_out=run / "qa/subunit_alignment.json",
        strict=True,
    )
    fig.canvas.draw()
    renderer = cast(FigureCanvasAgg, fig.canvas).get_renderer()
    # Physical-size checks cover the requested refinements, including stroke extents.
    module_geometry = {}
    for ax, expected in zip(panels, [(4, 64, 56, 53), (67, 64, 107, 53), (4, 3, 170, 55)]):
        position = ax.get_position()
        actual = np.array(
            [position.x0 * 178, position.y0 * 122, position.width * 178, position.height * 122]
        )
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)
        module_geometry[ax.get_label()] = actual.tolist()
    magnifier = cast(Circle, next(p for p in panels[1].patches if p.get_gid() == "path_magnifier"))
    # Circle API is established by the drawing module; no numerical data are changed.
    circle_bottom = magnifier.center[1] - magnifier.radius
    stroke_clearance = circle_bottom - (magnifier.get_linewidth() + 1.1) * 25.4 / 144
    if stroke_clearance < 2:
        raise ValueError("Path magnifier has less than 2 mm clear space to the module stroke")
    escaped = []
    for ax in panels + subs:
        frame = ax.get_window_extent(renderer)
        for item in ax.texts:
            if item.get_gid() == "panel_label":
                continue
            box = item.get_window_extent(renderer)
            if not frame.contains(box.x0, box.y0) or not frame.contains(box.x1, box.y1):
                escaped.append([ax.get_label(), item.get_text()])
    if escaped:
        raise ValueError(f"Text outside its own module/subunit: {escaped}")
    _write(
        run / "qa/refinement_geometry.json",
        {
            "status": "PASS",
            "unchanged_module_geometry_mm": module_geometry,
            "magnifier_bottom_clearance_including_strokes_mm": stroke_clearance,
            "magnifier_diameter_mm": magnifier.radius * 2,
            "all_text_within_own_frame": True,
            "scope": (
                "Rendered text bounds and requested layout geometry; " "not full PDF collision QA"
            ),
        },
    )
    labels = [t for ax in fig.axes for t in ax.texts if t.get_text()]
    overlaps = []
    for i, first in enumerate(labels):
        bb = first.get_window_extent(renderer)
        for second in labels[i + 1 :]:
            intersection = bb.intersection(bb, second.get_window_extent(renderer))
            if intersection is not None and intersection.width > 0.5 and intersection.height > 0.5:
                overlaps.append([first.get_text(), second.get_text()])
    _write(
        run / "qa/rendered_text_boxes.json",
        {
            "status": "FAIL" if overlaps else "PASS",
            "overlaps": overlaps,
            "text_count": len(labels),
            "scope": "Text bounding boxes only; excludes graphical paths and tissue",
        },
    )
    # A preview of a failed trial remains traceable; it is not a passing export.
    fig.savefig(run / "workflow_preview.png", dpi=300, facecolor="white")
    if overlaps:
        raise ValueError(f"Text overlaps: {overlaps}; preview: {run}")
    save_publication_figure(
        fig,
        run / "artwork",
        root=ROOT,
        figure_id="fig_01",
        profile=profile,
        sources=[*(ROOT / name for name in FROZEN), CONFIG, Path(drawing.__file__)],
        plot_script=Path(__file__),
        metadata={
            "dataset_kind": "Frozen same-section geometric control and evidence-tier workflow",
            "repeat_unit": "One fixed construction; not independent biological slices",
            "sample_size": "3632 observations; 8 candidates per side; transported mass 4",
            "metrics": "Saved costs, path lengths, cross-objectives, certificates and identities",
            "statistics": data["stats"],
            "data_selection": "No array changes or subsampling",
            "transforms": "Display-only affine maps, hatch clip, color keys and label rounding",
            "axes_units": "Array pitches; d/26.5; squared residual; unit transport mass",
            "caption": CAPTION,
            "new_experiments": 0,
            "experimental_recomputations": 0,
            "style_exception": (
                "User requests 1.1pt module frames and " "1.05-1.2pt semantic path strokes"
            ),
        },
    )
    plt.close(fig)
    for name in ("fig_01.pdf", "fig_01.svg", "fig_01.png"):
        if not (run / "artwork" / name).is_file():
            raise RuntimeError(f"Missing export: {name}")
    for name in ["displayed_arrays.npz", "tissue_context.npz"]:
        assert file_digest(BASE / name) == file_digest(run / name)
    assert all(file_digest(ROOT / name) == sha for name, sha in FROZEN.items())
    _write(
        run / "qa/unchanged_inputs.json", {"status": "PASS", "checks": "Before/after file hashes"}
    )
    (run / "caption_for_review.md").write_text(CAPTION + "\n", encoding="utf-8")
    meta = json.loads((run / "run_metadata.json").read_text(encoding="utf-8"))
    meta.update(status="rendered_review_candidate", new_experiments=0, network_operations=0)
    _write(run / "run_metadata.json", meta)
    print(json.dumps({"run": run.relative_to(ROOT).as_posix(), "new_experiments": 0}), flush=True)


if __name__ == "__main__":
    main()
