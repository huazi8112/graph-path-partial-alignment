"""Rebuild S11's native-exposure and landmark-coverage count panels without a prior PDF."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

from project_runtime import new_artifact_directory, prepare_runtime

PACKAGE = Path(__file__).resolve().parents[2]
prepare_runtime(PACKAGE)
sys.path.insert(0, str(PACKAGE / "code/src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PathCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from frozen.other import plot_aggregate_diagnostics as drawing  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    load_profile,
    save_publication_figure,
    set_publication_style,
)


def main() -> int:
    """Draw the complete three-panel aggregate from explicitly recomputed inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-inputs", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    source = args.prepared_inputs.resolve() / "coverage_inputs.json"
    data = json.loads(source.read_text(encoding="utf-8"))
    base = replace(
        load_profile(),
        double_width_mm=183,
        max_height_mm=170,
        min_font_pt=5,
        max_font_pt=7,
        body_font_pt=6.5,
        tick_font_pt=6,
        panel_font_pt=8,
        line_width_pt=0.6,
    )
    set_publication_style(base)
    exposed = {(row["domain"], row["direction"]): row for row in data["exposed_summary"]}
    figure, axes, statistics = drawing.xenium_from_data(data["geometry"], data["scores"], exposed)
    scale = 178 / 183
    figure.set_size_inches(*(figure.get_size_inches() * scale))
    figure.canvas.draw()
    for artist in figure.findobj():
        if isinstance(artist, Text) and artist.get_text():
            artist.set_fontsize(max(float(artist.get_fontsize()) * scale, 6.5))
        elif isinstance(artist, Line2D):
            artist.set_linewidth(artist.get_linewidth() * scale)
            artist.set_markersize(float(artist.get_markersize()) * scale)
        elif isinstance(artist, PathCollection):
            artist.set_sizes(artist.get_sizes() * scale**2)
            artist.set_linewidth(np.asarray(artist.get_linewidth()) * scale)
        elif isinstance(artist, Patch):
            artist.set_linewidth(artist.get_linewidth() * scale)
    # Keep both full legend labels inside the canvas at the required glyph floor.
    # Counts and bar/point coordinates are unchanged from the adopted panel.
    axes[2].legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.03),
        ncols=1,
        fontsize=6.5,
        frameon=False,
        handlelength=1.1,
        columnspacing=0.9,
    )
    run = new_artifact_directory(args.output_root.resolve(), "figures", "xenium_coverage_rebuild")
    require_matplotlib_panel_alignment(
        figure,
        axes=axes,
        panel_ids=list("abc"),
        strict=True,
        row_groups=[{"id": "three_count_panels", "panels": list("abc")}],
        json_out=run / "alignment.json",
    )
    profile = replace(
        base,
        double_width_mm=178,
        max_height_mm=70,
        min_font_pt=6.5,
        max_font_pt=8,
        panel_font_pt=8 * scale,
        preview_dpi=450,
    )
    common = Path(os.path.commonpath([str(PACKAGE), str(source), str(run)]))
    manifest = save_publication_figure(
        figure,
        run / "artwork",
        root=common,
        figure_id="fig_s11",
        profile=profile,
        sources=[source],
        plot_script=Path(__file__),
        metadata={
            "dataset_kind": "Serial Xenium geometry and held-out structural-query diagnostic",
            "repeat_unit": "One specimen, two serial sections",
            "sample_size": "18,336 endpoint pairs per section; 3 registered queries per direction",
            "metrics": "Native path increases, bilateral exposure, strict/coarse query coverage",
            "statistics": statistics,
            "data_selection": "Every registered query and both directions",
            "transforms": "Original 183 to 178 mm uniform display scale; minimum 6.5 pt typography",
            "axes_units": "Counts with printed denominators",
            "caption": "Xenium path exposure and landmark geometry coverage.",
            "prior_figure_or_manuscript_required": False,
            "new_fits": 0,
        },
    )
    exported = json.loads(manifest.read_text(encoding="utf-8"))
    failed = [check for check in exported["checks"] if check["status"] == "FAIL"]
    plt.close(figure)
    print(
        json.dumps(
            {"run": str(run), "status": "FAIL" if failed else exported["status"], "new_fits": 0}
        )
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
