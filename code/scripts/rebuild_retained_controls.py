"""Regenerate S5's technical and endpoint controls directly from numerical results."""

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
from matplotlib.text import Text  # noqa: E402

import plot_controlled_missingness_noise as renderer  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    load_profile,
    save_publication_figure,
    set_publication_style,
)
from paper2_alignment.technical_figure_inputs import (  # noqa: E402
    endpoint_start_readouts,
    technical_benchmark,
)


def main() -> int:
    """Use all original cohorts, recompute summaries, and export without a prior PDF."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    resources = args.resource_root.resolve()
    raw = resources / "runs/quality/bioinformatics_phase2_exposure_001/matched_strata_scores.csv"
    benchmark = technical_benchmark(raw)
    comparison, starts, sources = endpoint_start_readouts(
        resources / "runs/research/endpoint_full_baselines_001"
    )
    profile = replace(
        load_profile(),
        double_width_mm=178,
        max_height_mm=225,
        min_font_pt=6.5,
        body_font_pt=6.5,
        tick_font_pt=6.5,
        panel_font_pt=8.5,
        max_font_pt=9,
        preview_dpi=450,
    )
    set_publication_style(profile)
    figure, axes, groups, statistics, bound_sources = renderer.retained_plate(
        benchmark, [raw], comparison, starts, sources
    )
    figure.canvas.draw()
    for text in figure.findobj(match=Text):
        if isinstance(text, Text) and text.get_text() and float(text.get_fontsize()) < 6.5:
            text.set_fontsize(6.5)
    run = new_artifact_directory(args.output_root.resolve(), "figures", "retained_controls_rebuild")
    require_matplotlib_panel_alignment(
        figure,
        axes=axes,
        panel_ids=list("abcdef"),
        row_groups=groups,
        column_groups=[],
        json_out=run / "alignment.json",
        strict=True,
    )
    (run / "recomputed_statistics.json").write_text(
        json.dumps(statistics, indent=2) + "\n", encoding="utf-8"
    )
    common = Path(os.path.commonpath([str(PACKAGE), str(resources), str(run)]))
    manifest = save_publication_figure(
        figure,
        run / "artwork",
        root=common,
        figure_id="fig_s5",
        profile=profile,
        sources=bound_sources,
        plot_script=Path(__file__),
        metadata={
            "dataset_kind": "Technical fixed/exposed controls and largest endpoint baselines",
            "repeat_unit": "Recorded same-section technical configurations",
            "sample_size": "32 fixed, 20 exposed panels; 14 selected cases and 72 stored starts",
            "metrics": "Exact hard/decoded point-pair F1; saved-plan identity mass",
            "statistics": statistics,
            "data_selection": "Every declared cohort and all stored native starts",
            "transforms": "Original panel coordinates; minimum 6.5 pt typography",
            "axes_units": "Fractions and paired panel counts",
            "caption": "Retained technical and endpoint controls.",
            "new_fits": 0,
            "prior_figure_or_manuscript_required": False,
        },
    )
    exported = json.loads(manifest.read_text(encoding="utf-8"))
    failed = [check for check in exported["checks"] if check["status"] == "FAIL"]
    plt.close(figure)
    print(
        json.dumps(
            {
                "run": str(run),
                "status": "FAIL" if failed else exported["status"],
                "new_fits": 0,
                "recomputed_start_records": len(starts),
            }
        )
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
