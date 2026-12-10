"""Rebuild S4's fourteen spatial maps from raw tissue context and selected saved plans."""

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

import render_supplement_tissue_evidence as renderer  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.endpoint_figure_inputs import load_endpoint_inputs  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    load_profile,
    save_publication_figure,
    set_publication_style,
)


def main() -> int:
    """Export the complete prespecified S4 panel set; no prior figure is required."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--provider-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    maps, context, rows, sources = load_endpoint_inputs(
        args.resource_root, PACKAGE / "code/configs/data_sources.json", args.provider_root
    )
    run = new_artifact_directory(
        args.output_root.resolve(), "figures", "endpoint_supplement_rebuild"
    )
    np.savez_compressed(run / "receiver_values.npz", **maps)
    np.savez_compressed(run / "native_context.npz", **context)
    profile = replace(
        load_profile(),
        double_width_mm=178,
        max_height_mm=114,
        min_font_pt=6.5,
        body_font_pt=6.5,
        tick_font_pt=6.5,
        panel_font_pt=9,
        max_font_pt=9,
        preview_dpi=450,
    )
    set_publication_style(profile)
    figure, axes, statistics, _ = renderer.s4_from_arrays(maps, context, rows)
    ids = list("abcdefghijklmn")
    require_matplotlib_panel_alignment(
        figure,
        axes=axes,
        panel_ids=ids,
        strict=True,
        require_panel_labels=True,
        row_groups=[
            {"id": "first_section", "panels": ids[:7]},
            {"id": "second_section", "panels": ids[7:]},
        ],
        json_out=run / "alignment.json",
    )
    provider = (args.provider_root or args.resource_root).resolve()
    common = Path(
        os.path.commonpath(
            [str(PACKAGE), str(args.resource_root.resolve()), str(provider), str(run)]
        )
    )
    manifest = save_publication_figure(
        figure,
        run / "artwork",
        root=common,
        figure_id="fig_s4",
        profile=profile,
        sources=sources,
        plot_script=Path(__file__),
        metadata={
            "dataset_kind": "Same-section fixed-endpoint controlled results",
            "repeat_unit": "Two sections from two donors",
            "sample_size": "14 maps; 768 receivers per map; 3632/3454 native spots",
            "metrics": "Correct-identity received-mass fraction and coverage",
            "statistics": statistics,
            "data_selection": "All seven methods on both sections",
            "transforms": "Native pitch coordinates; original prespecified display scale",
            "axes_units": "Native array pitches; received-mass fractions",
            "caption": "Selected endpoint baseline receiver maps.",
            "new_fits": 0,
            "prior_figure_or_manuscript_required": False,
        },
    )
    exported = json.loads(manifest.read_text(encoding="utf-8"))
    failures = [check for check in exported["checks"] if check["status"] == "FAIL"]
    plt.close(figure)
    print(
        json.dumps(
            {
                "run": str(run),
                "status": "FAIL" if failures else exported["status"],
                "independent_receiver_maps": 14,
                "new_fits": 0,
            }
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
