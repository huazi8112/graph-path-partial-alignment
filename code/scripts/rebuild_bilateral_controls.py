"""Rebuild supplementary S6's exact four-arm and eight-window controls from scientific inputs."""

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

from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from frozen.other import draw_workflow_figures as drawing  # noqa: E402
from paper2_alignment.bilateral_control_inputs import bilateral_windows  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    load_profile,
    save_publication_figure,
    set_publication_style,
)


def main() -> int:
    """Regenerate every displayed classification and avoid all previous PDF inputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--workflow-inputs", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    config = PACKAGE / "code/configs/workflow_replay_v1.json"
    xy, rows, sources = bilateral_windows(args.resource_root, args.workflow_inputs, config)
    binding = json.loads(config.read_text(encoding="utf-8"))
    exact = json.loads(
        (args.workflow_inputs / "exact_certificate.json").read_text(encoding="utf-8")
    )
    panel = drawing.Panel(
        xy,
        tuple(binding["endpoints"]["source_graph_rows"]),
        tuple(binding["endpoints"]["target_graph_rows"]),
        tuple(exact["reference_edges"]),
        tuple(exact["four_arms"]["P/S"]["soft_optimum_edge_sets"][0]),
        tuple(dict.fromkeys(row["case"] for row in rows)),
        {(row["case"], row["arm"]): row for row in rows},
    )
    figure, axes, groups, statistics, _ = drawing._figure_four(panel)
    figure.canvas.draw()
    for text in figure.findobj(match=Text):
        if isinstance(text, Text) and text.get_text() and float(text.get_fontsize()) < 6.5:
            text.set_fontsize(6.5)
    run = new_artifact_directory(
        args.output_root.resolve(), "figures", "bilateral_controls_rebuild"
    )
    require_matplotlib_panel_alignment(
        figure,
        axes=axes,
        panel_ids=list("abc"),
        row_groups=groups,
        strict=True,
        json_out=run / "alignment.json",
        exemptions=[
            {
                "panels": list("abc"),
                "checks": ["panel-width"],
                "reason": (
                    "The central loss/certificate table is 65 mm; "
                    "flanking map/window columns are 47 mm."
                ),
            }
        ],
    )
    (run / "bilateral_readouts.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    profile = replace(
        load_profile(),
        double_width_mm=178,
        max_height_mm=100,
        min_font_pt=6.5,
        body_font_pt=6.5,
        tick_font_pt=6.5,
        panel_font_pt=8.5,
        max_font_pt=10,
        preview_dpi=450,
    )
    set_publication_style(profile)
    common = Path(
        os.path.commonpath(
            [
                str(PACKAGE),
                str(args.resource_root.resolve()),
                str(args.workflow_inputs.resolve()),
                str(run),
            ]
        )
    )
    manifest = save_publication_figure(
        figure,
        run / "artwork",
        root=common,
        figure_id="fig_s6",
        profile=profile,
        sources=sources,
        plot_script=Path(__file__),
        metadata={
            "dataset_kind": "Same-endpoint graph-path domain controls",
            "repeat_unit": "Eight prespecified technical windows",
            "sample_size": "32 paired arms; 117,600 hard vertices per arm",
            "metrics": "Exact hard minimum/reference losses; representative soft certificate",
            "statistics": statistics,
            "data_selection": "All four arms in all eight windows",
            "transforms": "Original array-pitch maps and loss-axis factor 10,000",
            "axes_units": "Array pitches; normalized squared-distance residual loss",
            "caption": "Four-arm reference and exact-minimum controls.",
            "prior_figure_or_manuscript_required": False,
            "new_natural_fits": 0,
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
                "recomputed_bilateral_cases": len(rows),
            }
        )
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
