"""Rebuild main Figure 2 from saved scientific results, without older figure assets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime

PACKAGE = Path(__file__).resolve().parents[2]
prepare_runtime(PACKAGE)
sys.path.insert(0, str(PACKAGE / "code/src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import render_controlled_scale_figure as producer  # noqa: E402
import render_main_scale_evidence as renderer  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    save_publication_figure,
    set_publication_style,
)


def rebuild_arrays(resource_root: Path) -> tuple[dict[str, Any], dict[str, Any], list[Path]]:
    """Read saved plans and exact checks; assemble arrays without fitting a plan.

    Resources use the relative output layout of the registered scientific tasks.
    No previous figure PDF/SVG, caption, manuscript or source ZIP is read.
    """
    resource_root = resource_root.resolve()
    producer.ROOT = resource_root
    for name, value in list(vars(producer).items()):
        if isinstance(value, Path) and value.is_relative_to(PACKAGE):
            relative = value.relative_to(PACKAGE)
            if relative.parts and relative.parts[0] in {"runs", "data"}:
                setattr(producer, name, resource_root / relative)
    data, readback, sources = producer._read()
    return producer.display_arrays(data), readback, sources


def main() -> int:
    """Export the preserved Figure 2 design from independently rebuilt arrays."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    arrays, readback, sources = rebuild_arrays(args.resource_root)
    run = new_artifact_directory(args.output_root.resolve(), "figures", "main_scale_rebuild")
    np.savez_compressed(run / "displayed_arrays.npz", **arrays)
    (run / "readback.json").write_text(json.dumps(readback, indent=2) + "\n", encoding="utf-8")
    set_publication_style(renderer.PROFILE)
    figure = renderer.compose(arrays, readback)
    qa = run / "qa"
    qa.mkdir()
    named = {axis.get_label(): axis for axis in figure.axes}
    require_matplotlib_panel_alignment(
        figure,
        axes=[
            named[n]
            for n in [
                "map_151674",
                "map_151670",
                "certification",
                "synthetic_pairs",
                "scale_heatmap",
                "start_heatmap",
            ]
        ],
        panel_ids=[
            "map_151674",
            "map_151670",
            "certification",
            "synthetic_pairs",
            "scale_heatmap",
            "start_heatmap",
        ],
        row_groups=[
            {
                "id": "aligned_top",
                "panels": ["map_151674", "map_151670", "certification", "synthetic_pairs"],
            },
            {"id": "aligned_heatmaps", "panels": ["scale_heatmap", "start_heatmap"]},
        ],
        json_out=qa / "panel_alignment.json",
        strict=True,
        exemptions=[
            {
                "panels": ["scale_heatmap", "start_heatmap"],
                "checks": ["panel-width"],
                "reason": (
                    "Requested row-label and colorbar allowances create distinct matrix widths; "
                    "both data rectangles have the same top and bottom."
                ),
            },
            {
                "panels": ["map_151674", "map_151670", "certification", "synthetic_pairs"],
                "checks": ["panel-width", "horizontal-gutter"],
                "reason": (
                    "Requested two native maps plus unequal quantitative panels "
                    "share exact vertical extent."
                ),
            },
        ],
    )
    common = Path(os.path.commonpath([str(PACKAGE), str(args.resource_root.resolve()), str(run)]))
    manifest = save_publication_figure(
        figure,
        run / "artwork",
        root=common,
        figure_id="fig_02",
        profile=renderer.PROFILE,
        sources=list(
            dict.fromkeys(sources + [run / "displayed_arrays.npz", run / "readback.json"])
        ),
        plot_script=Path(__file__),
        config_path=PACKAGE / "code/configs/manuscript_visual_unification.json",
        metadata={
            "dataset_kind": "Controlled graph-path diagnostics and saved endpoint plans",
            "repeat_unit": "Recorded fixed constructions and endpoint configurations",
            "sample_size": "30 endpoint arm panels; 90 stored starts; fixed certificate panels",
            "metrics": "Saved-plan identity mass, exact certificates and synthetic comparisons",
            "statistics": readback,
            "data_selection": "All panels returned by the registered scientific-result readers",
            "transforms": "Original main Figure 2 display transformations",
            "axes_units": "Native array pitches, fractions and stated normalized costs",
            "caption": "Controlled scale and path-domain evidence.",
            "new_fits": 0,
            "input_scope": "Scientific results, not a full new experiment",
        },
    )
    renderer.record_display_exceptions(manifest)
    exported = json.loads(manifest.read_text(encoding="utf-8"))
    failed = [item for item in exported["checks"] if item["status"] == "FAIL"]
    binding = {
        "status": "FAIL" if failed else exported["status"],
        "scope": "Numeric-result reconstruction and export; visual review remains separate",
        "array_sha256": {
            name: hashlib.sha256(value.tobytes()).hexdigest() for name, value in arrays.items()
        },
        "new_fits": 0,
        "previous_figure_assets_required": False,
        "manuscript_inputs_required": False,
    }
    (run / "reconstruction.json").write_text(json.dumps(binding, indent=2) + "\n", encoding="utf-8")
    plt.close(figure)
    print(json.dumps({"run": str(run), "status": binding["status"], "new_fits": 0}))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
