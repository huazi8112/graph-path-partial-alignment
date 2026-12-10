"""Reconstruct supplementary S1 from public raw tissue and exact four-arm certificates."""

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
from matplotlib.text import Text  # noqa: E402

import draw_workflow_control as drawing  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment import workflow_certificate_replay as certificate  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    load_profile,
    save_publication_figure,
    set_publication_style,
)


def main() -> int:
    """Use every original matrix entry and independently certified hard/soft optima."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run = new_artifact_directory(args.output_root.resolve(), "figures", "workflow_control_rebuild")
    certificate.replay(args.h5.resolve(), run / "exact_certificate.json")
    config = PACKAGE / "code/configs/workflow_replay_v1.json"
    binding = json.loads(config.read_text(encoding="utf-8"))
    tables = certificate._geometry(args.h5.resolve(), binding)
    exact = json.loads((run / "exact_certificate.json").read_text(encoding="utf-8"))
    reference = exact["reference_edges"]
    plans = []
    for arm in ("P/P", "P/S"):
        (edges,) = exact["four_arms"][arm]["soft_optimum_edge_sets"]
        plan = np.zeros((8, 8))
        ii, jj = np.divmod(edges, 8)
        plan[ii, jj] = 1
        plans.append(plan)
    delta = (tables["target_s"] - tables["target_p"]) * binding["scale"]
    data = {
        "cp": tables["target_p"],
        "cs": tables["target_s"],
        "delta": delta,
        "changed": delta > 1e-12,
        "plans": plans,
        "reference": reference,
    }
    np.savez_compressed(
        run / "displayed_arrays.npz",
        target_p=data["cp"],
        target_s=data["cs"],
        delta=delta,
        coupling_pp=plans[0],
        coupling_ps=plans[1],
    )
    profile = replace(
        load_profile(),
        double_width_mm=178,
        max_height_mm=80,
        min_font_pt=6.5,
        body_font_pt=6.5,
        tick_font_pt=6.5,
        panel_font_pt=8.5,
        max_font_pt=9,
        preview_dpi=450,
    )
    set_publication_style(profile)
    figure, panels, matrices = drawing._compose_control(data)
    figure.canvas.draw()
    for text in figure.findobj(match=Text):
        if isinstance(text, Text) and text.get_text() and float(text.get_fontsize()) < 6.5:
            text.set_fontsize(6.5)
    require_matplotlib_panel_alignment(
        figure,
        axes=panels,
        panel_ids=list("abcde"),
        row_groups=[{"id": "five_complete_matrices", "panels": list("abcde")}],
        strict=True,
        json_out=run / "alignment.json",
    )
    for axis, matrix in zip(matrices, [data["cp"], data["cs"], delta, *plans]):
        np.testing.assert_array_equal(axis.images[0].get_array(), matrix)
    common = Path(os.path.commonpath([str(PACKAGE), str(args.h5.resolve()), str(run)]))
    manifest = save_publication_figure(
        figure,
        run / "artwork",
        root=common,
        figure_id="fig_s1",
        profile=profile,
        sources=[args.h5.resolve(), config, run / "exact_certificate.json"],
        plot_script=Path(__file__),
        metadata={
            "dataset_kind": "One fixed same-section graph-path construction",
            "repeat_unit": "One deterministic endpoint construction",
            "sample_size": "Eight endpoints per side; mass 4; unit capacities",
            "metrics": "Complete normalized target matrices and certified zero-loss plans",
            "statistics": exact,
            "data_selection": "All five complete 8 by 8 matrices",
            "transforms": "Original common 26.5 distance scale and 6.5 pt typography",
            "axes_units": "Normalized distance; array pitches; transport mass",
            "caption": "Fixed-endpoint target geometry and exact coupling controls.",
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
                "complete_matrices": 5,
                "raw_h5_reconstructed": True,
            }
        )
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
