"""Rebuild supplementary S7 from selected MERFISH plans and regional baseline results."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from project_runtime import new_artifact_directory
from public_input_provenance import checked_path
from rebuild_figure_checks import audit_export
from rebuild_merfish_results_figure import PACKAGE, read_json, rebuild_arrays
from rebuild_merfish_supplement import sealed_file

import matplotlib.pyplot as plt  # isort: skip
from matplotlib.text import Text  # isort: skip
import numpy as np  # isort: skip

import plot_seven_figure_experiments as renderer  # isort: skip
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # isort: skip
from paper2_alignment.publication_figures import (  # isort: skip
    load_profile,
    save_publication_figure,
)


def regional_data(root: Path) -> tuple[dict[str, Any], list[Path]]:
    """Recalculate the adopted regional table arithmetic and positive-mass plan checks.

    Br5595 uses the five declared classes in its saved class table. Br8100 uses
    the expression-assisted layer labels of its source-bound P08 input. Neither
    is an independent cell-identity or histological correspondence reference.
    """
    run = root / "runs/research/br5595_regional_validation_001"
    case_path, table_path = run / "case_index.json", run / "regional_results.json"
    completed = read_json(run / "sha256_manifest.json")
    for path in [case_path, table_path]:
        sealed_file(path, run, completed)
    cases = read_json(case_path)
    tables = read_json(table_path)["methods"]
    if len(cases) != 7 or len({row["input"] for row in cases}) != 1:
        raise ValueError("Expected all seven Br5595 baselines on one common input.")
    input_path = checked_path(root, cases[0]["input"])
    with np.load(input_path, allow_pickle=False) as stored:
        a, b = stored["a"], stored["b"]
        if stored["xf"].shape != (300, 2000) or stored["yf"].shape != (300, 2000):
            raise ValueError("Regional baseline input design differs.")
    sources = [case_path, table_path, input_path, run / "sha256_manifest.json"]
    first = []
    for case in cases:
        path = checked_path(run, case["path"]) / "plan.npy"
        sealed_file(path, run, completed)
        plan = np.load(path, allow_pickle=False)
        if plan.shape != (300, 300) or not np.isfinite(plan).all():
            raise ValueError("Invalid regional baseline plan.")
        residual = max(
            abs(float(plan.sum()) - 0.75),
            float((plan.sum(1) - a).max()),
            float((plan.sum(0) - b).max()),
            float(-plan.min()),
        )
        if residual >= 1e-8:
            raise ValueError("Regional plan violates fixed capacity or mass constraints.")
        table = np.asarray(tables[case["method"]]["class_table"])
        value = float(np.trace(table[:5, :5]) / plan.sum())
        if abs(value - tables[case["method"]]["same_region_fraction"]) >= 1e-12:
            raise ValueError("Regional table and reported same-class fraction disagree.")
        first.append(
            {
                "method": case["method"],
                "same_region_fraction": value,
                "maximum_capacity_or_mass_violation": residual,
            }
        )
        sources.append(path)
    p11 = root / "runs/research/p11_real_alignment_001"
    index_path = p11 / "effective_case_index.json"
    evaluation = root / "runs/research/p08_dlpfc_reference_001/inputs/private/evaluation.npz"
    with np.load(evaluation, allow_pickle=False) as stored:
        same = np.equal.outer(stored["source_labels"], stored["target_labels"])
    second = []
    for case in read_json(index_path):
        if case["track"] != "supplied_075":
            continue
        inputs = checked_path(root, case["input"])
        with np.load(inputs, allow_pickle=False) as stored:
            a, b = stored["a"], stored["b"]
        plan_path = checked_path(p11, case["path"]) / "plan.npy"
        plan = np.load(plan_path, allow_pickle=False)
        if plan.shape != (300, 300) or not np.isfinite(plan).all():
            raise ValueError("Invalid P11 regional baseline plan.")
        residual = max(
            abs(float(plan.sum()) - 0.75),
            float((plan.sum(1) - a).max()),
            float((plan.sum(0) - b).max()),
            float(-plan.min()),
        )
        if residual >= 1e-8:
            raise ValueError("Positive-mass P11 baseline is infeasible.")
        second.append(
            {
                "dataset": case["dataset"],
                "method": case["method"],
                "shape": list(plan.shape),
                "mass": float(plan.sum()),
                "same_region_fraction": (
                    float(plan[same].sum() / plan.sum()) if case["dataset"] == "dlpfc" else None
                ),
                "feasibility_violation": residual,
            }
        )
        sources += [inputs, plan_path]
    if len(second) != 14:
        raise ValueError("Expected all fourteen positive-mass300node P11 cases.")
    sources += [index_path, evaluation]
    return {"br5595": first, "p11_nonzero_300_cases": second}, list(dict.fromkeys(sources))


def rebuild_data(
    resource_root: Path,
    provider_root: Path | None = None,
    verification_run: Path | None = None,
    *,
    legacy_attribution: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[Path]]:
    """Combine all seven methods' conditional forward/reverse queries and regional checks."""
    _, stats, sources = rebuild_arrays(
        resource_root, provider_root, verification_run, legacy_attribution=legacy_attribution
    )
    regional, regional_sources = regional_data(resource_root.resolve())
    data = {"selected": stats["original_selected_readouts"], "common_sets": stats["common_sets"]}
    return data, regional, list(dict.fromkeys(sources + regional_sources))


def main() -> int:
    """Export adopted S7 without old figure assets or a manuscript archive."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", required=True, type=Path)
    parser.add_argument("--provider-root", type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--verification-run", type=Path)
    parser.add_argument("--legacy-attribution", action="store_true")
    args = parser.parse_args()
    data, regional, sources = rebuild_data(
        args.resource_root,
        args.provider_root,
        args.verification_run,
        legacy_attribution=args.legacy_attribution,
    )
    run = new_artifact_directory(args.output_root, "figures", "supplement_s7_rebuild")
    qa = run / "qa"
    qa.mkdir()
    fig, axes, groups, statistics, _ = renderer.figure_four_from_data(data, regional, sources)
    labels = [
        text for text in fig.findobj() if getattr(text, "get_gid", lambda: None)() == "panel_label"
    ]
    panel_size = float(cast(Text, labels[0]).get_fontsize()) if labels else 9.0
    profile = replace(
        load_profile(),
        double_width_mm=178.0,
        max_height_mm=225.0,
        min_font_pt=6.0,
        max_font_pt=7.5,
        panel_font_pt=panel_size,
    )
    require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=list("abcd"),
        row_groups=groups,
        json_out=qa / "panel_alignment.json",
        strict=True,
    )
    (run / "numeric_readback.json").write_text(
        json.dumps(statistics, indent=2) + "\n", encoding="utf-8"
    )
    roots = [PACKAGE, args.resource_root.resolve(), run]
    if args.provider_root is not None:
        roots.append(args.provider_root.resolve())
    manifest = save_publication_figure(
        fig,
        run / "artwork",
        root=Path(os.path.commonpath([str(p) for p in roots])),
        figure_id="fig_s7",
        profile=profile,
        sources=sources,
        plot_script=Path(__file__),
        config_path=PACKAGE / "code/configs/figure_style.json",
        metadata={
            "dataset_kind": "MERFISH common-query and DLPFC regional baseline comparisons",
            "repeat_unit": (
                "Recorded technical configurations; references " "are not biological replicates"
            ),
            "sample_size": "7methods,2massconditions;2DLPFCregionalpairs",
            "metrics": "Conditional landmark error, bidirectional coverage and same-region mass",
            "statistics": statistics,
            "data_selection": "All seven methods and positive-mass300node cases",
            "transforms": "Adopted fullprecision summaries and display coordinates",
            "axes_units": "Frame-diagonal error, percent mass and reference index",
            "caption": "Common-query and regional baseline diagnostics.",
            "new_fits": 0,
        },
    )
    result = read_json(manifest)
    audit_export(Path(__file__), manifest.parent / "fig_s7.pdf", qa)
    plt.close(fig)
    print(json.dumps({"run": str(run), "status": result["status"]}))
    return 1 if any(c["status"] == "FAIL" for c in result["checks"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
