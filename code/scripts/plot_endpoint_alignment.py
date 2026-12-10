# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Show sealed known-identity spatial transports and endpoint-scale controls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path[:0] = [
    str(ROOT / "code/src"),
    str(ROOT / "code/scripts/frozen/other"),
]

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from frozen.other import draw_experiment_figures as style  # noqa: E402
from paper2_alignment.publication_figures import file_digest, save_publication_figure  # noqa: E402

RUN = ROOT / "runs/research/dlpfc_endpoint_scale_002"
GRAPHS = ROOT / "runs/quality/bioinformatics_phase1_001/sealed_graphs"
ARMS = ("P/S", "S/S", "E/E")
COLORS = (style.BLUE, style.ORANGE, style.TEAL)
CAPTION = ""


def load_results() -> (
    tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]], list[Path]]
):
    """Bind sealed inputs and recompute identity-mass readouts for all 90 plans."""
    sources = [
        RUN / name
        for name in (
            "input_seal.json",
            "prediction_seal.json",
            "reference_seal.json",
            "config.json",
            "per_panel_results.csv",
        )
    ]
    for seal in sources[:3]:
        for relative, expected in json.loads(seal.read_text(encoding="utf-8")).items():
            path = ROOT / relative
            assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, relative
    config = json.loads((RUN / "config.json").read_text(encoding="utf-8"))
    with (RUN / "per_panel_results.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 30 and all(row["status"] == "complete" for row in rows)
    records: list[dict[str, Any]] = []
    spatial: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        n, section, case, arm = int(row["n"]), row["section"], row["case"], row["arm"]
        reference = RUN / "reference" / f"{case}.npz"
        with np.load(reference, allow_pickle=False) as raw:
            left, right = raw["source_rows"].copy(), raw["target_rows"].copy()
        mask = np.equal.outer(left, right)
        assert int(mask.sum()) == 3 * n // 4
        folder = RUN / "predictions" / f"{case}_{arm.replace('/', '')}"
        with np.load(folder / "plans.npz", allow_pickle=False) as raw:
            plans = raw["plans"]
        assert plans.shape == (3, n, n) and np.isfinite(plans).all()
        assert plans.min() >= -1e-10
        np.testing.assert_allclose(plans.sum(axis=(1, 2)), 0.75, atol=1e-12, rtol=0)
        assert plans.sum(1).max() <= 1 / n + 1e-12
        assert plans.sum(2).max() <= 1 / n + 1e-12
        scores = plans[:, mask].sum(axis=1) / 0.75
        selected = int(row["selected_start"])
        status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        assert selected == int(np.argmin([start["loss"] for start in status["starts"]]))
        np.testing.assert_allclose(
            scores[selected], float(row["identity_mass"]), atol=1e-12, rtol=0
        )
        records.append(
            {
                "case": case,
                "section": section,
                "donor": row["donor"],
                "n": n,
                "arm": arm,
                "selected_start": selected,
                "identity_mass": float(scores[selected]),
                "all_start_identity_mass": scores.tolist(),
            }
        )
        sources.extend([reference, folder / "plans.npz", folder / "status.json"])
        if n == 768:
            graph = GRAPHS / f"{section}.npz"
            assert file_digest(graph) == config["sections"][section]["sha256"]
            with np.load(graph, allow_pickle=False) as raw:
                xy = raw["xy"][right].copy()
            plan = plans[selected]
            inflow = plan.sum(0)
            covered = inflow > 1e-12
            identity_inflow = (plan * mask).sum(0)
            fraction = np.full(n, np.nan)
            fraction[covered] = identity_inflow[covered] / inflow[covered]
            assert np.nanmin(fraction) >= -1e-10 and np.nanmax(fraction) <= 1 + 1e-10
            display = np.column_stack([xy[:, 1] - xy[:, 1].min(), xy[:, 0].max() - xy[:, 0]])
            spatial[case, arm] = {
                "xy": display,
                "covered": covered,
                "fraction": fraction,
                "identity_mass": float(scores[selected]),
                "covered_count": int(covered.sum()),
                "selected_start": selected,
            }
            sources.append(graph)
    return records, spatial, list(dict.fromkeys(sources))


def main() -> None:
    """Render the complete frozen experiment cohort without a new solver call."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--edition", type=int, required=True)
    parser.add_argument("--figure-skill-scripts", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.figure_skill_scripts))
    from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment

    run = args.run_directory.resolve()
    assert run.is_relative_to(ROOT / "runs/figures")
    output = run / f"publication_{args.edition:03}"
    output.mkdir(exist_ok=False)
    rows, spatial, sources = load_results()
    fig = style.ev.make_figure(170)
    axes = []
    artist = None
    for i, case in enumerate(("151674_768", "151670_768")):
        for j, arm in enumerate(ARMS):
            ax = style.axis(fig, (13 + 57 * j, 130 - 43 * i, 44, 27), chr(97 + 3 * i + j))
            data = spatial[case, arm]
            xy, covered = data["xy"], data["covered"]
            ax.scatter(xy[~covered, 0], xy[~covered, 1], s=5, fc="white", ec=style.GRAY, lw=0.3)
            artist = ax.scatter(
                xy[covered, 0],
                xy[covered, 1],
                s=5,
                c=data["fraction"][covered],
                cmap="cividis",
                vmin=0,
                vmax=1,
                lw=0,
            )
            ax.set(
                xlim=(-3, 69),
                ylim=(-3, 35),
                xticks=[0, 30, 60],
                yticks=[0, 15, 30],
                xlabel=f"Display x · {arm} · I = {100 * data['identity_mass']:.2f}%",
            )
            ax.set_aspect("equal", adjustable="box")
            ax.xaxis.label.set_size(6)
            if j == 0:
                ax.set_ylabel(f"{case[:6]} · display y", fontsize=6.2)
            axes.append(ax)
    bar_axis = fig.add_axes((28 / 178, 75 / 170, 123 / 178, 2.3 / 170))
    colorbar = fig.colorbar(artist, cax=bar_axis, orientation="horizontal", ticks=[0, 0.5, 1])
    colorbar.set_label("Correct-identity fraction of received mass", fontsize=6.2, labelpad=1)
    colorbar.outline.set_linewidth(0.4)
    fig.legend(
        handles=[
            Line2D(
                [],
                [],
                marker="o",
                markersize=3,
                mfc="white",
                mec=style.GRAY,
                lw=0,
                label="Uncovered target",
            )
        ],
        loc="center",
        bbox_to_anchor=(0.5, 64 / 170),
        fontsize=6.1,
        frameon=False,
    )
    g = style.axis(fig, (35, 13, 66, 37), "g")
    cases = list(dict.fromkeys(row["case"] for row in rows))
    index = {(row["case"], row["arm"]): row for row in rows}
    for i, case in enumerate(cases):
        values = [index[case, arm]["identity_mass"] for arm in ARMS]
        g.plot([min(values), max(values)], [i, i], c=style.GRAY, lw=0.65, zorder=1)
        for j, (value, color, marker) in enumerate(zip(values, COLORS, ("o", "s", "D"))):
            g.scatter(value, i + (j - 1) * 0.12, s=13, c=color, marker=marker, lw=0, zorder=3)
    g.set(
        xlim=(-0.03, 1.03),
        ylim=(len(cases) - 0.45, -0.55),
        xticks=[0, 0.5, 1],
        yticks=range(len(cases)),
        yticklabels=[case.replace("_", " · ") for case in cases],
        xlabel="Identity mass fraction",
    )
    g.tick_params(axis="y", labelsize=5.9)
    h = style.axis(fig, (131, 13, 38, 37), "h")
    groups = [(case, arm) for case in ("151674_768", "151670_768") for arm in ARMS]
    for i, (case, arm) in enumerate(groups):
        record = index[case, arm]
        for start, value in enumerate(record["all_start_identity_mass"]):
            selected = start == record["selected_start"]
            h.scatter(
                value,
                i + (start - 1) * 0.12,
                s=18 if selected else 11,
                fc=COLORS[ARMS.index(arm)] if selected else "white",
                ec=COLORS[ARMS.index(arm)] if selected else style.GRAY,
                lw=0.6,
                zorder=3 if selected else 2,
            )
    h.set(
        xlim=(-0.04, 1.04),
        ylim=(5.5, -0.5),
        xticks=[0, 0.5, 1],
        yticks=range(6),
        yticklabels=[f"{case[:6]} · {arm}" for case, arm in groups],
        xlabel="Identity mass fraction",
    )
    h.tick_params(axis="y", labelsize=5.9)
    fig.legend(
        handles=[
            Line2D([], [], marker=marker, color=color, lw=0, markersize=3, label=arm)
            for arm, color, marker in zip(ARMS, COLORS, ("o", "s", "D"))
        ],
        loc="center",
        bbox_to_anchor=(66 / 178, 57 / 170),
        ncol=3,
        fontsize=6.1,
        frameon=False,
        columnspacing=1.4,
    )
    fig.text(
        131 / 178,
        55 / 170,
        "Open: other starts · Filled: selected",
        fontsize=6.1,
        ha="center",
        color=style.INK,
    )
    axes.extend([g, h])
    audit = require_matplotlib_panel_alignment(
        fig,
        axes=axes,
        panel_ids=list("abcdefgh"),
        row_groups=[
            {"id": "section_151674", "panels": list("abc")},
            {"id": "section_151670", "panels": list("def")},
            {"id": "summaries", "panels": list("gh")},
        ],
        require_panel_labels=True,
        strict=True,
        exemptions=[
            {
                "panels": ["g", "h"],
                "checks": ["panel-width"],
                "reason": "Ten-panel summary and six-fit start display need different widths.",
            }
        ],
    )
    target = output / "figure_02"
    save_publication_figure(
        fig,
        target,
        root=ROOT,
        figure_id="fig_02",
        profile=style.ev.PROFILE,
        sources=[*sources, run / "figure_contract.md", Path(style.__file__)],
        plot_script=Path(__file__),
        metadata={
            "dataset_kind": "Sealed same-section measured-coordinate transport experiments",
            "repeat_unit": "Ten technical panels from four sections and two donors",
            "sample_size": "192/384/768 endpoints per side; 30 selected fits; all 90 starts",
            "metrics": "Identity transported mass and per-target identity-inflow fraction",
            "statistics": {
                "records": rows,
                "spatial_counts": {
                    f"{case}_{arm}": {
                        key: value
                        for key, value in data.items()
                        if key not in ("xy", "covered", "fraction")
                    }
                    for (case, arm), data in spatial.items()
                },
            },
            "data_selection": (
                "Both prespecified 768 panels, every arm and start, all ten endpoint-scale panels"
            ),
            "transforms": (
                "One rigid quarter turn with per-section translation and common spatial limits; "
                "no warping"
            ),
            "axes_units": "Stored coordinate units; identity mass fractions",
            "caption": CAPTION,
        },
    )
    (target / "alignment.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    (target / "identity_scores.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    fig.savefig(output / "figure_02_preview.png", dpi=180, facecolor="white")
    plt.close(fig)
    print(
        json.dumps(
            {"output": str(target.relative_to(ROOT)), "recomputed_plans": 90, "new_solves": 0}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
