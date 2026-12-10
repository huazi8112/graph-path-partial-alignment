# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Plot frozen ordinary-composition summaries without fitting or rescoring maps.

The loader checks terminal execution and the complete pre-evaluation score
freeze before reading small reports. No count, field or annotation arrays are
loaded; only their stored hashes are checked where registered by the freeze.
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from paper2_alignment.figure_validation import preflight_manifest
from paper2_alignment.publication_figures import (
    FigureProfile,
    save_publication_figure,
    set_publication_style,
)
from project_runtime import next_artifact_path, sha256, write_artifact_metadata

SCORERS = ("composition_hellinger", "constant_composition_control")
MAP_IDENTITIES = (
    ("identity", "identity", None, 1),
    *(
        (f"{model}_seed_{seed:03d}", model, seed, 1 if seed < 100 else -1)
        for model in ("similarity", "affine")
        for seed in (28, 64, 100, 103)
    ),
)
SOURCE_FILES = (
    "candidate_scores.csv",
    "selected_maps.json",
    "directional_diagnostics.csv",
    "candidate_development_errors.csv",
    "status.json",
    "scores_frozen.json",
    "effective_config.json",
    "fixed_maps.json",
)
FROZEN_REQUIRED = {
    "candidate_scores.csv",
    "selected_maps.json",
    "directional_diagnostics.csv",
    "effective_config.json",
    "fixed_maps.json",
}


@dataclass(frozen=True)
class MapScore:
    """One original-order map record and its two saved ordinary losses."""

    map_id: str
    model: str
    seed_index: int | None
    parity: int
    losses: tuple[float, float]


@dataclass(frozen=True)
class SavedSelection:
    """A saved own-loss minimum and every record in its 1e-12 tolerance set."""

    scorer: str
    minimum: float
    selected_ids: tuple[str, ...]
    first_id: str


@dataclass(frozen=True)
class Coverage:
    """Saved fractions of complete target/source receiver supports, in [0,1]."""

    map_id: str
    forward: float
    reverse: float


@dataclass(frozen=True)
class DevelopmentError:
    """Archived structural-location error summaries, not independent replicates."""

    map_id: str
    mean: float
    median: float
    maximum: float


@dataclass(frozen=True)
class SavedCompositionPlot:
    """Validated small reports and immutable-source identities for one fixed pool."""

    scores: tuple[MapScore, ...]
    selections: tuple[SavedSelection, ...]
    coverage: tuple[Coverage, ...]
    errors: tuple[DevelopmentError, ...]
    source_hashes: dict[str, str]
    frozen_hashes: dict[str, str]


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _finite(value: str | float | int) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Saved plot values must be finite.")
    return number


def _identity(row: dict[str, Any]) -> tuple[str, str, int | None, int]:
    seed = row["seed_index"]
    return (
        row["map_id"],
        row["model"],
        None if seed in (None, "") else int(seed),
        int(row["parity"]),
    )


def _require_completed_freeze(run: Path) -> dict[str, str]:
    status = _json(run / "status.json")
    if status.get("execution") != "PASS":
        raise ValueError("Execution must PASS before any composition reports are plotted.")
    frozen = _json(run / "scores_frozen.json")
    if not isinstance(frozen, dict) or not FROZEN_REQUIRED.issubset(frozen):
        raise ValueError("Require the complete score, selection and diagnostic freeze.")
    for name, digest in frozen.items():
        if not isinstance(name, str) or not isinstance(digest, str):
            raise ValueError(
                "Frozen artifact identities must be relative paths and SHA256 strings."
            )
        path = (run / name).resolve()
        if not path.is_relative_to(run.resolve()) or sha256(path) != digest:
            raise ValueError("A pre-evaluation frozen artifact changed or escaped its run.")
    return frozen


def load_saved_composition_plot(run: Path) -> SavedCompositionPlot:
    """Load only saved summaries after terminal PASS and all frozen hashes match.

    Require the exact original nine-map order and ID/model/seed/parity metadata,
    both saved minima and complete tolerance-tie sets, all directional coverage
    rows and all nine ID-joined development summaries. No score, minimum, map,
    reference-error mean, uncertainty interval or selection is re-estimated.
    """
    frozen = _require_completed_freeze(run)
    bindings = {name: sha256(run / name) for name in SOURCE_FILES}
    config = _json(run / "effective_config.json")
    if (
        config.get("map_ids") != [item[0] for item in MAP_IDENTITIES]
        or config.get("scorers") != list(SCORERS)
        or config.get("genes") != 483
        or config.get("tie_atol") != 1e-12
    ):
        raise ValueError("Require the frozen nine maps, both scorers, all483 genes and tolerance.")
    fixed = _json(run / "fixed_maps.json")
    if tuple(_identity(row) for row in fixed) != MAP_IDENTITIES:
        raise ValueError("Fixed map identities or their original record order changed.")
    maps = []
    for row in _csv(run / "candidate_scores.csv"):
        values = tuple(_finite(row[name]) for name in SCORERS)
        if any(not 0 <= value <= 1 for value in values):
            raise ValueError("Saved squared-Hellinger losses must lie in [0,1].")
        maps.append(MapScore(*_identity(row), (values[0], values[1])))
    if tuple((r.map_id, r.model, r.seed_index, r.parity) for r in maps) != MAP_IDENTITIES:
        raise ValueError("Score records must retain all nine exact frozen map identities/order.")
    raw_selections = _json(run / "selected_maps.json")
    if [row["scorer"] for row in raw_selections] != list(SCORERS):
        raise ValueError("Require both saved selections in the frozen scorer order.")
    selections = []
    for j, row in enumerate(raw_selections):
        minimum = _finite(row["minimum_loss"])
        raw_losses = [r.losses[j] for r in maps]
        if minimum not in raw_losses or any(value < minimum for value in raw_losses):
            raise ValueError("A saved minimum must equal a raw score and not exceed another score.")
        expected = tuple(r.map_id for r in maps if r.losses[j] <= minimum + 1e-12)
        selected = tuple(row["selected_map_ids"])
        if (
            selected != expected
            or row["first_map_id"] != selected[0]
            or row["optimum_count"] != len(selected)
        ):
            raise ValueError("Preserve every saved tolerance tie and deterministic first record.")
        selections.append(SavedSelection(row["scorer"], minimum, selected, row["first_map_id"]))
    coverage = []
    for row in _csv(run / "directional_diagnostics.csv"):
        forward, reverse = _finite(row["forward_coverage"]), _finite(row["reverse_coverage"])
        if not 0 <= forward <= 1 or not 0 <= reverse <= 1:
            raise ValueError("Saved receiver coverage fractions must lie in [0,1].")
        coverage.append(Coverage(row["map_id"], forward, reverse))
    ids = {row.map_id for row in maps}
    if len(coverage) != 9 or {row.map_id for row in coverage} != ids:
        raise ValueError("Require exactly nine uniquely ID-joined coverage records.")
    lookup = {row.map_id: row for row in maps}
    errors = []
    for row in _csv(run / "candidate_development_errors.csv"):
        key = row["map_id"]
        if key not in lookup or _identity(row) != (
            key,
            lookup[key].model,
            lookup[key].seed_index,
            lookup[key].parity,
        ):
            raise ValueError("Development summaries must join by exact map/model/seed/parity.")
        error_values = [
            _finite(row[f"development_{name}_error"]) for name in ("mean", "median", "maximum")
        ]
        if min(error_values) < 0 or max(error_values[:2]) > error_values[2]:
            raise ValueError("Nonnegative saved development summaries must not exceed maximum.")
        errors.append(DevelopmentError(key, error_values[0], error_values[1], error_values[2]))
    if len(errors) != 9 or {row.map_id for row in errors} != ids:
        raise ValueError("Require exactly nine uniquely ID-joined development summaries.")
    if any(sha256(run / name) != digest for name, digest in bindings.items()):
        raise ValueError("A report changed during loading; refuse inconsistent source records.")
    return SavedCompositionPlot(
        tuple(maps), tuple(selections), tuple(coverage), tuple(errors), bindings, frozen
    )


def _display_delta(value: float) -> str:
    if value == 0:
        return "0.000000"
    return f"{value:.2e}" if value < 0.5e-6 else f"{value:.6f}"


def _caption() -> str:
    return ""


def render_merfish_composition_information(root: Path, run: Path, profile: FigureProfile) -> int:
    """Export a frozen183-by-140mm three-panel layout after all source gates pass."""
    root, run = root.resolve(), run.resolve()
    if not run.is_relative_to(root / "runs/research"):
        raise ValueError("Require a saved research run inside the selected project.")
    saved = load_saved_composition_plot(run)
    if profile.max_height_mm < 140 or profile.preview_dpi != 450:
        raise ValueError("This layout requires a140-mm allowance and the450-dpi working profile.")
    selections = {row.scorer: row for row in saved.selections}
    coverage = {row.map_id: row for row in saved.coverage}
    errors = {row.map_id: row for row in saved.errors}
    differences = np.array(
        [
            [row.losses[j] - selections[name].minimum for j, name in enumerate(SCORERS)]
            for row in saved.scores
        ]
    )
    if not np.isfinite(differences).all() or np.any(differences < 0):
        raise ValueError("Saved-minus-own-minimum display deltas must be finite/nonnegative.")
    labels = [
        (
            "Identity"
            if row.model == "identity"
            else f"{row.model.capitalize()} {row.seed_index} ({'−' if row.parity < 0 else '+'})"
        )
        for row in saved.scores
    ]
    output = next_artifact_path(root, "figures", "merfish_composition_information")
    entry = Path(__file__).resolve()
    sources = [run / name for name in SOURCE_FILES]
    metadata = {
        "dataset_kind": "one natural MERFISH pair; ordinary fixed-map composition diagnostic",
        "repeat_unit": "one pair; nine map records and thirteen correlated prior reference points",
        "sample_size": 1,
        "metrics": "saved own-minimum loss deltas; directional receiver coverage; saved mean error",
        "statistics": (
            "18 arithmetic display deltas,18 saved coverages,nine saved means; noCI/p/refit"
        ),
        "data_selection": "all nine original records,both scorers,all483 gene channels",
        "transforms": "display delta=loss−saved own minimum only; no null subtraction in selection",
        "axes_units": "a unitless loss difference; b fraction0..1; c error/target-frame diagonal",
        "source_run": run.relative_to(root).as_posix(),
        "saved_source_hashes": saved.source_hashes,
        "pre_evaluation_frozen_hashes": saved.frozen_hashes,
        "map_order": [row.map_id for row in saved.scores],
        "gene_channels": 483,
        "independent_validation": False,
        "caption": _caption(),
    }
    with mpl.rc_context():
        set_publication_style(profile)
        figure, axes = plt.subplots(
            1,
            3,
            figsize=(profile.double_width_mm / 25.4, 140 / 25.4),
            gridspec_kw={"width_ratios": (1.55, 1, 1)},
            sharey=True,
            layout="constrained",
        )
        try:
            vmax = float(differences.max()) if np.any(differences > 0) else 1.0
            image = axes[0].imshow(differences, cmap="cividis", vmin=0, vmax=vmax, aspect="auto")
            for i, row in enumerate(saved.scores):
                for j, name in enumerate(SCORERS):
                    text = _display_delta(float(differences[i, j]))
                    if row.map_id in selections[name].selected_ids:
                        text += "*"
                    axes[0].text(
                        j,
                        i,
                        text,
                        ha="center",
                        va="center",
                        fontsize=profile.tick_font_pt,
                        color="white" if differences[i, j] < 0.5 * vmax else "black",
                    )
            axes[0].set_xticks(range(2), ("Observed\ncomposition", "Constant\ncomposition"))
            axes[0].set_yticks(range(9), labels)
            axes[0].set_xlabel("Ordinary scorer")
            axes[0].set_ylabel("Frozen map (original record order)")
            colorbar = figure.colorbar(
                image, ax=axes[0], orientation="horizontal", fraction=0.045, pad=0.085
            )
            colorbar.set_label("Loss − own saved minimum")
            rows = np.arange(9)
            axes[1].plot(
                [coverage[r.map_id].forward for r in saved.scores],
                rows - 0.12,
                "o",
                color="#0072B2",
                markersize=3.6,
                label="Forward (target)",
            )
            axes[1].plot(
                [coverage[r.map_id].reverse for r in saved.scores],
                rows + 0.12,
                "s",
                color="#D55E00",
                markersize=3.6,
                label="Reverse (source)",
            )
            axes[1].set_xlim(0, 1)
            axes[1].set_xticks([0, 0.5, 1])
            axes[1].set_xlabel("Receiver support covered\n(fraction)")
            axes[1].set_ylabel("Frozen map (shared order)")
            axes[1].legend(
                loc="lower center",
                bbox_to_anchor=(0.5, 1.025),
                frameon=False,
                fontsize=profile.tick_font_pt,
            )
            means = [errors[row.map_id].mean for row in saved.scores]
            axes[2].plot(means, rows, "o", color="black", markersize=3.6)
            axes[2].set_xlim(0, max(means) * 1.15 if max(means) > 0 else 1)
            axes[2].set_xlabel("Saved mean error /\ntarget-frame diagonal")
            axes[2].set_ylabel("Frozen map (shared order)")
            axes[2].xaxis.set_major_locator(MaxNLocator(4))
            axes[0].set_ylim(8.5, -0.5)
            for index, axis in enumerate(axes):
                if index:
                    axis.tick_params(axis="y", labelleft=False)
                panel = axis.text(
                    -0.15,
                    1.035,
                    chr(97 + index),
                    transform=axis.transAxes,
                    fontsize=profile.panel_font_pt,
                    fontweight="bold",
                    va="bottom",
                )
                panel.set_gid("panel_label")
            manifest = save_publication_figure(
                figure,
                output,
                root=root,
                figure_id="fig_merfish_composition_information",
                profile=profile,
                sources=[*sources, entry],
                plot_script=Path(__file__),
                metadata=metadata,
            )
        finally:
            plt.close(figure)
    write_artifact_metadata(root, output)
    record = _json(manifest)
    plot_rows = [
        {
            "map_id": row.map_id,
            "scorer": name,
            "saved_loss": row.losses[j],
            "saved_minimum": selections[name].minimum,
            "display_difference": float(differences[i, j]),
            "saved_selected_record": row.map_id in selections[name].selected_ids,
        }
        for i, row in enumerate(saved.scores)
        for j, name in enumerate(SCORERS)
    ]
    values_path = output / "plotted_loss_differences.csv"
    with values_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(plot_rows[0]))
        writer.writeheader()
        writer.writerows(plot_rows)
    record["outputs"][values_path.name] = sha256(values_path)
    for filename in SOURCE_FILES:
        destination = output / ("source_" + filename)
        shutil.copyfile(run / filename, destination)
        if sha256(destination) != saved.source_hashes[filename]:
            raise ValueError("A source report changed during export.")
        record["outputs"][destination.name] = sha256(destination)
    relative = entry.relative_to(root).as_posix()
    with zipfile.ZipFile(
        output / "code_and_style_snapshot.zip", "a", zipfile.ZIP_DEFLATED
    ) as archive:
        archive.write(entry, relative)
    record["archived_sources"].append(relative)
    for filename in ("run_metadata.json", "code_and_style_snapshot.zip"):
        record["outputs"][filename] = sha256(output / filename)
    manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    checks = preflight_manifest(manifest, root)
    states = [check.status for check in checks]
    state = "FAIL" if "FAIL" in states else "WARNING" if "WARNING" in states else "PASS"
    qa = output / "preflight.json"
    qa.write_text(
        json.dumps(
            {
                "status": state,
                "checks": [asdict(check) for check in checks],
                "scope": "saved-report export only; no scoring,fit or reevaluation",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    record["outputs"][qa.name] = sha256(qa)
    record["preflight_status"] = state
    manifest.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": state, "manifest": manifest.relative_to(root).as_posix()}))
    return int(record["status"] == "FAIL" or state == "FAIL")
