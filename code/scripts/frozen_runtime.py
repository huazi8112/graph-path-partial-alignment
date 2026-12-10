"""Local path and task adapter for source-only historical experiment entrypoints.

Source, configuration, external resources and new outputs have distinct roots.
No ancestor working project or user-profile environment is searched for inputs.
The task runner only executes a task after an explicit ``--task`` selection.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

RUN_DIRECTORIES: dict[str, str] = {
    "bioinformatics_phase1/bind_assets.py": "runs/quality/bioinformatics_phase1_001",
    "bioinformatics_phase1/screen_paths.py": "runs/quality/bioinformatics_phase1_001",
    "bioinformatics_phase1/verify_screen.py": "runs/quality/bioinformatics_phase1_001",
    "bioinformatics_phase2_exposure/bilinear_au"
    + "dit.py": "runs/quality/bioinformatics_phase2_exposur"
    + "e_001",
    "bioinformatics_phase2_exposure/prepare_pan"
    + "els.py": "runs/quality/bioinformatics_phase2_exposur"
    + "e_001",
    "bioinformatics_phase2_exposure/run_panels."
    + "py": "runs/quality/bioinformatics_phase2_exposur"
    + "e_001",
    "bioinformatics_phase2_exposure/stationarit"
    + "y_audit.py": "runs/quality/bioinformatics_phase2_exposur"
    + "e_001",
    "bioinformatics_phase2_exposure/verify_bili"
    + "near.py": "runs/quality/bioinformatics_phase2_exposur"
    + "e_001",
    "bioinformatics_phase2_native/run_native.py": "runs/quality/bioinformatics_phase2_native_"
    + "001",
    "bioinformatics_phase2_technical/fit_cases."
    + "py": "runs/quality/bioinformatics_phase2_technic"
    + "al_001",
    "bioinformatics_phase2_technical/prepare_ca"
    + "ses.py": "runs/quality/bioinformatics_phase2_technic"
    + "al_001",
    "bioinformatics_phase2_technical/score_case"
    + "s.py": "runs/quality/bioinformatics_phase2_technic"
    + "al_001",
    "bioinformatics_phase2_technical/summarize."
    + "py": "runs/quality/bioinformatics_phase2_technic"
    + "al_001",
    "dlpfc_cross_section_path_intervention/run_"
    + "path_intervention.py": "runs/research/dlpfc_cross_section_path_int"
    + "ervention_001",
    "dlpfc_cross_section_path_intervention/veri"
    + "fy_regional_scores.py": "runs/research/dlpfc_cross_section_path_int"
    + "ervention_001",
    "dlpfc_endpoint_scale/run_endpoint_scale.py": "runs/research/dlpfc_endpoint_scale_002",
    "dlpfc_endpoint_scale/verify_endpoint_scale" + ".py": "runs/research/dlpfc_endpoint_scale_002",
    "dlpfc_expression_error_decomposition/decom"
    + "pose_expression_error.py": "runs/quality/dlpfc_expression_error_decomp"
    + "osition_001",
    "dlpfc_path_exposed_expression_audit/score_"
    + "expression_transfer.py": "runs/research/dlpfc_path_exposed_expressio"
    + "n_audit_001",
    "dlpfc_path_exposed_expression_audit/verify"
    + "_expression_scores.py": "runs/research/dlpfc_path_exposed_expressio"
    + "n_audit_001",
    "merfish_landmark_sharp_uncertainty/verify_"
    + "reversal_witnesses.py": "runs/quality/merfish_landmark_sharp_uncert"
    + "ainty_001",
    "mosta_input_intake/download_mosta_inputs.p" + "y": "runs/quality/mosta_input_intake_001",
    "mosta_input_intake/verify_mosta_inputs.py": "runs/quality/mosta_input_intake_001",
    "mosta_path_diagnostic/verify_saved_results" + ".py": "runs/research/mosta_path_diagnostic_002",
    "other/draw_certified_workflow.py": "runs/figures/other/paper2_certified_workfl" + "ow_007",
    "other/draw_editorial_figures.py": "runs/figures/other/paper2_editorial_figure" + "s_001",
    "other/draw_experiment_figures.py": "runs/figures/other/paper2_experiment_figur" + "es_001",
    "other/draw_workflow_figures.py": "runs/figures/other/paper2_workflow_figures" + "_001",
    "other/plot_aggregate_diagnostics.py": "runs/figures/other/natural_aggregate_diagn"
    + "ostics_001",
    "other/plot_dlpfc_spatial.py": "runs/figures/other/dlpfc_spatial_readout_0" + "01",
    "other/plot_visium_alignment.py": "runs/figures/other/manuscript_title_free_f" + "igures_001",
    "other/render_controlled_bubble_figure.py": "runs/figures/other/main_controlled_bubble_"
    + "003",
    "other/render_merfish_pastel_predictions.py": "runs/figures/other/main_merfish_pastel_pre"
    + "dictions_004",
    "other/render_open_controlled_figure.py": "runs/figures/other/main_controlled_open_00" + "2",
    "other/render_traced_theory_figure.py": "runs/figures/other/main_theory_trace_007",
    "xenium_objective_witness/verify_exact_witn"
    + "ess.py": "runs/quality/xenium_objective_witness_001",
    "xenium_observed_feature_transfer/score_fea"
    + "tures.py": "runs/quality/xenium_observed_feature_trans"
    + "fer_001",
    "xenium_serial_external_validation/audit_pu"
    + "blished_rois.py": "runs/research/xenium_serial_external_valid"
    + "ation_001",
    "xenium_serial_external_validation/run_comp"
    + "onent_followup.py": "runs/research/xenium_serial_external_valid"
    + "ation_001",
    "xenium_serial_external_validation/run_roi_"
    + "structural_controls.py": "runs/research/xenium_serial_external_valid"
    + "ation_001",
    "xenium_serial_external_validation/run_seal"
    + "ed_structural_control.py": "runs/research/xenium_serial_external_valid"
    + "ation_001",
    "xenium_serial_external_validation/verify_e"
    + "xternal_validation.py": "runs/research/xenium_serial_external_valid"
    + "ation_001",
    "xenium_serial_path_exposure/source_snapsho"
    + "t.py": "runs/research/xenium_serial_path_exposure_"
    + "001",
    "xenium_serial_path_exposure/verify_saved_e"
    + "xposure.py": "runs/research/xenium_serial_path_exposure_"
    + "001",
}
SOURCE_FILES: dict[str, str] = {
    run + "/" + Path(task).name: "code/scripts/frozen/" + task
    for task, run in RUN_DIRECTORIES.items()
}
DEPENDENCIES = {
    "bioinformatics_phase2_exposure": ("bioinformatics_phase2_technical",),
    "bioinformatics_phase2_native": ("bioinformatics_phase2_technical",),
    "dlpfc_cross_section_path_intervention": ("dlpfc_endpoint_scale",),
    "dlpfc_expression_error_decomposition": ("dlpfc_path_exposed_expression_audit",),
}


def package_root(source: Path) -> Path:
    """Find the nearest package marker and reject an incomplete nested package."""
    for parent in source.resolve().parents:
        if (parent / "pyproject.toml").is_file():
            if not (parent / "code/src").is_dir():
                raise FileNotFoundError("The nearest package is missing code/src.")
            return parent
    raise FileNotFoundError("No package pyproject.toml was found above the selected source.")


def _root_setting(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else default.resolve()


def _inside(root: Path, relative: str | Path) -> Path:
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError("A task-relative path escapes its selected root.")
    return target


@dataclass(frozen=True)
class FrozenContext:
    """Explicit source/resource/output roots for one relocated entrypoint."""

    package: Path
    resource_root: Path
    output_root: Path
    group: str
    task: str

    def source_group(self, group: str) -> Path:
        """Return code only; never import a source file from a result directory."""
        directory = _inside(self.package / "code/scripts/frozen", group)
        if not directory.is_dir():
            raise FileNotFoundError(f"Required frozen source group is absent: {group}")
        return directory

    def run_directory(self) -> Path:
        """Return the logical output run path without creating it during import."""
        return _inside(self.output_root, RUN_DIRECTORIES[self.task])

    def prepare_output(self) -> None:
        """Create the output parent only; individual scripts retain overwrite checks."""
        target = self.run_directory()
        if target.is_relative_to(self.package / "code"):
            raise ValueError("Frozen tasks must not write into source directories.")
        target.mkdir(parents=True, exist_ok=True)


def bootstrap(source: str | Path) -> FrozenContext:
    """Configure import search paths without creating files or fitting a model."""
    path = Path(source).resolve()
    package = package_root(path)
    task = path.relative_to(package / "code/scripts/frozen").as_posix()
    if task not in RUN_DIRECTORIES:
        raise ValueError(f"Unregistered frozen task: {task}")
    group = path.parent.name
    context = FrozenContext(
        package,
        _root_setting("PAPER_RESOURCE_ROOT", package),
        _root_setting("PAPER_OUTPUT_ROOT", package),
        group,
        task,
    )
    directories = [context.source_group(group)]
    directories.extend(context.source_group(name) for name in DEPENDENCIES.get(group, ()))
    directories.extend([package / "code/scripts", package / "code/src"])
    qa = package / "code/scripts/figure_qa"
    if qa.is_dir():
        directories.append(qa)
    for directory in reversed(directories):
        value = str(directory)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
    return context


def source_file(path: str | Path) -> Path:
    """Map a historical source address to its reviewed relocated code member."""
    package = package_root(Path(__file__))
    candidate = Path(path).resolve()
    roots = [package, _root_setting("PAPER_OUTPUT_ROOT", package)]
    for root in roots:
        if candidate.is_relative_to(root):
            relative = candidate.relative_to(root).as_posix()
            if relative in SOURCE_FILES:
                return _inside(package, SOURCE_FILES[relative])
    if candidate.is_relative_to(package / "code") and candidate.is_file():
        return candidate
    raise FileNotFoundError("The historical source has no relocated source-only member.")


def input_path(value: Any) -> Any:
    """Resolve a read-only filesystem input, leaving file-like objects unchanged.

    New outputs take precedence over an explicitly selected resource tree. Code
    and initialization config.json seeds use this package; prepared effective
    configurations prefer the selected run. Missing inputs fail with preparation
    guidance; no download or ancestor fallback is attempted.
    """
    if not isinstance(value, (str, Path)):
        return value
    package = package_root(Path(__file__))
    output = _root_setting("PAPER_OUTPUT_ROOT", package)
    resource = _root_setting("PAPER_RESOURCE_ROOT", package)
    path = Path(value).resolve()
    logical = None
    for root in (output, package):
        if path.is_relative_to(root):
            logical = path.relative_to(root)
            break
    if logical is None:
        if path.is_relative_to(resource) and path.exists():
            return path
        raise FileNotFoundError("Input is outside the selected package/resource/output roots.")
    relocated = SOURCE_FILES.get(logical.as_posix())
    if relocated is not None:
        candidate = _inside(package, relocated)
        if not candidate.is_file():
            raise FileNotFoundError("A required relocated source is missing.")
        return candidate
    if logical.parts and logical.parts[0] == "code":
        candidate = _inside(package, logical)
        if candidate.exists():
            return candidate
    selected = os.environ.get("PAPER_FROZEN_TASK", "")
    explicit = os.environ.get("PAPER_FROZEN_CONFIG")
    if (
        explicit
        and RUN_DIRECTORIES.get(selected) == logical.parent.as_posix()
        and logical.name in {"config.json", "effective_config.json"}
    ):
        candidate = Path(explicit).resolve()
        if not candidate.is_file():
            raise FileNotFoundError("The explicitly selected --config file is missing.")
        return candidate
    template = None
    for task, run in RUN_DIRECTORIES.items():
        if logical.parent.as_posix() != run or logical.name not in {
            "config.json",
            "effective_config.json",
        }:
            continue
        candidate = package / "code/configs/frozen" / Path(task).parent / logical.name
        if candidate.is_file():
            template = candidate
            break
    # A seed must remain independent of a conflicting file already at its destination.
    if template is not None and logical.name == "config.json":
        return template
    candidate = _inside(output, logical)
    if candidate.exists():
        return candidate
    if path.exists():
        return path
    candidate = _inside(resource, logical)
    if candidate.exists():
        return candidate
    if template is not None:
        return template
    provider = _provider_path(package, logical)
    if provider is not None:
        return provider
    raise FileNotFoundError(
        f"Required input is not bundled: {logical.as_posix()}. "
        "Prepare it locally or select an explicit --resource-root with the same relative layout."
    )


def _provider_path(package: Path, logical: Path) -> Path | None:
    """Read only declared provider paths from an explicit separate raw-data root.

    This supports a fresh derived-resource tree without making the author's
    historical runs available as fallback inputs. Provider identities are checked
    by preparation stages; this resolver never grants access to unlisted files.
    """
    value = os.environ.get("PAPER_PROVIDER_ROOT")
    if not value:
        return None
    manifest = json.loads((package / "code/configs/data_sources.json").read_text("utf-8"))
    names = {row["path"] for row in manifest["files"]}
    relative = logical.as_posix()
    if relative not in names and not any(name.startswith(relative + "/") for name in names):
        return None
    candidate = _inside(Path(value).resolve(), logical)
    return candidate if candidate.exists() else None


def input_exists(value: Any) -> bool:
    """Check an optional read input using the same explicit roots as input_path."""
    try:
        path = input_path(value)
    except FileNotFoundError:
        return False
    return bool(path.exists())


def optional_input(value: Any) -> Any:
    """Resolve an existing optional input without treating absence as an error."""
    try:
        return input_path(value)
    except FileNotFoundError:
        return value


def input_glob(directory: Path, pattern: str = "*") -> Iterator[Path]:
    """Enumerate explicit inputs while retaining logical relative seal addresses."""
    actual = Path(input_path(directory))
    provider_value = os.environ.get("PAPER_PROVIDER_ROOT")
    provider = Path(provider_value).resolve() if provider_value else None
    for path in actual.glob(pattern):
        if provider is not None and path.is_relative_to(provider):
            package = package_root(Path(__file__))
            if _provider_path(package, path.relative_to(provider)) is None:
                continue
        yield directory / path.relative_to(actual)


def main() -> int:
    """List/describe local task paths, or explicitly execute one selected task."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List tasks without importing them")
    parser.add_argument("--task", choices=sorted(RUN_DIRECTORIES))
    parser.add_argument("--describe", action="store_true", help="Print paths without executing")
    parser.add_argument("--resource-root", type=Path)
    parser.add_argument("--provider-root", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    package = package_root(Path(__file__))
    if args.list:
        print(json.dumps(sorted(RUN_DIRECTORIES), indent=2))
        return 0
    if not args.task:
        parser.error("Select --list or --task. No experiment is run by default.")
    for name, value in (
        ("PAPER_RESOURCE_ROOT", args.resource_root),
        ("PAPER_PROVIDER_ROOT", args.provider_root),
        ("PAPER_OUTPUT_ROOT", args.output_root),
        ("PAPER_FROZEN_CONFIG", args.config),
    ):
        if value is not None:
            os.environ[name] = str(value.resolve())
    os.environ["PAPER_FROZEN_TASK"] = args.task
    target = _inside(package / "code/scripts/frozen", args.task)
    context = bootstrap(target)
    if args.describe:
        print(
            json.dumps(
                {
                    "task": args.task,
                    "package": str(context.package),
                    "resources": str(context.resource_root),
                    "output": str(context.run_directory()),
                    "execution": "not_started",
                },
                indent=2,
            )
        )
        return 0
    context.prepare_output()
    arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
    sys.argv = [str(target), *arguments]
    runpy.run_path(str(target), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
