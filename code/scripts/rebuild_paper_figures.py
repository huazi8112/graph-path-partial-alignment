"""Plan or rebuild all seventeen paper figures from explicit scientific resources."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory

PACKAGE = Path(__file__).resolve().parents[2]
FIGURES = tuple([f"f{i}" for i in range(1, 5)] + [f"s{i}" for i in range(1, 14)])


@dataclass(frozen=True)
class FigureStep:
    """One explicit subprocess and, optionally, its generated prerequisite directory."""

    name: str
    script: str
    arguments: tuple[str, ...]
    interpreter: str = "figures"
    capture: str = ""


def plan_figures(
    figures: list[str],
    resources: Path,
    providers: Path,
    output: Path,
    mosta_run: str,
    merfish_verification_run: str = "runs/quality/merfish_complete_verification_001",
) -> list[FigureStep]:
    """Plan finite figure/preparation steps without opening data or running fits.

    S2/S3 share one exact-theory export. Native context is generated once for
    S9/S10/S12. All model-dependent figures require completed scientific outputs.
    """
    selected = set(figures)
    if not selected or not selected.issubset(FIGURES):
        raise ValueError("Select known main or supplementary figure identifiers.")
    for label, value in (("MOSTA", mosta_run), ("MERFISH verification", merfish_verification_run)):
        if Path(value).is_absolute() or ".." in Path(value).parts or "\\" in value or ":" in value:
            raise ValueError(f"The {label} run must be relative to the scientific resource root.")
    r, p, o = str(resources.resolve()), str(providers.resolve()), str(output.resolve())
    h5 = str(providers.resolve() / "data/raw/dlpfc/pair_151673_151674/151674_preprocessed.h5")
    common = ("--resource-root", r, "--output-root", o)
    public = (*common, "--provider-root", p)
    merfish = (*public, "--verification-run", merfish_verification_run)
    steps: list[FigureStep] = []
    if selected.intersection({"f1", "s6"}):
        steps.append(
            FigureStep(
                "prepare_workflow",
                "prepare_workflow_inputs.py",
                ("--h5", h5, *common),
                "inputs",
                "workflow",
            )
        )
    if selected.intersection({"s9", "s10", "s12"}):
        steps.append(
            FigureStep(
                "prepare_native_context",
                "prepare_natural_figure_context.py",
                ("--provider-root", p, "--output-root", o),
                "inputs",
                "native_context",
            )
        )
    if "s11" in selected:
        steps.append(
            FigureStep(
                "prepare_xenium_coverage", "prepare_xenium_coverage.py", common, capture="coverage"
            )
        )
    routes: dict[str, tuple[str, tuple[str, ...]]] = {
        "f1": ("rebuild_workflow_figure.py", (*common, "--prepared-inputs", "{workflow}")),
        "f2": ("rebuild_main_scale_figure.py", common),
        "f3": ("rebuild_controlled_results_figure.py", public),
        "f4": ("rebuild_merfish_results_figure.py", merfish),
        "s1": ("rebuild_workflow_control.py", ("--h5", h5, "--output-root", o)),
        "s4": ("rebuild_endpoint_supplement.py", public),
        "s5": ("rebuild_retained_controls.py", common),
        "s6": ("rebuild_bilateral_controls.py", (*common, "--workflow-inputs", "{workflow}")),
        "s7": ("rebuild_common_baseline_supplement.py", merfish),
        "s8": ("rebuild_merfish_supplement.py", (*merfish, "--figure", "s8")),
        "s11": (
            "rebuild_xenium_coverage.py",
            ("--prepared-inputs", "{coverage}", "--output-root", o),
        ),
        "s13": ("rebuild_merfish_supplement.py", (*merfish, "--figure", "s13")),
    }
    for name in FIGURES:
        if name in {"s2", "s3"}:
            if name == "s2" and selected.intersection({"s2", "s3"}):
                steps.append(FigureStep("s2_s3", "rebuild_theory_figures.py", ("--output-root", o)))
        elif name == "s9":
            natural = tuple(x for x in ("s9", "s10", "s12") if x in selected)
            if natural:
                steps.append(
                    FigureStep(
                        "natural_supplement",
                        "rebuild_natural_supplement.py",
                        (
                            *common,
                            "--context",
                            "{native_context}",
                            "--mosta-run",
                            mosta_run,
                            "--figures",
                            *natural,
                        ),
                    )
                )
        elif name not in {"s10", "s12"} and name in selected:
            script, arguments = routes[name]
            steps.append(FigureStep(name, script, arguments))
    return steps


def run_step(command: list[str], log: Path, timeout: float) -> list[dict[str, Any]]:
    """Run one checked subprocess, retain failure output, and parse compact JSON receipts."""
    try:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            cwd=PACKAGE,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        parts = ["TimeoutExpired\n"]
        for value in (error.stdout, error.stderr):
            if value is not None:
                parts.append(
                    value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value
                )
        log.write_text("".join(parts), encoding="utf-8")
        raise RuntimeError("Figure subprocess timed out; retained log: " + str(log)) from error
    log.write_text(result.stdout + result.stderr, encoding="utf-8")
    records: list[dict[str, Any]] = []
    for line in result.stdout.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            records.append(value)
    if result.returncode or any(row.get("status") == "FAIL" for row in records):
        raise RuntimeError("Figure subprocess failed; retained log: " + str(log))
    return records


def main() -> int:
    """Select explicit resources/interpreters; no download or model fitting is launched."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--provider-root", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--inputs-python", default=sys.executable)
    parser.add_argument("--figures", nargs="+", choices=FIGURES, default=list(FIGURES))
    parser.add_argument("--mosta-run", default="runs/research/mosta_path_diagnostic_001")
    parser.add_argument(
        "--merfish-verification-run", default="runs/quality/merfish_complete_verification_001"
    )
    parser.add_argument("--timeout-seconds", type=float, default=900)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive.")
    providers = args.provider_root or args.resource_root
    steps = plan_figures(
        args.figures,
        args.resource_root,
        providers,
        args.output_root,
        args.mosta_run,
        args.merfish_verification_run,
    )
    if args.plan:
        print(
            json.dumps(
                {"execution": "not_started", "steps": [asdict(step) for step in steps]}, indent=2
            )
        )
        return 0
    batch = new_artifact_directory(args.output_root.resolve(), "quality", "paper_figure_rebuild")
    captured: dict[str, str] = {}
    results: list[dict[str, Any]] = []
    success = False
    try:
        for step in steps:
            python = args.inputs_python if step.interpreter == "inputs" else sys.executable
            arguments = [item.format(**captured) for item in step.arguments]
            command = [
                python,
                "-B",
                "-X",
                "utf8",
                str(PACKAGE / "code/scripts" / step.script),
                *arguments,
            ]
            records = run_step(command, batch / (step.name + ".log"), args.timeout_seconds)
            if step.capture:
                field = "context" if step.capture == "native_context" else "run"
                matches = [row[field] for row in records if isinstance(row.get(field), str)]
                if len(matches) != 1:
                    raise ValueError("Preparation did not report exactly one generated directory.")
                target = Path(matches[0]).resolve()
                if not target.is_relative_to(args.output_root.resolve()) or not target.is_dir():
                    raise ValueError("Preparation output is outside the selected output root.")
                if step.capture == "native_context":
                    target = target / "native_context.npz"
                captured[step.capture] = str(target)
            results.append({"step": step.name, "records": records})
            print(json.dumps({"step": step.name, "execution": "completed"}), flush=True)
        success = True
    finally:
        (batch / "execution.json").write_text(
            json.dumps(
                {
                    "execution": "COMPLETE" if success else "FAIL",
                    "steps": results,
                    "new_model_fits": 0,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
