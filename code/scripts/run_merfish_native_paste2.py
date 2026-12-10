"""One cached-native PASTE2-model baseline with one shared GLM-PCA fit."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import shutil
import subprocess
import sys
import time
import traceback
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from scipy.sparse import load_npz  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.native_paste2_pipeline import (  # noqa: E402
    fit_native_paste2,
    prepare_native_representation,
)
from paper2_alignment.p11_baselines import load_paste2  # noqa: E402
from paper2_alignment.runtime_dependencies import (  # noqa: E402
    paste2_source_identity,
    require_runtime,
)
from paper2_alignment.weighted_baseline_transport import partial_transport  # noqa: E402
from run_merfish_complete_baselines import (  # noqa: E402
    evaluate_saved_plans,
    read_json,
    terminal_status,
    write_csv,
    write_json,
)
from run_research import ResourceMonitor  # noqa: E402

CONFIG = ROOT / "code/configs/merfish_native_paste2_v1.json"


def preprocess(run: Path, cfg: dict[str, Any]) -> None:
    """Native feature extraction only; the intercept returns no fitted coupling."""
    with np.load(run / "inputs/source_atoms.npz", allow_pickle=False) as source:
        x, a, genes = source["coordinates"], source["capacities"], source["gene_ids"]
    with np.load(run / "inputs/target_atoms.npz", allow_pickle=False) as target:
        y, b = target["coordinates"], target["capacities"]
        if not np.array_equal(genes, target["gene_ids"]):
            raise ValueError("Gene identity/order differs between frozen atoms.")
    sx, sy = (load_npz(run / f"inputs/{side}_counts.npz") for side in ("source", "target"))
    prepared = prepare_native_representation(
        sx, sy, x, y, tuple(map(str, genes)), ROOT, cfg, a=a, b=b
    )
    arrays = {
        name: prepared[name]
        for name in (
            "M",
            "Dx",
            "Dy",
            "a",
            "b",
            "captured_initial_plan",
            "factors",
            "loadings",
            "deviance_trace",
        )
    }
    arrays["gene_ids"] = np.asarray(prepared["genes"])
    for name in ("coef_x", "coef_z"):
        if prepared[name] is not None:
            arrays[name] = prepared[name]
    np.savez_compressed(run / "preprocess/native_representation.npz", **arrays)
    write_json(run / "preprocess/metadata.json", prepared["metadata"])
    write_json(run / "preprocess/provenance.json", prepared["provenance"])
    np.savez_compressed(
        run / "inputs/common_inputs.npz",
        expression=prepared["M"],
        dx=prepared["Dx"],
        dy=prepared["Dy"],
        source_coordinates=x,
        target_coordinates=y,
        a=a,
        b=b,
        gene_ids=genes,
    )
    previous = ROOT / cfg["baseline_run"]
    initial_dir = run / "initializations"
    initial_dir.mkdir()
    for track, mass in cfg["tracks"].items():
        path = previous / f"initializations/{track}.npz"
        with np.load(path, allow_pickle=False) as data:
            starts = {name: data[name] for name in cfg["starts"]}
        result = partial_transport(prepared["M"], a, b, mass, ROOT, cfg)
        starts["expression_ot"] = result.pop("plan")
        np.savez_compressed(initial_dir / f"{track}.npz", **starts)
        if any(not np.isfinite(plan).all() or np.any(plan < 0) for plan in starts.values()):
            raise ValueError("Invalid initial mass array saved; no clipping or replacement.")
        write_json(
            initial_dir / f"{track}.json",
            {
                "native_expression_lp": result,
                "other_four_initials": (
                    "Byte-value copies from frozen prior plans; "
                    "expressionOT alone recomputed with nativeM"
                ),
            },
        )


def stage_worker(run: Path, stage: str) -> int:
    cfg = read_json(run / "effective_config.json")
    directory = run / "preprocess" if stage == "preprocess" else run / "cases" / stage
    started = time.perf_counter()
    try:
        with ResourceMonitor() as monitor:
            if stage == "preprocess":
                preprocess(run, cfg)
            else:
                case = next(
                    item for item in read_json(run / "cases.json") if item["case_id"] == stage
                )
                with np.load(
                    run / "preprocess/native_representation.npz", allow_pickle=False
                ) as data:
                    values = {key: data[key] for key in ("M", "Dx", "Dy", "a", "b")}
                with np.load(
                    run / f"initializations/{case['track']}.npz", allow_pickle=False
                ) as data:
                    starts = {name: data[name] for name in cfg["starts"]}
                result = fit_native_paste2(
                    values["M"],
                    values["Dx"],
                    values["Dy"],
                    values["a"],
                    values["b"],
                    case["nominal_mass"],
                    starts,
                    ROOT,
                    cfg,
                )
                plan = result.pop("plan")
                native = result.pop("native_plans")
                np.savez_compressed(
                    directory / "plans.npz",
                    selected=plan,
                    **{"native_" + name: value for name, value in native.items()},
                )
                if not np.isfinite(plan).all() or np.any(plan < 0):
                    raise ValueError("Selected non-probability coupling saved without clipping.")
                write_json(directory / "result.json", result)
        write_json(
            directory / "resources.json",
            {
                "seconds": time.perf_counter() - started,
                "sampled_peak_rss_mib": monitor.peak / 2**20,
            },
        )
        write_json(
            directory / "status.json",
            {"execution": "PASS", "stage": stage, "scientific_validation": False},
        )
        return 0
    except Exception as error:
        write_json(
            directory / "failure.json", {"error": str(error), "traceback": traceback.format_exc()}
        )
        write_json(
            directory / "status.json", {"execution": "FAIL", "stage": stage, "error": str(error)}
        )
        return 1


def launch_stage(run: Path, stage: str, timeout: float) -> dict[str, Any]:
    directory = run / "preprocess" if stage == "preprocess" else run / "cases" / stage
    started = time.perf_counter()
    process: subprocess.Popen[bytes] | None = None
    code: int | None = None
    timed_out = False
    error_text = None
    try:
        with (directory / "worker.log").open("xb") as stream:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--run-directory",
                    str(run),
                    "--stage",
                    stage,
                ],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                process.kill()
                code = process.wait()
                timed_out = True
    except (OSError, subprocess.SubprocessError) as error:
        error_text = f"{type(error).__name__}: {error}"
        if process is not None:
            if process.poll() is None:
                process.kill()
            code = process.wait()
    record = {
        "case_id": stage,
        "returncode": code,
        "timed_out": timed_out,
        "supervisor_error": error_text,
        "seconds": time.perf_counter() - started,
    }
    write_json(directory / "supervisor.json", record)
    print(str({"terminal_stage": stage, "returncode": code, "timed_out": timed_out}), flush=True)
    return record


def stage_allowed(directory: Path, record: dict[str, Any]) -> bool:
    """A saved worker PASS alone cannot certify process completion."""
    return terminal_status(directory, record)["execution"] == "PASS"


def prepare_sources(run: Path, cfg: dict[str, Any]) -> None:
    previous = ROOT / cfg["baseline_run"]
    frozen = read_json(previous / "plans_frozen.json")
    inputs = run / "inputs"
    inputs.mkdir()
    bindings = {}
    for name in (
        "source_counts.npz",
        "target_counts.npz",
        "source_atoms.npz",
        "target_atoms.npz",
        "coarsening_diagnostics.json",
    ):
        path = previous / "inputs" / name
        if sha256(path) != frozen[f"inputs/{name}"]:
            raise ValueError("Prior atom identity changed: " + name)
        shutil.copy2(path, inputs / name)
        bindings[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)}
    for track in cfg["tracks"]:
        path = previous / f"initializations/{track}.npz"
        if sha256(path) != frozen[f"initializations/{track}.npz"]:
            raise ValueError("Prior initial-plan identity changed.")
        bindings[track] = {"path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)}
    frame = previous / "frame_metadata.json"
    if sha256(frame) != frozen[frame.name]:
        raise ValueError("Original frame metadata changed.")
    shutil.copy2(frame, run / frame.name)
    write_json(run / "input_bindings.json", bindings)
    sources = [
        Path(__file__),
        CONFIG,
        ROOT / "code/scripts/Start-Research.ps1",
        ROOT / "code/scripts/run_merfish_complete_baselines.py",
        ROOT / "code/scripts/project_runtime.py",
        ROOT / "code/scripts/run_research.py",
        ROOT / "code/src/paper2_alignment/native_paste2_pipeline.py",
        ROOT / "code/tests/test_native_paste2_pipeline.py",
        ROOT / "code/tests/test_merfish_native_runner.py",
        ROOT / "code/src/paper2_alignment/weighted_baseline_transport.py",
        ROOT / "code/src/paper2_alignment/transport_landmark_evaluation.py",
        ROOT / "code/src/paper2_alignment/p11_baselines.py",
        ROOT / "code/src/paper2_alignment/runtime_dependencies.py",
    ]
    sources.extend(ROOT / relative for relative in paste2_source_identity(ROOT))
    write_json(
        run / "source_binding.json",
        {path.relative_to(ROOT).as_posix(): sha256(path) for path in sources},
    )
    with zipfile.ZipFile(run / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, path.relative_to(ROOT).as_posix())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path)
    parser.add_argument("--check-runtime", action="store_true")
    parser.add_argument("--stage", default="")
    args = parser.parse_args()
    if args.check_runtime:
        _, provenance = load_paste2(ROOT)
        print(json.dumps({"runtime": "PASS", "provenance": provenance}, sort_keys=True))
        return 0
    if args.run_directory is None:
        parser.error("--run-directory is required unless --check-runtime is used")
    require_runtime("paste2")
    paste2_source_identity(ROOT)
    run = args.run_directory.resolve()
    if not run.is_relative_to(ROOT / "runs/research"):
        raise ValueError("Use the selected project research directory.")
    if args.stage:
        return stage_worker(run, args.stage)
    if not (run / "run_metadata.json").exists() or (run / "effective_config.json").exists():
        raise ValueError("Use a new allocated native-model run; refuse overwriting.")
    logging.basicConfig(
        filename=run / "execution.log",
        level=logging.INFO,
        encoding="utf-8",
        format="%(asctime)s %(levelname)s %(message)s",
    )
    started = time.perf_counter()
    try:
        cfg = read_json(CONFIG)
        write_json(run / "effective_config.json", cfg)
        write_json(
            run / "environment.json",
            {
                "python": sys.version,
                "platform": platform.platform(),
                "numpy": version("numpy"),
                "scipy": version("scipy"),
                "note": (
                    "Exact native cached sources/dependency identities "
                    "also in preprocessing provenance"
                ),
            },
        )
        prepare_sources(run, cfg)
        (run / "preprocess").mkdir()
        logging.info("PHASE1 launch exactlyone native sharedGLMPCA extraction, no reference read")
        before = launch_stage(run, "preprocess", cfg["preprocess_timeout_seconds"])
        if not stage_allowed(run / "preprocess", before):
            raise RuntimeError(
                "Native preprocessing did not complete; preserve failure without retry."
            )
        cases = [
            {
                "case_id": f"{track}_paste2_native_model",
                "track": track,
                "method": "paste2_native_model",
                "nominal_mass": mass,
            }
            for track, mass in cfg["tracks"].items()
        ]
        write_json(run / "cases.json", cases)
        (run / "cases").mkdir()
        for case in cases:
            (run / "cases" / case["case_id"]).mkdir()
        logging.info("PHASE2 same native representation reused for both suppliedmass cases")
        with ThreadPoolExecutor(max_workers=cfg["workers"]) as executor:
            futures = [
                executor.submit(launch_stage, run, case["case_id"], cfg["worker_timeout_seconds"])
                for case in cases
            ]
            terminal = [future.result() for future in as_completed(futures)]
        write_json(run / "terminal_cases.json", terminal)
        terminal_by_id = {item["case_id"]: item for item in terminal}
        catalog, results = [], []
        for track in cfg["tracks"]:
            for name in cfg["starts"]:
                catalog.append(
                    {
                        "plan_id": f"{track}_initial_{name}",
                        "kind": "initial",
                        "track": track,
                        "method": name,
                        "case_id": None,
                        "path": f"initializations/{track}.npz",
                        "key": name,
                    }
                )
        for case in cases:
            directory = run / "cases" / case["case_id"]
            state = terminal_status(directory, terminal_by_id[case["case_id"]])
            if state["execution"] == "PASS":
                result = read_json(directory / "result.json")
                catalog.append(
                    {
                        "plan_id": case["case_id"],
                        "kind": "selected",
                        "track": case["track"],
                        "method": case["method"],
                        "case_id": case["case_id"],
                        "path": f"cases/{case['case_id']}/plans.npz",
                        "key": "selected",
                    }
                )
                for tied in result["tied_incumbents"]:
                    kind, name = tied["kind"], tied["start"]
                    catalog.append(
                        {
                            "plan_id": f"{case['case_id']}_tied_{kind}_{name}",
                            "kind": "tied",
                            "track": case["track"],
                            "method": case["method"],
                            "case_id": case["case_id"],
                            "path": (
                                f"initializations/{case['track']}.npz"
                                if kind == "initial"
                                else f"cases/{case['case_id']}/plans.npz"
                            ),
                            "key": name if kind == "initial" else "native_" + name,
                        }
                    )
                scalars = {
                    key: value
                    for key, value in result.items()
                    if isinstance(value, (str, bool, int, float)) or value is None
                }
                results.append(
                    {
                        **case,
                        "execution": "PASS",
                        **scalars,
                        **read_json(directory / "resources.json"),
                    }
                )
            else:
                results.append(
                    {
                        **case,
                        "execution": state["execution"],
                        "error": state.get("error", "See failed worker"),
                    }
                )
        write_csv(run / "case_results.csv", results)
        write_json(run / "plan_catalog.json", catalog)
        files = [
            path
            for folder in ("inputs", "preprocess", "initializations", "cases")
            for path in (run / folder).rglob("*")
            if path.is_file()
        ]
        files.extend(
            run / name
            for name in (
                "effective_config.json",
                "source_binding.json",
                "source_snapshot.zip",
                "input_bindings.json",
                "frame_metadata.json",
                "cases.json",
                "terminal_cases.json",
                "case_results.csv",
                "plan_catalog.json",
            )
        )
        write_json(
            run / "plans_frozen.json",
            {path.relative_to(run).as_posix(): sha256(path) for path in files},
        )
        logging.info(
            "PHASE3 all costs/initial/native/selected/tied plans hashed "
            "before13-reference coordinates"
        )
        evaluate_saved_plans(run)
        logging.info(
            "PHASE4 archived developmentqueries evaluated with unchanged regional evaluator"
        )
        execution = (
            "PASS" if all(item["execution"] == "PASS" for item in results) else "PARTIAL_EXECUTION"
        )
        write_json(
            run / "resources.json",
            {
                "seconds": time.perf_counter() - started,
                "note": "Separate preprocess/worker resource records; no process-tree peak claimed",
            },
        )
        write_json(
            run / "status.json",
            {
                "execution": execution,
                "new_algorithm_approved": False,
                "independent_validation": False,
                "historical_outputs_changed": False,
            },
        )
        write_json(
            run / "sha256_manifest.json",
            {
                path.relative_to(run).as_posix(): sha256(path)
                for path in sorted(run.rglob("*"))
                if path.is_file()
            },
        )
        print(
            str({"run": run.name, "execution": execution, "new_algorithm_approved": False}),
            flush=True,
        )
        return 0
    except Exception as error:
        logging.exception("Native model batch stopped")
        write_json(run / "failure.json", {"error": str(error), "traceback": traceback.format_exc()})
        write_json(
            run / "status.json",
            {"execution": "FAIL", "error": str(error), "new_algorithm_approved": False},
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
