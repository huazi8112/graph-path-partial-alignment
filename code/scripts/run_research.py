"""本地运行入口：生成独立记录、源码快照、输入身份与失败证据。"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import threading
import time
import traceback
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, TypedDict

from project_runtime import new_artifact_directory, prepare_runtime, project_root

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code" / "src"))
LOCAL = ROOT / ".local"
sys.dont_write_bytecode = True


class SymmetryCandidate(TypedDict):
    """One named synthetic matching and its three scalar objective values."""

    candidate: str
    geometry: float
    communication: float
    joint: float


import numpy as np  # noqa: E402
import psutil  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.evaluation import score_identity  # noqa: E402
from paper2_alignment.objective import AlignmentObjective, structure_value_gradient  # noqa: E402
from paper2_alignment.partial_transport import solve_partial  # noqa: E402
from paper2_alignment.simulation import make_partial_pair, make_symmetry_case  # noqa: E402


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ResourceMonitor:
    """轮询本进程及子进程RSS总和；不是GPU或操作系统级精确峰值。"""

    def __init__(self) -> None:
        self.peak = 0
        self.stop_event = threading.Event()
        self.process = psutil.Process()

    def sample(self) -> None:
        processes = [self.process] + self.process.children(recursive=True)
        total = 0
        for process in processes:
            try:
                total += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        self.peak = max(self.peak, total)

    def loop(self) -> None:
        while not self.stop_event.wait(0.05):
            self.sample()

    def __enter__(self) -> ResourceMonitor:
        self.sample()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        self.started = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        self.sample()
        self.stop_event.set()
        self.thread.join()
        self.seconds = time.perf_counter() - self.started

    def report(self) -> dict[str, Any]:
        return {
            "seconds": self.seconds,
            "peak_rss_mib": self.peak / 2**20,
            "measurement": "50ms polling; process plus descendants; may miss brief peaks",
        }


def snapshot_sources(run: Path) -> None:
    sources = sorted(
        p
        for directory in ["src", "scripts", "tests", "configs"]
        for p in (ROOT / "code" / directory).rglob("*")
        if p.is_file() and p.suffix in {".py", ".ps1", ".json"}
    )
    sources += [ROOT / "pyproject.toml"]
    manifest = {str(p.relative_to(ROOT)).replace("\\", "/"): digest(p) for p in sources}
    write_json(run / "source_manifest.json", manifest)
    with zipfile.ZipFile(run / "code_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, str(path.relative_to(ROOT)))


def run_resource(config: dict[str, Any], run: Path) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for count in config["reference_counts"]:
        estimate = 20 * count * count * 8
        available = psutil.virtual_memory().available
        if estimate > min(
            config["estimated_memory_limit_mib"] * 2**20,
            config["available_memory_fraction"] * available,
        ):
            records.append(
                {
                    "reference_count": count,
                    "status": "skipped_memory_precheck",
                    "conservative_estimate_mib": estimate / 2**20,
                }
            )
            continue
        print("resource case", count, flush=True)
        with ResourceMonitor() as monitor:
            prepare_start = time.perf_counter()
            pair = make_partial_pair(count, config["seed"])
            objective = AlignmentObjective(
                pair["feature_cost"],
                [
                    (
                        "geometry",
                        pair["source_geometry"],
                        pair["target_geometry"],
                        config["geometry_weight"],
                    ),
                    (
                        "communication",
                        pair["source_relation"],
                        pair["target_relation"],
                        config["communication_weight"],
                    ),
                ],
                pair["mass"],
            )
            preparation_seconds = time.perf_counter() - prepare_start
            result = solve_partial(
                objective,
                pair["source_mass"],
                pair["target_mass"],
                max_iterations=config["max_iterations"],
                tolerance=config["tolerance"],
                feasibility_tolerance=config["feasibility_tolerance"],
                time_budget_seconds=config["time_budget_seconds"],
            )
            score_start = time.perf_counter()
            scoring = score_identity(
                result["plan"],
                pair["source_ids"],
                pair["target_ids"],
                pair["source_mass"],
                pair["target_mass"],
            )
            scoring_seconds = time.perf_counter() - score_start
        output = run / ("case_" + str(count))
        output.mkdir()
        np.savez_compressed(output / "inputs.npz", **pair)
        np.savez_compressed(output / "prediction.npz", plan=result.pop("plan"))
        write_json(output / "solver.json", result)
        record = {
            "reference_count": count,
            "source_count": len(pair["source_ids"]),
            "target_count": len(pair["target_ids"]),
            "resource": monitor.report(),
            "preparation_seconds": preparation_seconds,
            "scoring_seconds": scoring_seconds,
            "solver_seconds": result["seconds"],
            "solver_status": result["status"],
            "feasible": result["feasible"],
            "converged": result["converged"],
            "residuals": result["residuals"],
            "exploratory_scores": scoring,
            "scientific_acceptance": "resource pilot; not a validated alignment result",
        }
        write_json(output / "metrics.json", record)
        records.append(record)
        write_json(run / "metrics.json", {"cases": records, "partial": True})
    write_json(
        run / "input_manifest.json",
        {
            "type": "pure simulation",
            "generator": "make_partial_pair",
            "seed": config["seed"],
            "identity_mass": "1/reference_count, inherited after crop",
            "files": {
                str(p.relative_to(run)).replace("\\", "/"): digest(p)
                for p in run.glob("case_*/inputs.npz")
            },
        },
    )
    return {"cases": records, "partial": False}


def run_symmetry(config: dict[str, Any], run: Path) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for seed in config["seeds"]:
        da, db, ka, kb, candidates = make_symmetry_case(seed, config["point_count"])
        values: list[SymmetryCandidate] = []
        for name, matching in candidates.items():
            plan = np.zeros_like(da)
            plan[np.arange(len(da)), matching] = 1 / len(da)
            geometry = structure_value_gradient(plan, da, db)[0]
            relation = structure_value_gradient(plan, ka, kb)[0]
            values.append(
                {
                    "candidate": name,
                    "geometry": geometry,
                    "communication": relation,
                    "joint": geometry + relation,
                }
            )
        minimum_geometry = min(item["geometry"] for item in values)
        minimum_joint = min(item["joint"] for item in values)
        record = {
            "seed": seed,
            "candidates": values,
            "geometry_minimizer_count": sum(
                abs(v["geometry"] - minimum_geometry) <= config["tie_tolerance"] for v in values
            ),
            "joint_minimizers": [
                v["candidate"]
                for v in values
                if abs(v["joint"] - minimum_joint) <= config["tie_tolerance"]
            ],
            "wrong_candidate_relation_margin": min(
                v["communication"] for v in values if v["candidate"] != "identity"
            ),
        }
        np.savez_compressed(
            run / ("case_" + str(seed) + ".npz"),
            source_geometry=da,
            target_geometry=db,
            source_relation=ka,
            target_relation=kb,
            **{"candidate_" + name: value for name, value in candidates.items()},
        )
        records.append(record)
    write_json(
        run / "input_manifest.json",
        {
            "type": "idealized inherited-relation simulation",
            "generator": "make_symmetry_case",
            "seeds": config["seeds"],
            "files": {p.name: digest(p) for p in run.glob("case_*.npz")},
        },
    )
    return {
        "cases": records,
        "scope": (
            "four finite candidates; exact inherited relations; "
            "not soft-OT recovery or biological validation"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--tests", action="store_true")
    args = parser.parse_args()
    if args.tests == bool(args.config):
        parser.error("Choose exactly one of --tests or --config.")
    config_path = None
    if args.config:
        config_path = (ROOT / args.config).resolve()
        if not config_path.is_relative_to(ROOT):
            parser.error("Configuration must be inside the selected project.")
        config = json.loads(config_path.read_text(encoding="utf-8"))
    else:
        config = {"experiment_id": "E01", "kind": "numerical_tests", "pytest": ["code/tests", "-q"]}
    now = datetime.now(timezone(timedelta(hours=8)))
    purposes = {
        "numerical_tests": "numerical_tests",
        "resource": "resource_pilot",
        "finite_candidates": "finite_candidates",
        "communication_ablation": "communication_comparison",
    }
    label = config["experiment_id"].lower() + "_" + purposes[config["kind"]]
    run = new_artifact_directory(ROOT, "research", label)
    run_id = run.name
    write_json(run / "config_resolved.json", config)
    snapshot_sources(run)
    versions: dict[str, str | None] = {}
    for package in ["numpy", "scipy", "POT", "pytest", "psutil"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    write_json(
        run / "environment.json",
        {
            "python": platform.python_version(),
            "platform": platform.system(),
            "packages": versions,
            "logical_processors": os.cpu_count(),
            "dtype": "float64",
            "threads": 2,
            "device": "CPU",
            "network": "not requested by this runner",
        },
    )
    status: dict[str, Any] = {"run_id": run_id, "status": "running", "started": now.isoformat()}
    write_json(run / "status.json", status)
    exit_code = 0
    with (run / "run.log").open("w", encoding="utf-8") as stream:
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            try:
                with ResourceMonitor() as monitor:
                    if args.tests:
                        import pytest

                        exit_code = int(
                            pytest.main(
                                [
                                    str(ROOT / "code" / "tests"),
                                    "-q",
                                    "-p",
                                    "no:cacheprovider",
                                    "--basetemp=" + str(LOCAL / "tmp" / run_id),
                                    "--junitxml=" + str(run / "tests.xml"),
                                ]
                            )
                        )
                        write_json(
                            run / "input_manifest.json",
                            {
                                "type": "deterministic test fixtures",
                                "identity": "source_manifest.json",
                            },
                        )
                        metrics: dict[str, Any] = {"pytest_exit_code": exit_code}
                    elif config["kind"] == "resource":
                        metrics = run_resource(config, run)
                    elif config["kind"] == "finite_candidates":
                        metrics = run_symmetry(config, run)
                    elif config["kind"] == "communication_ablation":
                        from communication_experiment import run_communication

                        metrics = run_communication(config, run, write_json, digest)
                    else:
                        raise ValueError("Unsupported experiment kind.")
                metrics["overall_resource"] = monitor.report()
                write_json(run / "metrics.json", metrics)
                status["status"] = "completed" if exit_code == 0 else "failed"
            except BaseException as error:
                traceback.print_exc()
                status.update(
                    status="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                    error_type=type(error).__name__,
                    error=str(error),
                )
                exit_code = 1
    status["ended"] = datetime.now(timezone(timedelta(hours=8))).isoformat()
    status["output_bytes"] = sum(p.stat().st_size for p in run.rglob("*") if p.is_file())
    write_json(run / "status.json", status)
    registry = ROOT / "docs" / "project" / "experiment_registry.csv"
    new = not registry.exists()
    with registry.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        if new:
            writer.writerow(
                [
                    "experiment_id",
                    "run_id",
                    "execution_status",
                    "config_sha256",
                    "source_manifest_sha256",
                    "run_directory",
                ]
            )
        writer.writerow(
            [
                config["experiment_id"],
                run_id,
                status["status"],
                digest(run / "config_resolved.json"),
                digest(run / "source_manifest.json"),
                run.relative_to(ROOT).as_posix(),
            ]
        )
    print(
        json.dumps(
            {
                "run_id": run_id,
                "status": status["status"],
                "run_directory": run.relative_to(ROOT).as_posix(),
            },
            ensure_ascii=True,
        )
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
