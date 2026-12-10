"""P07 execution-control preparation; no geometry construction or OT is imported here."""

from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

GIB = 1024**3


def resource_budget(nx: int, ny: int, genes: int) -> dict[str, int]:
    """Frozen dense-workspace planning envelope, in bytes; not a peak-RSS theorem."""
    if min(nx, ny, genes) < 1 or genes > 2000:
        raise ValueError("Positive dimensions and at most 2000 frozen genes required.")
    estimated = GIB + 8 * (4 * nx**2 + 4 * ny**2 + 24 * nx * ny + 4 * genes * (nx + ny))
    return {
        "source_nodes": nx,
        "target_nodes": ny,
        "genes": genes,
        "estimated_worker_bytes": estimated,
        "required_available_ram_bytes": estimated + 2 * GIB,
        "worker_rss_limit_bytes": 4 * GIB,
        "one_transport_matrix_bytes": 8 * nx * ny,
    }


def resource_gate(budget: dict[str, int], available_ram: int) -> dict[str, Any]:
    """Apply the unchanged node/envelope/free-RAM gates; never change task dimensions."""
    checks = {
        "node_limit": max(budget["source_nodes"], budget["target_nodes"]) <= 4000,
        "worker_envelope": budget["estimated_worker_bytes"] <= 4 * GIB,
        "available_ram": available_ram >= budget["required_available_ram_bytes"],
    }
    return {"status": "PASS" if all(checks.values()) else "HOLD", "checks": checks}


def execution_plan() -> list[dict[str, Any]]:
    """Fourteen fixed ordinary solves plus two private diagnostics, never restarts.

    This is a work specification, not an implemented real-data alignment dispatcher.
    Oracle jobs must remain blocked until ordinary outputs have been sealed.
    """
    jobs = []
    for case in ("complete", "partial"):
        for arm in range(7):
            jobs.append(
                {
                    "job_id": f"{case}_b{arm}",
                    "case": case,
                    "arm": f"B{arm}",
                    "role": "ordinary_predictor",
                    "input": f"public/{case}.npz",
                    "solve_seconds": 600,
                    "graph_seconds": 300,
                    "requires_sealed_ordinary_outputs": False,
                }
            )
    for oracle_arm in ("O-full", "O-induced"):
        jobs.append(
            {
                "job_id": "partial_" + oracle_arm.lower().replace("-", "_"),
                "case": "partial",
                "arm": oracle_arm,
                "role": "private_oracle_evaluator",
                "input": "private/partial.json",
                "solve_seconds": 600,
                "graph_seconds": 300,
                "requires_sealed_ordinary_outputs": True,
            }
        )
    return jobs


def reserve_job(ledger: Path, job_id: str, *, ordinary_sealed: bool = False) -> Path:
    """Persist one launch reservation before launch; a failed job still uses its slot.

    The ledger directory must belong to a new authorized run. Existing reservations
    are never cleared to retry a solve. A reservation alone is not a solver result.
    """
    choices = {job["job_id"]: job for job in execution_plan()}
    if job_id not in choices:
        raise ValueError("Job is outside the frozen fourteen-plus-two work order.")
    if choices[job_id]["requires_sealed_ordinary_outputs"] and not ordinary_sealed:
        raise ValueError("Oracle launch requires previously sealed ordinary outputs.")
    ledger.mkdir(parents=True, exist_ok=True)
    path = ledger / (job_id + ".json")
    with path.open("x", encoding="utf-8") as stream:
        json.dump({"status": "RESERVED_NOT_A_RESULT", **choices[job_id]}, stream, indent=2)
    return path


def guarded_process(
    command: list[str],
    directory: Path,
    *,
    seconds: float,
    rss_limit_bytes: int = 4 * GIB,
) -> dict[str, Any]:
    """Monitor only this new process tree; file-backed logs avoid pipe-fill deadlock.

    Stops on wall time, sampled aggregate RSS or denied monitoring. Sampling is
    not a continuous-time peak guarantee. Never kills unrelated user processes.
    Callers must impose the overall three-hour budget and actual prelaunch gates.
    """
    import psutil  # type: ignore[import-untyped]

    if not math.isfinite(seconds) or seconds <= 0 or rss_limit_bytes <= 0:
        raise ValueError("Positive finite wall-time and RSS limits required.")
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    reason = None
    peak = 0
    monitored_pids = set()
    with (
        (directory / "stdout.log").open("x", encoding="utf-8") as stdout,
        (directory / "stderr.log").open("x", encoding="utf-8") as stderr,
    ):
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr, cwd=Path.cwd()
        )
        parent = psutil.Process(process.pid)
        try:
            while process.poll() is None:
                try:
                    members = [parent] + parent.children(recursive=True)
                    rss = 0
                    for member in members:
                        try:
                            rss += member.memory_info().rss
                            monitored_pids.add(member.pid)
                        except psutil.NoSuchProcess:
                            continue
                    peak = max(peak, rss)
                except psutil.NoSuchProcess:
                    break
                except psutil.AccessDenied:
                    reason = "MONITORING_DENIED"
                if peak > rss_limit_bytes:
                    reason = "MEMORY_LIMIT"
                if reason is None and time.monotonic() - started > seconds:
                    reason = "TIMEOUT"
                if reason is not None:
                    break
                time.sleep(0.02)
        finally:
            if reason is not None or process.poll() is None:
                try:
                    for child in reversed(parent.children(recursive=True)):
                        try:
                            child.kill()
                        except psutil.NoSuchProcess:
                            continue
                except psutil.NoSuchProcess:
                    pass
                if process.poll() is None:
                    process.kill()
            returncode = process.wait(timeout=10)
    result = {
        "status": "PASS" if reason is None and returncode == 0 else "FAIL",
        "reason": reason,
        "returncode": returncode,
        "seconds": time.monotonic() - started,
        "peak_sampled_rss_bytes": peak,
        "rss_scope": "aggregate_owned_process_tree",
        "monitored_pid_count": len(monitored_pids),
        "wall_limit_seconds": seconds,
        "rss_limit_bytes": rss_limit_bytes,
    }
    with (directory / "process_result.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    return result
