"""Execute versioned real-input LAC-OT and common-information baseline cases."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import subprocess
import sys
import zipfile
from pathlib import Path
from time import perf_counter
from typing import Any

from project_runtime import prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
import scipy  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.lac_alignment import (  # noqa: E402
    SpatialSlice,
    align_slices,
    prepare_expression,
)
from paper2_alignment.local_geometry_ot import (  # noqa: E402
    bounded_cost,
    estimate_cardinality,
    expression_discrepancy,
    geometry_costs,
    neighborhoods,
    solve,
    transport_residual,
)
from run_local_geometry_validation import _distances  # noqa: E402
from run_research import ResourceMonitor  # noqa: E402

CONFIG = ROOT / "code/configs/p11_real_alignment_v2.json"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def _csv(path: Path, header: list[str], rows: Any) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def _inputs(path: Path) -> tuple[SpatialSlice, SpatialSlice]:
    with np.load(path, allow_pickle=False) as data:
        slices = []
        for side, prefix in (("source", "x"), ("target", "y")):
            slices.append(
                SpatialSlice(
                    data[prefix + "f"],
                    data[prefix + "z"],
                    tuple(data["genes"].tolist()),
                    tuple(f"{side}_row_{i:04d}" for i in range(len(data[prefix + "f"]))),
                )
            )
    return slices[0], slices[1]


def _worker(run: Path, case: dict[str, str], config: dict[str, Any]) -> None:
    output = run / case["path"]
    start = perf_counter()
    path = ROOT / case["input"]
    initial_hash = sha256(path)
    source, target = _inputs(path)
    x, y, genes = prepare_expression(source, target, "preprocessed")
    n = len(source.spot_ids)
    if n != len(target.spot_ids):
        raise ValueError("This registered batch requires equal observed spot counts.")
    a = np.full(n, 1 / n)
    raw = np.empty((n, n))
    block = config["block_size"]
    for i in range(0, n, block):
        for j in range(0, n, block):
            raw[i : i + block, j : j + block] = expression_discrepancy(
                x[i : i + block].toarray(), y[j : j + block].toarray()
            )
    estimated = estimate_cardinality(raw, 0.34)
    count = estimated if case["track"] == "estimated" else round(config["supplied_mass"] * n)
    mass, method = count / n, case["method"]
    expression = bounded_cost(raw)
    _write(
        output / "input_binding.json",
        {
            "input": case["input"],
            "sha256": initial_hash,
            "source_ids": source.spot_ids,
            "target_ids": target.spot_ids,
            "genes": genes,
            "capacity_each": 1 / n,
            "source_capacity_total": float(a.sum()),
            "target_capacity_total": float(a.sum()),
            "maximum_mass": float(a.sum()),
            "estimated_count": estimated,
            "mass": mass,
            "track": case["track"],
            "minimum_expression_rms": float(np.sqrt(raw.min())),
        },
    )
    prep_seconds = perf_counter() - start
    certificate: dict[str, Any] = {}
    if method == "lac_ot":
        result = align_slices(
            source,
            target,
            expression_mode="preprocessed",
            mass=None if case["track"] == "estimated" else mass,
            block_size=block,
        )
        plan, value = result.transport.plan, result.transport.objective
        certificate = {
            "dual_bound": result.transport.dual_bound,
            "duality_gap": value - result.transport.dual_bound,
            "source_spectral_pass": int(result.design.source.valid.sum()),
            "target_spectral_pass": int(result.design.target.valid.sum()),
        }
        np.savez_compressed(
            output / "design.npz",
            cost=result.design.cost,
            geometry=result.design.geometry,
            expression=result.expression_cost,
            eligibility=result.design.eligibility,
            source_members=result.design.source.members,
            target_members=result.design.target.members,
        )
    elif method in ("expression_ot", "p10_0"):
        cost = expression
        if method == "p10_0":
            nx, ny = (neighborhoods(s.coordinates, 3) for s in (source, target))
            _, geometry = geometry_costs(nx, ny)
            cost = 0.5 * expression + 0.5 * geometry
        result_lp = solve(cost, a, a, mass)
        plan, value = result_lp.plan, result_lp.objective
        certificate = {
            "dual_bound": result_lp.dual_bound,
            "duality_gap": value - result_lp.dual_bound,
        }
        np.save(output / "cost.npy", cost, allow_pickle=False)
    else:
        # At zero mass the feasible domain contains only zero. The averaged
        # nonlinear objective has no defined value and its numerical solver is unnecessary.
        if not count:
            plan, value = np.zeros_like(expression), None
            certificate = {"execution": "unique_zero_plan", "fw_gap": None, "starts": []}
        else:
            starts = {"product": np.outer(a, a) * mass}
            for name in ("expression_ot", "p10_0", "lac_ot"):
                base = (
                    run
                    / case.get("initialization_root", str(output.parent.relative_to(run)))
                    / name
                )
                if _read(base / "status.json")["status"] != "PASS":
                    raise ValueError(f"Initial plan unavailable: {name}")
                starts[name] = np.load(base / "plan.npy", allow_pickle=False)
            rng = np.random.default_rng(config["random_seed"])
            random = np.zeros_like(expression)
            random[rng.permutation(n)[:count], rng.permutation(n)[:count]] = 1 / n
            starts["random"] = random
            dx, dy = _distances(source.coordinates, target.coordinates)
            if method == "paste2_common":
                from paper2_alignment.p11_baselines import fit_paste2

                fitted = fit_paste2(expression, dx, dy, count, starts, config, ROOT)
            else:
                from paper2_alignment.p11_baselines import fit_pot

                fitted = fit_pot(
                    config["fgw_weights"][method], expression, dx, dy, count, starts, config, ROOT
                )
            plan = fitted.pop("plan")
            value = fitted.pop("objective")
            certificate = fitted
            certificate["stationarity_pass"] = fitted["fw_gap"] <= config["stationarity_tolerance"]
            np.savez_compressed(
                output / "objective_inputs.npz", expression=expression, dx=dx, dy=dy
            )
    residual = transport_residual(plan, a, a, mass)
    if not np.isfinite(plan).all() or residual > config["feasibility_tolerance"]:
        raise ValueError("Final plan violates the frozen capacity or mass tolerance.")
    np.save(output / "plan.npy", plan, allow_pickle=False)
    rows, columns = np.nonzero(plan > 0)
    _csv(
        output / "matches.csv",
        ["source_id", "target_id", "mass"],
        (
            (source.spot_ids[i], target.spot_ids[j], float(plan[i, j]))
            for i, j in zip(rows, columns, strict=True)
        ),
    )
    for side, ids, used in (
        ("source", source.spot_ids, plan.sum(1)),
        ("target", target.spot_ids, plan.sum(0)),
    ):
        records = [
            (s, float(c), float(u), float(c - u)) for s, c, u in zip(ids, a, used, strict=True)
        ]
        _csv(
            output / f"{side}_mass.csv", ["spot_id", "capacity", "transported", "residual"], records
        )
        _csv(
            output / f"{side}_unmatched.csv",
            ["spot_id", "capacity", "transported", "residual"],
            [r for r in records if r[2] <= 1e-8],
        )
    _write(
        output / "metrics.json",
        {
            "dataset": case["dataset"],
            "method": method,
            "track": case["track"],
            "spots_per_slice": n,
            "mass": mass,
            "estimated_count": estimated,
            "objective": value,
            "residual": residual,
            "source_unmatched_mass": float(a.sum() - plan.sum()),
            "target_unmatched_mass": float(a.sum() - plan.sum()),
            "source_unmatched_nodes": int(np.count_nonzero(plan.sum(1) <= 1e-8)),
            "target_unmatched_nodes": int(np.count_nonzero(plan.sum(0) <= 1e-8)),
            "preparation_seconds": prep_seconds,
            "total_worker_seconds": perf_counter() - start,
            "certificate": certificate,
        },
    )
    if sha256(path) != initial_hash:
        raise RuntimeError("Input changed during execution.")


def _run_cases(run: Path, cases: list[dict[str, str]], config: dict[str, Any]) -> None:
    for case in cases:
        output = run / case["path"]
        output.mkdir(parents=True, exist_ok=False)
        _write(output / "case.json", case)
        command = [
            sys.executable,
            "-B",
            str(Path(__file__)),
            "--run-directory",
            str(run),
            "--worker",
            case["path"],
        ]
        timed_out = False
        with ResourceMonitor() as monitor:
            try:
                proc = subprocess.run(
                    command,
                    cwd=ROOT,
                    capture_output=True,
                    encoding="utf-8",
                    timeout=config["worker_timeout_seconds"],
                )
                text, status = proc.stdout + proc.stderr, "PASS" if proc.returncode == 0 else "FAIL"
            except subprocess.TimeoutExpired:
                text, status, timed_out = "Worker exceeded frozen time budget.\n", "FAIL", True
        (output / "run.log").write_text(text, encoding="utf-8")
        _write(output / "resources.json", monitor.report())
        _write(
            output / "status.json",
            {"status": status, "timeout": timed_out, "scientific_accuracy_validated": False},
        )
        print(json.dumps({**case, "status": status, **monitor.report()}), flush=True)


def main() -> None:
    """Execute the preallocated new batch, worker, or resource-approved600 extension."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-directory", required=True)
    parser.add_argument("--worker")
    parser.add_argument("--extend600", action="store_true")
    parser.add_argument("--repair-pot", action="store_true")
    args = parser.parse_args()
    run = (ROOT / args.run_directory).resolve()
    if not run.is_relative_to(ROOT / "runs/research") or not (run / "run_metadata.json").is_file():
        raise ValueError("Use a newly allocated project research directory.")
    if args.worker:
        case_file = (run / args.worker / "case.json").resolve()
        if not case_file.is_relative_to(run):
            raise ValueError("Case path escapes the run.")
        logging.basicConfig(level=logging.INFO)
        case = _read(case_file)
        config_path = run / case.get("solver_config", "effective_config.json")
        _write(
            case_file.parent / "runtime_binding.json",
            {
                "config": str(config_path.relative_to(run)),
                "config_sha256": sha256(config_path),
                "source_files": {
                    str(p.relative_to(ROOT)): sha256(p)
                    for p in (
                        Path(__file__),
                        ROOT / "code/src/paper2_alignment/p11_baselines.py",
                        ROOT / "code/src/paper2_alignment/lac_alignment.py",
                    )
                },
            },
        )
        _worker(run, case, _read(config_path))
        return
    if args.repair_pot:
        repair = run / "solver_repair_001"
        repair.mkdir(exist_ok=False)
        config = {**_read(run / "effective_config.json"), "inner_emd_iteration_limit": 1_000_000}
        _write(repair / "config.json", config)
        files = [Path(__file__), ROOT / "code/src/paper2_alignment/p11_baselines.py"]
        _write(
            repair / "source_hashes.json",
            {p.relative_to(ROOT).as_posix(): sha256(p) for p in files},
        )
        with zipfile.ZipFile(repair / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(ROOT).as_posix())
        original = _read(run / "case_index.json")
        cases, effective = [], []
        for case in original:
            status = _read(run / case["path"] / "status.json")["status"]
            if status == "FAIL" and case["method"].startswith("partial_fgw"):
                retry = {
                    **case,
                    "path": "solver_repair_001/" + case["path"],
                    "initialization_root": str(Path(case["path"]).parent).replace("\\", "/"),
                    "solver_config": "solver_repair_001/config.json",
                }
                cases.append(retry)
                effective.append(retry)
            else:
                effective.append(case)
        _write(repair / "case_index.json", cases)
        _write(run / "effective_case_index.json", effective)
    elif args.extend600:
        config = _read(run / "effective_config.json")
        for dataset in config["datasets"]:
            for track in config["tracks"]:
                path = run / dataset / track / "lac_ot"
                stats = _read(path / "resources.json")
                if _read(path / "status.json")["status"] != "PASS" or (
                    stats["seconds"] > config["600_gate_max_seconds"]
                    or stats["peak_rss_mib"] > config["600_gate_max_rss_mib"]
                ):
                    raise RuntimeError("Frozen600 resource gate failed.")
        inputs = {
            d: (run / "inputs_600" / d / "prediction.npz").relative_to(ROOT).as_posix()
            for d in config["datasets"]
        }
        cases = [
            {
                "dataset": d,
                "track": t,
                "method": "lac_ot",
                "input": p,
                "path": f"scale_600/{d}/{t}/lac_ot",
            }
            for d, p in inputs.items()
            for t in config["600_tracks"]
        ]
        _write(run / "extension_case_index.json", cases)
    else:
        config = _read(CONFIG)
        _write(run / "effective_config.json", config)
        _write(
            run / "environment.json",
            {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "threads": 2,
            },
        )
        files = (
            sorted((ROOT / "code/src/paper2_alignment").rglob("*.py"))
            + sorted((ROOT / "code/scripts").glob("*.py"))
            + [CONFIG, ROOT / "code/scripts/Start-Research.ps1"]
        )
        _write(
            run / "source_hashes.json", {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}
        )
        with zipfile.ZipFile(run / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(ROOT).as_posix())
        cases = [
            {"dataset": d, "track": t, "method": m, "input": p, "path": f"{d}/{t}/{m}"}
            for d, p in config["datasets"].items()
            for t in config["tracks"]
            for m in config["methods"]
        ]
        _write(run / "case_index.json", cases)
    _run_cases(run, cases, config)


if __name__ == "__main__":
    main()
