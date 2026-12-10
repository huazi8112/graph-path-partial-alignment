"""Independently score saved P11-1 plans without invoking transport optimizers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any, TypeAlias

from project_runtime import prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse.csgraph import (  # type: ignore[import-untyped]  # noqa: E402
    maximum_bipartite_matching,
)

Array: TypeAlias = NDArray[np.float64]


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _near(actual: Any, expected: Any, tolerance: float, message: str) -> None:
    _require(bool(np.allclose(actual, expected, atol=tolerance, rtol=0)), message)


def _local(run: Path, relative: str) -> Path:
    path = (run / relative).resolve()
    _require(path.is_relative_to(run), "Case path escaped the run.")
    return path


def _archive(directory: Path) -> dict[str, str]:
    """Check immutable source bytes against their recorded SHA-256 identities."""
    hashes: dict[str, str] = _read(directory / "source_hashes.json")
    with zipfile.ZipFile(directory / "source_snapshot.zip") as archive:
        _require(set(archive.namelist()) == set(hashes), "Source archive membership differs.")
        for relative, digest in hashes.items():
            _require(
                hashlib.sha256(archive.read(relative)).hexdigest() == digest,
                "Source archive differs from its hash binding.",
            )
    return hashes


def _runtime_binding(
    run: Path, case: dict[str, str], archived_hashes: dict[str, set[str]]
) -> list[str]:
    """Bind later workers to their saved solver configuration and source archive."""
    binding_file = _local(run, case["path"]) / "runtime_binding.json"
    if not binding_file.exists():
        _require(
            not case["path"].startswith(("solver_repair_001/", "scale_600/")),
            "Later worker lacks its runtime binding.",
        )
        return []
    binding = _read(binding_file)
    expected_config = case.get("solver_config", "effective_config.json")
    _require(binding["config"].replace("\\", "/") == expected_config, "Config path differs.")
    _require(
        binding["config_sha256"] == sha256(_local(run, expected_config)),
        "Worker configuration hash differs.",
    )
    warnings = []
    for relative, digest in binding["source_files"].items():
        normalized = relative.replace("\\", "/")
        if (
            digest not in archived_hashes.get(normalized, set())
            and case["path"].startswith("scale_600/")
            and case["method"] == "lac_ot"
            and normalized == "code/src/paper2_alignment/p11_baselines.py"
        ):
            warnings.append(
                f"Unused baseline adapter snapshot unavailable for recorded hash {digest}. "
                "This LAC-only worker does not import that method-specific adapter. "
                "The runtime hash is retained; unavailable bytes are not reconstructed."
            )
            continue
        _require(
            digest in archived_hashes.get(normalized, set()),
            "Worker source bytes are not bound to an archived source snapshot.",
        )
    return warnings


def _input(relative: str) -> dict[str, Any]:
    path = (ROOT / relative).resolve()
    _require(path.is_relative_to(ROOT) and path.is_file(), "Input escaped the project.")
    with np.load(path, allow_pickle=False) as data:
        original_genes = data["genes"].tolist()
        genes = sorted(original_genes)
        _require(len(set(genes)) == len(genes), "Input gene IDs are not unique.")
        order = np.argsort(data["genes"], kind="stable")
        x = np.asarray(data["xf"][:, order], dtype=np.float64)
        y = np.asarray(data["yf"][:, order], dtype=np.float64)
        n = len(x)
        _require(len(y) == n and x.shape[1] == y.shape[1], "Input shape mismatch.")
        a, b = data["a"].copy(), data["b"].copy()
        _near(a, np.full(n, 1 / n), 1e-12, "Input source capacities differ.")
        _near(b, np.full(n, 1 / n), 1e-12, "Input target capacities differ.")
        raw = np.empty((n, n))
        for i in range(0, n, 8):
            for j in range(0, n, 8):
                raw[i : i + 8, j : j + 8] = ((x[i : i + 8, None] - y[None, j : j + 8]) ** 2).mean(
                    axis=2
                )
        _require(bool(np.isfinite(raw).all()), "Nonfinite expression discrepancy.")
        graph = csr_matrix(raw <= 0.34**2)
        count = int(np.count_nonzero(maximum_bipartite_matching(graph) >= 0))
        distance = []
        for name in ("xz", "yz"):
            points = data[name]
            d = np.sqrt(np.sum((points[:, None] - points[None, :]) ** 2, axis=2))
            scale = float(np.median(d[np.triu_indices(n, 1)]))
            _require(scale > 0, "Global distance median is zero.")
            distance.append(d / scale)
        peak = max(float(d.max()) for d in distance)
    return {
        "sha256": sha256(path),
        "genes": genes,
        "n": n,
        "a": a,
        "b": b,
        "expression": raw / (1 + raw),
        "minimum_rms": float(np.sqrt(raw.min())),
        "estimated_count": count,
        "dx": distance[0] / peak,
        "dy": distance[1] / peak,
    }


def _outputs(output: Path, plan: Array, source_ids: list[str], target_ids: list[str]) -> None:
    rows, cols = np.nonzero(plan > 0)
    expected = {
        (source_ids[i], target_ids[j]): float(plan[i, j]) for i, j in zip(rows, cols, strict=True)
    }
    reported = _csv(output / "matches.csv")
    actual = {(r["source_id"], r["target_id"]): float(r["mass"]) for r in reported}
    _require(len(actual) == len(reported), "Duplicate reported match.")
    _require(actual.keys() == expected.keys(), "Positive plan edges differ from matches.csv.")
    _near(list(actual.values()), [expected[k] for k in actual], 1e-12, "Match masses differ.")
    for side, ids, used in (
        ("source", source_ids, plan.sum(axis=1)),
        ("target", target_ids, plan.sum(axis=0)),
    ):
        table = _csv(output / f"{side}_mass.csv")
        _require([r["spot_id"] for r in table] == ids, "Mass table identity order differs.")
        capacity = np.full(len(ids), 1 / len(ids))
        for key, values in (
            ("capacity", capacity),
            ("transported", used),
            ("residual", capacity - used),
        ):
            _near([float(r[key]) for r in table], values, 1e-12, f"{side} {key} differs.")
        unmatched = _csv(output / f"{side}_unmatched.csv")
        expected_unmatched = [r for r, value in zip(table, used, strict=True) if value <= 1e-8]
        _require(unmatched == expected_unmatched, "Unmatched table differs from fixed rule.")


def _case(
    run: Path, case: dict[str, str], config: dict[str, Any], observation: dict[str, Any]
) -> dict[str, Any]:
    output = _local(run, case["path"])
    _require(_read(output / "status.json")["status"] == "PASS", "Worker failed.")
    _require(_read(output / "case.json") == case, "Case index differs from worker case.")
    binding, metrics = (_read(output / name) for name in ("input_binding.json", "metrics.json"))
    n = observation["n"]
    _require(binding["input"] == case["input"], "Input path differs from case index.")
    _require(binding["sha256"] == observation["sha256"], "Input hash differs.")
    _require(binding["genes"] == observation["genes"], "Shared gene order differs.")
    source_ids = [f"source_row_{i:04d}" for i in range(n)]
    target_ids = [f"target_row_{i:04d}" for i in range(n)]
    _require(binding["source_ids"] == source_ids, "Source identity order differs.")
    _require(binding["target_ids"] == target_ids, "Target identity order differs.")
    _near(binding["capacity_each"], 1 / n, 1e-12, "Common atom capacity differs.")
    for field in ("source_capacity_total", "target_capacity_total", "maximum_mass"):
        _near(binding[field], 1, 1e-12, "Capacity total differs.")
    _near(binding["minimum_expression_rms"], observation["minimum_rms"], 1e-12, "RMS differs.")
    _require(binding["estimated_count"] == observation["estimated_count"], "Estimate differs.")
    _require(binding["track"] == case["track"], "Budget track differs.")
    count = observation["estimated_count"]
    if case["track"] != "estimated":
        count = round(config["supplied_mass"] * n)
    mass = count / n
    _near(binding["mass"], mass, 1e-12, "Budget differs.")
    _near(metrics["mass"], mass, 1e-12, "Metric budget differs.")
    for key in ("dataset", "method", "track"):
        _require(metrics[key] == case[key], "Metric case identity differs.")
    _require(metrics["spots_per_slice"] == n, "Recorded spot count differs.")
    _require(
        metrics["estimated_count"] == observation["estimated_count"], "Metric estimate differs."
    )
    plan = np.load(output / "plan.npy", allow_pickle=False)
    _require(plan.shape == (n, n) and bool(np.isfinite(plan).all()), "Invalid plan array.")
    a, b = observation["a"], observation["b"]
    residual = max(
        0.0,
        float(-plan.min()),
        float(np.max(plan.sum(1) - a)),
        float(np.max(plan.sum(0) - b)),
        float(abs(plan.sum() - mass)),
    )
    _require(residual <= 1e-8, "Plan violates common capacities or mass.")
    _near(metrics["residual"], residual, 1e-12, "Recorded residual differs.")
    _outputs(output, plan, source_ids, target_ids)
    for side, capacity, used in (("source", a, plan.sum(1)), ("target", b, plan.sum(0))):
        _near(
            metrics[f"{side}_unmatched_mass"],
            float(capacity.sum() - plan.sum()),
            1e-12,
            "Unmatched mass differs.",
        )
        _require(
            metrics[f"{side}_unmatched_nodes"] == int(np.count_nonzero(used <= 1e-8)),
            "Unmatched node count differs.",
        )
    certificate = metrics["certificate"]
    objective: float | None
    nonlinear = case["method"] not in ("expression_ot", "p10_0", "lac_ot")
    if nonlinear and mass == 0:
        _require(bool(np.all(plan == 0)), "Zero-budget plan is nonzero.")
        _require(metrics["objective"] is None, "Zero-mass averaged objective must be null.")
        _require(certificate["fw_gap"] is None, "Zero-mass FW gap must be null.")
        _require(certificate["starts"] == [], "Zero-mass case reports optimizer starts.")
        objective = None
    elif nonlinear:
        with np.load(output / "objective_inputs.npz", allow_pickle=False) as inputs:
            expression, dx, dy = (inputs[key] for key in ("expression", "dx", "dy"))
            for key, values in (("expression", expression), ("dx", dx), ("dy", dy)):
                _near(values, observation[key], 1e-12, f"Nonlinear {key} input differs.")
            r, t = plan.sum(1), plan.sum(0)
            quadratic = float(
                r @ (dx * dx) @ r + t @ (dy * dy) @ t - 2 * np.sum((dx @ plan @ dy.T) * plan)
            )
            alpha = (
                config["paste2_weight"]
                if case["method"] == "paste2_common"
                else config["fgw_weights"][case["method"]]
            )
            objective = float(
                (1 - alpha) * np.sum(expression * plan) / mass + alpha * quadratic / mass**2
            )
        _require(np.isfinite(certificate["fw_gap"]), "Recorded FW gap is nonfinite.")
        _require(
            certificate["stationarity_pass"]
            == (certificate["fw_gap"] <= config["stationarity_tolerance"]),
            "Stationarity flag differs from recorded gap.",
        )
        starts = certificate["starts"]
        _require(
            {r["start"] for r in starts} == set(config["initializations"]),
            "Nonlinear starts do not match the frozen common initialization list.",
        )
        _near(objective, min(r["objective"] for r in starts), 1e-8, "Chosen objective differs.")
    else:
        if case["method"] == "lac_ot":
            with np.load(output / "design.npz", allow_pickle=False) as design:
                cost = design["cost"]
                _near(
                    design["expression"],
                    observation["expression"],
                    1e-12,
                    "LAC expression differs.",
                )
                fused = np.where(
                    design["eligibility"],
                    0.5 * design["expression"] + 0.5 * design["geometry"],
                    design["expression"],
                )
                _near(cost, fused, 1e-12, "Frozen LAC cost fusion differs.")
        else:
            cost = np.load(output / "cost.npy", allow_pickle=False)
            if case["method"] == "expression_ot":
                _near(cost, observation["expression"], 1e-12, "Expression cost differs.")
        _require(cost.shape == plan.shape and bool(np.isfinite(cost).all()), "Invalid linear cost.")
        objective = float(np.sum(cost * plan, dtype=np.float64))
        gap = objective - certificate["dual_bound"]
        _near(gap, certificate["duality_gap"], 1e-12, "Recorded linear gap differs.")
        _require(abs(gap) <= 1e-8 * max(1.0, abs(objective)), "Linear gap exceeds tolerance.")
    difference = None
    if objective is not None:
        difference = abs(objective - metrics["objective"])
        _require(difference <= 1e-8, "Recomputed objective differs.")
    resources = _read(output / "resources.json")
    _require(
        resources["seconds"] > 0 and resources["peak_rss_mib"] > 0, "Missing resource evidence."
    )
    return {
        **case,
        "status": "PASS",
        "spots_per_slice": n,
        "mass": mass,
        "primal_residual_recomputed": residual,
        "objective_recomputed": objective,
        "objective_absolute_difference": difference,
        "reported_fw_gap": certificate.get("fw_gap"),
        "reported_stationarity_pass": certificate.get("stationarity_pass"),
        "global_optimality_independently_certified": False,
        "seconds_recorded": resources["seconds"],
        "peak_rss_mib_recorded": resources["peak_rss_mib"],
    }


def main() -> int:
    """Verify a completed batch and write its exclusive saved-result audit."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-directory", required=True)
    args = parser.parse_args()
    run = (ROOT / args.run_directory).resolve()
    _require(run.is_relative_to(ROOT / "runs/research"), "Use a project research run.")
    _require(not (run / "verification.json").exists(), "Verification already exists.")
    config = _read(run / "effective_config.json")
    _require(
        config["oracle"] == "unavailable_no_independent_shared_mass_truth",
        "Natural data must not claim an independent Oracle budget.",
    )
    initial = _read(run / "case_index.json")
    effective_file = run / "effective_case_index.json"
    cases = _read(effective_file) if effective_file.exists() else initial
    expected = {
        (d, t, m) for d in config["datasets"] for t in config["tracks"] for m in config["methods"]
    }
    for index in (initial, cases):
        _require(len(index) == len(expected), "Incorrect initial/effective case count.")
        _require(
            {(r["dataset"], r["track"], r["method"]) for r in index} == expected,
            "Requested methods or tracks are missing.",
        )
    extension_file = run / "extension_case_index.json"
    extension = _read(extension_file) if extension_file.exists() else []
    if extension:
        expected600 = {
            (d, t, m)
            for d in config["datasets"]
            for t in config["600_tracks"]
            for m in config["600_methods"]
        }
        _require(len(extension) == len(expected600), "Incorrect 600 case count.")
        _require(
            {(r["dataset"], r["track"], r["method"]) for r in extension} == expected600,
            "600 extension methods or tracks are missing.",
        )
    all_cases = [*cases, *extension]
    _require(len({r["path"] for r in all_cases}) == len(all_cases), "Repeated output path.")
    for case in [*initial, *all_cases]:
        _require(
            (_local(run, case["path"]) / "status.json").is_file(),
            "Run is still incomplete; verification has not been written.",
        )
    for relative, digest in _read(run / "historical_binding.json").items():
        _require(sha256(ROOT / relative) == digest, "Frozen historical binding differs.")
    sources = _archive(run)
    archived_hashes = {p: {h} for p, h in sources.items()}
    if (run / "scale_600/source_hashes.json").is_file():
        for path, digest in _archive(run / "scale_600").items():
            archived_hashes.setdefault(path, set()).add(digest)
    repairs = [r for r in cases if r["path"] not in {p["path"] for p in initial}]
    if repairs:
        repair = run / "solver_repair_001"
        repaired_config = _read(repair / "config.json")
        _require(
            repaired_config == {**config, "inner_emd_iteration_limit": 1_000_000},
            "Solver repair changed configuration beyond its inner EMD budget.",
        )
        _require(_read(repair / "case_index.json") == repairs, "Repair case index differs.")
        for path, digest in _archive(repair).items():
            archived_hashes.setdefault(path, set()).add(digest)
        for case in repairs:
            identity = tuple(case[k] for k in ("dataset", "track", "method"))
            old = next(
                r
                for r in initial
                if tuple(r[k] for k in ("dataset", "track", "method")) == identity
            )
            _require(case["input"] == old["input"], "Repair changed the observation input.")
            _require(
                _read(_local(run, old["path"]) / "status.json")["status"] == "FAIL",
                "Repair supplanted a successful initial case.",
            )
    original_failures = []
    for case in initial:
        if _read(_local(run, case["path"]) / "status.json")["status"] != "PASS":
            original_failures.append(case["path"])
    cache: dict[str, dict[str, Any]] = {}
    records = []
    for case in all_cases:
        if case["input"] not in cache:
            cache[case["input"]] = _input(case["input"])
        try:
            warnings = _runtime_binding(run, case, archived_hashes)
            record = _case(run, case, config, cache[case["input"]])
            record["provenance_warnings"] = warnings
            records.append(record)
        except (ValueError, KeyError, OSError, TypeError) as error:
            records.append({**case, "status": "FAIL", "reason": str(error)})
    success = all(r["status"] == "PASS" for r in records)
    archive_note_file = run / "scale_600/source_archive_provenance.json"
    archive_note = _read(archive_note_file) if archive_note_file.exists() else None
    provenance_warnings = any(r.get("provenance_warnings") for r in records) or (
        archive_note is not None and archive_note["status"] == "WARNING"
    )
    report = {
        "status": ("WARNING" if provenance_warnings else "PASS") if success else "FAIL",
        "saved_output_checks": "PASS" if success else "FAIL",
        "provenance_status": "WARNING" if provenance_warnings else "PASS",
        "extension_archive_provenance": archive_note,
        "original_case_count": len(initial),
        "effective_case_count": len(cases),
        "extension_case_count": len(extension),
        "original_failed_paths_preserved": original_failures,
        "repair_paths": [r["path"] for r in repairs],
        "oracle": config["oracle"],
        "scope": "Saved observations, plans and outputs only; no transport optimizer called.",
        "certificate_scope": (
            "Primal feasibility and objective independently recomputed. Dual bounds and FW gaps "
            "checked for recorded consistency only; dual vectors and minimizing witnesses absent. "
            "FW stationarity never certifies a nonconvex global optimum."
        ),
        "initial_source_hashes_bound": len(sources),
        "live_initial_sources_changed": [p for p, h in sources.items() if sha256(ROOT / p) != h],
        "cases": records,
    }
    with (run / "verification.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            {k: report[k] for k in ("status", "effective_case_count", "extension_case_count")}
        )
    )
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
