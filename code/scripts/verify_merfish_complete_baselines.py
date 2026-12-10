"""Independently check saved MERFISH plans and produce posthoc attribution.

This verifier never fits or selects a transport plan. Its two direct HiGHS
oracles certify numerical first-order conditions, not global optimality.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import traceback
import zipfile
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime

PACKAGE = Path(__file__).resolve().parents[2]
prepare_runtime(PACKAGE)

import numpy as np  # noqa: E402
from scipy.optimize import linprog  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse import csr_matrix, load_npz  # type: ignore[import-untyped]  # noqa: E402

ROOT = PACKAGE
RUN = ROOT / "runs/research/merfish_complete_baselines_001"
CHECKS: list[dict[str, Any]] = []
READS: dict[str, str] = {}
MAXIMA: dict[str, float] = {}
POSTHOC: list[dict[str, Any]] = []
TANGENT_ARRAYS: dict[str, np.ndarray] = {}
TANGENT_CERTS: dict[str, Any] = {}
SOURCE_EPOCH_CHANGES: dict[str, Any] = {}
ATOL = 1e-10
RTOL = 1e-10


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(path: Path) -> str:
    key = path.resolve().relative_to(ROOT).as_posix()
    value = digest(path)
    READS[key] = value
    return value


def read_json(path: Path) -> Any:
    identity(path)
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    identity(path)
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def archive_arrays(path: Path) -> dict[str, np.ndarray]:
    identity(path)
    with np.load(path, allow_pickle=False) as arrays:
        return {key: arrays[key] for key in arrays.files}


def check(name: str, passed: bool | np.bool_, detail: Any = None) -> None:
    if not passed:
        raise AssertionError(name + ": " + str(detail))
    CHECKS.append({"check": name, "status": "PASS", "detail": detail})


def close(actual: Any, expected: Any, name: str) -> None:
    if expected is None:
        check(name, actual in (None, ""), "undefined must remain null")
        return
    a, b = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    if not np.allclose(a, b, atol=ATOL, rtol=RTOL):
        raise AssertionError(f"{name}: actual={actual!r}, expected={expected!r}")
    delta = float(np.max(np.abs(a - b))) if a.size else 0.0
    MAXIMA[name.split(":")[0]] = max(MAXIMA.get(name.split(":")[0], 0.0), delta)


def number(row: dict[str, str], key: str) -> float | None:
    return float(row[key]) if row[key] != "" else None


def verify_hash_mapping(mapping: dict[str, str], base: Path) -> None:
    for name, expected in mapping.items():
        path = (base / name).resolve()
        check("hash_path_inside_project", path.is_relative_to(ROOT), name)
        check("bound_file_hash", identity(path) == expected, name)


def feasible(p: np.ndarray, a: np.ndarray, b: np.ndarray, mass: float) -> float:
    check("plan_shape_domain", p.shape == (len(a), len(b)), list(p.shape))
    check("plan_finite_nonnegative", bool(np.isfinite(p).all() and np.all(p >= 0)))
    residual = max(
        abs(float(p.sum()) - mass),
        0.0,
        float(np.max(p.sum(axis=1) - a)),
        float(np.max(p.sum(axis=0) - b)),
    )
    return residual


def quadratic(
    p: np.ndarray, e: np.ndarray, dx: np.ndarray, dy: np.ndarray, mass: float
) -> tuple[float, float]:
    """Independent expansion uses actual partial row/column marginals, not a/b."""
    r, c = p.sum(axis=1), p.sum(axis=0)
    q = r @ (dx * dx) @ r + c @ (dy * dy) @ c
    q -= 2 * np.sum(p * (dx @ p @ dy.T))
    return float(np.sum(e * p) / mass), float(q / (mass * mass))


def objective(components: tuple[float, float], alpha: float) -> float:
    return (1 - alpha) * components[0] + alpha * components[1]


def independent_gradient(
    p: np.ndarray,
    e: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    mass: float,
    alpha: float,
) -> np.ndarray:
    r, c = p.sum(axis=1), p.sum(axis=0)
    contraction = (dx * dx) @ r
    contraction = contraction[:, None] + ((dy * dy) @ c)[None, :]
    contraction -= 2 * (dx @ p @ dy.T)
    return (1 - alpha) * e / mass + 2 * alpha * contraction / mass**2


def verify_tangent(
    key: str,
    p: np.ndarray,
    e: np.ndarray,
    dx: np.ndarray,
    dy: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    mass: float,
    alpha: float,
    runtime: dict[str, Any],
    acceptance: float,
) -> None:
    """Exactly one authorized direct LP per prespecified selected plan."""
    g = independent_gradient(p, e, dx, dy, mass, alpha)
    TANGENT_ARRAYS[key + "_gradient"] = g
    n, m = p.shape
    indices = np.arange(n * m)
    constraint_rows = np.concatenate((np.repeat(np.arange(n), m), n + np.tile(np.arange(m), n)))
    aub = csr_matrix(
        (np.ones(2 * n * m), (constraint_rows, np.tile(indices, 2))), shape=(n + m, n * m)
    )
    aeq = csr_matrix((np.ones(n * m), (np.zeros(n * m, dtype=int), indices)), shape=(1, n * m))
    cert = {
        "attempted": True,
        "primal_feasibility_tolerance": 1e-9,
        "dual_feasibility_tolerance": 1e-9,
        "acceptance": acceptance,
    }
    TANGENT_CERTS[key] = cert
    lp = linprog(
        g.ravel(),
        A_ub=aub,
        b_ub=np.concatenate((a, b)),
        A_eq=aeq,
        b_eq=np.array([mass]),
        bounds=(0, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9},
    )
    cert.update(status=int(lp.status), success=bool(lp.success), message=lp.message)
    if lp.x is not None:
        TANGENT_ARRAYS[key + "_oracle_plan"] = np.asarray(lp.x).reshape(p.shape)
    check("two_tangent_LP_exit", bool(lp.success) and lp.status == 0, key)
    oracle = np.asarray(lp.x).reshape(p.shape)
    raw = np.asarray(lp.ineqlin.marginals)
    raw_x, raw_y = raw[:n], raw[n:]
    gamma = float(lp.eqlin.marginals[0])
    safe_x, safe_y = np.minimum(raw_x, 0), np.minimum(raw_y, 0)
    violation = max(0.0, float(np.max(safe_x[:, None] + safe_y[None, :] + gamma - g)))
    safe_gamma = gamma - violation
    dual_residual = max(0.0, float(np.max(safe_x[:, None] + safe_y[None, :] + safe_gamma - g)))
    lower_bound = float(np.dot(a, safe_x) + np.dot(b, safe_y) + mass * safe_gamma)
    primal = float(np.sum(g * oracle))
    selected_tangent = float(np.sum(g * p))
    fw_upper = selected_tangent - lower_bound
    residual = feasible(oracle, a, b, mass)
    cert.update(
        primal_residual=residual,
        primal_objective=primal,
        inequality_dual_maximum=float(max(raw.max(), 0)),
        correction_violation=violation,
        corrected_equality_dual=safe_gamma,
        corrected_dual_residual=dual_residual,
        corrected_lower_bound=lower_bound,
        primal_dual_gap=primal - lower_bound,
        selected_tangent=selected_tangent,
        fw_upper=fw_upper,
        saved_runtime_fw_upper=float(runtime["fw_gap"]),
        fw_upper_difference=fw_upper - float(runtime["fw_gap"]),
    )
    for name, value in (
        ("row_dual_raw", raw_x),
        ("column_dual_raw", raw_y),
        ("row_dual_corrected", safe_x),
        ("column_dual_corrected", safe_y),
        ("equality_dual_raw", np.asarray(gamma)),
        ("equality_dual_corrected", np.asarray(safe_gamma)),
    ):
        TANGENT_ARRAYS[key + "_" + name] = value
    check("two_tangent_primal_feasibility", residual <= acceptance, key)
    check("two_tangent_corrected_dual", dual_residual <= acceptance, key)
    check("two_tangent_primal_dual_gap", abs(primal - lower_bound) <= acceptance, key)
    check("two_tangent_FW_upper", -acceptance <= fw_upper <= acceptance, key)
    check(
        "two_tangent_saved_gap_consistency",
        abs(fw_upper - float(runtime["fw_gap"])) <= acceptance,
        key,
    )
    close(primal, float(lp.fun), "tangent_native_primal_value:" + key)


def compare_components(
    saved: dict[str, Any], components: tuple[float, float], alpha: float, label: str
) -> None:
    for key, value in (
        ("expression_component", components[0]),
        ("geometry_component", components[1]),
        ("weighted_expression_component", (1 - alpha) * components[0]),
        ("weighted_geometry_component", alpha * components[1]),
        ("objective", objective(components, alpha)),
    ):
        close(saved[key], value, "objective_components:" + label + ":" + key)


def query_summary(rows: list[dict[str, Any]], diagonal: float) -> dict[str, Any]:
    valid = [row for row in rows if row["covered"]]
    values = [row["error_target_diagonal"] for row in valid]
    fractions = [row["row_mass_fraction"] for row in rows]
    spread = [row["conditional_rms_spread"] for row in valid]
    traces = [row["conditional_covariance_trace"] for row in valid]
    return {
        "reference_count": len(rows),
        "covered_reference_count": len(valid),
        "abstained_reference_count": len(rows) - len(valid),
        "reference_coverage": len(valid) / len(rows),
        "covered_mean_error_target_diagonal": float(np.mean(values)) if valid else None,
        "covered_median_error_target_diagonal": float(np.median(values)) if valid else None,
        "covered_maximum_error_target_diagonal": max(values) if valid else None,
        "all_reference_mean_unit_abstention_loss": (
            sum(row["all_reference_loss"] for row in rows) / len(rows)
        ),
        "queried_row_mass_fraction_minimum": min(fractions),
        "queried_row_mass_fraction_maximum": max(fractions),
        "queried_row_mass_fraction_range": max(fractions) - min(fractions),
        "covered_mean_conditional_covariance_trace": float(np.mean(traces)) if valid else None,
        "covered_mean_conditional_rms_spread": float(np.mean(spread)) if valid else None,
        "covered_mean_conditional_rms_spread_target_diagonal": (
            float(np.mean(spread)) / diagonal if valid else None
        ),
    }


def direct_queries(
    x: np.ndarray,
    y: np.ndarray,
    a: np.ndarray,
    p: np.ndarray,
    sr: np.ndarray,
    tr: np.ndarray,
    diagonal: float,
    atol: float,
) -> list[dict[str, Any]]:
    """Direct weighted arithmetic only; does not call the production evaluator."""
    rows = []
    for index in range(len(sr)):
        ds = np.hypot(x[:, 0] - sr[index, 0], x[:, 1] - sr[index, 1])
        dt = np.hypot(y[:, 0] - tr[index, 0], y[:, 1] - tr[index, 1])
        si, ti = int(np.argmin(ds)), int(np.argmin(dt))
        r = float(np.sum(p[si]))
        row = {
            "reference_index": index,
            "source_atom_index": si,
            "nearest_source_atom_distance": float(ds[si]),
            "nearest_target_atom_index": ti,
            "nearest_target_atom_distance": float(dt[ti]),
            "nearest_target_atom_distance_target_diagonal": float(dt[ti] / diagonal),
            "source_capacity": float(a[si]),
            "row_mass": r,
            "row_mass_fraction": float(r / a[si]),
            "covered": r > atol,
            "prediction": None,
            "conditional_covariance_trace": None,
            "conditional_rms_spread": None,
            "conditional_rms_spread_target_diagonal": None,
            "error_target_units": None,
            "error_target_diagonal": None,
            "all_reference_loss": 1.0,
        }
        if r > atol:
            mean = np.sum(p[si, :, None] * y, axis=0) / r
            w = p[si] / r
            offsets = y - mean
            trace = float(np.dot(w, offsets[:, 0] ** 2) + np.dot(w, offsets[:, 1] ** 2))
            error = float(np.linalg.norm(mean - tr[index]))
            row.update(
                prediction=mean.tolist(),
                conditional_covariance_trace=trace,
                conditional_rms_spread=math.sqrt(trace),
                conditional_rms_spread_target_diagonal=math.sqrt(trace) / diagonal,
                error_target_units=error,
                error_target_diagonal=error / diagonal,
                all_reference_loss=error / diagonal,
            )
        rows.append(row)
    return rows


def verify_frozen_source_binding(source: dict[str, str]) -> None:
    """Check the exact fitting-epoch source snapshot, reporting current differences.

    Saved-plan arithmetic does not execute the fitting source. Its provenance is
    the sealed ZIP, whose entire member set and bytes must equal source_binding.
    Current files belong to the verification epoch and may differ after a repair.
    """
    snapshot = RUN / "source_snapshot.zip"
    identity(snapshot)
    with zipfile.ZipFile(snapshot) as archive:
        check("fitting_snapshot_exact_source_set", set(archive.namelist()) == set(source))
        for name, expected in source.items():
            path = (ROOT / name).resolve()
            check("fitting_source_path_inside_project", path.is_relative_to(ROOT), name)
            observed = hashlib.sha256(archive.read(name)).hexdigest()
            check("fitting_snapshot_source_hash", observed == expected, name)
            current = digest(path) if path.is_file() else None
            if current != expected:
                SOURCE_EPOCH_CHANGES[name] = {
                    "fitting_snapshot_sha256": expected,
                    "current_verification_epoch_sha256": current,
                    "binding_basis": "sealed fitting-epoch source_snapshot.zip member",
                }


def verify_saved_run() -> dict[str, Any]:
    row: dict[str, Any]
    # Exact-size invented algebra check before any natural run is read.
    p0 = np.array([[0.1, 0.2], [0.0, 0.3]])
    d0, d1 = np.array([[0.0, 2.0], [2.0, 0.0]]), np.array([[0.0, 3.0], [3.0, 0.0]])
    expanded = quadratic(p0, np.zeros((2, 2)), d0, d1, 0.6)[1]
    literal = (
        sum(
            (d0[i, k] - d1[j, l]) ** 2 * p0[i, j] * p0[k, l]
            for i in range(2)
            for j in range(2)
            for k in range(2)
            for l in range(2)  # noqa: E741
        )
        / 0.6**2
    )
    close(expanded, literal, "independent_quadratic_selfcheck")
    direction = np.array([[0.01, 0.0], [0.0, -0.02]])
    h = 0.001
    finite_difference = (
        objective(quadratic(p0 + h * direction, np.zeros((2, 2)), d0, d1, 0.6), 0.5)
        - objective(quadratic(p0 - h * direction, np.zeros((2, 2)), d0, d1, 0.6), 0.5)
    ) / (2 * h)
    close(
        float(np.sum(independent_gradient(p0, np.zeros((2, 2)), d0, d1, 0.6, 0.5) * direction)),
        finite_difference,
        "independent_gradient_selfcheck",
    )
    status = read_json(RUN / "status.json")
    check("run_terminal_PASS", status["execution"] == "PASS")
    cfg = read_json(RUN / "effective_config.json")
    frozen = read_json(RUN / "plans_frozen.json")
    verify_hash_mapping(frozen, RUN)
    source = read_json(RUN / "source_binding.json")
    verify_frozen_source_binding(source)
    identity(RUN / "source_snapshot.zip")
    with zipfile.ZipFile(RUN / "source_snapshot.zip") as z:
        check("snapshot_exact_source_set", set(z.namelist()) == set(source))
        for name, expected in source.items():
            check(
                "snapshot_source_hash", hashlib.sha256(z.read(name)).hexdigest() == expected, name
            )
    for item in read_json(RUN / "input_bindings.json").values():
        check("input_identity", identity(ROOT / item["path"]) == item["sha256"], item["path"])
    cases = read_json(RUN / "cases.json")
    expected_ids = [f"{track}_{method}" for track in cfg["tracks"] for method in cfg["methods"]]
    check(
        "all12_case_identities", len(cases) == 12 and [c["case_id"] for c in cases] == expected_ids
    )
    supervisors = read_json(RUN / "terminal_cases.json")
    check(
        "all12_terminal_records",
        len(supervisors) == 12 and {s["case_id"] for s in supervisors} == set(expected_ids),
    )
    for s in supervisors:
        case_dir = RUN / "cases" / s["case_id"]
        check(
            "supervisor_exit",
            s["returncode"] == 0 and not s["timed_out"] and not s["supervisor_error"],
            s["case_id"],
        )
        check("supervisor_record_identity", read_json(case_dir / "supervisor.json") == s)
        check("worker_terminal_PASS", read_json(case_dir / "status.json")["execution"] == "PASS")
    common = archive_arrays(RUN / "inputs/common_inputs.npz")
    e, dx, dy, a, b = (common[key] for key in ("expression", "dx", "dy", "a", "b"))
    x, y = common["source_coordinates"], common["target_coordinates"]
    check("common_dimensions", e.shape == (300, 300) and len(common["gene_ids"]) == 483)
    check("positive_capacities", bool(np.all(a > 0) and np.all(b > 0)))
    close([a.sum(), b.sum()], [1, 1], "normalized_capacities")
    coarsening = read_json(RUN / "inputs/coarsening_diagnostics.json")
    count_arrays = {}
    quantization = {}
    for side, caps in (("source", a), ("target", b)):
        atom = archive_arrays(RUN / f"inputs/{side}_atoms.npz")
        path = RUN / f"inputs/{side}_counts.npz"
        identity(path)
        counts = load_npz(path)
        diag = coarsening[side]
        cc = np.bincount(atom["cluster_ids"], minlength=300)
        check(
            "saved_cluster_counts",
            cc.tolist() == diag["cluster_cell_counts"]
            and len(atom["cluster_ids"]) == diag["cells"],
            side,
        )
        close(caps, cc / cc.sum(), "cell_measure_capacities:" + side)
        check("atom_gene_ids", np.array_equal(atom["gene_ids"], common["gene_ids"]), side)
        check(
            "atom_count_domain",
            counts.shape == (300, 483) and counts.dtype == np.int64 and np.all(counts.data >= 0),
            side,
        )
        totals = np.asarray(counts.sum(axis=0)).ravel().tolist()
        check(
            "saved_gene_conservation",
            totals == diag["gene_totals_before"] == diag["gene_totals_after"],
            side,
        )
        rna = np.asarray(counts.sum(axis=1)).ravel()
        check(
            "saved_RNA_conservation",
            rna.tolist() == diag["cluster_total_rna"]
            and int(rna.sum()) == diag["total_rna_before"] == diag["total_rna_after"],
            side,
        )
        rms = np.asarray(diag["cluster_rms_spatial_errors"])
        mx = np.asarray(diag["cluster_max_spatial_errors"])
        close(
            math.sqrt(float(np.dot(cc, rms * rms) / cc.sum())),
            diag["cluster_mean_rms_error"],
            "saved_W2_weighted_accounting:" + side,
        )
        close(float(mx.max()), diag["cluster_mean_max_error"], "saved_Winf_accounting:" + side)
        hd = np.asarray(diag["cluster_rna_weighted_hellinger_dispersion"])
        close(
            float(np.dot(rna, hd) / rna.sum()),
            diag["rna_weighted_mean_hellinger_dispersion"],
            "saved_Hellinger_accounting:" + side,
        )
        close(
            float(hd.mean()),
            diag["atom_uniform_mean_hellinger_dispersion"],
            "saved_Hellinger_mean:" + side,
        )
        count_arrays[side] = counts.toarray()
        quantization[side] = {
            key: diag[key] for key in ("cells", "cluster_mean_rms_error", "cluster_mean_max_error")
        }
    px = count_arrays["source"] / count_arrays["source"].sum(axis=1, keepdims=True)
    py = count_arrays["target"] / count_arrays["target"].sum(axis=1, keepdims=True)
    close(e, 1 - np.sqrt(px) @ np.sqrt(py).T, "common_expression_cost")
    for name, points, distances in (("source", x, dx), ("target", y, dy)):
        raw = np.sqrt(np.sum((points[:, None, :] - points[None, :, :]) ** 2, axis=2))
        close(distances, raw / np.median(raw[raw > 0]), "common_spatial_cost:" + name)
    initials = {
        track: archive_arrays(RUN / f"initializations/{track}.npz") for track in cfg["tracks"]
    }
    mass_by_track = {}
    for track, nominal in cfg["tracks"].items():
        mass = min(nominal, float(a.sum()), float(b.sum()))
        mass_by_track[track] = mass
        meta = read_json(RUN / f"initializations/{track}.json")
        close(meta["effective_mass"], mass, "effective_initial_mass:" + track)
        for name in cfg["starts"]:
            check(
                "all10_initials_feasible",
                feasible(initials[track][name], a, b, mass) <= cfg["feasibility_tolerance"],
                track + ":" + name,
            )
        close(
            initials[track]["product"],
            mass * np.outer(a, b) / (a.sum() * b.sum()),
            "product_initial:" + track,
        )
    arrays_by_case, results, components_by_case = {}, {}, {}
    expected_catalog = []
    for track in cfg["tracks"]:
        for name in cfg["starts"]:
            expected_catalog.append(
                dict(
                    plan_id=f"{track}_initial_{name}",
                    kind="initial",
                    track=track,
                    method=name,
                    case_id=None,
                    path=f"initializations/{track}.npz",
                    key=name,
                )
            )
    valid_native_count = 0
    for case in cases:
        key, track, method = case["case_id"], case["track"], case["method"]
        result = read_json(RUN / "cases" / key / "result.json")
        arrays = archive_arrays(RUN / "cases" / key / "plans.npz")
        arrays_by_case[key], results[key] = arrays, result
        alpha, mass = cfg["alphas"][method], mass_by_track[track]
        close(result["effective_mass"], mass, "effective_case_mass:" + key)
        close(result["alpha"], alpha, "case_alpha:" + key)
        check(
            "all12_selected_feasible",
            feasible(arrays["selected"], a, b, mass) <= cfg["feasibility_tolerance"],
            key,
        )
        comp = quadratic(arrays["selected"], e, dx, dy, mass)
        components_by_case[key] = comp
        compare_components(result, comp, alpha, key)
        incumbents = [("initial", name, initials[track][name]) for name in cfg["starts"]]
        successful = [row for row in result["starts"] if row["native_success"]]
        check("native_success_count", len(successful) == result["native_success_count"], key)
        for record in successful:
            name = record["start"]
            p = arrays["native_" + name]
            check(
                "valid_native_feasible",
                feasible(p, a, b, mass) <= cfg["feasibility_tolerance"],
                key + ":" + name,
            )
            compare_components(record, quadratic(p, e, dx, dy, mass), alpha, key + ":" + name)
            incumbents.append(("native", name, p))
            valid_native_count += 1
        scored = [
            (kind, name, p, objective(quadratic(p, e, dx, dy, mass), alpha))
            for kind, name, p in incumbents
        ]
        minimum = min(item[3] for item in scored)
        tied = [item for item in scored if item[3] <= minimum + cfg["tie_atol"]]
        check(
            "all_own_objective_ties",
            [(r["kind"], r["start"]) for r in result["tied_incumbents"]]
            == [(r[0], r[1]) for r in tied],
            key,
        )
        check(
            "fixed_order_first_incumbent",
            (result["chosen_incumbent_type"], result["chosenstart"]) == tied[0][:2]
            and np.array_equal(arrays["selected"], tied[0][2]),
            key,
        )
        close(result["minimum_objective"], minimum, "minimum_objective:" + key)
        check(
            "saved_stationarity_flag_algebra",
            bool(result["stationarity_pass"])
            == (result["fw_gap"] <= cfg["stationarity_tolerance"]),
            key,
        )
        expected_catalog.append(
            dict(
                plan_id=key,
                kind="selected",
                track=track,
                method=method,
                case_id=key,
                path=f"cases/{key}/plans.npz",
                key="selected",
            )
        )
        for kind, name, _, value in tied:
            expected_catalog.append(
                dict(
                    plan_id=f"{key}_tied_{kind}_{name}",
                    kind="tied",
                    track=track,
                    method=method,
                    case_id=key,
                    path=(
                        f"initializations/{track}.npz"
                        if kind == "initial"
                        else f"cases/{key}/plans.npz"
                    ),
                    key=name if kind == "initial" else "native_" + name,
                )
            )
    catalog = read_json(RUN / "plan_catalog.json")
    check("full_catalog_exact_records", catalog == expected_catalog, len(catalog))
    check("catalog_unique_ids", len({r["plan_id"] for r in catalog}) == len(catalog))
    for item in catalog:
        check("every_catalog_plan_frozen", item["path"] in frozen, item["plan_id"])
    for track in cfg["tracks"]:
        key = track + "_partial_fgw_050"
        verify_tangent(
            key,
            arrays_by_case[key]["selected"],
            e,
            dx,
            dy,
            a,
            b,
            mass_by_track[track],
            0.5,
            results[key],
            cfg["stationarity_tolerance"],
        )
    # All input/plan/source identity checks precede this reference-coordinate read.
    binding = read_json(RUN / "evaluation_bindings.json")
    reference_path = ROOT / binding["path"]
    check("reference_coordinate_identity", identity(reference_path) == binding["sha256"])
    ref = [row for row in read_csv(reference_path) if row["model"] == "identity"]
    ref.sort(key=lambda row: int(row["annotation_index"]))
    check(
        "all13_reference_indices", [int(row["annotation_index"]) for row in ref] == list(range(13))
    )
    sr = np.array([[float(row["source_x"]), float(row["source_y"])] for row in ref])
    tr = np.array([[float(row["target_x"]), float(row["target_y"])] for row in ref])
    diagonal = read_json(RUN / "frame_metadata.json")["target_diagonal"]
    summaries = read_csv(RUN / "landmark_summary.csv")
    queries = read_csv(RUN / "per_landmark_results.csv")
    check(
        "summary_catalog_identity",
        [r["plan_id"] for r in summaries] == [r["plan_id"] for r in catalog],
    )
    check("all_query_record_count", len(queries) == len(catalog) * 13, len(queries))
    by_summary = {row["plan_id"]: row for row in summaries}
    by_query = {}
    for item in catalog:
        key = item["plan_id"]
        raw_rows = [row for row in queries if row["plan_id"] == key]
        check(
            "all_query_identities",
            [int(row["reference_index"]) for row in raw_rows] == list(range(13)),
            key,
        )
        rows = []
        for row in raw_rows:
            for label in ("kind", "track", "method", "case_id"):
                check("query_catalog_join", row[label] == (item[label] or ""), key + ":" + label)
            parsed: dict[str, Any] = {
                name: number(row, name)
                for name in (
                    "row_mass",
                    "row_mass_fraction",
                    "source_capacity",
                    "error_target_units",
                    "error_target_diagonal",
                    "conditional_covariance_trace",
                    "conditional_rms_spread",
                    "conditional_rms_spread_target_diagonal",
                    "all_reference_loss",
                )
            }
            parsed["covered"] = row["covered"] == "True"
            check(
                "query_coverage_rule",
                parsed["covered"] == (parsed["row_mass"] > cfg["row_mass_atol"]),
                key,
            )
            close(
                parsed["row_mass_fraction"],
                parsed["row_mass"] / parsed["source_capacity"],
                "query_mass_fraction",
            )
            if parsed["covered"]:
                close(
                    parsed["error_target_diagonal"],
                    parsed["error_target_units"] / diagonal,
                    "query_error_normalization",
                )
                close(
                    parsed["conditional_rms_spread"] ** 2,
                    parsed["conditional_covariance_trace"],
                    "query_spread_trace",
                )
                close(
                    parsed["conditional_rms_spread_target_diagonal"],
                    parsed["conditional_rms_spread"] / diagonal,
                    "query_spread_normalization",
                )
                close(
                    parsed["all_reference_loss"],
                    parsed["error_target_diagonal"],
                    "covered_unit_loss",
                )
            else:
                check(
                    "abstained_fields_null",
                    row["prediction"] == ""
                    and all(
                        parsed[k] is None
                        for k in (
                            "error_target_units",
                            "error_target_diagonal",
                            "conditional_covariance_trace",
                            "conditional_rms_spread",
                        )
                    ),
                    key,
                )
                close(parsed["all_reference_loss"], 1.0, "abstention_unit_loss")
            rows.append(parsed)
        expected = query_summary(rows, diagonal)
        saved = by_summary[key]
        for label in ("kind", "track", "method", "case_id"):
            check("summary_catalog_join", saved[label] == (item[label] or ""), key + ":" + label)
        for label, value in expected.items():
            close(number(saved, label), value, "summary_algebra:" + label)
        by_query[key] = raw_rows
    for track in cfg["tracks"]:
        key = track + "_partial_fgw_050"
        direct = direct_queries(
            x, y, a, arrays_by_case[key]["selected"], sr, tr, diagonal, cfg["row_mass_atol"]
        )
        for expected, saved in zip(direct, by_query[key]):
            for label, value in expected.items():
                if label == "prediction":
                    actual = json.loads(saved[label]) if saved[label] else None
                elif label == "covered":
                    actual = saved[label] == "True"
                else:
                    actual = number(saved, label)
                close(actual, value, "manual26_queries:" + label)
        for label, value in query_summary(direct, diagonal).items():
            close(number(by_summary[key], label), value, "manual2_summaries:" + label)
    ties = read_csv(RUN / "tie_evaluation_summary.csv")
    check("all12_tie_summary_identities", [r["case_id"] for r in ties] == expected_ids)
    for row in ties:
        values = [
            float(by_summary[item["plan_id"]]["all_reference_mean_unit_abstention_loss"])
            for item in catalog
            if item["kind"] == "tied" and item["case_id"] == row["case_id"]
        ]
        close(float(row["tied_record_count"]), len(values), "tie_record_count")
        for label, value in (
            ("first_record", values[0]),
            ("best_record", min(values)),
            ("worst_record", max(values)),
            ("record_average", float(np.mean(values))),
        ):
            close(
                float(row[label + "_unit_abstention_loss"]), value, "tie_reference_summary:" + label
            )
    raw_identity = read_json(RUN / "identity_reference.json")
    identity_errors = np.sqrt(np.sum((sr - tr) ** 2, axis=1)) / diagonal
    close(raw_identity["errors_target_diagonal"], identity_errors, "raw_coordinate_identity")
    close(
        raw_identity["mean_error_target_diagonal"],
        float(identity_errors.mean()),
        "raw_identity_mean",
    )
    log_path = RUN / "execution.log"
    identity(log_path)
    log = log_path.read_text(encoding="utf-8")
    check("recorded_phase_order", log.index("PHASE2") < log.index("PHASE3") < log.index("PHASE4"))
    for case in cases:
        key, track, method = case["case_id"], case["track"], case["method"]
        alpha = cfg["alphas"][method]
        selected = components_by_case[key]
        initial = quadratic(initials[track]["geometry_positive"], e, dx, dy, mass_by_track[track])
        selected_summary = by_summary[key]
        initial_id = track + "_initial_geometry_positive"
        initial_summary = by_summary[initial_id]
        row = {
            "analysis_role": (
                "posthoc saved-plan attribution; not an optimization or selection rule"
            ),
            "case_id": key,
            "track": track,
            "method": method,
            "alpha": alpha,
            "effective_mass": mass_by_track[track],
            "comparison_initial_id": initial_id,
            "selected_expression_component": selected[0],
            "initial_expression_component": initial[0],
            "delta_expression_component": selected[0] - initial[0],
            "selected_geometry_component": selected[1],
            "initial_geometry_component": initial[1],
            "delta_geometry_component": selected[1] - initial[1],
            "selected_own_objective": objective(selected, alpha),
            "initial_own_objective": objective(initial, alpha),
            "delta_own_objective": objective(selected, alpha) - objective(initial, alpha),
        }
        for label in (
            "all_reference_mean_unit_abstention_loss",
            "covered_mean_error_target_diagonal",
            "reference_coverage",
        ):
            sv, iv = number(selected_summary, label), number(initial_summary, label)
            row["selected_" + label] = sv
            row["initial_" + label] = iv
            row["delta_" + label] = sv - iv if sv is not None and iv is not None else None
        POSTHOC.append(row)
    check("posthoc_all12_same_track_controls", len(POSTHOC) == 12)
    return {
        "cases": len(cases),
        "initials": 10,
        "valid_native_returns": valid_native_count,
        "catalog_records": len(catalog),
        "tied_records": len(catalog) - 22,
        "query_rows": len(queries),
        "manual_query_rows": 26,
        "manual_summary_cases": 2,
        "quantization_saved_accounting": quantization,
        "posthoc_objective_not_higher_count": sum(
            row["delta_own_objective"] <= cfg["tie_atol"] for row in POSTHOC
        ),
        "posthoc_reference_unit_loss_increase_count": sum(
            row["delta_all_reference_mean_unit_abstention_loss"] > 0 for row in POSTHOC
        ),
        "saved_stationarity_pass_count": sum(
            bool(result["stationarity_pass"]) for result in results.values()
        ),
        "independently_verified_tangent_LPs": len(TANGENT_CERTS),
    }


def main() -> int:
    """Verify one frozen common run into a distinct initialized quality run."""
    global ROOT, RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, default=PACKAGE)
    parser.add_argument("--source-run", default="runs/research/merfish_complete_baselines_001")
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args()
    ROOT = args.resource_root.resolve()
    RUN = (ROOT / args.source_run).resolve()
    output = args.run_directory.resolve()
    if not RUN.is_relative_to(ROOT / "runs/research"):
        raise ValueError("The saved scientific source must stay below the selected runs/research.")
    if (
        not output.is_relative_to(ROOT / "runs/quality")
        or not (output / "run_metadata.json").is_file()
    ):
        raise ValueError("Initialize a distinct unused quality run with reproduce.py init first.")
    names = (
        "independent_verification.json",
        "objective_reference_attribution.csv",
        "tangent_certificates.npz",
        "tangent_certificates.json",
        "status.json",
        "source_snapshot.zip",
        "environment.json",
    )
    if any((output / name).exists() for name in names):
        raise RuntimeError("Refuse to overwrite an existing verification output.")
    CHECKS.clear()
    READS.clear()
    MAXIMA.clear()
    POSTHOC.clear()
    TANGENT_ARRAYS.clear()
    TANGENT_CERTS.clear()
    SOURCE_EPOCH_CHANGES.clear()
    report: dict[str, Any] = {
        "status": "FAIL",
        "scientific_validation": False,
        "independent_biological_validation": False,
        "numeric_comparison_atol": ATOL,
        "numeric_comparison_rtol": RTOL,
        "scope": "Independent saved-plan arithmetic and two fixed selected-plan tangent LPs.",
        "source_run": RUN.relative_to(ROOT).as_posix(),
        "attribution_role": "posthoc; no fitting, selection or plan changes",
    }
    try:
        seal = RUN / "sha256_manifest.json"
        report["source_seal_sha256"] = identity(seal)
        verify_hash_mapping(read_json(seal), RUN)
        report["results"] = verify_saved_run()
        check("source_seal_unchanged", digest(seal) == report["source_seal_sha256"])
        path = output / "objective_reference_attribution.csv"
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(POSTHOC[0]))
            writer.writeheader()
            writer.writerows(POSTHOC)
        report["posthoc_attribution_sha256"] = digest(path)
        report["status"] = "PASS"
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
    finally:
        if TANGENT_ARRAYS:
            np.savez_compressed(output / "tangent_certificates.npz", **TANGENT_ARRAYS)
            tangent = {
                "status": report["status"],
                "cases": TANGENT_CERTS,
                "arrays_sha256": digest(output / "tangent_certificates.npz"),
                "scope": "Two fixed FGW0.5 selected tangent LPs; no new plan selection.",
            }
            (output / "tangent_certificates.json").write_text(
                json.dumps(tangent, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
        with zipfile.ZipFile(output / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
            for path in (Path(__file__), PACKAGE / "code/scripts/project_runtime.py"):
                archive.write(path, path.relative_to(PACKAGE).as_posix())
        report.update(
            source_binding_basis="sealed_fitting_epoch_snapshot",
            source_epoch_changes=SOURCE_EPOCH_CHANGES,
            checks=CHECKS,
            comparison_maxima=MAXIMA,
            inputs=READS,
            verifier_sha256=digest(Path(__file__)),
        )
        report["limitations"] = [
            "Saved cluster accounting is checked; "
            "raw-cell aggregation is not rerun by this verifier.",
            "Only two selected FGW0.5 plans receive direct regional-query and tangent-LP checks.",
            "Other query rows receive identity, reporting and summary arithmetic checks.",
            "First-order stationarity proves neither global optimality nor anatomical correctness.",
            "One development pair and thirteen correlated queries are not biological replication.",
        ]
        (output / "independent_verification.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        (output / "environment.json").write_text(
            json.dumps({"python": platform.python_version(), "numpy": np.__version__}, indent=2)
            + "\n",
            encoding="utf-8",
        )
        (output / "status.json").write_text(
            json.dumps({"execution": report["status"], "scope": report["scope"]}, indent=2) + "\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "status": report["status"],
                "results": report.get("results"),
                "error": report.get("error"),
            }
        )
    )
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
