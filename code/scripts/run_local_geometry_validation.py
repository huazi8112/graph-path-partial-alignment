"""Run the frozen P10-0 local-geometry partial OT pilot and its two mass tracks."""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import logging
import platform
import sys
import warnings
import zipfile
from pathlib import Path
from time import perf_counter
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402

from paper2_alignment.local_geometry_ot import (  # noqa: E402
    Array,
    IndexArray,
    bounded_cost,
    estimate_cardinality,
    expression_discrepancy,
    geometry_costs,
    neighborhoods,
    solve,
    transport_residual,
)

CONFIG = ROOT / "code/configs/p10_local_geometry_v1.json"
PROTOCOL = ROOT / "docs/protocols/p10_local_geometry_v1.md"
CANDIDATE = "rooted_patch_ot"
RIGID = "rigid"
NOISY = "partial_noise"


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _rotation(angle: float) -> Array:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def _deform(points: Array, region: IndexArray, condition: str, severity: float) -> Array:
    centers = np.array([[-5.0, -0.7], [5.0, 0.7]])
    local = points - centers[region]
    changed = local.copy()
    if condition == "local_scale":
        changed[region == 0] = (1 - 0.36 * severity) * local[region == 0] @ _rotation(0.4)
        changed[region == 1] = (1 + 0.57 * severity) * local[region == 1] @ _rotation(-0.55)
    elif condition in ("nonuniform", NOISY):
        x, y = local.T
        changed[:, 0] += severity * (0.25 * y**2 + 0.16 * x * y)
        changed[:, 1] += severity * (0.31 * x**2 - 0.11 * y * x)
    elif condition == "anisotropic":
        for r, sign in enumerate((-1, 1)):
            stretch = np.array([[1 + 0.7 * severity, 0.45 * sign], [0, 1 - 0.37 * severity]])
            changed[region == r] = local[region == r] @ _rotation(0.33 * sign) @ stretch
    elif condition != RIGID:
        raise ValueError("Unregistered condition.")
    return changed + centers[region]


def _generate(
    seed: int, condition: str, cfg: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    extra = np.random.default_rng(seed + 100_000)
    count, dims = cfg["n_per_slice"], cfg["expression_features"]
    standard = cfg["standard_shared_atoms"]
    centers = np.array([[-5.0, -0.7], [5.0, 0.7]])
    region = np.repeat(np.arange(2), standard // 2)
    points = centers[region] + rng.uniform(-1.7, 1.7, size=(standard, 2))
    programs = rng.normal(0, 0.55, size=(2, dims))
    identity_sd = cfg["shared_identity_sd"]
    expression = programs[region] + rng.normal(0, identity_sd, size=(standard, dims))
    if condition == NOISY:
        choices = cfg["noise_shared_atoms"]
        k = choices[seed % len(choices)]
        removed = extra.choice(standard, size=standard - k, replace=False)
        shared = np.delete(np.arange(standard), removed)
    else:
        shared = np.arange(standard)
    severity = float(rng.uniform(0.8, 1.2))
    rotation = _rotation(float(rng.uniform(-2, 2)))
    translation = rng.uniform(-8, 8, size=2)
    expr_sd = cfg["noise_group_expression_sd"] if condition == NOISY else cfg["expression_noise_sd"]
    views = []
    for side in range(2):
        private = count - len(shared)
        private_region = (np.arange(private) + side) % 2
        private_coordinates = centers[private_region] + rng.uniform(-2.1, 2.1, size=(private, 2))
        coordinates = np.vstack((points[shared], private_coordinates))
        regions = np.r_[region[shared], private_region]
        private_expression = programs[private_region] + rng.normal(
            0, identity_sd, size=(private, dims)
        )
        features = np.vstack((expression[shared], private_expression))
        features += rng.normal(0, expr_sd, size=features.shape)
        if side:
            coordinates = (
                _deform(coordinates, regions, condition, severity) @ rotation + translation
            )
        if condition == NOISY:
            coordinates += extra.normal(0, cfg["noise_group_coordinate_sd"], size=coordinates.shape)
        order = rng.permutation(count)
        identity = np.r_[shared, -1 - side * count - np.arange(private)]
        views.append(
            (
                {
                    "coordinates": coordinates[order].tolist(),
                    "expression": features[order].tolist(),
                },
                {"regions": regions[order].tolist(), "latent_ids": identity[order].tolist()},
            )
        )
    source, source_ref = views[0]
    target, target_ref = views[1]
    target_positions = {x: j for j, x in enumerate(target_ref["latent_ids"])}
    truth = [(i, target_positions[x]) for i, x in enumerate(source_ref["latent_ids"]) if x >= 0]
    return (
        {"source": source, "target": target, "observed_row_ids": list(range(count))},
        {
            "true_pairs": truth,
            "source": source_ref,
            "target": target_ref,
            "seed": seed,
            "condition": condition,
            "severity": severity,
            "rigid_rotation": rotation.tolist(),
            "rigid_translation": translation.tolist(),
        },
    )


def _distances(x: Array, y: Array) -> tuple[Array, Array]:
    mats = [np.linalg.norm(p[:, None] - p[None, :], axis=2) for p in (x, y)]
    scaled = [d / np.median(d[np.triu_indices(len(d), 1)]) for d in mats]
    peak = max(d.max() for d in scaled)
    return scaled[0] / peak, scaled[1] / peak


def _gw_terms(x: Array, y: Array, plan: Array) -> tuple[float, Array]:
    contraction = (x**2 @ plan.sum(1))[:, None] + (y**2 @ plan.sum(0))[None, :] - 2 * x @ plan @ y.T
    return float(np.sum(contraction * plan)), contraction


def _baseline(
    alpha: float,
    expression: Array,
    distances: tuple[Array, Array],
    capacity: Array,
    mass: float,
    starts: dict[str, Array],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    ot = importlib.import_module("ot")
    x, y = distances
    best: dict[str, Any] = {}
    records = []
    # POT checks warm-start capacities without tolerance. Use integer atom units
    # for these equal-capacity pilots; its product start is generated internally.
    atom_count = len(capacity)
    mass_units = round(mass * atom_count)
    units = np.ones_like(capacity)
    for name, initial in starts.items():
        warm = None
        if name != "product":
            warm = np.rint(initial * atom_count)
            if (
                not np.allclose(warm, initial * atom_count, atol=1e-8, rtol=0)
                or transport_residual(warm, units, units, mass_units) != 0
            ):
                raise RuntimeError(f"Invalid atom-unit warm start: {name}.")
        kwargs = dict(
            m=mass_units,
            G0=warm,
            log=True,
            loss_fun="square_loss",
            symmetric=True,
            warn=True,
            numItermax=cfg["baseline_iteration_limit"],
            tol=cfg["baseline_tolerance"],
            nb_dummies=1,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if alpha == 1:
                plan, log = ot.gromov.partial_gromov_wasserstein(x, y, units, units, **kwargs)
                library_value = log["partial_gw_dist"]
            else:
                plan, log = ot.gromov.partial_fused_gromov_wasserstein(
                    mass_units * expression, x, y, units, units, alpha=alpha, **kwargs
                )
                library_value = log["partial_fgw_dist"]
        plan = np.asarray(plan, dtype=float) / atom_count
        residual = transport_residual(plan, capacity, capacity, mass)
        if not np.isfinite(plan).all() or residual > cfg["feasibility_tolerance"]:
            raise RuntimeError(f"Nonfeasible GW/FGW plan from start {name}: {residual:g}.")
        quadratic, contraction = _gw_terms(x, y, plan)
        value = float((1 - alpha) * np.sum(expression * plan) / mass + alpha * quadratic / mass**2)
        if abs(value - float(library_value) / mass_units**2) > 1e-8:
            raise RuntimeError("Independent normalized GW/FGW objective disagrees with POT.")
        gradient = (1 - alpha) * expression / mass + 2 * alpha * contraction / mass**2
        lower = solve(gradient, capacity, capacity, mass).dual_bound
        gap = max(0.0, float(np.sum(gradient * plan) - lower))
        loss = list(map(float, log["loss"]))
        records.append(
            {
                "start": name,
                "objective": value,
                "objective_trace_native_units": loss,
                "fw_gap_upper": gap,
                "iterations": len(loss) - 1,
                "hit_iteration_cap": len(loss) - 1 >= cfg["baseline_iteration_limit"],
                "warnings": [str(w.message) for w in caught],
                "residual": residual,
            }
        )
        if not best or value < best["objective"]:
            best = dict(plan=plan, objective=value, residual=residual, fw_gap_upper=gap, start=name)
    return {**best, "starts": records}


def _hard(plan: Array, capacity: Array, count: int) -> list[list[int]]:
    mass = count / len(capacity)
    projected = solve(-plan, capacity, capacity, mass).plan
    rows, cols = np.where(projected > 0.5 / len(capacity))
    if len(rows) != count or len(set(rows)) != count or len(set(cols)) != count:
        raise RuntimeError("Hard decode did not yield a matching of the requested cardinality.")
    return [[int(i), int(j)] for i, j in zip(rows, cols, strict=True)]


def _predict(
    obs: dict[str, Any], cfg: dict[str, Any], seed: int, oracle_count: int | None
) -> dict[str, Any]:
    start = perf_counter()
    x, y = (np.asarray(obs[side]["coordinates"], dtype=float) for side in ("source", "target"))
    ex, ey = (np.asarray(obs[side]["expression"], dtype=float) for side in ("source", "target"))
    raw_expression = expression_discrepancy(ex, ey)
    expression = bounded_cost(raw_expression)
    expression_seconds = perf_counter() - start
    start = perf_counter()
    count = (
        estimate_cardinality(raw_expression, cfg["mass_expression_rms_cutoff"])
        if oracle_count is None
        else oracle_count
    )
    estimate_seconds = perf_counter() - start
    start = perf_counter()
    hx, hy = (neighborhoods(points, cfg["neighbors"]) for points in (x, y))
    radial, patch = geometry_costs(hx, hy)
    geometry_seconds = perf_counter() - start
    start = perf_counter()
    distances = _distances(x, y)
    global_seconds = perf_counter() - start
    weight = cfg["local_geometry_weight"]
    capacity = np.full(len(x), 1 / len(x))
    mass = count / len(x)
    outputs = {}
    costs = {
        "expression_ot": expression,
        "radial_geometry_ot": radial,
        "patch_geometry_ot": patch,
        "radial_expression_ot": (1 - weight) * expression + weight * radial,
        CANDIDATE: (1 - weight) * expression + weight * patch,
    }
    for method, cost in costs.items():
        start = perf_counter()
        linear = solve(cost, capacity, capacity, mass)
        outputs[method] = {
            "plan": linear.plan,
            "objective": linear.objective,
            "dual_bound": linear.dual_bound,
            "residual": linear.residual,
            "solve_seconds": perf_counter() - start,
        }

    # Give both nonconvex baselines the same fixed warm starts, including the strongest local arms.
    starts = {"product": np.outer(capacity, capacity) * mass}
    starts.update({name: row["plan"] for name, row in outputs.items()})
    rng = np.random.default_rng(seed + 55_021)
    for index in range(cfg["random_starts"]):
        plan = np.zeros_like(expression)
        plan[rng.permutation(len(x))[:count], rng.permutation(len(y))[:count]] = 1 / len(x)
        starts[f"random_{index}"] = plan
    for method, alpha in [("partial_gw", 1.0)] + [
        (f"partial_fgw_{round(100 * a):03d}", a) for a in cfg["fgw_weights"]
    ]:
        start = perf_counter()
        if mass == 0:
            result = dict(
                plan=np.zeros_like(expression),
                objective=0.0,
                residual=0.0,
                fw_gap_upper=0.0,
                starts=[],
                start="zero_mass",
            )
        else:
            result = _baseline(alpha, expression, distances, capacity, mass, starts, cfg)
        outputs[method] = {**result, "solve_seconds": perf_counter() - start}
    for row in outputs.values():
        start = perf_counter()
        plan = row["plan"]
        row["pairs"] = _hard(plan, capacity, count)
        row["decode_seconds"] = perf_counter() - start
        row["plan"] = plan.tolist()
    return {
        "count": count,
        "mass": mass,
        "outputs": outputs,
        "preparation_seconds": {
            "expression": expression_seconds,
            "mass": estimate_seconds,
            "local_geometry": geometry_seconds,
            "global_geometry": global_seconds,
        },
        "observed_costs": {key: value.tolist() for key, value in costs.items()},
        "source_neighbors": hx.members.tolist(),
        "target_neighbors": hy.members.tolist(),
    }


def _precision_recall_f1(predicted: set[Any], truth: set[Any]) -> tuple[float, float, float]:
    overlap = len(predicted & truth)
    return (
        overlap / max(1, len(predicted)),
        overlap / len(truth),
        2 * overlap / (len(predicted) + len(truth)),
    )


def _evaluate(pred: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    truth = set(map(tuple, reference["true_pairs"]))
    truth_support = [set(column) for column in zip(*truth, strict=True)]
    region_source = np.asarray(reference["source"]["regions"])
    region_target = np.asarray(reference["target"]["regions"])
    metrics = {}
    for method, record in pred["outputs"].items():
        plan = np.asarray(record["plan"])
        pairs = set(map(tuple, record["pairs"]))
        p, r, f1 = _precision_recall_f1(pairs, truth)
        support = [
            _precision_recall_f1({pair[i] for pair in pairs}, truth_support[i]) for i in (0, 1)
        ]
        true_mass = sum(float(plan[i, j]) for i, j in truth)
        match_mass = pred["mass"]
        region_mass = float(plan[region_source[:, None] == region_target[None, :]].sum())
        metrics[method] = {
            "pair_precision": p,
            "pair_recall": r,
            "pair_f1": f1,
            "source_support_precision": support[0][0],
            "source_support_recall": support[0][1],
            "source_support_f1": support[0][2],
            "target_support_precision": support[1][0],
            "target_support_recall": support[1][1],
            "target_support_f1": support[1][2],
            "support_f1": float(np.mean(support, axis=0)[2]),
            "pair_f1_conditioned_on_true_supports": _precision_recall_f1(
                {(i, j) for i, j in pairs if i in truth_support[0] and j in truth_support[1]}, truth
            )[2],
            "region_mass_agreement": region_mass / match_mass if match_mass else 0.0,
            "true_edge_mass": true_mass,
            "true_edge_mass_fraction": true_mass / match_mass if match_mass else 0.0,
            "zero_mass_decoded_edges": sum(int(plan[i, j] <= 1e-10) for i, j in pairs),
            "source_unmatched_mass": 1 - match_mass,
            "target_unmatched_mass": 1 - match_mass,
            "true_unmatched_mass": 1 - len(truth) / len(plan),
            "estimated_count_error": pred["count"] - len(truth),
            "objective": record["objective"],
            "residual": record["residual"],
            "solve_seconds": record["solve_seconds"],
            "decode_seconds": record["decode_seconds"],
        }
    ranks = {}
    for name in ("radial_geometry_ot", "patch_geometry_ot"):
        cost = np.asarray(pred["observed_costs"][name])
        ranks[name] = {
            "mean_row_fraction_strictly_better_than_truth": float(
                np.mean([np.mean(cost[i] < cost[i, j] - 1e-12) for i, j in truth])
            ),
            "mean_true_pair_cost": float(np.mean([cost[i, j] for i, j in truth])),
            "mean_bidirectional_true_neighborhood_retention": float(
                np.mean(
                    [
                        len(
                            {j2 for i2, j2 in truth if i2 in pred["source_neighbors"][i][1:]}
                            & set(pred["target_neighbors"][j][1:])
                        )
                        / (len(pred["source_neighbors"][i]) - 1)
                        for i, j in truth
                    ]
                )
            ),
        }
    return {"reference_count": len(truth), "metrics": metrics, "geometry_diagnostics": ranks}


def _mean_scores(
    evaluations: dict[str, Any], conditions: list[str], seeds: list[int]
) -> dict[str, Any]:
    methods = evaluations[f"{conditions[0]}_{seeds[0]}"]["metrics"]
    return {
        method: {
            key: float(
                np.mean(
                    [
                        evaluations[f"{condition}_{seed}"]["metrics"][method][key]
                        for condition in conditions
                        for seed in seeds
                    ]
                )
            )
            for key in columns
        }
        for method, columns in methods.items()
    }


def _summarize(
    cfg: dict[str, Any], pred: dict[str, Any], results: dict[str, Any]
) -> dict[str, Any]:
    seeds, conditions = cfg["seeds"], cfg["conditions"]
    gate = cfg["gate"]
    primary_conditions = gate["primary_conditions"]
    tables = {}
    for track, rows in results.items():
        tables[track] = {
            name: _mean_scores(rows, group, seeds)
            for name, group in [
                *((cond, [cond]) for cond in conditions),
                ("primary", primary_conditions),
            ]
        }
    estimated, oracle = tables["estimated"]["primary"], tables["oracle"]["primary"]
    baselines = [m for m in estimated if m != CANDIDATE]
    best = max(baselines, key=lambda m: estimated[m]["pair_f1"])
    best_oracle = max(baselines, key=lambda m: oracle[m]["pair_f1"])
    best_support = max(baselines, key=lambda m: estimated[m]["support_f1"])
    rigid = tables["estimated"][RIGID]
    best_rigid = max(baselines, key=lambda m: rigid[m]["pair_f1"])
    block_deltas = np.asarray(
        [
            np.mean(
                [
                    results["estimated"][f"{c}_{seed}"]["metrics"][CANDIDATE]["pair_f1"]
                    - results["estimated"][f"{c}_{seed}"]["metrics"][best]["pair_f1"]
                    for c in primary_conditions
                ]
            )
            for seed in seeds
        ]
    )
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    draws = rng.choice(block_deltas, size=(cfg["bootstrap_draws"], len(seeds)), replace=True)
    interval = [float(np.quantile(draws.mean(axis=1), q)) for q in (0.025, 0.975)]
    gain = float(block_deltas.mean())
    support_delta = estimated[CANDIDATE]["support_f1"] - estimated[best_support]["support_f1"]
    oracle_delta = oracle[CANDIDATE]["pair_f1"] - oracle[best_oracle]["pair_f1"]
    rigid_delta = rigid[CANDIDATE]["pair_f1"] - rigid[best_rigid]["pair_f1"]
    checks = {
        "estimated_pair_gain": gain >= gate["minimum_estimated_f1_gain"],
        "estimated_paired_interval": interval[0] > gate["minimum_paired_lower_bound"],
        "estimated_support": support_delta >= -gate["maximum_support_f1_loss"],
        "oracle_pair_guard": oracle_delta >= -gate["maximum_oracle_f1_loss"],
        "rigid_guard": rigid_delta >= -gate["maximum_rigid_f1_loss"],
    }
    stability: dict[str, Any] = {}
    for track, rows in results.items():
        stability[track] = {}
        for c in primary_conditions:
            methods = tables[track][c]
            stability[track][c] = {
                method: {
                    "mean_signed_pair_f1_change_from_rigid": (
                        methods[method]["pair_f1"] - tables[track][RIGID][method]["pair_f1"]
                    ),
                    "mean_absolute_plan_l1_change_from_rigid": float(
                        np.mean(
                            [
                                np.abs(
                                    np.asarray(pred[track][f"{c}_{s}"]["outputs"][method]["plan"])
                                    - np.asarray(
                                        pred[track][f"{RIGID}_{s}"]["outputs"][method]["plan"]
                                    )
                                ).sum()
                                for s in seeds
                            ]
                        )
                    ),
                }
                for method in methods
            }
    mass_stats = {}
    for cond in conditions:
        estimates = [pred["estimated"][f"{cond}_{s}"]["count"] for s in seeds]
        true = [results["estimated"][f"{cond}_{s}"]["reference_count"] for s in seeds]
        error = np.asarray(estimates) - np.asarray(true)
        mass_stats[cond] = {
            "mean_true_count": float(np.mean(true)),
            "mean_estimated_count": float(np.mean(estimates)),
            "mean_absolute_count_error": float(np.mean(np.abs(error))),
            "mean_signed_count_error": float(error.mean()),
            "exact_counts": int((error == 0).sum()),
        }
    geometry = {}
    for cond in conditions:
        values = [results["estimated"][f"{cond}_{s}"]["geometry_diagnostics"] for s in seeds]
        geometry[cond] = {
            method: {key: float(np.mean([d[method][key] for d in values])) for key in metrics}
            for method, metrics in values[0].items()
        }
    return {
        "decision": "GO" if all(checks.values()) else "STOP",
        "checks": checks,
        "primary": {
            "strongest_estimated_pair": best,
            "strongest_estimated_support": best_support,
            "strongest_oracle_pair": best_oracle,
            "strongest_rigid_pair": best_rigid,
            "estimated_pair_delta": gain,
            "estimated_pair_delta_bootstrap95": interval,
            "estimated_support_delta": support_delta,
            "oracle_pair_delta": oracle_delta,
            "estimated_rigid_pair_delta": rigid_delta,
            "estimated_paired_block_deltas": block_deltas.tolist(),
        },
        "tables": tables,
        "stability": stability,
        "mass": mass_stats,
        "geometry": geometry,
    }


def _write_summary_table(path: Path, summary: dict[str, Any]) -> None:
    tables = summary["tables"]
    example = tables["estimated"][RIGID][CANDIDATE]
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["track", "condition", "method", *example])
        writer.writeheader()
        for track, groups in tables.items():
            for condition, methods in groups.items():
                for method, metrics in methods.items():
                    writer.writerow(
                        {"track": track, "condition": condition, "method": method, **metrics}
                    )


def _history() -> dict[str, str]:
    names = (
        "robust_partial_alignment",
        "robust_independent",
        "risk_coverage",
        "candidate_coverage",
    )
    paths = [f"runs/research/p09_{name}_001/sha256_manifest.json" for name in names]
    bound = {path: sha256(ROOT / path) for path in paths}
    latest = _read(ROOT / paths[-1])
    for name, expected in latest["prior_evidence"].items():
        if sha256(ROOT / name) != expected:
            raise RuntimeError(f"P09 sealed evidence changed: {name}")
    return bound


def _execute(output: Path) -> dict[str, Any]:
    cfg = _read(CONFIG)
    binding = _history()
    code = [
        Path(__file__),
        CONFIG,
        PROTOCOL,
        ROOT / "code/scripts/Start-Research.ps1",
        ROOT / "code/scripts/project_runtime.py",
        ROOT / "code/tests/test_local_geometry_ot.py",
        ROOT / "code/src/paper2_alignment/local_geometry_ot/__init__.py",
    ]
    with zipfile.ZipFile(output / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for path in code:
            archive.write(path, path.relative_to(ROOT).as_posix())
    _write(output / "source_hashes.json", {p.relative_to(ROOT).as_posix(): sha256(p) for p in code})
    _write(output / "p09_binding.json", binding)
    (output / "effective_config.json").write_bytes(CONFIG.read_bytes())
    (output / "protocol.md").write_bytes(PROTOCOL.read_bytes())
    _write(
        output / "environment.json",
        {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "scipy": importlib.import_module("scipy").__version__,
            "pot": importlib.import_module("ot").__version__,
            "blas_environment_threads": 2,
            "dtype": "float64",
        },
    )
    observations, truth, seeds_by_id = {}, {}, {}
    for condition in cfg["conditions"]:
        for seed in cfg["seeds"]:
            label = f"{condition}_{seed}"
            observations[label], truth[label] = _generate(seed, condition, cfg)
            seeds_by_id[label] = seed
    _write(output / "observations.json", observations)
    _write(output / "reference.json", truth)
    _write(
        output / "oracle_counts.json", {key: len(ref["true_pairs"]) for key, ref in truth.items()}
    )
    del truth
    obs = _read(output / "observations.json")
    for track in ("estimated", "oracle"):
        counts = _read(output / "oracle_counts.json") if track == "oracle" else {}
        predictions = {}
        for name, observation in obs.items():
            predictions[name] = _predict(observation, cfg, seeds_by_id[name], counts.get(name))
            logging.info("%s %s count %s", track, name, predictions[name]["count"])
        _write(output / f"{track}_predictions.json", predictions)
        _write(
            output / f"{track}_seal.json",
            {
                name: sha256(output / name)
                for name in (
                    "observations.json",
                    "effective_config.json",
                    f"{track}_predictions.json",
                    *(("oracle_counts.json",) if track == "oracle" else ()),
                )
            },
        )
        del predictions
    return _score_sealed(output, "evaluation.json")


def _score_sealed(output: Path, evaluation_name: str) -> dict[str, Any]:
    for track in ("estimated", "oracle"):
        for name, expected in _read(output / f"{track}_seal.json").items():
            if sha256(output / name) != expected:
                raise ValueError(f"Sealed prediction input changed: {name}.")
    if _history() != _read(output / "p09_binding.json"):
        raise RuntimeError("P09 archive identities changed during the pilot.")
    cfg = _read(output / "effective_config.json")
    truth = _read(output / "reference.json")
    tracks = {
        track: _read(output / f"{track}_predictions.json") for track in ("estimated", "oracle")
    }
    evaluated = {
        track: {name: _evaluate(record, truth[name]) for name, record in records.items()}
        for track, records in tracks.items()
    }
    summary = _summarize(cfg, tracks, evaluated)
    _write(output / evaluation_name, evaluated)
    _write(output / "summary.json", summary)
    _write_summary_table(output / "summary.csv", summary)
    return summary


def _closeout(output: Path) -> int:
    if output.parent != (ROOT / "runs/research").resolve() or not output.name.startswith(
        "p10_local_geometry_"
    ):
        raise ValueError("Closeout requires a P10-0 research run directory.")
    status = _read(output / "status.json")
    if status["status"] != "FAIL" or "int32 is not JSON serializable" not in status["error"]:
        raise ValueError("This closeout only applies to the preserved integer serialization error.")
    summary = _score_sealed(output, "verified_evaluation.json")
    with zipfile.ZipFile(
        output / "closeout_source_snapshot.zip", "x", zipfile.ZIP_DEFLATED
    ) as archive:
        for path in (Path(__file__), ROOT / "code/scripts/Start-Research.ps1"):
            archive.write(path, path.relative_to(ROOT).as_posix())
    _write(
        output / "closeout_status.json",
        {
            "status": "PASS",
            "scientific_decision": summary["decision"],
            "source_sha256": sha256(Path(__file__)),
            "scoring_only": True,
            "new_solves": 0,
            "original_failure_preserved": True,
        },
    )
    logging.info("Closed out %s: %s", output.relative_to(ROOT), summary["decision"])
    return 0


def main() -> int:
    """Execute one new run, preserve failures and log the frozen scientific decision."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closeout", type=Path)
    args = parser.parse_args()
    if args.closeout:
        return _closeout(args.closeout.resolve())
    if not PROTOCOL.is_file() or not CONFIG.is_file():
        raise FileNotFoundError(
            "This unregistered P10 pilot CLI requires its original research protocol/config. "
            "Its distance helper remains available to historical_real_baselines; "
            "use reproduce.py list for supported paper tasks."
        )
    output = new_artifact_directory(ROOT, "research", "p10_local_geometry")
    handler = logging.FileHandler(output / "run.log", mode="x", encoding="utf-8")
    logging.getLogger().addHandler(handler)
    try:
        summary = _execute(output)
    except Exception as error:
        logging.exception("P10-0 failed; run retained.")
        _write(output / "status.json", {"status": "FAIL", "error": repr(error)})
        raise
    else:
        _write(
            output / "status.json", {"status": "PASS", "scientific_decision": summary["decision"]}
        )
        logging.info("Completed %s: %s", output.relative_to(ROOT), summary["decision"])
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
