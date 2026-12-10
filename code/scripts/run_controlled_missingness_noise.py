"""Execute the frozen real-geometry missingness/count-noise technical experiment."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

from project_runtime import prepare_runtime, project_root, sha256
from public_input_provenance import provider_files

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # type: ignore[import-untyped]  # noqa: E402
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.dlpfc_inputs import read_metadata, selected_counts  # noqa: E402
from paper2_alignment.natural_pair_inputs import array_coordinates  # noqa: E402
from paper2_alignment.semisynthetic_controls import (  # noqa: E402
    endpoint_views,
    multinomial_frame,
    observation_domains,
    receiver_scores,
)
from run_endpoint_full_baselines import expression_cost, fit, read, seal  # noqa: E402
from run_merfish_complete_baselines import write_csv, write_json  # noqa: E402
from run_mosta_path_diagnostic import common_starts, loss_gradient, solve_branch  # noqa: E402
from run_research import ResourceMonitor  # noqa: E402

CONFIG = ROOT / "code/configs/controlled_missingness_noise_v1.json"
GEOMETRY = {
    "ambient_graph_gw": ("p", "p"),
    "source_restricted_graph_gw": ("s", "p"),
    "target_restricted_graph_gw": ("p", "s"),
    "restricted_graph_gw": ("s", "s"),
    "euclidean_gw": ("e", "e"),
}
ARMS = list(GEOMETRY)[:4]


def workspace(run: Path, case: str) -> Path:
    """Locate a prespecified case workspace without creating or overwriting it."""
    return run / "cases" / case


def result_directory(run: Path, case: str, method: str) -> Path:
    """Return the existing comparator adapter's per-case result location."""
    return workspace(run, case) / "cases" / f"{case}_{method}"


def prepare(run: Path, resource_root: Path | None = None) -> None:
    """Freeze all 48 anonymous cases and separate identities before any model execution."""
    cfg = read(CONFIG)
    resources = ROOT if resource_root is None else resource_root.resolve()
    write_json(run / "config.json", cfg)
    (run / "cases").mkdir()
    (run / "reference").mkdir()
    parent = ROOT / cfg["parent_input_run"]
    for name in ("input_seal.json", "reference_seal.json"):
        for rel, digest in read(parent / name).items():
            if sha256(parent / rel) != digest:
                raise ValueError("Parent input identity changed")
    entries: list[dict[str, Any]] = []
    bindings: dict[str, Any] = {}
    with ResourceMonitor() as monitor:
        for section, section_info in cfg["sections"].items():
            graph_path = (
                ROOT / f"runs/quality/bioinformatics_phase1_001/sealed_graphs/{section}.npz"
            )
            original_binding = read(parent / "input_binding.json")[section + "_768"]
            if sha256(graph_path) != original_binding["graph_sha256"]:
                raise ValueError("Native graph identity changed")
            with np.load(graph_path, allow_pickle=False) as raw:
                xy = raw["xy"].copy()
                graph = csr_matrix(
                    (raw["weights"], raw["indices"], raw["indptr"]), shape=(len(xy), len(xy))
                )
            relative_h5 = section_info["raw_directory"] + f"/{section}_preprocessed.h5"
            provider_files(ROOT, resources, "dlpfc", [relative_h5])
            h5 = resources / relative_h5
            if sha256(h5) != original_binding["raw_counts_sha256"]:
                raise ValueError("Original integer count identity changed")
            meta = read_metadata(h5, section)
            original_xy = array_coordinates(meta.array_coordinates)
            lookup = {tuple(row): i for i, row in enumerate(original_xy)}
            if len(lookup) != len(original_xy):
                raise ValueError("Ambiguous native-coordinate join")
            original_rows = np.asarray([lookup[tuple(row)] for row in xy])
            np.testing.assert_array_equal(original_xy[original_rows], xy)
            with np.load(parent / "inputs" / f"{section}_768.npz", allow_pickle=False) as raw:
                genes = raw["genes"].copy()
            gene_lookup = {gene: i for i, gene in enumerate(meta.gene_ids)}
            counts = selected_counts(meta, original_rows)[
                :, [gene_lookup[g] for g in genes]
            ].toarray()
            if np.any(counts.sum(1) <= 0):
                raise ValueError("Zero selected-gene library; stop before fitting")
            ambient = dijkstra(graph, directed=False)
            upper = ambient[np.triu_indices(len(xy), 1)]
            if not np.isfinite(upper).all():
                raise ValueError("Parent graph must be connected")
            scale = float(np.median(upper[upper > 0]))
            ambient /= scale
            binding: dict[str, Any] = {
                "donor": section_info["donor"],
                "graph_sha256": sha256(graph_path),
                "raw_counts_sha256": sha256(h5),
                "gene_panel_sha256": original_binding["gene_order_sha256"],
                "native_rows": len(xy),
                "distance_scale_array_pitches": scale,
                "coordinate_join_exact": True,
                "independent_specimens_added": 0,
                "domains": {},
            }
            # Parent-wide independent frames make noise comparisons independent of masks.
            frames = {
                (rep, delta, side): multinomial_frame(
                    counts, delta, cfg["seed"] + int(section) * 100 + rep * 2 + side
                )
                for rep in cfg["replicates"]
                for delta in cfg["noise_pseudocounts"]
                for side in (0, 1)
            }
            for family_index, family in enumerate(cfg["domain_families"]):
                source_domain, target_domain = observation_domains(xy, graph, family)
                source_pool, target_pool = np.flatnonzero(source_domain), np.flatnonzero(
                    target_domain
                )
                restricted_x = dijkstra(graph[source_pool][:, source_pool], directed=False) / scale
                restricted_y = dijkstra(graph[target_pool][:, target_pool], directed=False) / scale
                sx_lookup = np.full(len(xy), -1, dtype=int)
                ty_lookup = np.full(len(xy), -1, dtype=int)
                sx_lookup[source_pool] = np.arange(len(source_pool))
                ty_lookup[target_pool] = np.arange(len(target_pool))
                domain_info = {
                    "source_vertices": len(source_pool),
                    "target_vertices": len(target_pool),
                    "common_vertices": int((source_domain & target_domain).sum()),
                    "source_private_vertices": int((source_domain & ~target_domain).sum()),
                    "target_private_vertices": int((target_domain & ~source_domain).sum()),
                }
                binding["domains"][family] = domain_info
                for mass in cfg["masses"]:
                    for rep in cfg["replicates"]:
                        source, target = endpoint_views(
                            source_domain,
                            target_domain,
                            cfg["nodes_per_side"],
                            mass,
                            cfg["seed"] + int(section) + 1000 * family_index + rep,
                        )
                        base = {
                            "source_p": ambient[np.ix_(source, source)],
                            "target_p": ambient[np.ix_(target, target)],
                            "source_s": restricted_x[np.ix_(sx_lookup[source], sx_lookup[source])],
                            "target_s": restricted_y[np.ix_(ty_lookup[target], ty_lookup[target])],
                            "source_e": cdist(xy[source], xy[source]) / scale,
                            "target_e": cdist(xy[target], xy[target]) / scale,
                            "source_xy": xy[source],
                            "target_xy": xy[target],
                            "genes": genes,
                            "source_context_xy": xy[source_pool],
                            "target_context_xy": xy[target_pool],
                        }
                        for delta in cfg["noise_pseudocounts"]:
                            case = (
                                f"{section}_{family}_m{round(mass*100):03}"
                                f"_d{round(delta*100):03}_r{rep}"
                            )
                            work = workspace(run, case)
                            (work / "inputs").mkdir(parents=True)
                            (work / "cases").mkdir()
                            case_cfg = cfg | {"transport_mass": mass}
                            write_json(work / "config.json", case_cfg)
                            left = frames[rep, delta, 0][source]
                            right = frames[rep, delta, 1][target]
                            np.savez_compressed(
                                work / "inputs" / f"{case}.npz",
                                **base,
                                source_counts=left,
                                target_counts=right,
                                expression=expression_cost(left, right),
                            )
                            np.savez_compressed(
                                run / "reference" / f"{case}.npz",
                                source_ids=source,
                                target_ids=target,
                            )
                            entries.append(
                                dict(
                                    case=case,
                                    section=section,
                                    donor=section_info["donor"],
                                    family=family,
                                    mass=mass,
                                    delta=delta,
                                    replicate=rep,
                                )
                            )
            bindings[section] = binding
            print(json.dumps({"prepared_section": section, "cases": len(entries)}), flush=True)
    write_json(run / "preparation_resources.json", monitor.report())
    write_json(run / "entries.json", entries)
    write_json(run / "input_binding.json", bindings)
    sources = [
        CONFIG,
        Path(__file__),
        ROOT / "code/src/paper2_alignment/semisynthetic_controls.py",
        ROOT / "code/scripts/project_runtime.py",
        ROOT / "code/scripts/run_research.py",
        ROOT / "code/scripts/run_merfish_complete_baselines.py",
    ]
    sources += [ROOT / rel for rel in read(parent / "source_binding.json")]
    sources = list(dict.fromkeys(sources))
    with ZipFile(run / "source_snapshot.zip", "x", ZIP_DEFLATED) as archive:
        for path in sources:
            archive.write(path, path.relative_to(ROOT).as_posix())
    binding = seal(sources, ROOT)
    write_json(run / "source_binding.json", binding)
    for entry in entries:
        work = workspace(run, entry["case"])
        write_json(work / "source_binding.json", binding)
        write_json(
            work / "input_seal.json",
            seal(
                [
                    work / "config.json",
                    work / "source_binding.json",
                    work / "inputs" / (entry["case"] + ".npz"),
                ],
                work,
            ),
        )
    write_json(
        run / "input_seal.json",
        seal(
            [
                run / "config.json",
                run / "entries.json",
                run / "input_binding.json",
                run / "source_snapshot.zip",
                *[
                    p
                    for e in entries
                    for p in (
                        workspace(run, e["case"]) / "input_seal.json",
                        workspace(run, e["case"]) / "config.json",
                        workspace(run, e["case"]) / "source_binding.json",
                        workspace(run, e["case"]) / "inputs" / (e["case"] + ".npz"),
                    )
                ],
            ],
            run,
        ),
    )
    write_json(run / "reference_seal.json", seal(list((run / "reference").glob("*.npz")), run))
    write_json(
        run / "environment.json",
        {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "threads_per_worker": 2,
            "workers": cfg["concurrent_workers"],
            "same_existing_environment": True,
        },
    )
    if len(entries) != 48:
        raise ValueError("Incomplete prespecified design")


def fit_cross_arm(work: Path, case: str, method: str) -> None:
    """Fit one additional single-side restriction using the unchanged geometric solver."""
    cfg = read(work / "config.json")
    for rel, digest in read(work / "input_seal.json").items():
        if sha256(work / rel) != digest:
            raise ValueError("Input seal changed")
    for rel, digest in read(work / "source_binding.json").items():
        if sha256(ROOT / rel) != digest:
            raise ValueError("Frozen source changed")
    with np.load(work / "inputs" / (case + ".npz"), allow_pickle=False) as raw:
        left = raw["source_" + GEOMETRY[method][0]]
        right = raw["target_" + GEOMETRY[method][1]]
    starts = common_starts(cfg["nodes_per_side"], cfg["transport_mass"], cfg, 0)
    begin = perf_counter()
    with ResourceMonitor() as monitor:
        native, entries = solve_branch(left, right, starts, cfg)
        candidates = [
            (f"start_{i}", "initial", p, loss_gradient(left, right, p, cfg["transport_mass"])[0])
            for i, p in enumerate(starts)
        ]
        candidates += [
            (f"start_{i}", "native", p, e["loss"]) for i, (p, e) in enumerate(zip(native, entries))
        ]
        best = min(candidates, key=lambda item: item[3])
    output = work / "cases" / f"{case}_{method}"
    np.savez_compressed(
        output / "plans.npz",
        selected=best[2],
        **{f"initial_start_{i}": p for i, p in enumerate(starts)},
        **{f"native_start_{i}": p for i, p in enumerate(native)},
    )
    write_json(
        output / "diagnostics.json",
        {
            "objective": best[3],
            "chosenstart": best[0],
            "chosen_incumbent_type": best[1],
            "native_success_count": len(native),
            "starts": entries,
        },
    )
    write_json(
        output / "resources.json", monitor.report() | {"end_to_end_seconds": perf_counter() - begin}
    )


def execute(run: Path) -> None:
    """Execute every prespecified slot with two independent local worker processes."""
    cfg = read(run / "config.json")
    for rel, digest in read(run / "input_seal.json").items():
        if sha256(run / rel) != digest:
            raise ValueError("Batch input seal changed")

    def one(entry: dict[str, Any], method: str) -> dict[str, Any]:
        case = entry["case"]
        directory = result_directory(run, case, method)
        directory.mkdir(exist_ok=False)
        with (directory / "worker.log").open("xb") as log:
            start = perf_counter()
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__)),
                    "--run-directory",
                    str(run),
                    "--mode",
                    "worker",
                    "--case",
                    case,
                    "--method",
                    method,
                ],
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                code = process.wait(timeout=cfg["worker_timeout_seconds"])
                status = (
                    "RETURNED" if code == 0 and (directory / "plans.npz").is_file() else "FAILED"
                )
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                code, status = None, "TIMEOUT"
        terminal = {
            **entry,
            "method": method,
            "status": status,
            "exit_code": code,
            "wall_seconds": perf_counter() - start,
        }
        write_json(directory / "terminal.json", terminal)
        return terminal

    terminals = []
    with ThreadPoolExecutor(max_workers=cfg["concurrent_workers"]) as pool:
        jobs = [
            pool.submit(one, entry, method)
            for entry in read(run / "entries.json")
            for method in cfg["methods"]
        ]
        for future in as_completed(jobs):
            terminal = future.result()
            terminals.append(terminal)
            print(
                json.dumps(
                    {
                        "completed": len(terminals),
                        "total": len(jobs),
                        "case": terminal["case"],
                        "method": terminal["method"],
                        "status": terminal["status"],
                    }
                ),
                flush=True,
            )
    write_json(run / "terminal_slots.json", terminals)
    write_json(
        run / "prediction_seal.json",
        seal(
            [
                p
                for p in (run / "cases").rglob("*")
                if p.is_file()
                and p.name
                in (
                    "plans.npz",
                    "diagnostics.json",
                    "resources.json",
                    "terminal.json",
                    "native_representation.npz",
                    "native_preprocessing.json",
                )
            ],
            run,
        ),
    )


def score(run: Path) -> None:
    """Score only after the complete terminal prediction seal, retaining all failures."""
    cfg = read(run / "config.json")
    terminals = read(run / "terminal_slots.json")
    if len(terminals) != 432:
        raise ValueError("Scoring before every planned slot is terminal is prohibited")
    for name in ("prediction_seal.json", "reference_seal.json"):
        for rel, digest in read(run / name).items():
            if sha256(run / rel) != digest:
                raise ValueError("Sealed prediction/reference changed")
    rows, starts, exposure = [], [], []
    for entry in read(run / "entries.json"):
        case = entry["case"]
        n = cfg["nodes_per_side"]
        work = workspace(run, case)
        with np.load(work / "inputs" / (case + ".npz"), allow_pickle=False) as raw:
            data = {k: raw[k] for k in raw.files}
        with np.load(run / "reference" / (case + ".npz"), allow_pickle=False) as raw:
            source_ids, target_ids = raw["source_ids"], raw["target_ids"]
        lookup = {int(v): j for j, v in enumerate(target_ids)}
        source_known = np.flatnonzero(np.isin(source_ids, target_ids))
        corresponding = np.asarray([lookup[int(source_ids[i])] for i in source_known])
        scored: dict[str, dict[str, Any]] = {}
        plans: dict[str, Any] = {}
        for side in ("source", "target"):
            diff = data[side + "_s"] - data[side + "_p"]
            mask = np.triu(np.ones(diff.shape, dtype=bool), 1)
            exposure.append(
                {
                    **entry,
                    "side": side,
                    "longer_pairs": int(np.sum(diff[mask] > 1e-10)),
                    "unordered_pairs": int(mask.sum()),
                }
            )
        for method in cfg["methods"]:
            terminal = next(t for t in terminals if t["case"] == case and t["method"] == method)
            if terminal["status"] != "RETURNED":
                rows.append(terminal)
                continue
            directory = result_directory(run, case, method)
            with np.load(directory / "plans.npz", allow_pickle=False) as raw:
                plan = raw["selected"].copy()
                for key in raw.files:
                    if key != "selected":
                        value = raw[key]
                        starts.append(
                            {
                                **entry,
                                "method": method,
                                "plan": key,
                                "identity_mass": float(
                                    value[source_known, corresponding].sum() / value.sum()
                                ),
                            }
                        )
            mass, n = entry["mass"], cfg["nodes_per_side"]
            residual = max(
                abs(float(plan.sum()) - mass),
                float(np.maximum(plan.sum(0) - 1 / n, 0).max()),
                float(np.maximum(plan.sum(1) - 1 / n, 0).max()),
            )
            if residual > cfg["feasibility_tolerance"]:
                raise ValueError("Selected plan violates fixed capacity or mass")
            values = receiver_scores(
                plan, source_ids, target_ids, data["source_xy"], data["target_xy"]
            )
            scored[method], plans[method] = values, plan
            row = {
                **terminal,
                **{
                    k: values[k]
                    for k in (
                        "identity_mass",
                        "support_mass",
                        "source_rejection_loss",
                        "target_rejection_loss",
                    )
                },
                "feasibility_residual": residual,
            }
            for side in ("source", "target"):
                eligible = values[side + "_known"]
                row[side + "_known_n"] = int(eligible.sum())
                row[side + "_covered_known_n"] = int(np.sum(eligible & values[side + "_covered"]))
            if method in GEOMETRY:
                x, y = GEOMETRY[method]
                dx, dy = data["source_" + x], data["target_" + y]
                returned = loss_gradient(dx, dy, plan, mass)[0]
                reference = float(
                    np.mean(
                        (
                            dx[np.ix_(source_known, source_known)]
                            - dy[np.ix_(corresponding, corresponding)]
                        )
                        ** 2
                    )
                )
                row.update(
                    returned_geometric_loss=returned,
                    identity_reference_loss=reference,
                    objective_status=(
                        "REFERENCE_BEATEN"
                        if returned < reference - 1e-10
                        else (
                            "RETURN_BEATEN_BY_REFERENCE"
                            if returned > reference + 1e-10
                            else "NOT_SEPARATED"
                        )
                    ),
                )
            rows.append(row)
        for group, methods in (("all_nine", cfg["methods"]), ("four_arms", ARMS)):
            complete = all(method in scored for method in methods)
            for side in ("source", "target"):
                shared = (
                    np.logical_and.reduce(
                        [scored[m][side + "_known"] & scored[m][side + "_covered"] for m in methods]
                    )
                    if complete
                    else np.zeros(n, dtype=bool)
                )
                for row in [r for r in rows if r["case"] == case and r["status"] == "RETURNED"]:
                    if row["method"] in methods:
                        row[f"{group}_{side}_common_n"] = int(shared.sum()) if complete else None
                        row[f"{group}_{side}_common_error"] = (
                            float(scored[row["method"]][side + "_errors"][shared].mean())
                            if shared.any()
                            else None
                        )
        write_json(
            run / "reference" / (case + "_evaluation.json"),
            {
                "case": entry,
                "metrics": [r for r in rows if r["case"] == case],
                "shared_expression_exact": bool(
                    np.array_equal(
                        data["source_counts"][source_known], data["target_counts"][corresponding]
                    )
                ),
            },
        )
    write_csv(run / "comparison.csv", rows)
    write_csv(run / "all_start_scores.csv", starts)
    write_csv(run / "path_exposure.csv", exposure)
    write_json(
        run / "summary.json",
        {
            "status": (
                "COMPLETE_WITH_REPORTED_FAILURES"
                if any(r["status"] != "RETURNED" for r in rows)
                else "COMPLETE"
            ),
            "cases": 48,
            "slots": len(rows),
            "returned": sum(r["status"] == "RETURNED" for r in rows),
            "new_independent_specimens": 0,
            "new_independent_natural_validation": False,
            "global_optimality_not_certified": True,
        },
    )
    print(json.dumps(read(run / "summary.json")), flush=True)


def main() -> None:
    """Dispatch the authorized prepare, fit, sealed-score stages without overwriting them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--resource-root", type=Path)
    parser.add_argument("--mode", choices=("prepare", "run", "worker", "score"), required=True)
    parser.add_argument("--case")
    parser.add_argument("--method")
    args = parser.parse_args()
    run = args.run_directory.resolve()
    if not run.is_relative_to(ROOT / "runs/research") or not (run / "run_metadata.json").is_file():
        raise ValueError("Use an allocated project research batch")
    logging.basicConfig(level=logging.INFO)
    if args.mode == "worker":
        work = workspace(run, args.case)
        if args.method in ("source_restricted_graph_gw", "target_restricted_graph_gw"):
            fit_cross_arm(work, args.case, args.method)
        else:
            fit(work, args.case, args.method)
    elif args.mode == "prepare":
        prepare(run, args.resource_root)
    else:
        {"run": execute, "score": score}[args.mode](run)


if __name__ == "__main__":
    main()
