"""Frozen independent graph-mechanism benchmark with exact hard candidate costs."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import sys
import zipfile
from fractions import Fraction
from itertools import combinations, permutations
from math import comb
from pathlib import Path
from time import perf_counter
from typing import Any

from project_runtime import prepare_runtime, project_root, sha256
from verify_support_induced_geometry import _simple_path_distance

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

from paper2_alignment.support_induced_geometry import path_metric  # noqa: E402

Row = dict[str, Any]


def generate_case(seed: int, condition: str) -> tuple[Row, Row]:
    """Return observed graphs and separate planted identities; never select by scores.

    A shared recursive tree and one private vertex per side yield five declared
    mechanism conditions. Independent permutations hide original core indices.
    """
    rng = random.Random(seed)
    core = [(rng.randrange(i), i, Fraction(rng.randint(3, 9))) for i in range(1, 4)]
    base = [rng.randrange(3) for _ in range(4)]
    features = [
        [base[i] + rng.randint(-1, 1) for i in range(4)] + [rng.randrange(3)] for _ in range(2)
    ]
    graphs = []
    for side in range(2):
        edges = list(core)
        if condition == "symmetry":
            edges = [(i, (i + 1) % 4, Fraction(5)) for i in range(4)]
            features[side] = [0] * 5
        if condition == "unmatched_bridge":
            u, v, weight = edges.pop(0)
            edges += [(u, 4, weight / 2), (4, v, weight / 2)]
        elif condition == "external_shortcuts":
            a, b = rng.sample(range(4), 2)
            edges += [(a, 4, Fraction(1)), (b, 4, Fraction(1))]
        else:
            edges += [(rng.randrange(4), 4, Fraction(7))]
        if condition == "internal_deformation" and side == 1:
            u, v, weight = edges[0]
            edges[0] = (u, v, weight * 2)
        graphs.append(edges)
    if condition not in {
        "clean",
        "external_shortcuts",
        "internal_deformation",
        "unmatched_bridge",
        "symmetry",
    }:
        raise ValueError("Unknown frozen condition")
    orders = [rng.sample(range(5), 5), rng.sample(range(5), 5)]
    index = [{node: i for i, node in enumerate(order)} for order in orders]
    observed_features = [[features[s][v] for v in orders[s]] for s in range(2)]
    costs = [
        [str(Fraction(abs(x - y), 3)) for y in observed_features[1]] for x in observed_features[0]
    ]
    obs = dict(n_source=5, n_target=5, q=4, expression=costs, features=observed_features)
    for side, name in enumerate(("source_edges", "target_edges")):
        obs[name] = [[index[side][u], index[side][v], str(w)] for u, v, w in graphs[side]]
    truth = dict(pairs=sorted([[index[0][i], index[1][i]] for i in range(4)]))
    return obs, truth


def exact_candidates(obs: Row) -> tuple[list[Row], int]:
    """Evaluate every q-injection, verifying metric tables by independent path DFS.

    No truth is accepted. Disconnected supports remain for unrestricted controls;
    common-domain methods receive null objectives. All arithmetic is rational.
    """
    n, q = obs["n_source"], obs["q"]
    subsets = [tuple(range(n))] + list(combinations(range(n), q))
    metrics = []
    checks = 0
    for side in ("source_edges", "target_edges"):
        edges = tuple((u, v, Fraction(w)) for u, v, w in obs[side])
        tables = {}
        for nodes in subsets:
            distances = path_metric(nodes, edges)
            independent = tuple(
                tuple(_simple_path_distance(i, j, set(nodes), obs[side]) for j in nodes)
                for i in nodes
            )
            feasible = all(v is not None for row in independent for v in row)
            assert (distances is not None) == feasible
            if feasible:
                assert distances == independent
            checks += len(nodes) ** 2
            tables[nodes] = distances
        metrics.append(tables)
    full_x, full_y = (m[tuple(range(n))] for m in metrics)
    assert full_x is not None and full_y is not None
    expression = [[Fraction(v) for v in row] for row in obs["expression"]]
    assert expression == [
        [Fraction(abs(x - y), 3) for y in obs["features"][1]] for x in obs["features"][0]
    ]
    results = []
    for sx in combinations(range(n), q):
        for ty in combinations(range(n), q):
            dx, dy = metrics[0][sx], metrics[1][ty]
            for order in permutations(range(q)):
                pairs = tuple(zip(sx, (ty[j] for j in order)))
                unary = sum((expression[i][j] for i, j in pairs), Fraction(0)) / q
                fixed = sum(
                    ((full_x[i][k] - full_y[j][ell]) ** 2 for i, j in pairs for k, ell in pairs),
                    Fraction(0),
                ) / (q * q)
                values = dict(expression_unrestricted=unary, fixed_fgw_unrestricted=unary + fixed)
                if dx is not None and dy is not None:
                    induced = sum(
                        (
                            (dx[a][b] - dy[order[a]][order[b]]) ** 2
                            for a in range(q)
                            for b in range(q)
                        ),
                        Fraction(0),
                    ) / (q * q)
                    signature = sum(
                        (
                            (u - v) ** 2
                            for a in range(q)
                            for u, v in zip(sorted(dx[a]), sorted(dy[order[a]]))
                        ),
                        Fraction(0),
                    ) / (q * q)
                    # Independent unordered-pair identity checks coefficient 2/q^2.
                    assert fixed == 2 * sum(
                        (
                            (full_x[i][k] - full_y[j][ell]) ** 2
                            for (i, j), (k, ell) in combinations(pairs, 2)
                        ),
                        Fraction(0),
                    ) / (q * q)
                    assert induced == 2 * sum(
                        (
                            (dx[a][b] - dy[order[a]][order[b]]) ** 2
                            for a, b in combinations(range(q), 2)
                        ),
                        Fraction(0),
                    ) / (q * q)
                    values.update(
                        expression_common=unary,
                        fixed_fgw_common=unary + fixed,
                        signature_common=unary + signature,
                        induced_common=unary + induced,
                    )
                results.append(dict(pairs=pairs, objectives={k: str(v) for k, v in values.items()}))
    assert len(results) == comb(n, q) ** 2 * 24 == len({tuple(r["pairs"]) for r in results})
    return results, checks


def evaluate_methods(rows: list[Row], truth: Row, methods: list[str]) -> list[Row]:
    """Score all optimal ties only after predictions are sealed; q equals truth size."""
    true = set(map(tuple, truth["pairs"]))
    output = []
    for method in methods:
        feasible = [r for r in rows if method in r["objectives"]]
        values = sorted({Fraction(r["objectives"][method]) for r in feasible})
        best = values[0]
        winners = [r for r in feasible if Fraction(r["objectives"][method]) == best]
        scores = [Fraction(len(set(map(tuple, r["pairs"])) & true), len(true)) for r in winners]
        true_row = next((r for r in feasible if set(map(tuple, r["pairs"])) == true), None)
        support_scores = []
        for r in winners:
            source, target = ({p[s] for p in r["pairs"]} for s in (0, 1))
            ts, tt = ({p[s] for p in true} for s in (0, 1))
            support_scores.append(Fraction(len(source & ts) + len(target & tt), 2 * len(true)))
        output.append(
            dict(
                method=method,
                feasible_candidates=len(feasible),
                true_feasible=int(true_row is not None),
                true_optimal=int(
                    true_row is not None and Fraction(true_row["objectives"][method]) == best
                ),
                unique_true=int(len(winners) == 1 and scores[0] == 1),
                optimum=str(best),
                next_distinct=str(values[1]) if len(values) > 1 else None,
                gap=str(values[1] - best) if len(values) > 1 else None,
                ties=len(winners),
                pair_f1_worst=float(min(scores)),
                pair_f1_mean=float(sum(scores) / len(scores)),
                pair_f1_best=float(max(scores)),
                support_f1_worst=float(min(support_scores)),
            )
        )
    return output


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def main() -> None:
    """Generate once, predict without truth, seal, then evaluate all cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    output = (ROOT / parser.parse_args().run_directory).resolve()
    if not output.is_dir() or not output.is_relative_to(ROOT / "runs/research"):
        raise ValueError("Use an allocated research directory")
    cfg = json.loads((ROOT / "code/configs/support_geometry_validation_v1.json").read_text())
    _write(output / "effective_config.json", cfg)
    logging.basicConfig(filename=output / "run.log", encoding="utf-8", level=logging.INFO)
    for name in ("inputs", "truth", "candidates"):
        (output / name).mkdir()
    with zipfile.ZipFile(output / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for name in cfg["source_files"] + [
            "code/scripts/project_runtime.py",
            "code/scripts/verify_support_induced_geometry.py",
        ]:
            archive.write(ROOT / name, name)
    cases = []
    for seed in cfg["seeds"]:
        for condition in cfg["conditions"]:
            name = f"{condition}_{seed}"
            obs, truth = generate_case(seed, condition)
            _write(output / "inputs" / (name + ".json"), obs)
            _write(output / "truth" / (name + ".json"), truth)
            cases.append(dict(case=name, seed=seed, condition=condition))
    _write(output / "case_manifest.json", cases)
    _write(
        output / "input_binding.json",
        {
            p.relative_to(output).as_posix(): sha256(p)
            for d in ("inputs", "truth")
            for p in sorted((output / d).glob("*.json"))
        },
    )
    resource, verification = {}, {}
    for case in cases:
        name = case["case"]
        started = perf_counter()
        rows, checks = exact_candidates(
            json.loads((output / "inputs" / (name + ".json")).read_text())
        )
        resource[name] = perf_counter() - started
        _write(output / "candidates" / (name + ".json"), rows)
        verification[name] = dict(
            candidates=len(rows), independently_checked_distance_entries=checks
        )
        logging.info("Completed predictions %s", name)
    _write(
        output / "prediction_seal.json",
        {
            p.relative_to(output).as_posix(): sha256(p)
            for p in sorted((output / "candidates").glob("*.json"))
        },
    )
    scored: list[Row] = []
    for case in cases:
        name = case["case"]
        rows = json.loads((output / "candidates" / (name + ".json")).read_text())
        truth = json.loads((output / "truth" / (name + ".json")).read_text())
        scored.extend(dict(**case, **r) for r in evaluate_methods(rows, truth, cfg["methods"]))
    with (output / "per_case_results.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(scored[0]))
        writer.writeheader()
        writer.writerows(scored)
    grouped = []
    for condition in cfg["conditions"]:
        for method in cfg["methods"]:
            subset = [r for r in scored if r["condition"] == condition and r["method"] == method]
            grouped.append(
                dict(
                    condition=condition,
                    method=method,
                    blocks=len(subset),
                    **{
                        k: sum(r[k] for r in subset) / len(subset)
                        for k in (
                            "pair_f1_worst",
                            "pair_f1_mean",
                            "support_f1_worst",
                            "unique_true",
                            "true_feasible",
                            "true_optimal",
                            "ties",
                        )
                    },
                )
            )
    with (output / "groupwise_results.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(grouped[0]))
        writer.writeheader()
        writer.writerows(grouped)
    paired = []
    for seed in cfg["seeds"]:
        lookup = {
            r["method"]: r
            for r in scored
            if r["seed"] == seed and r["condition"] == "external_shortcuts"
        }
        paired.append(
            lookup["induced_common"]["pair_f1_worst"] - lookup["fixed_fgw_common"]["pair_f1_worst"]
        )
    positive, negative = sum(x > 0 for x in paired), sum(x < 0 for x in paired)
    n = positive + negative
    pvalue = (
        min(1.0, 2 * sum(comb(n, k) for k in range(min(positive, negative) + 1)) / 2**n)
        if n
        else 1.0
    )
    _write(
        output / "primary_comparison.json",
        dict(
            differences=paired,
            positive=positive,
            negative=negative,
            zero=12 - n,
            exact_sign_p=pvalue,
            mean_difference=sum(paired) / 12,
            primary_pass=sum(paired) > 0 and pvalue < 0.05,
        ),
    )
    _write(
        output / "independent_verification.json",
        dict(
            status="PASS",
            cases=verification,
            scope=(
                "All metric tables via independent simple paths; completeness"
                "/count; pairwise coefficient identity. This is not independe"
                "nt reimplementation of the complete pipeline."
            ),
        ),
    )
    _write(output / "resources.json", resource)
    _write(
        output / "status.json",
        dict(
            state="COMPLETE",
            cases=len(cases),
            candidates=sum(v["candidates"] for v in verification.values()),
            historical_batches_rerun=0,
        ),
    )
    print(json.dumps(dict(cases=len(cases), primary_p=pvalue, mean_difference=sum(paired) / 12)))


if __name__ == "__main__":
    main()
