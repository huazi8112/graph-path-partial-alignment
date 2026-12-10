"""Independently verify exact reference outputs using simple-path enumeration."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from itertools import combinations, permutations
from pathlib import Path
from typing import Any

from project_runtime import project_root, sha256


def _simple_path_distance(
    start: int, end: int, nodes: set[int], edges: list[list[Any]]
) -> Fraction | None:
    if start == end:
        return Fraction(0)
    best = None
    stack = [(start, frozenset([start]), Fraction(0))]
    while stack:
        vertex, seen, length = stack.pop()
        for u, v, raw_weight in edges:
            neighbor = v if u == vertex else u if v == vertex else None
            if neighbor is None or neighbor not in nodes or neighbor in seen:
                continue
            distance = length + Fraction(raw_weight)
            if neighbor == end:
                if best is None or distance < best:
                    best = distance
            else:
                stack.append((neighbor, seen | {neighbor}, distance))
    return best


def main() -> None:
    """Check candidate completeness and all objectives without the candidate module."""
    root = project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args()
    output = (root / args.run_directory).resolve()
    if not output.is_relative_to(root / "runs/research"):
        raise ValueError("Verification output must be within project research results")
    cfg = json.loads((output / "effective_config.json").read_text())
    seals = json.loads((output / "prediction_seal.json").read_text())
    inputs = json.loads((output / "input_binding.json").read_text())
    assert all(sha256(output / name) == value for name, value in inputs.items())
    checks = []
    for name in cfg["cases"]:
        observation = json.loads((output / "inputs" / f"{name}.json").read_text())
        path = output / "candidates" / f"{name}.json"
        assert sha256(path) == seals[path.name]
        rows = json.loads(path.read_text())
        n, m, q = observation["n_source"], observation["n_target"], observation["q"]
        sx, ty = observation["source_edges"], observation["target_edges"]
        cache: dict[tuple[str, frozenset[int], int, int], Fraction | None] = {}

        def distance(side: str, nodes: set[int], i: int, j: int) -> Fraction | None:
            key = (side, frozenset(nodes), min(i, j), max(i, j))
            if key not in cache:
                cache[key] = _simple_path_distance(i, j, nodes, sx if side == "x" else ty)
            return cache[key]

        # Independent ordering: target combinations and ordered source tuples.
        expected = set()
        for t in combinations(range(m), q):
            if any(distance("y", set(t), t[0], v) is None for v in t):
                continue
            for s in permutations(range(n), q):
                if all(distance("x", set(s), s[0], u) is not None for u in s):
                    expected.add(tuple(sorted(zip(s, t))))
        observed = [tuple(tuple(pair) for pair in r["pairs"]) for r in rows]
        assert len(observed) == len(set(observed))
        assert set(observed) == expected
        for row, pairs in zip(rows, observed):
            source, target = {i for i, _ in pairs}, {j for _, j in pairs}
            unary = sum(Fraction(observation["expression"][i][j]) for i, j in pairs) / q
            assert Fraction(row["objectives"]["expression"]) == unary
            for method in ("fixed", "induced"):
                left = set(range(n)) if method == "fixed" else source
                right = set(range(m)) if method == "fixed" else target
                error = Fraction(0)
                for (i, j), (k, ell) in combinations(pairs, 2):
                    dx, dy = distance("x", left, i, k), distance("y", right, j, ell)
                    assert dx is not None and dy is not None
                    error += (dx - dy) ** 2
                objective = unary + Fraction(cfg["geometry_weight"]) * 2 * error / (q * q)
                assert Fraction(row["objectives"][method]) == objective
        checks.append(
            dict(case=name, complete=True, unique=True, exact_objectives=True, count=len(rows))
        )
    target_path = output / "independent_verification.json"
    with target_path.open("x", encoding="utf-8") as stream:
        json.dump(
            dict(status="PASS", checks=checks, total_candidates=sum(c["count"] for c in checks)),
            stream,
            indent=2,
        )
    print(
        json.dumps(
            dict(status="PASS", cases=len(checks), candidates=sum(c["count"] for c in checks))
        )
    )


if __name__ == "__main__":
    main()
