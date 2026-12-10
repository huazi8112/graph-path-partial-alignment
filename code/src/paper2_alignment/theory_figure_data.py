"""Generate the two distinct analytic families used by supplementary Figures S2/S3.

The finite compatibility example and the normalized continuous-switch curves
are separate constructions. All graph lengths and loss coefficients are exact
rationals until conversion to the float64 display arrays. No saved artwork,
manuscript, fitted coupling or sampled biological observation is an input.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations, product
from typing import Any

import numpy as np
from numpy.typing import NDArray

Graphs = dict[str, dict[str, Any]]
Arrays = dict[str, NDArray[Any]]


def construction_graphs() -> Graphs:
    """Return the published k=3, p=1 representative with exact shortest distances.

    S1..S3 denote the shared class, D1..D3 ordinary private vertices, and h the
    source-only hub. These are schematic logical vertices, not sample IDs.
    """
    pairs = list(combinations(range(1, 4), 2))
    delta = Fraction(1, 300)
    nodes = [f"{kind}{i}" for kind in ("S", "D") for i in range(1, 4)]
    graphs: Graphs = {}
    for side in ("source", "target"):
        names = nodes + (["h"] if side == "source" else [])
        edges = [
            (a, b, Fraction(5, 2) if side == "source" else Fraction(4))
            for a in nodes[:3]
            for b in nodes[3:]
        ]
        for rank, (i, j) in enumerate(pairs):
            shared = Fraction(7, 2) + Fraction(rank, 60)
            private = Fraction(3) + 4 * delta * rank + (delta if side == "target" else 0)
            edges += [(f"S{i}", f"S{j}", shared), (f"D{i}", f"D{j}", private)]
        if side == "source":
            edges += [
                ("h", node, Fraction(1) if node.startswith("S") else Fraction(5, 2))
                for node in nodes
            ]
        distance = {(a, b): value for a, b, value in edges}
        distance |= {(b, a): value for a, b, value in edges}
        distance |= {(a, a): Fraction(0) for a in names}
        for middle in names:
            for a in names:
                for b in names:
                    distance[a, b] = min(distance[a, b], distance[a, middle] + distance[middle, b])
        graphs[side] = {
            "vertices": names,
            "direct_edges": [[a, b, str(value)] for a, b, value in edges],
            "ambient_distances": [[a, b, str(distance[a, b])] for a, b, _ in edges],
        }
    return graphs


def build_theory_data() -> tuple[Graphs, Arrays, dict[str, NDArray[np.float64]], dict[str, Any]]:
    """Build 42x42 loss, unit-capacity mass-three plans, floor graph and analytic curves.

    K is the squared difference of the p=1 shortest distances, in length squared
    units. The 7x6 plans have three unit entries. Their reported objectives use
    the original mass-squared denominator 9. Curves are dimensionless analytic
    functions on the declared 151-point z grid, not experimental measurements.
    """
    graphs = construction_graphs()
    distances: dict[str, dict[tuple[str, str], Fraction]] = {}
    for side, graph in graphs.items():
        values = {(a, b): Fraction(value) for a, b, value in graph["ambient_distances"]}
        values |= {(b, a): value for (a, b), value in list(values.items())}
        values |= {(a, a): Fraction(0) for a in graph["vertices"]}
        distances[side] = values
    reference = [(f"S{i}", f"S{i}") for i in range(1, 4)]
    private = [(f"D{i}", f"D{i}") for i in range(1, 4)]
    candidates = list(product(graphs["source"]["vertices"], graphs["target"]["vertices"]))
    order = reference + private + [edge for edge in candidates if edge not in reference + private]
    exact_loss = [
        [(distances["source"][a, c] - distances["target"][b, d]) ** 2 for c, d in order]
        for a, b in order
    ]
    delta2 = Fraction(1, 300) ** 2
    if min(value for row in exact_loss for value in row if value) != delta2:
        raise ArithmeticError("The exact off-diagonal loss floor is not delta squared.")
    loss = np.asarray([[float(value) for value in row] for row in exact_loss], dtype=np.float64)
    arrays: Arrays = {"K": loss}
    for name, support in (("R", reference), ("Q", private)):
        plan = np.zeros((7, 6), dtype=np.float64)
        for a, b in support:
            plan[graphs["source"]["vertices"].index(a), graphs["target"]["vertices"].index(b)] = 1
        arrays["coupling_" + name] = plan
    transpose = [((f"D{i}", f"D{j}"), (f"D{j}", f"D{i}")) for i, j in combinations(range(1, 4), 2)]
    active = private + [edge for pair in transpose for edge in pair]
    active_indices = [order.index(edge) for edge in active]
    arrays["active_compatibility"] = np.asarray(
        [[int(exact_loss[i][j] == delta2) for j in active_indices] for i in active_indices],
        dtype=np.int32,
    )
    floor_links = {
        edge: [
            other
            for other in candidates
            if other != edge
            and (distances["source"][edge[0], other[0]] - distances["target"][edge[1], other[1]])
            ** 2
            == delta2
        ]
        for edge in candidates
    }
    loss_r = sum(exact_loss[i][j] for i in range(3) for j in range(3)) / 9
    loss_q = sum(exact_loss[i][j] for i in range(3, 6) for j in range(3, 6)) / 9
    grid = [Fraction(i, 100) for i in range(151)]
    curves = {
        "R": np.asarray([[float(z), float(z**2)] for z in grid], dtype=np.float64),
        "Q": np.asarray([[float(z), 1.0] for z in grid], dtype=np.float64),
        "minimum": np.asarray(
            [[float(z), float(min(z**2, Fraction(1)))] for z in grid], dtype=np.float64
        ),
    }
    h = Fraction(1, 30)
    eta = h**2 / (48000 * 2)
    energy = 3 * eta**2
    low, high = Fraction(4), Fraction(6)
    for _ in range(64):
        middle = (low + high) / 2
        if (6 - middle) ** 2 > energy:
            low = middle
        else:
            high = middle
    exact = {
        "status": "PASS",
        "candidate_count": len(candidates),
        "isolate_count": sum(not neighbors for neighbors in floor_links.values()),
        "transpose_pairs": transpose,
        "unique_three_clique": private,
        "all_floor_neighbors": {
            str(edge): sorted(neighbors) for edge, neighbors in floor_links.items()
        },
        "loss_R_exact": str(loss_r),
        "loss_Q_exact": str(loss_q),
        "threshold_case": {
            "k": 3,
            "p": 1,
            "h_0": str(h),
            "eta": str(eta),
            "U_p": str(energy),
            "threshold_lower": str(low),
            "threshold_upper": str(high),
        },
        "mixture_bound": "min(3 alpha, 3(1-alpha), 1)",
        "new_experiments": False,
    }
    return graphs, arrays, curves, exact
