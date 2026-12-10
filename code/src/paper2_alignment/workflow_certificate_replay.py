"""Rebuild the 151674 four-arm soft optimum certificate from the public Visium H5."""

import hashlib
import importlib
import json
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .workflow_certificate_primitives import (
    audit,
    graph_distances,
    graph_from_array,
    hard_losses,
    independent_vertices,
    kernel_integers,
)

ARMS = (
    ("P/P", "source_p", "target_p"),
    ("S/P", "source_s", "target_p"),
    ("P/S", "source_p", "target_s"),
    ("S/S", "source_s", "target_s"),
)


def _checked_arrays(arrays: dict[str, NDArray[Any]], hashes: dict[str, str]) -> None:
    for name, array in arrays.items():
        if hashlib.sha256(array.tobytes(order="C")).hexdigest() != hashes[name]:
            raise ValueError(f"Rebuilt array differs from the frozen representation: {name}")


def _geometry(source: Path, binding: dict[str, Any]) -> dict[str, NDArray[np.float64]]:
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != binding["h5_sha256"]:
        raise ValueError("The source differs from the frozen 151674 H5 file")
    h5py = importlib.import_module("h5py")
    with h5py.File(source, "r") as data:
        obs = data["obs"]
        rows = np.flatnonzero((obs["in_tissue"][:] == 1) & (obs["discard"][:] == 0))
        lattice = np.column_stack((obs["array_row"][:], obs["array_col"][:]))[rows]
    _checked_arrays({"h5_rows": rows, "array_row_col": lattice}, binding["coordinate_arrays"])
    graph, xy = graph_from_array(lattice)
    _checked_arrays(
        {"xy": xy, "indices": graph.indices, "indptr": graph.indptr, "weights": graph.data},
        binding["graph_arrays"],
    )
    full = np.arange(len(xy), dtype=np.int64)
    restricted = np.flatnonzero(xy[:, 0] <= np.quantile(xy[:, 0], 0.5, method="linear"))
    endpoints = binding["endpoints"]
    tables = {
        f"{side}_{name}": graph_distances(
            graph, domain, endpoints[f"{side}_graph_rows"], binding["scale"]
        )
        for name, domain in (("p", full), ("s", restricted))
        for side in ("source", "target")
    }
    _checked_arrays(tables, binding["distance_arrays"])
    return tables


def _certificate(
    left: NDArray[np.float64],
    right: NDArray[np.float64],
    edges: NDArray[np.int64],
    reference_edges: list[int],
) -> dict[str, Any]:
    losses, divisor = hard_losses(left, right, edges)
    minimum = int(min(losses))
    reference_index = np.flatnonzero(np.all(edges == reference_edges, axis=1))
    if len(reference_index) != 1:
        raise ValueError("Reference edges must specify one feasible hard plan")
    best = sorted(edges[losses == minimum].tolist())
    if minimum == 0:
        # Positive off-diagonal distances force any zero-loss support to be a matching.
        # A support with at least five edges would give at least five distinct zero-loss
        # mass-four hard matchings. Otherwise each of its four edges must carry unit mass.
        if not 1 <= len(best) < 5:
            raise ValueError("The complete zero-optimum set requires a tighter support check")
        status = "unique_zero_soft" if len(best) == 1 else "multiple_zero_soft"
        checks = {"argument": "positive distances and fewer than five zero hard optima"}
    else:
        kernel, scale = kernel_integers(left, right)
        checks = audit(kernel, scale, edges, best[0], 8)
        status = checks["status"]
        if status != "certified_unique_soft":
            raise ValueError(f"Positive-loss soft uniqueness not certified: {status}")
    return {
        "reference_exact": str(Fraction(int(losses[reference_index[0]]), divisor)),
        "best_hard_exact": str(Fraction(minimum, divisor)),
        "soft_status": status,
        "soft_optimum_edge_sets": best,
        "certificate": checks,
    }


def replay(source: Path, output: Path) -> None:
    """Check the frozen arrays and write the exact four-arm readout to a new JSON."""
    if output.exists() or not output.parent.is_dir():
        raise ValueError("Supply a new output path under an existing directory")
    binding_path = Path(__file__).resolve().parents[2] / "configs/workflow_replay_v1.json"
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    tables = _geometry(source, binding)
    edges = independent_vertices()
    if len(edges) != 117600 or len(np.unique(edges, axis=0)) != len(edges):
        raise ValueError("Incomplete hard-vertex enumeration")
    reference = sorted(8 * i + j for i, j in binding["endpoints"]["reference"])
    results = {}
    for arm, left, right in ARMS:
        check = _certificate(tables[left], tables[right], edges, reference)
        for key, expected in binding["expected"][arm].items():
            if check[key] != expected:
                raise ValueError(f"{arm} differs from the archived result: {key}")
        results[arm] = check
    document = {
        "h5_sha256": binding["h5_sha256"],
        "verified_arrays": 10,
        "hard_vertices_per_arm": len(edges),
        "reference_edges": reference,
        "four_arms": results,
    }
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(document, stream, indent=2)
        stream.write("\n")
