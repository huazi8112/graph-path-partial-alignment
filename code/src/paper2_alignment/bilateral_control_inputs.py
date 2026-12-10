"""Rebuild the eight-window/four-arm exact hard readouts from prepared scientific graphs."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]

from paper2_alignment.endpoint_figure_inputs import file_digest
from paper2_alignment.workflow_certificate_primitives import (
    graph_distances,
    hard_losses,
    independent_vertices,
)


def bilateral_windows(
    resource_root: Path, workflow_inputs: Path, binding_path: Path
) -> tuple[NDArray[np.float64], list[dict[str, str]], list[Path]]:
    """Enumerate all 117,600 mass-four hard plans for each of 32 paired path domains.

    Only the 151674 four-arm soft claims are displayed; those are separately
    checked against the independently recomputed raw-H5 certificate. The other
    windows contribute hard-optimality classifications, with no invented soft certificate.
    """
    root = resource_root.resolve()
    phase1 = root / "runs/quality/bioinformatics_phase1_001"
    exposure = root / "runs/quality/bioinformatics_phase2_exposure_001"
    seal = json.loads((exposure / "input_seal.json").read_text(encoding="utf-8"))
    if file_digest(exposure / "inputs.json") != seal["inputs.json"]:
        raise ValueError("Technical input declaration seal failed.")
    scales = {
        row["case"]: row["scale"]
        for row in json.loads((exposure / "inputs.json").read_text(encoding="utf-8"))
        if row["kind"] == "curve"
    }
    if len(scales) != 8:
        raise ValueError("Expected the eight prespecified technical windows.")
    with (phase1 / "SHA256_manifest.txt").open(encoding="utf-8-sig") as stream:
        graph_seal = {
            path: digest for digest, path in (line.strip().split(maxsplit=1) for line in stream)
        }
    binding = json.loads(binding_path.read_text(encoding="utf-8"))
    certificate = json.loads(
        (workflow_inputs / "exact_certificate.json").read_text(encoding="utf-8")
    )
    if certificate["h5_sha256"] != binding["h5_sha256"]:
        raise ValueError("The displayed workflow certificate has a different raw input.")
    edges = independent_vertices()
    sources = [
        exposure / "input_seal.json",
        exposure / "inputs.json",
        phase1 / "SHA256_manifest.txt",
        workflow_inputs / "exact_certificate.json",
        binding_path,
    ]
    results = []
    representative: NDArray[np.float64] | None = None
    for case, scale in sorted(scales.items()):
        section = case.removesuffix("_curve")
        graph_path = phase1 / f"sealed_graphs/{section}.npz"
        if file_digest(graph_path) != graph_seal[f"sealed_graphs/{section}.npz"]:
            raise ValueError("Sealed native graph changed: " + section)
        with np.load(graph_path, allow_pickle=False) as stored:
            xy = stored["xy"]
            graph = csr_matrix(
                (stored["weights"], stored["indices"], stored["indptr"]), shape=(len(xy), len(xy))
            )
        case_path, reference_path = (
            exposure / f"case_inputs/{case}.npz",
            exposure / f"reference/{case}.json",
        )
        for path in (case_path, reference_path):
            if file_digest(path) != seal[path.relative_to(exposure).as_posix()]:
                raise ValueError("Technical case input or reference changed: " + case)
        reference = json.loads(reference_path.read_text(encoding="utf-8"))
        chosen = sorted(8 * i + j for i, j in reference["reference"])
        full = np.arange(len(xy), dtype=np.int64)
        restricted = np.flatnonzero(xy[:, 0] <= np.quantile(xy[:, 0], 0.5, method="linear"))
        sx = graph_distances(graph, restricted, reference["source_graph_rows"], scale)
        px = graph_distances(graph, full, reference["source_graph_rows"], scale)
        sy = graph_distances(graph, restricted, reference["target_graph_rows"], scale)
        py = graph_distances(graph, full, reference["target_graph_rows"], scale)
        with np.load(case_path, allow_pickle=False) as stored:
            for name, actual in (("curve_0.5", sx), ("curve_1.0", px), ("target", sy)):
                if stored[name].tobytes() != actual.tobytes():
                    raise ValueError("Rebuilt graph distances disagree with prepared inputs.")
        if case == "151674_curve":
            representative = xy.copy()
            for key, value in (("xy", xy),):
                if hashlib.sha256(value.tobytes()).hexdigest() != binding["graph_arrays"][key]:
                    raise ValueError("Representative native graph order differs from raw replay.")
        for arm, left, right in (
            ("P/P", px, py),
            ("S/P", sx, py),
            ("P/S", px, sy),
            ("S/S", sx, sy),
        ):
            losses, divisor = hard_losses(left, right, edges)
            reference_index = np.flatnonzero(np.all(edges == chosen, axis=1))
            if len(reference_index) != 1:
                raise ValueError("Reference is not a single feasible hard vertex.")
            value = int(min(losses))
            reference_value = int(losses[reference_index[0]])
            best = sorted(edges[losses == value].tolist())
            exact_reference, exact_best = str(Fraction(reference_value, divisor)), str(
                Fraction(value, divisor)
            )
            if case == "151674_curve":
                recorded = certificate["four_arms"][arm]
                if (
                    recorded["reference_exact"] != exact_reference
                    or recorded["best_hard_exact"] != exact_best
                    or recorded["soft_optimum_edge_sets"] != best
                ):
                    raise ValueError(
                        "Displayed soft/hard 151674 certificate disagrees with this reconstruction."
                    )
            results.append(
                {
                    "case": case,
                    "arm": arm,
                    "reference_exact": exact_reference,
                    "best_hard_exact": exact_best,
                    "hard_minimizers": str(len(best)),
                    "reference_hard_optimal": str(reference_value == value),
                    "best_hard_edge_ids": json.dumps(best),
                }
            )
        sources += [graph_path, case_path, reference_path]
    if representative is None or len(results) != 32:
        raise ValueError("Missing representative graph or bilateral readouts.")
    return representative, results, sources
