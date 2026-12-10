"""Rebuild the workflow's 19 numerical inputs from public H5 and saved natural plans."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path
from typing import Any, cast

from project_runtime import new_artifact_directory, prepare_runtime

PACKAGE = Path(__file__).resolve().parents[2]
prepare_runtime(PACKAGE)
sys.path.insert(0, str(PACKAGE / "code/src"))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment import workflow_certificate_primitives as primitives  # noqa: E402
from paper2_alignment import workflow_certificate_replay as certificate  # noqa: E402


def digest(path: Path) -> str:
    """Hash a declared input in bounded memory."""
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def natural_joint(resource_root: Path) -> NDArray[np.int32]:
    """Compute coverage intersections using own-loss-selected Br5595 saved plans."""
    root = resource_root / "runs/research/dlpfc_cross_section_path_intervention_001"
    seal = json.loads((root / "prediction_seal.json").read_text(encoding="utf-8"))
    active = []
    for arm in ("pp", "sp", "ps", "ss"):
        folder = root / "predictions" / ("Br5595_" + arm)
        for name in ("plans.npz", "status.json"):
            path = folder / name
            expected = seal.get(
                path.relative_to(resource_root).as_posix(),
                seal.get(path.relative_to(root).as_posix()),
            )
            if expected is None or digest(path) != expected:
                raise ValueError("Natural-plan input is not sealed: " + path.name)
        status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        if status["status"] != "complete":
            raise ValueError("Natural plan fitting did not complete.")
        selected = min(range(3), key=lambda i: status["starts"][i]["loss"])
        with np.load(folder / "plans.npz", allow_pickle=False) as stored:
            plan = stored["plans"][selected]
        if plan.shape != (384, 384) or not np.isfinite(plan).all():
            raise ValueError("Unexpected natural plan shape or nonfinite values.")
        if (
            abs(plan.sum() - 0.75) > 1e-8
            or plan.min() < -1e-8
            or max(plan.sum(0).max(), plan.sum(1).max()) > 1 / 384 + 1e-8
        ):
            raise ValueError("Natural saved plan violates the declared capacities/mass.")
        active.append(plan.sum(axis=0) > 1e-12)
    return np.asarray([np.count_nonzero(mask & active[0]) for mask in active], dtype=np.int32)


def _trace(
    predecessor: NDArray[np.int32], start: int, end: int, domain: NDArray[np.int64]
) -> NDArray[np.int32]:
    path = [end]
    while path[-1] != start:
        previous = int(predecessor[path[-1]])
        if previous < 0 or len(path) > len(domain):
            raise ValueError("Displayed route is disconnected or cyclic.")
        path.append(previous)
    return np.asarray([domain[i] for i in path], dtype=np.int32)


def main() -> int:
    """Prepare fresh arrays, run the complete exact certificate and preserve identities."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(
        (PACKAGE / "code/configs/workflow_replay_v1.json").read_text(encoding="utf-8")
    )
    run = new_artifact_directory(args.output_root.resolve(), "quality", "workflow_inputs")
    qa = run / "qa"
    qa.mkdir()
    certificate.replay(args.h5.resolve(), run / "exact_certificate.json")
    tables = certificate._geometry(args.h5.resolve(), config)
    h5py = importlib.import_module("h5py")
    with h5py.File(args.h5, "r") as stored:
        rows = np.flatnonzero((stored["obs/in_tissue"][:] == 1) & (stored["obs/discard"][:] == 0))
        lattice = np.column_stack((stored["obs/array_row"][:], stored["obs/array_col"][:]))[rows]
        layers = stored["obs/layer_guess_reordered"][:][rows]
    graph, xy = primitives.graph_from_array(lattice)
    reference = sorted(8 * i + j for i, j in config["endpoints"]["reference"])
    alternative = config["expected"]["P/S"]["soft_optimum_edge_sets"][0]
    plans = []
    for edges in (reference, alternative):
        plan = np.zeros((8, 8), dtype=np.float64)
        ii, jj = np.divmod(edges, 8)
        plan[ii, jj] = 1
        plans.append(plan)
    cx, cp, cs = tables["source_p"], tables["target_p"], tables["target_s"]
    residuals = [cx[:, None, :, None] - cost[None, :, None, :] for cost in (cp, cs)]
    scores = np.asarray(
        [
            [
                float(np.einsum("ijkl,ij,kl->", residual**2, plan, plan) / 16)
                for residual in residuals
            ]
            for plan in plans
        ]
    )
    ii, jj = np.nonzero(plans[0])
    residual = cx[np.ix_(ii, ii)] - cs[np.ix_(jj, jj)]
    u, v = np.argwhere(np.abs(residual) > 1e-14)[0]
    arrays = {
        "cx": cx,
        "cx_s": tables["source_s"],
        "cy_p": cp,
        "cy_s": cs,
        "delta": (cs - cp) * config["scale"],
        "coupling_pp": plans[0],
        "coupling_ps": plans[1],
        "cross_objectives": scores,
        "natural_joint": natural_joint(args.resource_root.resolve()),
        "example_pairwise_loss": residual**2,
        "example_source_pair": ii[[u, v]],
        "example_target_pair": jj[[u, v]],
    }
    tissue = {"h5_rows": rows, "native_xy": xy, "layer_codes": layers}
    routes = {}
    boundary = float(np.median(xy[:, 0]))
    for restricted, name in ((False, "p"), (True, "s")):
        domain = np.flatnonzero(xy[:, 0] <= boundary) if restricted else np.arange(len(xy))
        targets = [
            int(np.searchsorted(domain, int(endpoint)))
            for endpoint in config["endpoints"]["target_graph_rows"]
        ]
        _, predecessor = cast(
            tuple[NDArray[np.float64], NDArray[np.int32]],
            dijkstra(
                graph[domain][:, domain], directed=False, indices=targets, return_predecessors=True
            ),
        )
        path_rows = _trace(predecessor[5], int(targets[5]), int(targets[1]), domain)
        routes["path_" + name], routes["rows_" + name] = xy[path_rows], path_rows
    identities = {}
    for content, prefix in ((arrays, ""), (tissue, "tissue/"), (routes, "paths/")):
        for key, value in content.items():
            identities[prefix + key] = {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256_bytes": hashlib.sha256(value.tobytes()).hexdigest(),
            }
    if identities != config["figure_array_identities"]:
        bad = [
            name
            for name, value in identities.items()
            if value != config["figure_array_identities"].get(name)
        ]
        raise ValueError("Rebuilt figure array identities differ: " + ", ".join(bad))
    np.savez_compressed(run / "displayed_arrays.npz", **arrays)
    np.savez_compressed(run / "tissue_context.npz", **tissue)
    np.savez_compressed(run / "archived_path_vertices.npz", **routes)
    classification = {}
    for arm, plan in zip(("P/P", "P/S"), plans):
        pairs = [(int(i), int(j)) for i, j in zip(*np.nonzero(plan))]
        classification[arm] = {
            "correct": [pair for pair in pairs if 8 * pair[0] + pair[1] in reference],
            "mismatched": [pair for pair in pairs if 8 * pair[0] + pair[1] not in reference],
        }
    raw_endpoints = {
        side: rows[config["endpoints"][side + "_graph_rows"]].tolist()
        for side in ("source", "target")
    }
    readback: dict[str, Any] = {
        "tissue_context": {"all_endpoints_bound": raw_endpoints},
        "graph_endpoint_rows": {
            side: config["endpoints"][side + "_graph_rows"] for side in ("source", "target")
        },
        "reference_classification": classification,
        "cross_objectives": scores.tolist(),
        "path_lengths": [
            float(graph[routes["rows_" + key][:-1], routes["rows_" + key][1:]].sum())
            for key in ("p", "s")
        ],
        "natural_joint_of_384": arrays["natural_joint"].tolist(),
        "scope": (
            "Raw H5 reconstruction plus own-objective-selected saved natural plans; "
            "no new natural fit"
        ),
    }
    for path, value in (
        (run / "readback.json", readback),
        (qa / "array_integrity.json", {"arrays": identities}),
        (qa / "path_readback.json", {"boundary_pitches": boundary}),
    ):
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "run": str(run),
                "status": "PASS",
                "verified_figure_arrays": len(identities),
                "raw_h5_reconstructed": True,
                "new_natural_fits": 0,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
