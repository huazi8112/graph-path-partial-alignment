"""Existing baseline-environment worker: tiny fixtures or raw read-only smoke, never full OT."""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import sys
import tarfile
import warnings
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.p07_inputs import anonymous_order, file_hash, read_raw_slice  # noqa: E402
from paper2_alignment.p07_prediction import (  # noqa: E402
    feasible_initial,
    gw_score,
    kl_expression,
    require_feasible,
)
from paper2_alignment.p11_baselines import load_paste2  # noqa: E402


def write_json(path: Path, value: Any) -> None:
    """Create a new result; never overwrite an earlier worker record."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)


def fixture_io(output: Path) -> dict[str, Any]:
    """Independent two-spot H5 fixture with deliberately different coordinate order."""
    import h5py  # type: ignore[import-untyped]

    raw = output / "fixture"
    raw.mkdir()
    spatial = raw / "spatial"
    spatial.mkdir()
    counts = raw / "fixture_filtered_feature_bc_matrix.h5"
    with h5py.File(counts, "x") as handle:
        group = handle.create_group("matrix")
        for key, data in {
            "data": np.array([2, 1, 5], dtype=np.int32),
            "indices": np.array([0, 2, 1], dtype=np.int32),
            "indptr": np.array([0, 2, 3], dtype=np.int32),
            "shape": np.array([3, 2]),
            "barcodes": np.array([b"b1", b"b2"]),
        }.items():
            group.create_dataset(key, data=data)
        features = group.create_group("features")
        for key, data in {
            "id": [b"g2", b"g1", b"g3"],
            "name": [b"same", b"same", b"third"],
            "feature_type": [b"Gene Expression"] * 3,
            "genome": [b"mm10"] * 3,
        }.items():
            features.create_dataset(key, data=np.asarray(data))
    position = spatial / "tissue_positions_list.csv"
    position.write_text("b2,1,2,3,30,40\nout,0,4,5,50,60\nb1,1,0,1,10,20\n", encoding="utf-8")
    scale = spatial / "scalefactors_json.json"
    scale.write_text(
        json.dumps(
            {
                "spot_diameter_fullres": 2.0,
                "fiducial_diameter_fullres": 3.0,
                "tissue_hires_scalef": 0.5,
                "tissue_lowres_scalef": 0.1,
            }
        )
    )
    archive_path = raw / "fixture_spatial.tar.gz"
    with tarfile.open(archive_path, "w:gz") as archive:
        archive.add(position, arcname="spatial/tissue_positions_list.csv")
        archive.add(scale, arcname="spatial/scalefactors_json.json")
    manifest = {
        "sample_id": "fixture",
        "original_files": [
            {"path": p.name, "sha256": file_hash(p)} for p in [counts, archive_path]
        ],
        "extracted_spatial_metadata": [
            {"path": "spatial/" + p.name, "member": "spatial/" + p.name, "sha256": file_hash(p)}
            for p in [position, scale]
        ],
    }
    write_json(raw / "source_manifest.json", manifest)
    before = file_hash(counts)
    data = read_raw_slice(raw)
    checks = {
        "exact_counts_orientation": bool(
            np.array_equal(data.counts.toarray(), [[2, 0, 1], [0, 5, 0]])
        ),
        "exact_barcode_join": data.barcodes == ("b1", "b2"),
        "xy_is_column_then_row": bool(
            np.array_equal(data.coordinates, [[20.0, 10.0], [40.0, 30.0]])
        ),
        "gene_ids_not_symbols": data.gene_ids == ("g2", "g1", "g3"),
        "duplicate_symbols_retained": data.gene_symbols == ("same", "same", "third"),
        "raw_hash_unchanged": file_hash(counts) == before,
        "counts_readonly": not data.counts.data.flags.writeable,
    }
    position.write_text(position.read_text() + "bad", encoding="utf-8")
    try:
        read_raw_slice(raw)
    except ValueError as error:
        checks["tampered_input_rejected"] = "manifest" in str(error)
    else:
        checks["tampered_input_rejected"] = False
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "scope": "Synthetic IO fixture only; the deliberate corruption is retained.",
    }


def official_fixture(output: Path) -> dict[str, Any]:
    """Four tiny official API calls using the unchanged hash-bound vendored source."""
    from anndata import AnnData  # type: ignore[import-untyped]

    official, provenance = load_paste2(ROOT)
    original_low = official.partial_fused_gromov_wasserstein
    observed_calls: list[dict[str, Any]] = []

    def observed_low(*args: Any, **kwargs: Any) -> Any:
        """Record actual low-level arguments, delegating unmodified to frozen source."""
        bound = inspect.signature(original_low).bind(*args, **kwargs)
        bound.apply_defaults()
        values = bound.arguments
        index = len(observed_calls)
        np.savez_compressed(
            output / f"actual_call_{index:03d}.npz",
            M=values["M"],
            C1=values["C1"],
            C2=values["C2"],
            p=values["p"],
            q=values["q"],
            G0=values["G0"],
            m=values["m"],
        )
        observed_calls.append(
            {key: values[key] for key in ["alpha", "m", "numItermax", "stopThr", "stopThr2", "tol"]}
        )
        return original_low(*args, **kwargs)

    setattr(official, "partial_fused_gromov_wasserstein", observed_low)
    xf = np.array(
        [[1.0, 3.0, 2.0], [2.0, 1.0, 4.0], [4.0, 3.0, 1.0], [1.0, 1.0, 5.0], [3.0, 5.0, 2.0]]
    )
    yf = np.array([[2.0, 4.0, 1.0], [1.0, 2.0, 5.0], [5.0, 1.0, 2.0], [3.0, 2.0, 4.0]])
    xz, yz = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [2.0, 3.0], [3.0, 1.0]]), np.array(
        [[0.0, 0.0], [2.0, 0.0], [0.0, 3.0], [3.0, 4.0]]
    )
    a, b, mass = np.full(5, 0.2), np.full(4, 0.2), 0.4
    initial = feasible_initial(a, b, mass)
    left, right = AnnData(xf), AnnData(yf)
    for view in (left, right):
        view.var_names = ["g1", "g2", "g3"]
    left.obs_names = [f"source_{i}" for i in range(5)]
    right.obs_names = [f"target_{i}" for i in range(4)]
    left.obsm["spatial"], right.obsm["spatial"] = xz, yz
    cost = kl_expression(xf, yf)
    np.testing.assert_allclose(cost, official.kl_divergence(xf + 0.01, yf + 0.01), atol=1e-14)
    records = []
    plans = []
    for mode in ["high_common", "given_m_common", "low_common", "high_native"]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            if mode.startswith("high"):
                plan, value = official.partial_pairwise_align(
                    left.copy(),
                    right.copy(),
                    mass,
                    alpha=0.1,
                    dissimilarity="kl",
                    norm=mode == "high_native",
                    G_init=initial.copy(),
                    a_distribution=a.copy(),
                    b_distribution=b.copy(),
                    return_obj=True,
                    verbose=False,
                )
            elif mode == "given_m_common":
                plan, value = official.partial_pairwise_align_given_cost_matrix(
                    left.copy(),
                    right.copy(),
                    cost.copy(),
                    mass,
                    alpha=0.1,
                    norm=False,
                    G_init=initial.copy(),
                    a_distribution=a.copy(),
                    b_distribution=b.copy(),
                    return_obj=True,
                    verbose=False,
                )
            else:
                plan, log = official.partial_fused_gromov_wasserstein(
                    cost.copy(),
                    cdist(xz, xz),
                    cdist(yz, yz),
                    a.copy(),
                    b.copy(),
                    alpha=0.1,
                    m=mass,
                    G0=initial.copy(),
                    log=True,
                    verbose=False,
                )
                value = float(log["partial_fgw_cost"])
        plan = np.asarray(plan, dtype=np.float64)
        require_feasible(plan, a, b, mass)
        dx, dy = cdist(xz, xz), cdist(yz, yz)
        if mode == "high_native":
            dx = dx / dx[dx > 0].min()
            dy = dy / dy[dy > 0].min()
            dx = dx / dx[dx > 0].max() * cost.max()
            dy = dy / dy[dy > 0].max() * cost.max()
        expected = 0.9 * float(np.sum(cost * plan)) + 0.1 * mass**2 * gw_score(dx, dy, plan, mass)
        if abs(expected - value) > 1e-8 * max(1.0, abs(expected), abs(value)):
            raise ValueError("Official objective differs from actual-marginal matrix expansion.")
        plans.append(plan)
        records.append(
            {
                "mode": mode,
                "mass": float(plan.sum()),
                "a": a.tolist(),
                "b": b.tolist(),
                "initial_mass": float(initial.sum()),
                "objective": float(value),
                "independent_objective": expected,
                "warnings": [str(w.message) for w in caught],
                "status": "RETURNED_FEASIBLE_STOP_UNRESOLVED",
                "global_optimum_certified": False,
            }
        )
        np.save(output / (mode + "_plan.npy"), plan, allow_pickle=False)
    np.testing.assert_allclose(plans[0], plans[1], atol=1e-10)
    np.testing.assert_allclose(plans[0], plans[2], atol=1e-10)
    setattr(official, "partial_fused_gromov_wasserstein", original_low)
    return {
        "status": "PASS",
        "calls": records,
        "actual_low_level_parameters": observed_calls,
        "input_nodes": [5, 4],
        "source_sha256": next(
            digest for path, digest in provenance["files"].items() if Path(path).name == "PASTE2.py"
        ),
        "scope": "Tiny engineering interfaces only",
    }


def read_smoke(output: Path) -> dict[str, Any]:
    """Read only the approved mouse mother; save anonymous indices and a private reader map."""
    import psutil  # type: ignore[import-untyped]

    directory = ROOT / "data/raw/mouse_brain/section_1"
    process = psutil.Process()
    before = process.memory_info().rss
    data = read_raw_slice(directory)
    order = anonymous_order(data.barcodes, data.sample_id, "reader")
    public, private = output / "public", output / "private"
    public.mkdir()
    private.mkdir()
    np.save(public / "anonymous_node_index.npy", np.arange(len(order)), allow_pickle=False)
    with (private / "reader_evaluation_map.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["anonymous_index", "original_matrix_row", "barcode"])
        writer.writerows((i, int(row), data.barcodes[row]) for i, row in enumerate(order))
    public_record = {
        "counts_shape_spots_by_genes": list(data.counts.shape),
        "sparse_format": data.counts.format,
        "counts_dtype": str(data.counts.dtype),
        "coordinate_unit": "full_resolution_pixels; no common-spacing transform yet",
        "anonymous_index": "local sequential indices; private permutation stored separately",
        "counts_unchanged": True,
        "pair_generated": False,
        "graph_or_solver_called": False,
    }
    write_json(public / "reader_metadata.json", public_record)
    n, g = data.counts.shape
    estimate = 1024**3 + 8 * (32 * n * n + 4 * min(g, 2000) * 2 * n)
    return {
        "status": "PASS",
        "read": public_record,
        "raw_nnz": data.counts.nnz,
        "total_umi": int(data.counts.sum()),
        "raw_csr_bytes": data.counts.data.nbytes
        + data.counts.indices.nbytes
        + data.counts.indptr.nbytes,
        "rss_before_bytes": before,
        "rss_after_bytes": process.memory_info().rss,
        "available_ram_bytes": psutil.virtual_memory().available,
        "planning_uncropped_n_upper_envelope_bytes": estimate,
        "planning_required_available_bytes": estimate + 2 * 1024**3,
        "scope": "Real raw reading only; no QC/crop/feature selection/graph/OT",
    }


def main() -> int:
    """Only the two small fixture modes and a non-solving raw smoke are executable."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--task", choices=["fixture-io", "fixture-official", "read-smoke"], required=True
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--fixture-output-root",
        type=Path,
        help="Explicit temporary root for synthetic fixture tasks only; never for read-smoke.",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if args.fixture_output_root is not None and args.task == "read-smoke":
        raise ValueError("A fixture output root cannot be used for real-input read-smoke.")
    allowed_root = (
        args.fixture_output_root.resolve() if args.fixture_output_root is not None else ROOT
    )
    if not output.is_relative_to(allowed_root):
        raise ValueError("Worker outputs must stay within the selected project.")
    output.mkdir(parents=True, exist_ok=False)
    try:
        functions = {
            "fixture-io": fixture_io,
            "fixture-official": official_fixture,
            "read-smoke": read_smoke,
        }
        result = functions[args.task](output)
    except Exception as error:
        result = {"status": "FAIL", "type": type(error).__name__, "message": str(error)}
    write_json(output / "result.json", result)
    print(json.dumps(result), flush=True)
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
