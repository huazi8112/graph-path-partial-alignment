"""Audit all four SpatialData ROI rings using native Xenium distances only."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))
from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402
from frozen_runtime import source_file as _frozen_source  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import importlib.util  # noqa: E402
import json  # noqa: E402
import struct  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, TypeAlias  # noqa: E402
from zipfile import ZipFile  # noqa: E402

from project_runtime import prepare_runtime, sha256  # noqa: E402

ROOT = _FROZEN.output_root
prepare_runtime(ROOT)

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from paper2_alignment.anatomical_path_exposure import finite_cohort, inside_ring  # noqa: E402
from run_mosta_path_diagnostic import knn_graph  # noqa: E402

Array: TypeAlias = NDArray[np.float64]
GEOMETRY = ROOT / "runs/quality/xenium_serial_input_intake_001"
PRIOR = ROOT / "runs/research/xenium_serial_path_exposure_001"


def decode_lz4(data: bytes, size: int) -> bytes:
    """Decode a bounded raw LZ4 block from the known original archive."""
    pos = 0
    result = bytearray()

    def length(initial: int) -> int:
        nonlocal pos
        if initial != 15:
            return initial
        while pos < len(data):
            increment = data[pos]
            pos += 1
            initial += increment
            if increment != 255:
                return initial
        raise ValueError("Truncated LZ4 length.")

    while pos < len(data):
        token = data[pos]
        pos += 1
        literals = length(token >> 4)
        if pos + literals > len(data) or len(result) + literals > size:
            raise ValueError("LZ4 literal block exceeds the expected bounds.")
        result.extend(data[pos : pos + literals])
        pos += literals
        if pos == len(data):
            break
        if pos + 2 > len(data):
            raise ValueError("Truncated LZ4 offset.")
        offset = struct.unpack_from("<H", data, pos)[0]
        pos += 2
        count = length(token & 15) + 4
        if not 1 <= offset <= len(result) or len(result) + count > size:
            raise ValueError("LZ4 match extends outside the expected bounds.")
        for _ in range(count):
            result.append(result[-offset])
    if len(result) != size:
        raise ValueError("Raw LZ4 block decoded to the wrong size.")
    return bytes(result)


def read_rois() -> list[tuple[int, Array]]:
    """Decode the four exterior rings from the sealed Zarr v2 ZIP."""
    path = GEOMETRY / "original" / "sandbox.zarr.zip"
    manifest = json.loads(
        (_frozen_input(GEOMETRY / "sha256_manifest.json")).read_text(encoding="utf-8")
    )
    if sha256(_frozen_input(path)) != manifest["original/sandbox.zarr.zip"]:
        raise ValueError("The original ROI archive has changed.")
    with ZipFile(_frozen_input(path)) as archive:
        prefix = "sandbox.zarr/shapes/rois"
        values = {}
        for key in ("Index", "offset0", "offset1"):
            payload = archive.read(f"{prefix}/{key}/0")
            values[key] = np.frombuffer(payload[16:], dtype="<i8")
        meta = json.loads(archive.read(f"{prefix}/coords/.zarray"))
        payload = archive.read(f"{prefix}/coords/0/0")
    dims = tuple(meta["shape"])
    if (
        meta["chunks"] != list(dims)
        or meta["dtype"] != "<f8"
        or meta["filters"] is not None
        or meta["compressor"]["cname"] != "lz4"
        or meta["compressor"]["shuffle"] != 1
    ):
        raise ValueError("This audit expects the registered split/shuffled ROI chunk.")
    _, _, flags, width, nbytes, block, packed = struct.unpack_from("<BBBBIII", payload)
    offset = struct.unpack_from("<I", payload, 16)[0]
    if flags != 33 or width != 8 or nbytes != block or packed != len(payload) or offset != 20:
        raise ValueError("Unexpected Blosc chunk wrapper.")
    streams = []
    for _ in range(width):
        count = struct.unpack_from("<I", payload, offset)[0]
        offset += 4
        stream = payload[offset : offset + count]
        offset += count
        if len(stream) != count:
            raise ValueError("Truncated split stream.")
        streams.append(stream if count == nbytes // width else decode_lz4(stream, nbytes // width))
    if offset != len(payload):
        raise ValueError("Unexpected trailing ROI bytes.")
    transposed = np.frombuffer(b"".join(streams), dtype=np.uint8).reshape(width, -1)
    xy = np.frombuffer(transposed.T.copy().tobytes(), dtype="<f8").reshape(dims)
    if (
        not np.array_equal(values["Index"], np.arange(4))
        or not np.array_equal(values["offset1"], np.arange(5))
        or values["offset0"][-1] != len(xy)
        or not np.isfinite(xy).all()
    ):
        raise ValueError("Archive no longer contains four single-ring polygons.")
    result = []
    for idx, (begin, end) in enumerate(
        zip(values["offset0"][:-1], values["offset0"][1:], strict=True)
    ):
        poly = xy[begin:end]
        if len(poly) < 4 or not np.array_equal(poly[0], poly[-1]):
            raise ValueError(f"ROI {idx} is not a closed exterior ring.")
        result.append((idx, poly[:-1]))
    return result


def exposure_module() -> Any:
    """Load the exact previous run's earned geometry utilities, without executing its CLI."""
    path = PRIOR / "source_snapshot.py"
    spec = importlib.util.spec_from_file_location("fixed_xenium_geometry", _frozen_source(path))
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load the frozen Xenium exposure module.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paired_side(
    run: Path, sample: str, rois: list[tuple[int, Array]], prior: Any
) -> list[dict[str, Any]]:
    """Calculate fixed-panel changes and all-common-endpoint connectivity by ROI."""
    config = json.loads(
        (_frozen_input(PRIOR / "effective_config.json")).read_text(encoding="utf-8")
    )
    geometry = GEOMETRY / "geometry_input"
    for name, digest in config["input_sha256"].items():
        if sha256(_frozen_input(geometry / name)) != digest:
            raise ValueError(f"Frozen data changed: {name}.")
    domain = json.loads((_frozen_input(geometry / "domain.json")).read_text(encoding="utf-8"))
    transform = domain["rep2_to_rep1_domain_anchor_fit"]
    inverse = np.linalg.inv(np.asarray(transform["linear"]))
    offset = np.asarray(transform["shift"])
    with np.load(_frozen_input(geometry / f"{sample}_native.npz"), allow_pickle=False) as data:
        xy, ids = data["xy_um"], data["cell_ids"]
    full = knn_graph(xy, config["nn"])
    results = []
    for idx, vertices in rois:
        native_ring = 0.2125 * (vertices if sample == "Rep1" else (vertices - offset) @ inverse)
        nominal_mask = inside_ring(xy, native_ring)
        inward_mask = nominal_mask & (
            prior.distance_to_boundary(xy, native_ring) >= config["path_boundary_inset_native_um"]
        )
        nominal_ids = np.flatnonzero(nominal_mask)
        inward_ids = np.flatnonzero(inward_mask)
        nominal = full[nominal_ids][:, nominal_ids]
        inward = full[inward_ids][:, inward_ids]
        local, sizes = finite_cohort(
            inward, inward_ids, ids, config["endpoints_per_side"], config["seed"], sample
        )
        inward_nominal = np.asarray(np.searchsorted(nominal_ids, inward_ids), dtype=np.int64)
        anchor = inward_ids[local]
        full_reachable = prior.reachable_count(full, inward_ids) if len(inward_ids) else 0
        nominal_reachable = prior.reachable_count(nominal, inward_nominal) if len(inward_ids) else 0
        inward_reachable = (
            prior.reachable_count(inward, np.arange(len(inward_ids))) if len(inward_ids) else 0
        )
        if not 0 <= inward_reachable <= nominal_reachable <= full_reachable:
            raise ValueError("ROI connectivity violates nesting.")
        panel: dict[str, Any] = {"endpoint_count": len(anchor), "status": "unscorable"}
        if len(anchor) >= 2:
            ambient: Array = prior.metric(full, anchor)
            restricted: Array = prior.metric(nominal, inward_nominal[local])
            inset: Array = prior.metric(inward, local)
            tri = np.triu_indices(len(anchor), k=1)
            atol = config["path_change_tolerance"] * float(np.median(ambient[tri]))
            shift_a, shift_b = (restricted - ambient)[tri], (inset - ambient)[tri]
            if np.any(shift_a < -atol) or np.any(shift_b < shift_a - atol):
                raise ValueError("ROI metric violates nesting.")
            panel.update(
                status="complete" if len(anchor) == config["endpoints_per_side"] else "small_panel",
                pairs=len(shift_a),
                nominal_longer=int(np.count_nonzero(shift_a > atol)),
                inward_longer=int(np.count_nonzero(shift_b > atol)),
                longer_in_both=int(np.count_nonzero((shift_a > atol) & (shift_b > atol))),
                nominal_max_um=float(shift_a.max()),
                inward_max_um=float(shift_b.max()),
            )
            np.savez_compressed(
                run / f"{sample.lower()}_roi_{idx}_paths.npz",
                native_cell_ids=ids[anchor],
                native_xys_um=xy[anchor],
                ambient_um=ambient,
                nominal_um=restricted,
                inset_um=inset,
            )
        row = {
            "sample": sample,
            "archive_roi_index": idx,
            "roi_vertices": len(native_ring),
            "nominal_cells": len(nominal_ids),
            "inward_cells": len(inward_ids),
            "inward_largest_component": sizes[0] if sizes else 0,
            "common_candidate_pairs": len(inward_ids) * (len(inward_ids) - 1) // 2,
            "common_candidate_ambient_reachable": full_reachable,
            "newly_disconnected_nominal": full_reachable - nominal_reachable,
            "newly_disconnected_inward": full_reachable - inward_reachable,
            "panel": panel,
        }
        results.append(row)
        print(sample, idx, panel, flush=True)
    return results


def main() -> None:
    """Inspect every published ROI in original archive order."""
    run = _FROZEN.output_root / "runs/research/xenium_serial_external_validation_001"
    module = exposure_module()
    polygons = read_rois()
    items = []
    for sample in ("Rep1", "Rep2"):
        items.extend(paired_side(run, sample, polygons, module))
    with (run / "roi_exposure.json").open("x", encoding="utf-8") as stream:
        json.dump({"reference_labels_opened": False, "domains": items}, stream, indent=2)
        stream.write("\n")
    paths = [
        run / f"{sample.lower()}_roi_{roi}_paths.npz"
        for roi in range(4)
        for sample in ("Rep1", "Rep2")
    ]
    if any(not path.is_file() for path in paths):
        raise ValueError("All eight fresh ROI metric arrays are required before fitting.")
    with (run / "roi_prospective_bindings.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "record_kind": "Fresh geometry-only ROI binding; not a historical approval record",
                "reference_labels_opened": False,
                "path_matrices_sha256": {path.name: sha256(path) for path in paths},
                "geometry_audit_sha256": sha256(run / "roi_exposure.json"),
            },
            stream,
            indent=2,
            allow_nan=False,
        )
        stream.write("\n")


if __name__ == "__main__":
    main()
