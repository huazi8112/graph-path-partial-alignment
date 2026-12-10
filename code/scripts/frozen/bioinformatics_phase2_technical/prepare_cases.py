"""Prepare sealed, anonymized transport inputs from the eight Phase 1 graphs."""

from __future__ import annotations

# Relocated source uses explicit package/resource/output roots.
import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))

from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_glob as _frozen_glob  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

RUN = _FROZEN.run_directory()
ROOT = _FROZEN.output_root
PHASE1 = RUN.parent / "bioinformatics_phase1_001"
from project_runtime import prepare_runtime, sha256  # noqa: E402

prepare_runtime(ROOT)

import h5py  # type: ignore[import-untyped]  # noqa: E402
import numpy as np  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse.csgraph import dijkstra  # type: ignore[import-untyped]  # noqa: E402


def write_json(path: Path, value: object) -> None:
    """Exclusively create UTF-8 JSON."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def read_counts(path: Path) -> tuple[Any, Any]:
    """Read the registered count matrix as a CSR view and preserve input row order."""
    with h5py.File(_frozen_input(path), "r") as fp:
        if "obs" in fp:
            x = fp["X"]
            shape = tuple(x.attrs["shape"])
            data, ids, ptr = (x[k][:] for k in ("data", "indices", "indptr"))
            raw = csr_matrix((data, ids, ptr), shape=shape)
            genes = fp["var/_index"].asstr()[:].astype(str)
        else:
            x = fp["matrix"]
            genes = x["features/id"].asstr()[:].astype(str)
            shape = tuple(x["shape"][:][::-1])
            data, ids, ptr = (x[k][:] for k in ("data", "indices", "indptr"))
            raw = csr_matrix((data, ids, ptr), shape=shape)
    if raw.shape[1] != len(genes) or len(set(genes)) != len(genes):
        raise ValueError("Original feature IDs do not uniquely bind the matrix.")
    return raw, genes


def expression(raw: Any, genes: Any, rows: Any, a: Any, b: Any, key: str) -> dict[str, Any]:
    """Split integer counts by point, then select and normalize a common feature set."""
    counts = raw[rows].toarray()
    if not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("panel has invalid or non-integer counts")
    seed = int.from_bytes(hashlib.sha256(("expression|" + key).encode()).digest()[:8], "big")
    x = np.random.default_rng(seed).binomial(counts.astype(np.int64), 0.5)
    ax, bx = x[a], (counts.astype(np.int64) - x)[b]
    keep = np.flatnonzero((ax.sum(0) > 0) & (bx.sum(0) > 0))
    total = ax[:, keep].sum(0) + bx[:, keep].sum(0)
    order = np.lexsort((keep, -total))
    keep = np.sort(keep[order[:2000]])
    ax, bx = ax[:, keep], bx[:, keep]
    if len(keep) == 0 or (ax.sum(1) <= 0).any() or (bx.sum(1) <= 0).any():
        raise ValueError("zero common feature count or zero library after split")
    feat_a = np.log1p(1e4 * ax / ax.sum(1)[:, None])
    feat_b = np.log1p(1e4 * bx / bx.sum(1)[:, None])
    cost = ((feat_a[:, None] - feat_b[None]) ** 2).mean(axis=2)
    if cost.max() > 0:
        cost = cost / cost.max()
    return dict(expression=cost, counts_x=ax, counts_y=bx, gene_ids=genes[keep])


def ranks(ids: Any, salt: str) -> list[int]:
    """Order fixed IDs by independent deterministic hashes, breaking hash ties by row."""
    return sorted(
        map(int, ids),
        key=lambda row: (hashlib.sha256(f"{salt}|{row}".encode()).digest(), row),
    )


def views(points: Any, key: str, private: int, original_rows: Any) -> tuple[Any, Any, Any, Any]:
    """Build two permuted local index lists and two separately held reference plans."""
    order = ranks(original_rows[points], "phase2-technical-v1|" + key)[: 4 + 2 * private]
    if len(order) < 4 + 2 * private:
        raise ValueError("insufficient preassigned candidates")
    chosen = np.searchsorted(original_rows, order)
    a = np.asarray(ranks([0, 1, 2, 3, *range(4, 4 + private)], "source|" + key))
    b = np.asarray(ranks([0, 1, 2, 3, *range(4 + private, 4 + 2 * private)], "target|" + key))
    mapping_a, mapping_b = {v: i for i, v in enumerate(a)}, {v: i for i, v in enumerate(b)}
    r = [(int(mapping_a[j]), int(mapping_b[j])) for j in range(4)]
    q = [(int(mapping_a[4 + j]), int(mapping_b[4 + private + j])) for j in range(private)]
    return chosen, a, b, dict(reference=r, private_competitor=q)


def tables(graph: Any, ids: Any, endpoints: Any) -> Any:
    """Compute a symmetric endpoint table on a retained-vertex induced graph."""
    local = np.searchsorted(ids, endpoints)
    if not np.array_equal(ids[local], endpoints):
        raise ValueError("Out-of-domain endpoint")
    d = dijkstra(graph[ids][:, ids], directed=True, indices=local)[:, local]
    if not np.allclose(d, d.T, atol=1e-10, rtol=1e-9):
        raise ValueError("Asymmetric distances")
    return np.minimum(d, d.T)


def save_case(
    key: str,
    section: str,
    kind: str,
    graph: Any,
    xy: Any,
    array: Any,
    h5_rows: Any,
    q: float,
    axis: int,
    raw: Any,
    genes: Any,
) -> dict[str, Any]:
    """Bind the fixed candidate panel and save separate prediction and score inputs."""
    full = np.arange(len(xy))
    domain = np.flatnonzero(xy[:, axis] <= np.quantile(xy[:, axis], q, method="linear"))
    chosen, a, b, refs = views(domain, key, 2 if kind == "ablation" else 4, h5_rows)
    p, s = tables(graph, full, chosen), tables(graph, domain, chosen)
    d = array[chosen, None] - array[chosen][None]
    direct = np.sqrt(3 * d[..., 0] ** 2 + d[..., 1] ** 2) / 2
    ix_a, ix_b = np.ix_(a, a), np.ix_(b, b)
    scale = float(np.median(p[np.triu_indices(len(chosen), 1)]))
    output: dict[str, Any] = dict(
        ambient_x=p[ix_a] / scale,
        restricted_x=s[ix_a] / scale,
        target=s[ix_b] / scale,
        euclidean_x=direct[ix_a] / scale,
        euclidean_y=direct[ix_b] / scale,
        xy_x=xy[chosen[a]],
        xy_y=xy[chosen[b]],
    )
    if kind == "curve":
        for quantile in (0.5, 0.625, 0.75, 1.0):
            mask = np.flatnonzero(xy[:, 0] <= np.quantile(xy[:, 0], quantile, method="linear"))
            output[f"curve_{quantile}"] = tables(graph, mask, chosen)[ix_a] / scale
    finite = np.isfinite(scale) and all(np.isfinite(v).all() for v in output.values())
    failure = None
    if kind == "ablation":
        try:
            output.update(expression(raw, genes, h5_rows[chosen], a, b, key))
        except ValueError as error:
            failure = str(error)
    with (RUN / "case_inputs" / f"{key}.npz").open("xb") as stream:
        np.savez_compressed(stream, **output)
    write_json(
        RUN / "reference" / f"{key}.json",
        {
            **refs,
            "source_graph_rows": chosen[a].tolist(),
            "target_graph_rows": chosen[b].tolist(),
        },
    )
    return dict(
        case=key,
        section=section,
        axis="xy"[axis],
        quantile=q,
        kind=kind,
        status="finite" if finite else "panel_disconnected",
        scale=scale if finite else None,
        expression_failure=failure,
        candidate_count=len(a) * len(b),
    )


def main() -> None:
    """Create 32 ablation and 8 curve cases and seal them without scoring or solving."""
    signatures = (_frozen_input(PHASE1 / "SHA256_manifest.txt")).read_text().splitlines()
    for line in signatures:
        h, name = line.split("  ", 1)
        if sha256(_frozen_input(PHASE1 / name)) != h:
            raise ValueError(f"Phase 1 frozen input changed: {name}")
    with (_frozen_input(PHASE1 / "sample_split_manifest.csv")).open(encoding="utf-8") as stream:
        sections = [r for r in csv.DictReader(stream) if r["path_screen"] == "yes"]
    for name in ("case_inputs", "reference"):
        (RUN / name).mkdir()
    records = []
    for definition in sections:
        section = definition["section_id"]
        counts, genes = read_counts(ROOT / definition["original_asset"])
        with np.load(
            _frozen_input(ROOT / definition["spot_cell_coordinates"]), allow_pickle=False
        ) as info:
            lattice, rows = info["array_row_col"], info["h5_rows"]
        with np.load(
            _frozen_input(PHASE1 / "sealed_graphs" / f"{section}.npz"), allow_pickle=False
        ) as f:
            xy = f["xy"]
            graph = csr_matrix((f["weights"], f["indices"], f["indptr"]), shape=(len(xy), len(xy)))
        for axis in (0, 1):
            for q in (0.5, 0.75):
                key = f"{section}_{'xy'[axis]}{int(q * 100)}"
                records.append(
                    save_case(
                        key,
                        section,
                        "ablation",
                        graph,
                        xy,
                        lattice,
                        rows,
                        q,
                        axis,
                        counts,
                        genes,
                    )
                )
        records.append(
            save_case(
                f"{section}_curve",
                section,
                "curve",
                graph,
                xy,
                lattice,
                rows,
                0.5,
                0,
                counts,
                genes,
            )
        )
    write_json(RUN / "inputs.json", records)
    freeze = (
        [RUN / k for k in ("inputs.json", "protocol.md", "prepare_cases.py", "fit_cases.py")]
        + sorted(_frozen_glob(RUN / "case_inputs", "*.npz"))
        + sorted(_frozen_glob(RUN / "reference", "*.json"))
    )
    write_json(
        RUN / "input_seal.json",
        {p.relative_to(RUN).as_posix(): sha256(_frozen_input(p)) for p in freeze},
    )
    print(f"Sealed {len(records)} panels without running transport", flush=True)


if __name__ == "__main__":
    main()
