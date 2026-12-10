"""Select exposure panels solely from sealed coordinates and path geometry."""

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
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, cast  # noqa: E402

RUN = _FROZEN.run_directory()
ROOT = _FROZEN.output_root
PHASE1 = RUN.parent / "bioinformatics_phase1_001"
CONTROL = RUN.parent / "bioinformatics_phase2_technical_001"
NATIVE_CONTROL = RUN.parent / "bioinformatics_phase2_native_001"
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from prepare_cases import expression, ranks, read_counts, sha256, tables, write_json  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse.csgraph import (  # type: ignore[import-untyped]  # noqa: E402, E501; noqa: E402; noqa: E402
    connected_components,
    dijkstra,
)

ATOL, RTOL = 1e-10, 1e-9


def rows(path: Path) -> list[dict[str, str]]:
    """Load an existing manifested CSV."""
    with _frozen_input(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def verify_bundle(folder: Path) -> str:
    """Validate a prior result bundle before reuse and return manifest fingerprint."""
    manifest = folder / "SHA256_manifest.txt"
    for line in _frozen_input(manifest).read_text(encoding="utf-8").splitlines():
        fingerprint, name = line.split("  ", 1)
        if sha256(_frozen_input(folder / name)) != fingerprint:
            raise ValueError(f"Historical evidence hash mismatch: {folder.name}/{name}")
    return sha256(_frozen_input(manifest))


@dataclass(frozen=True)
class SliceGraph:
    """Frozen arrays and one temporary, full-slice shortest-path table."""

    xy: Any
    array_row_col: Any
    original_rows: Any
    graph: Any
    ambient: Any


def find_anchor(
    sample: SliceGraph,
    domain: Any,
    case: str,
) -> tuple[tuple[int, int] | None, int, int]:
    """Return the first hash-ordered finite longer pair and count every exposed pair."""
    subgraph = sample.graph[domain][:, domain]
    size = len(domain)
    targets = np.arange(size)
    best: tuple[bytes, int, int] | None = None
    longer, newly_disconnected = 0, 0
    for lo in range(0, size, 128):
        hi = min(lo + 128, size)
        start = np.arange(lo, hi)
        ds = dijkstra(subgraph, directed=True, indices=start)
        dp = sample.ambient[np.ix_(domain[lo:hi], domain)]
        upper = start[:, None] < targets
        both = upper & np.isfinite(dp) & np.isfinite(ds)
        delta = np.zeros(ds.shape)
        np.subtract(ds, dp, out=delta, where=both)
        changed = both & (delta > ATOL + RTOL * np.where(both, np.abs(dp), 0.0))
        longer += int(changed.sum())
        newly_disconnected += int((upper & np.isfinite(dp) & ~np.isfinite(ds)).sum())
        for i, j in np.argwhere(changed):
            left, right = int(domain[lo + i]), int(domain[j])
            orig = sorted((sample.original_rows[left], sample.original_rows[right]))
            key = f"phase2-exposure-v1|anchor|{case}|{orig[0]}|{orig[1]}".encode()
            rank = (hashlib.sha256(key).digest(), left, right)
            if best is None or rank < best:
                best = rank
    return ((best[1], best[2]) if best is not None else None), longer, newly_disconnected


def select_endpoints(
    sample: SliceGraph,
    allowed: Any,
    anchor: tuple[int, int],
    width: int,
    case: str,
) -> tuple[Any, Any, Any, dict[str, Any]] | None:
    """Impose the same anchor on both views, then fill by original input IDs."""
    _, labels = connected_components(sample.graph[allowed][:, allowed], directed=False)
    local = cast(NDArray[np.intp], np.searchsorted(allowed, anchor))
    if labels[local[0]] != labels[local[1]]:
        raise ValueError("A finite anchor is disconnected in the proposed graph.")
    feasible = allowed[labels == labels[local[0]]]
    private = width - 4
    needed = 2 + 2 * private
    options = np.setdiff1d(feasible, np.asarray(anchor))
    if len(options) < needed:
        return None
    salt = "phase2-exposure-v1|fill|" + case
    remainder = ranks(sample.original_rows[options], salt)[:needed]
    chosen = np.asarray(
        [*anchor, *cast(NDArray[np.intp], np.searchsorted(sample.original_rows, remainder))]
    )
    a = np.asarray(ranks(range(width), "source|phase2-exposure-v1|" + case))
    b = np.asarray(
        ranks([0, 1, 2, 3, *range(width, width + private)], "target|phase2-exposure-v1|" + case)
    )
    mapping_a, mapping_b = {v: i for i, v in enumerate(a)}, {v: i for i, v in enumerate(b)}
    references = {
        "reference": [(int(mapping_a[j]), int(mapping_b[j])) for j in range(4)],
        "private_competitor": [
            (int(mapping_a[4 + j]), int(mapping_b[width + j])) for j in range(private)
        ],
        "source_graph_rows": chosen[a].tolist(),
        "target_graph_rows": chosen[b].tolist(),
        "anchor_graph_rows": list(anchor),
    }
    return chosen, a, b, references


def construct(
    sample: SliceGraph,
    case: str,
    allowed: Any,
    anchor: tuple[int, int],
    raw: Any,
    genes: Any,
    *,
    curve: bool,
) -> dict[str, Any]:
    """Build the finite distance tables and seal the corresponding identities separately."""
    selected = select_endpoints(sample, allowed, anchor, 8 if curve else 6, case)
    if selected is None:
        return dict(status="component_insufficient")
    chosen, a, b, refs = selected
    p = sample.ambient[np.ix_(chosen, chosen)]
    p = np.minimum(p, p.T)
    s = tables(sample.graph, allowed, chosen)
    scale = float(np.median(p[np.triu_indices(len(chosen), 1)]))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid common scale.")
    ax, by = np.ix_(a, a), np.ix_(b, b)
    diff = sample.array_row_col[chosen, None] - sample.array_row_col[chosen][None]
    direct = np.sqrt(3 * diff[..., 0] ** 2 + diff[..., 1] ** 2) / 2
    data: dict[str, Any] = dict(
        ambient_x=p[ax] / scale,
        restricted_x=s[ax] / scale,
        target=s[by] / scale,
        euclidean_x=direct[ax] / scale,
        euclidean_y=direct[by] / scale,
        xy_x=sample.xy[chosen[a]],
        xy_y=sample.xy[chosen[b]],
    )
    expression_failure = None
    if curve:
        for q in (0.5, 0.625, 0.75, 1.0):
            mask = np.flatnonzero(
                sample.xy[:, 0]
                <= np.quantile(
                    sample.xy[:, 0],
                    q,
                    method="linear",
                )
            )
            data[f"curve_{q}"] = tables(sample.graph, mask, chosen)[ax] / scale
    else:
        try:
            data.update(expression(raw, genes, sample.original_rows[chosen], a, b, case))
        except ValueError as error:
            expression_failure = str(error)
    if not all(np.isfinite(data[k]).all() for k in data if k != "gene_ids"):
        raise ValueError("The precommitted common-component construction has an infinite input.")
    if not s[0, 1] - p[0, 1] > ATOL + RTOL * abs(p[0, 1]):
        raise ValueError("Chosen common pair failed finite path exposure check.")
    with (RUN / "case_inputs" / f"{case}.npz").open("xb") as file:
        np.savez_compressed(file, **data)
    write_json(RUN / "reference" / f"{case}.json", refs)
    return dict(
        status="finite",
        scale=scale,
        expression_failure=expression_failure,
        anchor_ambient_pitch=float(p[0, 1]),
        anchor_restricted_pitch=float(s[0, 1]),
    )


def audit_binding() -> dict[str, str]:
    """Record immutable provenance, including the exact reused adapters."""
    binding = {folder.name: verify_bundle(folder) for folder in (PHASE1, CONTROL, NATIVE_CONTROL)}
    for path in (
        RUN / "protocol.md",
        Path(__file__),
        RUN / "run_panels.py",
        CONTROL / "prepare_cases.py",
        CONTROL / "fit_cases.py",
        CONTROL / "score_cases.py",
    ):
        binding[path.relative_to(ROOT).as_posix()] = sha256(_frozen_input(path))
    return binding


def main() -> None:
    """Bind the prior screen, decide every panel, and commit inputs before prediction."""
    write_json(RUN / "pre_selection_seal.json", audit_binding())
    historical = {
        (r["section"], r["axis"], float(r["quantile"])): r
        for r in rows(PHASE1 / "path_exposure_results.csv")
        if r["variant"] == "nominal" and r["cohort"] == "nominal_endpoints"
    }
    for name in ("case_inputs", "reference"):
        (RUN / name).mkdir()
    parent_seal = json.loads(
        (_frozen_input(PHASE1 / "input_freeze.json")).read_text(encoding="utf-8")
    )
    result: list[dict[str, Any]] = []
    for row in rows(PHASE1 / "sample_split_manifest.csv"):
        if row["path_screen"] != "yes":
            continue
        section = row["section_id"]
        with np.load(
            _frozen_input(PHASE1 / "sealed_graphs" / f"{section}.npz"), allow_pickle=False
        ) as source:
            xy = source["xy"]
            shape = (len(xy), len(xy))
            g = csr_matrix((source["weights"], source["indices"], source["indptr"]), shape=shape)
        with np.load(
            _frozen_input(ROOT / row["spot_cell_coordinates"]), allow_pickle=False
        ) as source:
            sample = SliceGraph(
                xy,
                source["array_row_col"],
                source["h5_rows"],
                g,
                dijkstra(g, directed=True),
            )
        if (
            sha256(_frozen_input(ROOT / row["original_asset"]))
            != parent_seal["original_assets_and_history_sha256"][row["original_asset"]]
        ):
            raise ValueError(f"Original count source changed for {section}")
        raw, genes = read_counts(ROOT / row["original_asset"])
        for name, axis in (("x", 0), ("y", 1)):
            for fraction in (0.5, 0.75):
                key = f"{section}_{name}{int(fraction * 100)}"
                record = historical[section, name, fraction]
                allowed = np.flatnonzero(xy[:, axis] <= float(record["nominal_threshold_pitch"]))
                anchor, longer, lost = find_anchor(sample, allowed, key)
                if longer != int(record["longer"]) or lost != int(record["newly_disconnected"]):
                    raise ValueError(f"Historical exposure counts differ in {key}")
                metadata = dict(
                    section=section,
                    axis=name,
                    quantile=fraction,
                    donor=row["donor_id"],
                    full_window_finite_longer=longer,
                    full_window_disconnect=lost,
                )
                options = [(key, False)]
                if name == "x" and fraction == 0.5:
                    options.append((f"{section}_curve", True))
                for case, curve in options:
                    if anchor is None:
                        details = dict(status="disconnection_only" if lost else "no_finite_change")
                    else:
                        details = construct(sample, case, allowed, anchor, raw, genes, curve=curve)
                    result.append(
                        dict(
                            case=case,
                            kind="curve" if curve else "ablation",
                            **metadata,
                            **details,
                        )
                    )
        print(section, "geometry eligibility frozen", flush=True)
    assert len(result) == 40
    write_json(RUN / "inputs.json", result)
    files = [RUN / "inputs.json", RUN / "pre_selection_seal.json"]
    files.extend(sorted(_frozen_glob(RUN / "case_inputs", "*.npz")))
    files.extend(sorted(_frozen_glob(RUN / "reference", "*.json")))
    write_json(
        RUN / "input_seal.json",
        {p.relative_to(RUN).as_posix(): sha256(_frozen_input(p)) for p in files},
    )


if __name__ == "__main__":
    main()
