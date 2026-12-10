"""Generator-only, fixed-depth technical controls with private same-slice truth.

Conditional independent binomial views share the same observed count matrix;
they are not independent biological observations. No optimizer is imported.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]
from scipy.spatial import cKDTree  # type: ignore[import-untyped]

from .natural_pair_inputs import NaturalSliceMetadata, hash_order
from .p07_contracts import PredictionPair, PredictionView, immutable
from .p07_evaluation import EvaluationMap
from .p07_inputs import log_expression


def thin_counts(counts: Any, probability: float, seed: int, side: int) -> Any:
    """Return integer CSR Binomial(count,p), without modifying original buffers.

    Draws follow canonical CSR entry order; SeedSequence([seed,side]) separates
    source/target streams. Zero retained entries are removed without dropping nodes.
    """
    if not isinstance(counts, csr_matrix) or not counts.has_canonical_format:
        raise ValueError("Canonical CSR counts required")
    if not np.issubdtype(counts.dtype, np.integer) or np.any(counts.data < 0):
        raise ValueError("Nonnegative integer counts required")
    if not 0 < probability <= 1 or seed < 0 or side not in (0, 1):
        raise ValueError("Invalid probability or random stream")
    result = counts.copy()
    rng = np.random.default_rng(np.random.SeedSequence([seed, side]))
    result.data = rng.binomial(result.data.astype(np.int64), probability)
    result.eliminate_zeros()
    return result


def make_control(
    metadata: NaturalSliceMetadata,
    mother_rows: np.ndarray,
    counts: Any,
    input_genes: tuple[str, ...],
    train_columns: np.ndarray,
    seed: int,
    probability: float,
) -> tuple[PredictionPair, EvaluationMap, tuple[Any, Any], dict[str, Any]]:
    """Crop a fixed mother selection, anonymize, thin and normalize train genes.

    Costs see common-spacing coordinates and known total mass only. Original
    barcodes, pixel coordinates and truth remain generator/evaluator outputs.
    Library totals use the frozen P08 training universe, not heldout genes.
    """
    if counts.shape != (len(mother_rows), len(metadata.gene_ids)):
        raise ValueError("Mother counts/order mismatch")
    eligible = np.flatnonzero(metadata.positions[:, 0] == 1)
    columns = metadata.positions[eligible, 2]
    minimum, span = int(columns.min()), int(columns.max() - columns.min())
    if span <= 0 or len(set(mother_rows.tolist())) != len(mother_rows):
        raise ValueError("Invalid spatial span or duplicate mother selection")
    if not np.isin(mother_rows, eligible).all():
        raise ValueError("Selected mother rows include non-tissue positions")
    relative = metadata.positions[mother_rows, 2] - minimum
    views = [np.flatnonzero(4 * relative <= 3 * span), np.flatnonzero(4 * relative >= span)]
    for side, positions in enumerate(views):
        identities = tuple(metadata.barcodes[mother_rows[i]] for i in positions)
        views[side] = positions[hash_order(identities, f"p08-observation-order-v1|{side}")]
    rows = [mother_rows[v] for v in views]
    shared = set(rows[0]) & set(rows[1])
    if min(map(len, rows)) < 13 or not shared or any(len(shared) == len(r) for r in rows):
        raise ValueError("k=12 or nondegenerate partial-support requirements fail")
    gene_lookup = {gene: i for i, gene in enumerate(metadata.gene_ids)}
    if len(input_genes) != 2000 or any(g not in gene_lookup for g in input_genes):
        raise ValueError("Frozen 2000 gene IDs cannot be mapped")
    selected = np.asarray([gene_lookup[g] for g in input_genes], dtype=np.int64)
    if not np.isin(selected, train_columns).all() or len(set(train_columns.tolist())) != len(
        train_columns
    ):
        raise ValueError("Training universe or selected-gene isolation fails")
    inverse = {int(g): i for i, g in enumerate(train_columns)}
    local = np.asarray([inverse[int(g)] for g in selected], dtype=np.int64)
    thinned = tuple(thin_counts(counts[v], probability, seed, side) for side, v in enumerate(views))
    features = [log_expression(value[:, train_columns])[:, local].toarray() for value in thinned]
    xy = [metadata.positions[r][:, [4, 3]].astype(np.float64) for r in rows]
    spacing = float(np.median(cKDTree(xy[0]).query(xy[0], k=2)[0][:, 1]))
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Source-only common pixel spacing is invalid")
    target = xy[1] @ np.array([[0.0, 1.0], [-1.0, 0.0]]) / spacing + [10.0, -7.0]
    w = 1.0 / max(map(len, rows))

    def view(f: np.ndarray, z: np.ndarray) -> PredictionView:
        return PredictionView(
            immutable(f),
            immutable(z),
            immutable(np.full(len(f), w)),
            immutable(np.arange(len(f), dtype=np.int64)),
        )

    pair = PredictionPair(
        view(features[0], xy[0] / spacing),
        view(features[1], target),
        input_genes,
        len(shared) * w,
        spacing,
    )
    pair.validate()
    truth = EvaluationMap(
        tuple(metadata.barcodes[i] for i in rows[0]),
        tuple(metadata.barcodes[i] for i in rows[1]),
        xy[0],
        xy[1],
        tuple(map(int, rows[0])),
        tuple(map(int, rows[1])),
    )
    return (
        pair,
        truth,
        thinned,
        {
            "nodes": list(map(len, rows)),
            "shared": len(shared),
            "capacity_per_node": w,
            "nominal_mass": pair.mass,
            "common_spacing_pixels": spacing,
            "zero_original_umi": [
                int(np.sum(np.asarray(counts[v].sum(1)).ravel() == 0)) for v in views
            ],
            "thinned_total_umi": [int(x.sum()) for x in thinned],
            "seed": seed,
            "probability": probability,
            "technical_replicate_only": True,
            "normalization": "log1p(10000*count/training_universe_total), frozen P08 gene IDs",
        },
    )
