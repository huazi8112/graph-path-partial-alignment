"""P07 predictor whitelist. This module has no raw-data or evaluation dependency."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]
IntArray: TypeAlias = NDArray[np.int64]


def immutable(values: NDArray) -> NDArray:
    """Own a read-only copy; this is an interface guard, not OS access isolation."""
    result = values.copy()
    result.flags.writeable = False
    return result


def backend_mass(a: FloatArray, b: FloatArray, nominal: float) -> float:
    """Represent nominal mass at a capacity-sum boundary, within sixteen float64 spacings.

    Public nominal mass and original feasibility tolerances remain unchanged.
    This is not mass estimation or projection of a returned plan.
    """
    limit = float(min(a.sum(), b.sum()))
    if not np.isfinite(nominal) or nominal <= 0 or not np.isfinite(limit) or limit <= 0:
        raise ValueError("Invalid mass or capacity sum.")
    if nominal <= limit:
        return nominal
    if nominal - limit > 16 * np.spacing(max(1.0, abs(nominal))):
        raise ValueError("Known total mass exceeds capacity beyond float64 roundoff.")
    return limit


@dataclass(frozen=True)
class PredictionView:
    """Anonymous rows: log features, common-spacing xy and per-node mass capacity."""

    features: FloatArray
    coordinates: FloatArray
    capacities: FloatArray
    node_index: IntArray

    def validate(self) -> None:
        """Reject identities, malformed shapes and nonfinite/nonpositive capacities."""
        n = len(self.node_index)
        if self.features.ndim != 2 or self.features.shape[0] != n:
            raise ValueError("Features must be anonymous nodes by selected genes.")
        if self.coordinates.shape != (n, 2) or self.capacities.shape != (n,):
            raise ValueError("Coordinate/capacity dimensions differ from anonymous rows.")
        if not np.array_equal(self.node_index, np.arange(n, dtype=np.int64)):
            raise ValueError("Only local sequential anonymous node indices are accepted.")
        if n < 2 or not all(
            np.isfinite(x).all() for x in (self.features, self.coordinates, self.capacities)
        ):
            raise ValueError("Nonfinite or empty prediction input.")
        if np.any(self.capacities <= 0) or np.any(self.features < 0):
            raise ValueError("Capacities must be positive; log expression nonnegative.")


@dataclass(frozen=True)
class PredictionPair:
    """Only observables, common gene order and known oracle total mass are exposed."""

    source: PredictionView
    target: PredictionView
    gene_ids: tuple[str, ...]
    mass: float
    common_spacing_pixels: float

    def validate(self) -> None:
        """Check the fixed-mass protocol without reading support/identity labels."""
        self.source.validate()
        self.target.validate()
        if len(set(self.gene_ids)) != len(self.gene_ids) or len(self.gene_ids) < 2:
            raise ValueError("Selected gene IDs must be unique and nonempty.")
        if any(v.features.shape[1] != len(self.gene_ids) for v in (self.source, self.target)):
            raise ValueError("The two feature matrices need the same gene order.")
        a, b = self.source.capacities, self.target.capacities
        backend_mass(a, b, self.mass)
        if not np.isfinite(self.common_spacing_pixels) or self.common_spacing_pixels <= 0:
            raise ValueError("Common spacing must be positive full-resolution pixels.")


_PUBLIC_FIELDS = {"xf", "xz", "xa", "xi", "yf", "yz", "yb", "yi", "genes", "m", "s"}


def save_prediction(pair: PredictionPair, path: Path) -> None:
    """Serialize only the predictor whitelist, with no original IDs or hidden masks."""
    pair.validate()
    with path.open("xb") as stream:
        np.savez_compressed(
            stream,
            xf=pair.source.features,
            xz=pair.source.coordinates,
            xa=pair.source.capacities,
            xi=pair.source.node_index,
            yf=pair.target.features,
            yz=pair.target.coordinates,
            yb=pair.target.capacities,
            yi=pair.target.node_index,
            genes=np.asarray(pair.gene_ids),
            m=np.asarray(pair.mass),
            s=np.asarray(pair.common_spacing_pixels),
        )


def load_prediction(path: Path) -> PredictionPair:
    """Reject extra fields instead of silently accepting oracle/identity payloads."""
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != _PUBLIC_FIELDS:
            raise ValueError("Prediction bundle contains missing or unapproved fields.")
        pair = PredictionPair(
            PredictionView(*(immutable(data[k]) for k in ("xf", "xz", "xa", "xi"))),
            PredictionView(*(immutable(data[k]) for k in ("yf", "yz", "yb", "yi"))),
            tuple(str(x) for x in data["genes"]),
            float(data["m"]),
            float(data["s"]),
        )
    pair.validate()
    return pair
