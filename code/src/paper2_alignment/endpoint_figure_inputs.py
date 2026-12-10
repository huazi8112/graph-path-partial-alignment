"""Recompute all endpoint receiver display quantities from sealed selected plans."""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


def file_digest(path: Path) -> str:
    """Hash only the explicitly selected local input."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def receiver_values(
    plan: NDArray[np.float64], source_ids: NDArray[np.int64], target_ids: NDArray[np.int64]
) -> tuple[NDArray[np.bool_], NDArray[np.float64], float]:
    """Compute coverage and correct-identity share of each receiver's actual mass.

    Rows are source endpoints; columns are target receivers. Identifiers are
    within-section graph rows. Uncovered receivers have an undefined fraction (NaN)
    and remain explicitly marked by the returned coverage mask.
    """
    if plan.shape != (len(source_ids), len(target_ids)) or not np.isfinite(plan).all():
        raise ValueError("Plan shape does not match the endpoint identities.")
    if plan.min() < -1e-8 or plan.sum() <= 0:
        raise ValueError("Expected a nonnegative plan of positive transported mass.")
    received = plan.sum(axis=0)
    covered = received > 1e-12
    correct = (plan * (source_ids[:, None] == target_ids[None, :])).sum(axis=0)
    fraction = np.full_like(received, np.nan)
    fraction[covered] = correct[covered] / received[covered]
    return covered, fraction, float(correct.sum() / plan.sum())


def load_endpoint_inputs(
    resource_root: Path, public_sources: Path, provider_root: Path | None = None
) -> tuple[dict[str, NDArray[Any]], dict[str, NDArray[Any]], list[dict[str, str]], list[Path]]:
    """Read two native sections and all seven selected methods without a figure cache.

    Scientific results are relative to ``resource_root``. Public raw H5 paths in
    ``public_sources`` are relative to ``provider_root`` when supplied, otherwise
    to ``resource_root``. The H5 inputs are read only and checked against the
    declared hashes; they need not be copied into the scientific-result tree.
    """
    root = resource_root.resolve()
    provider = provider_root.resolve() if provider_root is not None else root
    run = root / "runs/research/endpoint_full_baselines_001"
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    for name in ("input_seal.json", "reference_seal.json", "prediction_seal.json"):
        for relative, expected in json.loads((run / name).read_text(encoding="utf-8")).items():
            path = (run / relative).resolve()
            if not path.is_relative_to(run) or file_digest(path) != expected:
                raise ValueError("Endpoint scientific input seal failed: " + relative)
    with (run / "comparison.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    sources = [
        run / name
        for name in (
            "config.json",
            "comparison.csv",
            "input_seal.json",
            "reference_seal.json",
            "prediction_seal.json",
        )
    ]
    manifest = json.loads(public_sources.read_text(encoding="utf-8"))
    maps: dict[str, NDArray[Any]] = {}
    context: dict[str, NDArray[Any]] = {}
    h5py = importlib.import_module("h5py")
    for section in config["sections"]:
        matches = [
            record
            for record in manifest["files"]
            if Path(record["path"]).name == section + "_preprocessed.h5"
        ]
        if len(matches) != 1:
            raise ValueError("Expected one declared raw HDF5 input per section.")
        record = matches[0]
        raw = (provider / record["path"]).resolve()
        if not raw.is_relative_to(provider):
            raise ValueError("Declared raw HDF5 path leaves the selected provider root.")
        if file_digest(raw) != record["sha256"]:
            raise ValueError("Raw cortical HDF5 identity changed.")
        with h5py.File(raw, "r") as data:
            retained = np.flatnonzero(
                (data["obs/in_tissue"][:] == 1) & ~np.asarray(data["obs/discard"][:], dtype=bool)
            )
            native = np.column_stack(
                (data["obs/array_col"][:] / 2, data["obs/array_row"][:] * (np.sqrt(3) / 2))
            )[retained]
            names = [name.decode() for name in data["obs/__categories/layer_guess_reordered"][:]]
            canonical = [f"Layer{i}" for i in range(1, 7)] + ["WM"]
            mapping = np.asarray([canonical.index(name) for name in names], dtype=np.int32)
            labels = np.asarray(data["obs/layer_guess_reordered"][:])[retained]
            if np.any(labels < 0):
                raise ValueError("A retained cortical layer annotation is missing.")
            context[section + "_layers"] = mapping[labels]
        context[section + "_native_xy"] = native
        context[section + "_candidate_cut"] = np.asarray(float(np.median(native[:, 0])))
        case = section + "_768"
        reference, inputs = run / f"reference/{case}.npz", run / f"inputs/{case}.npz"
        with np.load(reference, allow_pickle=False) as stored:
            source_ids, target_ids = stored["source_ids"], stored["target_ids"]
        with np.load(inputs, allow_pickle=False) as stored:
            target_xy = stored["target_xy"].copy()
            np.testing.assert_array_equal(native[source_ids], stored["source_xy"])
            np.testing.assert_array_equal(native[target_ids], target_xy)
        sources += [raw, reference, inputs]
        for method in config["methods"]:
            path = run / f"cases/{case}_{method}/plans.npz"
            with np.load(path, allow_pickle=False) as stored:
                plan = stored["selected"]
            if (
                abs(plan.sum() - 0.75) > 1e-8
                or max(plan.sum(0).max(), plan.sum(1).max()) > 1 / 768 + 1e-8
            ):
                raise ValueError("Selected endpoint plan violates the fixed mass or capacities.")
            covered, fraction, identity = receiver_values(plan, source_ids, target_ids)
            if int(covered.sum()) != 576:
                raise ValueError("Selected plan no longer has the declared receiver coverage.")
            (row,) = [row for row in rows if row["case"] == case and row["method"] == method]
            if abs(identity - float(row["identity_mass"])) > 1e-12:
                raise ValueError(
                    "Independent identity-mass calculation disagrees with comparison.csv."
                )
            prefix = case + "__" + method + "__"
            maps.update(
                {
                    prefix + "xy": target_xy.copy(),
                    prefix + "covered": covered,
                    prefix + "fraction": fraction,
                }
            )
            sources.append(path)
    if len(maps) != 42:
        raise ValueError("Expected all14receiver maps, three numerical arrays per map.")
    return maps, context, rows, sources
