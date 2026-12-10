"""Evaluate sealed geometry-only plans on previously unused target expression."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))

from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import csv  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, TypeAlias  # noqa: E402

import h5py  # type: ignore[import-untyped]  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

RUN = _FROZEN.run_directory()
ROOT = _FROZEN.output_root
PARENT = ROOT / "runs/research/dlpfc_cross_section_path_intervention_001"
PHASE = ROOT / "runs/quality/bioinformatics_phase1_001"
ARMS = ("P/P", "P/S", "S/P", "S/S", "E/E")
GENES = 128
COVER_TOL = 1e-12
FloatArray: TypeAlias = NDArray[np.float64]
BoolArray: TypeAlias = NDArray[np.bool_]


def read(path: Path) -> Any:
    """Read the specified local receipt."""
    return json.loads(_frozen_input(path).read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    """Hash the specified file in bounded blocks."""
    result = hashlib.sha256()
    with _frozen_input(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def verify_input(path: Path, expected: str) -> None:
    """Stop on an identity or byte mismatch."""
    if digest(path) != expected:
        raise ValueError(f"Input digest differs from the sealed original: {path.name}")


def raw_counts(
    section: str,
    pair: tuple[str, str],
    rows: NDArray[np.int64],
    expected: dict[str, str],
    bindings: dict[str, str],
) -> tuple[FloatArray, NDArray[np.str_]]:
    """Read raw counts for frozen candidate spot IDs and explicitly verify correspondence."""
    sample = ROOT / "data/raw/dlpfc" / f"pair_{pair[0]}_{pair[1]}" / f"{section}_preprocessed.h5"
    coords = PHASE / "coordinate_inputs" / f"{section}.npz"
    for path in (sample, coords):
        key = path.relative_to(ROOT).as_posix()
        verify_input(path, expected[key])
        bindings[key] = expected[key]
    with (
        np.load(_frozen_input(coords), allow_pickle=False) as coordinate,
        h5py.File(_frozen_input(sample), "r") as h5,
    ):
        idx = coordinate["h5_rows"][rows]
        expected_ids = coordinate["observation_ids"][rows]
        assert np.array_equal(h5["obs/_index"].asstr()[:][idx], expected_ids)
        gene = h5["var/gene_ids"].asstr()[:]
        if len(set(gene)) != len(gene):
            raise ValueError(f"Gene IDs are not unique in {section}.")
        x = h5["X"]
        pointer = x["indptr"][:]
        features = np.zeros((len(idx), len(gene)))
        for k, r in enumerate(idx):
            chunk = slice(pointer[r], pointer[r + 1])
            np.add.at(features[k], x["indices"][chunk], x["data"][chunk])
    assert np.isfinite(features).all() and features.min() >= 0
    return features, gene


def normalize(x: FloatArray) -> FloatArray:
    """Log-normalize each spot using the fixed vocabulary of jointly measured IDs."""
    total = x.sum(axis=1)
    if np.any(total <= 0):
        raise ValueError("A frozen candidate spot had zero jointly measured counts.")
    return np.asarray(np.log1p(10000.0 * x / total[:, None]), dtype=np.float64)


def features(
    source: FloatArray, target: FloatArray, vocabulary: NDArray[np.str_]
) -> tuple[FloatArray, FloatArray, FloatArray, list[str]]:
    """Rank genes by source-only variance with deterministic gene-ID tie-breaking."""
    var = source.var(axis=0)
    chosen = np.lexsort((vocabulary, -var))[:GENES]
    assert len(chosen) == GENES and np.all(var[chosen] > 0)
    return source[:, chosen], target[:, chosen], np.sqrt(var[chosen]), vocabulary[chosen].tolist()


def errors(
    plan: FloatArray,
    source: FloatArray,
    truth: FloatArray,
    sigma: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray, BoolArray]:
    """Score actual and decorrelated predictions with identical coverage and abstention fill."""
    target_mass = plan.sum(axis=0)
    source_mass = plan.sum(axis=1)
    transport_total = plan.sum()
    assert np.isfinite(plan).all() and plan.min() >= -1e-8
    assert abs(transport_total - 0.75) <= 1e-8
    assert max(target_mass.max(), source_mass.max()) <= 1.0 / len(source) + 1e-8
    covered = target_mass > COVER_TOL
    median = np.median(source, axis=0)
    predicted = np.broadcast_to(median, truth.shape).copy()
    predicted[covered] = (plan.T @ source)[covered] / target_mass[covered, None]
    products = np.broadcast_to(median, truth.shape).copy()
    products[covered] = (source_mass @ source) / transport_total
    mae = np.abs(predicted - truth) / sigma
    null_mae = np.abs(products - truth) / sigma
    simple_mae = np.abs(median - truth) / sigma

    # Read one covered target directly as a weighted sum on the original edges.
    if np.any(covered):
        first = int(np.flatnonzero(covered)[0])
        for gene in (0, len(sigma) - 1):
            edge_prediction = math.fsum(
                float(plan[i, first]) * float(source[i, gene]) for i in range(len(source))
            ) / math.fsum(map(float, plan[:, first]))
            assert abs(edge_prediction - predicted[first, gene]) < 1e-12
    return mae.mean(axis=1), null_mae.mean(axis=1), simple_mae.mean(axis=1), covered


def summarize(
    error: FloatArray, null: FloatArray, median: FloatArray, covered: BoolArray, take: BoolArray
) -> dict[str, float | int | None]:
    """Summarize a fixed target set and the separately identified coverage."""
    n = int(take.sum())
    return {
        "n": n,
        "covered": int((take & covered).sum()),
        "coverage": float(covered[take].mean()) if n else None,
        "transport_mae": float(error[take].mean()) if n else None,
        "same_marginal_product_mae": float(null[take].mean()) if n else None,
        "source_median_mae": float(median[take].mean()) if n else None,
        "delta_transport_vs_product": float((error[take] - null[take]).mean()) if n else None,
        "delta_transport_vs_median": float((error[take] - median[take]).mean()) if n else None,
    }


def json_save(path: Path, obj: object) -> None:
    """Save a single immutable JSON artifact."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main() -> None:
    """Read the sealed plans and generate directed, feature-blinded scores."""
    bindings = {}
    for name in ("input_seal.json", "reference_seal.json", "prediction_seal.json"):
        receipt = PARENT / name
        bindings[receipt.relative_to(ROOT).as_posix()] = digest(receipt)
        for path, expected in read(receipt).items():
            verify_input(ROOT / path, expected)
            bindings[path] = expected
    phase = read(PHASE / "input_freeze.json")
    original = {**phase["original_assets_and_history_sha256"], **phase["prepared_input_sha256"]}
    all_rows = []
    pair_rows = []
    endpoint_dump = {}
    family = {}
    for item in read(PARENT / "geometry.json"):
        key, s, t = item["case"], item["source"], item["target"]
        with np.load(
            _frozen_input(PARENT / "reference" / f"{key}.npz"), allow_pickle=False
        ) as row_refs:
            s_raw, s_ids = raw_counts(s, (s, t), row_refs["source_rows"], original, bindings)
            t_raw, t_ids = raw_counts(t, (s, t), row_refs["target_rows"], original, bindings)
            paired_genes, idx_s, idx_t = np.intersect1d(s_ids, t_ids, return_indices=True)
            around_s, around_t = row_refs["source_exposed"], row_refs["target_exposed"]
        s_exp, t_exp = normalize(s_raw[:, idx_s]), normalize(t_raw[:, idx_t])
        directional = (
            ("source_to_target", s_exp, t_exp, around_t),
            ("target_to_source", t_exp, s_exp, around_s),
        )
        for direction, source, truth, exposed in directional:
            source_eval, truth_eval, scale, chosen_genes = features(source, truth, paired_genes)
            family[f"{key}_{direction}"] = chosen_genes
            winner = {}
            rest = np.ones(len(truth), dtype=bool)
            for arm in ARMS:
                slug = arm.replace("/", "").lower()
                candidate = PARENT / "predictions" / f"{key}_{slug}"
                report = read(candidate / "status.json")
                assert report["status"] == "complete"
                selected = min(
                    range(len(report["starts"])), key=lambda index: report["starts"][index]["loss"]
                )
                with np.load(_frozen_input(candidate / "plans.npz"), allow_pickle=False) as saved:
                    plans = saved["plans"]
                for index, plan in enumerate(plans):
                    flow = plan if direction == "source_to_target" else plan.T
                    result = errors(flow, source_eval, truth_eval, scale)
                    if index == selected:
                        winner[arm] = result
                        for value_name, values in zip(
                            ("transport_mae", "product_mae", "median_mae", "covered"),
                            result,
                            strict=True,
                        ):
                            endpoint_dump[f"{key}_{direction}_{slug}_{value_name}"] = values
                    for stratum, take in (("exposed", exposed), ("all", rest)):
                        all_rows.append(
                            {
                                "donor": key,
                                "direction": direction,
                                "arm": arm,
                                "start": index,
                                "selected": index == selected,
                                "stratum": stratum,
                                **summarize(*result, take),
                            }
                        )
            paired = winner["P/P"][-1] & winner["S/S"][-1]
            endpoint_dump[f"{key}_{direction}_exposed"] = exposed
            for stratum, take in (
                ("exposed", exposed),
                ("common_exposed", exposed & paired),
                ("all", rest),
            ):
                pp = summarize(*winner["P/P"], take)
                ss = summarize(*winner["S/S"], take)
                relative = (
                    float((winner["S/S"][0][take] - winner["P/P"][0][take]).mean())
                    if take.any()
                    else None
                )
                pair_rows.append(
                    {
                        "donor": key,
                        "direction": direction,
                        "stratum": stratum,
                        "n": pp["n"],
                        "pp_covered": pp["covered"],
                        "ss_covered": ss["covered"],
                        "pp_transport_mae": pp["transport_mae"],
                        "ss_transport_mae": ss["transport_mae"],
                        "delta_ss_minus_pp": relative,
                        "median_mae": pp["source_median_mae"],
                        "pp_vs_product": pp["delta_transport_vs_product"],
                        "ss_vs_product": ss["delta_transport_vs_product"],
                    }
                )
    for name, entries in (("per_plan_scores.csv", all_rows), ("paired_scores.csv", pair_rows)):
        with (RUN / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(entries[0]))
            writer.writeheader()
            writer.writerows(entries)
    np.savez_compressed(RUN / "selected_endpoint_errors.npz", **endpoint_dump)
    json_save(RUN / "feature_manifest.json", family)
    json_save(RUN / "input_hashes.json", bindings)
    print(
        f"Evaluated {len(all_rows)} directional plan/stratum rows and {len(pair_rows)} contrasts."
    )


if __name__ == "__main__":
    main()
