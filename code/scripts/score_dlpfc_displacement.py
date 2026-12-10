"""Bound the change in endpoint error using two sealed conditional predictions."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, TypeAlias

PACKAGE = Path(__file__).resolve().parents[2]
ROOT = PACKAGE
sys.path.insert(0, str(ROOT / "code" / "scripts"))

from project_runtime import prepare_runtime, sha256  # noqa: E402

prepare_runtime(ROOT)

import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402

PAIR_RUN = ROOT / "runs/research/dlpfc_cross_section_path_intervention_001"
GRAPH_RUN = ROOT / "runs/quality/bioinformatics_phase1_001"
MIN_MASS = 1e-12
NATIVE_SIZE = 384
FloatArray: TypeAlias = npt.NDArray[np.float64]
BoolArray: TypeAlias = npt.NDArray[np.bool_]
Cell = str | int | float | None


def read_json(path: Path) -> Any:
    """Read one archived JSON record in UTF-8."""
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_file(path: Path, seal: dict[str, str], checked: dict[str, str]) -> None:
    """Verify a repository-relative input against its historical digest."""
    key = path.relative_to(ROOT).as_posix()
    digest = sha256(path)
    if digest != seal[key]:
        raise ValueError(f"Historical digest mismatch for {key}")
    checked[key] = digest


def predictions(plan: FloatArray, xy: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return marginal and conditional barycenter for each row.

    The plan has rows in query order and columns in receiving endpoint order.
    The receiving coordinates have shape (384, 2) in array pitches.
    Undefined barycenters are encoded as NaN.
    """
    if plan.shape != (NATIVE_SIZE, NATIVE_SIZE) or xy.shape != (NATIVE_SIZE, 2):
        raise ValueError("Unexpected archived coupling or native coordinate shape")
    marginal = plan.sum(axis=1)
    if not np.isfinite(plan).all() or plan.min() < -1e-8:
        raise ValueError("Invalid archived coupling")
    if abs(marginal.sum() - 0.75) > 1e-8:
        raise ValueError("Fixed mass mismatch")
    if max(marginal.max(), plan.sum(axis=0).max()) > 1 / NATIVE_SIZE + 1e-8:
        raise ValueError("Transport capacity exceeded")
    use = marginal > MIN_MASS
    barycenter = np.full(xy.shape, np.nan)
    barycenter[use] = (plan[use] @ xy) / marginal[use, None]
    for index in np.flatnonzero(use):
        direct = np.sum((plan[index] / marginal[index])[:, None] * xy, axis=0)
        np.testing.assert_allclose(barycenter[index], direct, atol=1e-10, rtol=0)
    return marginal, barycenter


def summarize(
    subset: BoolArray, first: FloatArray, second: FloatArray, displacement: FloatArray
) -> dict[str, Cell]:
    """Summarize one paired exposure subset without scoring abstentions as zero."""
    first_predicts = first > MIN_MASS
    second_predicts = second > MIN_MASS
    common = subset & first_predicts & second_predicts
    values = displacement[common]
    return {
        "eligible": int(subset.sum()),
        "pp_predicted": int((subset & first_predicts).sum()),
        "ss_predicted": int((subset & second_predicts).sum()),
        "common": int(common.sum()),
        "pp_only": int((subset & first_predicts & ~second_predicts).sum()),
        "ss_only": int((subset & second_predicts & ~first_predicts).sum()),
        "mean_pitch": float(values.mean()) if values.size else None,
        "median_pitch": float(np.median(values)) if values.size else None,
        "maximum_pitch": float(values.max()) if values.size else None,
    }


def write_rows(path: Path, rows: list[dict[str, Cell]]) -> None:
    """Write a CSV in a fresh destination."""
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """Read matched and historical selected starts, then save the bound."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, default=PACKAGE)
    parser.add_argument("--run-directory", type=Path, required=True)
    args = parser.parse_args()
    global ROOT, PAIR_RUN, GRAPH_RUN
    ROOT = args.resource_root.resolve()
    PAIR_RUN = ROOT / "runs/research/dlpfc_cross_section_path_intervention_001"
    GRAPH_RUN = ROOT / "runs/quality/bioinformatics_phase1_001"
    output = args.run_directory.resolve()
    if not (output / "run_metadata.json").is_file():
        raise ValueError("Initialize a fresh public readout directory first.")
    checked: dict[str, str] = {}
    predict_seal = read_json(PAIR_RUN / "prediction_seal.json")
    input_seal = read_json(PAIR_RUN / "input_seal.json")
    row_seal = read_json(PAIR_RUN / "reference_seal.json")
    graph_seal = {
        (GRAPH_RUN / item).relative_to(ROOT).as_posix(): digest
        for digest, item in (
            line.split(maxsplit=1)
            for line in (GRAPH_RUN / "SHA256_manifest.txt").read_text().splitlines()
            if line.strip()
        )
    }
    check_file(PAIR_RUN / "geometry.json", input_seal, checked)
    details: list[dict[str, Cell]] = []
    summaries: list[dict[str, Cell]] = []
    for record in read_json(PAIR_RUN / "geometry.json"):
        donor = record["case"]
        row_file = PAIR_RUN / "reference" / f"{donor}.npz"
        cost_file = PAIR_RUN / "case_inputs" / f"{donor}.npz"
        check_file(row_file, row_seal, checked)
        check_file(cost_file, input_seal, checked)
        coordinates = {}
        with np.load(row_file, allow_pickle=False) as manifest:
            with np.load(cost_file, allow_pickle=False) as costs:
                for side in ("source", "target"):
                    graph_file = GRAPH_RUN / "sealed_graphs" / f"{record[side]}.npz"
                    check_file(graph_file, graph_seal, checked)
                    with np.load(graph_file, allow_pickle=False) as graph:
                        xy = graph["xy"][manifest[f"{side}_rows"]]
                    expected = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=2)
                    archived = costs[f"{side}_e"] * record["common_scale"]
                    np.testing.assert_allclose(expected, archived, atol=1e-10, rtol=0)
                    coordinates[side] = (xy, manifest[f"{side}_exposed"])
        arms = {}
        for arm in ("pp", "ss"):
            folder = PAIR_RUN / "predictions" / f"{donor}_{arm}"
            check_file(folder / "status.json", predict_seal, checked)
            check_file(folder / "plans.npz", predict_seal, checked)
            report = read_json(folder / "status.json")
            if report["status"] != "complete" or len(report["starts"]) != 3:
                raise ValueError(f"Unexpected archived starts for {donor} {arm}")
            losses = [item["loss"] for item in report["starts"]]
            with np.load(folder / "plans.npz", allow_pickle=False) as archive:
                arms[arm] = archive["plans"], int(np.argmin(losses))
        first_plans, first_selected = arms["pp"]
        second_plans, second_selected = arms["ss"]
        comparisons = [(f"paired_{i}", i, i) for i in range(3)]
        comparisons.append(("selected", first_selected, second_selected))
        for setting, i, j in comparisons:
            first, second = first_plans[i], second_plans[j]
            for query, receiver, a, b in (
                ("source", "target", first, second),
                ("target", "source", first.T, second.T),
            ):
                xy, _ = coordinates[receiver]
                _, exposed = coordinates[query]
                ap, ac = predictions(a, xy)
                bp, bc = predictions(b, xy)
                delta = np.linalg.norm(bc - ac, axis=1)
                common = (ap > MIN_MASS) & (bp > MIN_MASS)
                np.testing.assert_array_equal(np.isfinite(delta), common)
                fields: dict[str, Cell] = {
                    "donor": donor,
                    "query_section": record[query],
                    "receiver_section": record[receiver],
                    "comparison": setting,
                    "pp_start": i,
                    "ss_start": j,
                }
                for row in range(NATIVE_SIZE):
                    details.append(
                        {
                            **fields,
                            "endpoint_index": row,
                            "exposed": int(exposed[row]),
                            "mass_pp": float(ap[row]),
                            "mass_ss": float(bp[row]),
                            "displacement_pitch": float(delta[row]) if common[row] else None,
                        }
                    )
                for label, mask in (("exposed", exposed), ("unexposed", ~exposed)):
                    summaries.append({**fields, "subset": label, **summarize(mask, ap, bp, delta)})
    write_rows(output / "endpoint_bounds.csv", details)
    write_rows(output / "summary.csv", summaries)
    with (output / "input_sha256.json").open("x", encoding="utf-8") as stream:
        json.dump(checked, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"endpoint_records": len(details), "summary_rows": len(summaries)}))

    from workflow_initialization import seal_directory

    seal_directory(output)


if __name__ == "__main__":
    main()
