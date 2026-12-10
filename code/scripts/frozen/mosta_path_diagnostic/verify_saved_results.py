"""Verify saved MOSTA plans with a direct residual sum and manual label votes."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))

from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
import argparse  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = _FROZEN.output_root
from sklearn.metrics import (  # type: ignore[import-untyped]  # noqa: E402, E501; noqa: E402; noqa: E402
    adjusted_mutual_info_score,
)

from paper2_alignment.p07_gw_budget import stable_gw_score  # noqa: E402


def linear_oracle_diagnostics(fit: dict) -> list[float]:
    """Extract and validate the logged terminal Frank–Wolfe and inner diagnostics."""
    gaps = []
    for axis in fit.values():
        for branch in axis["branches"].values():
            for start in branch["starts"]:
                assert all(r["warning"] is None for r in start["inner"])
                assert all(abs(r["real_mass"] - 0.75) < 1e-8 for r in start["inner"])
                gaps.append(start["first_order_gap"])
    return gaps


def verification_paths(mosta_run: Path, output: Path | None) -> tuple[Path, Path]:
    """Resolve selected run/output paths inside this execution tree without creating files."""
    selected = (ROOT / mosta_run).resolve()
    destination = selected if output is None else (ROOT / output).resolve()
    if not selected.is_relative_to(ROOT / "runs/research"):
        raise ValueError("The selected MOSTA run must stay below runs/research.")
    if not destination.is_relative_to(ROOT / "runs"):
        raise ValueError("The verification output must stay below runs.")
    return selected, destination


def main() -> None:
    """Verify all starts and process every saved projection without refitting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mosta-run", type=Path, default=Path("runs/research/mosta_path_diagnostic_001")
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    here, output = verification_paths(args.mosta_run, args.output)
    if not output.is_dir():
        raise FileNotFoundError("Initialize the selected verification output first.")
    fit = json.loads((_frozen_input(here / "fit_diagnostics.json")).read_text(encoding="utf-8"))
    scoring = json.loads(
        (_frozen_input(here / "annotation_metrics.json")).read_text(encoding="utf-8")
    )
    branches = ("ambient", "restricted", "euclidean")
    verified = {
        "identical_path_tables_count": 0,
        "identical_graph_branch_starts": 0,
        "feasible_plans_and_direct_residual_scores": 0,
        "annotation_projection_scores": 0,
        "maximum_first_order_gap": max(linear_oracle_diagnostics(fit)),
    }
    for axis, result in fit.items():
        with (
            np.load(_frozen_input(here / f"{axis}_predictions.npz"), allow_pickle=False) as pred,
            np.load(
                _frozen_input(here / f"{axis}_annotation_projection.npz"), allow_pickle=False
            ) as proj,
        ):
            plans = {}
            for side in ("source", "target"):
                assert np.array_equal(
                    pred[f"ambient_{side}_distance"], pred[f"restricted_{side}_distance"]
                )
                verified["identical_path_tables_count"] += 1
            for i in range(3):
                assert np.array_equal(pred["ambient_plans"][i], pred["restricted_plans"][i])
                verified["identical_graph_branch_starts"] += 1
            for branch in branches:
                a, b = (pred[f"{branch}_{side}_distance"] for side in ("source", "target"))
                row = result["branches"][branch]
                for plan, item in zip(pred[f"{branch}_plans"], row["starts"], strict=True):
                    assert np.min(plan) >= -1e-8
                    assert abs(plan.sum() - 0.75) < 1e-8
                    assert all(np.max(plan.sum(axis=k)) <= 1 / 192 + 1e-8 for k in (0, 1))
                    assert np.isclose(
                        stable_gw_score(a, b, plan, 0.75), item["loss"], rtol=1e-9, atol=1e-10
                    )
                    verified["feasible_plans_and_direct_residual_scores"] += 1
                plans[branch] = pred[f"{branch}_plans"][row["selected_start"]]
            for direction in ("forward", "backward"):
                source, target = proj["source_reference"], proj["target_reference"]
                donor, truth = (source, target) if direction == "forward" else (target, source)
                for branch, plan in plans.items():
                    coupling = plan if direction == "forward" else plan.T
                    key = f"{direction}_{branch}"
                    matches = []
                    for i, weights in enumerate(coupling.T):
                        totals = sorted(
                            ((label, weights[donor == label].sum()) for label in set(donor)),
                            key=lambda x: (-x[1], x[0]),
                        )
                        label, winning_mass = totals[0]
                        mass = weights.sum()
                        include = mass * 192 >= 0.5 and winning_mass >= 0.5 * mass
                        assert bool(proj[f"{key}_accepted"][i]) == include
                        if include:
                            assert proj[f"{key}_predicted_labels"][i] == label
                        matches.append(include)
                    mask = np.array(matches)
                    common = proj[f"{direction}_common_mask"]
                    inferred = proj[f"{key}_predicted_labels"]
                    for subset, relevant in (("covered", mask), ("common", common)):
                        values = scoring[axis][direction][branch][subset]
                        assert int(relevant.sum()) == values["count"]
                        assert np.isclose(
                            adjusted_mutual_info_score(truth[relevant], inferred[relevant]),
                            values["ami"],
                        )
                        assert np.isclose(
                            np.mean(truth[relevant] == inferred[relevant]),
                            values["label_agreement"],
                        )
                        verified["annotation_projection_scores"] += 1
    with (output / "independent_verification.json").open("x", encoding="utf-8") as stream:
        json.dump(verified, stream, indent=2)
        stream.write("\n")
    print(verified)


if __name__ == "__main__":
    main()
