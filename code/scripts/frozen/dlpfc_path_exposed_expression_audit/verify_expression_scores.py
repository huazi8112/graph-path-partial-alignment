"""Independently replay exported endpoint errors and verify denominator accounting."""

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

import numpy as np  # noqa: E402

RUN = _FROZEN.run_directory()
ROOT = _FROZEN.output_root


def main() -> None:
    """Cross-check selected and paired scores from the saved endpoint arrays."""
    binding = json.loads((_frozen_input(RUN / "input_hashes.json")).read_text(encoding="utf-8"))
    for name, expected in binding.items():
        assert hashlib.sha256((_frozen_input(ROOT / name)).read_bytes()).hexdigest() == expected
    forces = list(
        csv.DictReader((_frozen_input(RUN / "per_plan_scores.csv")).open(encoding="utf-8"))
    )
    contrasts = list(
        csv.DictReader((_frozen_input(RUN / "paired_scores.csv")).open(encoding="utf-8"))
    )
    chosen = [r for r in forces if r["selected"] == "True"]
    assert len(forces) == 180 and len(chosen) == 60 and len(contrasts) == 18
    errors = []
    residue = []
    matched_start_signs = {}
    shortfall = {"median": 0, "same_marginal_product": 0}
    with np.load(_frozen_input(RUN / "selected_endpoint_errors.npz"), allow_pickle=False) as saved:
        for r in chosen:
            key = f"{r['donor']}_{r['direction']}"
            branch = f"{key}_{r['arm'].replace('/', '').lower()}"
            exposure = saved[f"{key}_exposed"]
            covered = saved[f"{branch}_covered"]
            indices = np.flatnonzero(
                exposure if r["stratum"] == "exposed" else np.ones_like(exposure)
            )
            exp = saved[f"{branch}_transport_mae"]
            null = saved[f"{branch}_product_mae"]
            baseline = saved[f"{branch}_median_mae"]
            for estimate in (exp, null):
                values = np.abs(estimate[~covered] - baseline[~covered])
                residue.extend(values.tolist())
            assert len(indices) == int(r["n"])
            assert int(covered[indices].sum()) == int(r["covered"])
            if len(indices):
                for field, vector in (
                    ("transport_mae", exp),
                    ("same_marginal_product_mae", null),
                    ("source_median_mae", baseline),
                ):
                    reconstructed = math.fsum(float(vector[i]) for i in indices) / len(indices)
                    errors.append(abs(reconstructed - float(r[field])))
                if r["stratum"] == "exposed":
                    shortfall["median"] += float(r["delta_transport_vs_median"]) > 0
                    shortfall["same_marginal_product"] += float(r["delta_transport_vs_product"]) > 0
            else:
                assert not r["transport_mae"]
        for contrast in contrasts:
            key = f"{contrast['donor']}_{contrast['direction']}"
            exposure = saved[f"{key}_exposed"]
            eligible = {
                "exposed": exposure,
                "common_exposed": exposure
                & saved[f"{key}_pp_covered"]
                & saved[f"{key}_ss_covered"],
                "all": np.ones_like(exposure),
            }[contrast["stratum"]]
            n = int(eligible.sum())
            pp = saved[f"{key}_pp_transport_mae"]
            ss = saved[f"{key}_ss_transport_mae"]
            assert n == int(contrast["n"])
            if n:
                ref = (
                    math.fsum(
                        float(b) - float(a) for a, b in zip(pp[eligible], ss[eligible], strict=True)
                    )
                    / n
                )
                errors.append(abs(ref - float(contrast["delta_ss_minus_pp"])))
            else:
                assert contrast["delta_ss_minus_pp"] == ""
            if contrast["donor"] == "Br5292":
                assert np.array_equal(pp, ss)
        for key in (
            "Br8100_source_to_target",
            "Br8100_target_to_source",
            "Br5595_source_to_target",
            "Br5595_target_to_source",
        ):
            indexed = {
                (r["arm"], r["start"]): float(r["transport_mae"])
                for r in forces
                if f"{r['donor']}_{r['direction']}" == key and r["stratum"] == "exposed"
            }
            matched_start_signs[key] = [
                indexed["S/S", str(i)] - indexed["P/P", str(i)] for i in range(3)
            ]
    result = {
        "verified_source_bindings": len(binding),
        "selected_stratum_rows": len(chosen),
        "paired_contrasts": len(contrasts),
        "max_absolute_aggregate_difference": max(errors),
        "selected_exposed_transport_worse_than_baseline_counts": shortfall,
        "max_uncovered_fill_difference_from_source_median": max(residue),
        "no_exposure_control_exact_pp_ss_molecular_match": True,
        "same_start_ss_minus_pp_exposure_mae": matched_start_signs,
    }
    assert max(errors) < 1e-12 and max(residue) < 1e-12 and list(shortfall.values()) == [20, 20]
    with (RUN / "independent_verification.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
