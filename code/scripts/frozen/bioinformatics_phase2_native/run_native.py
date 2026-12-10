"""Extend the successful native PASTE2 feasibility run to all frozen technical windows."""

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


import json  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

RUN = _FROZEN.run_directory()
TECHNICAL = RUN.parent / "bioinformatics_phase2_technical_001"

import fit_cases as driver  # noqa: E402
import numpy as np  # noqa: E402
from prepare_cases import sha256, write_json  # noqa: E402
from score_cases import load, scores  # noqa: E402


def verified() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read the 32 main panels only after confirming immutable prediction and input files."""
    for key in ("input_seal", "native_seal", "core_seal"):
        for file, stored in load(f"{key}.json").items():
            if (
                not file.startswith("reference/")
                and sha256(_frozen_input(TECHNICAL / file)) != stored
            ):
                raise ValueError(f"Frozen input hash changed: {file}")
    screens = {k: load(f"native_predictions/{k}.json") for k in ("151673_x50", "section_1_x50")}
    if any(not r.get("successes") for r in screens.values()):
        raise ValueError("Both native eligibility panels must have actual returned plans.")
    return [row for row in load("inputs.json") if row["kind"] == "ablation"], screens


def main() -> None:
    """Fit the 30 untested panels, then independently score all 32 saved plans."""
    definitions, verified_panels = verified()
    write_json(
        RUN / "execution_seal.json",
        {
            "selection": "all 32 fixed Phase 2A ablation panels",
            "eligibility_panels_reused": sorted(verified_panels),
            "native_source": sha256(_frozen_input(TECHNICAL / "fit_cases.py")),
            "panel_input_seal": sha256(_frozen_input(TECHNICAL / "input_seal.json")),
            "fit_wrapper_sha256": sha256(_frozen_input(Path(__file__))),
            "prior_native_seal": sha256(_frozen_input(TECHNICAL / "native_seal.json")),
        },
    )
    output = RUN / "native_predictions"
    output.mkdir()
    # The frozen helper uses RUN only as an output path, with all inputs passed explicitly.
    driver.RUN = RUN
    for panel in definitions:
        case = panel["case"]
        if case in verified_panels:
            continue
        if panel["status"] != "finite":
            record = {"status": panel["status"]}
        else:
            with np.load(
                _frozen_input(TECHNICAL / "case_inputs" / f"{case}.npz"), allow_pickle=False
            ) as incoming:
                record = driver.fit_native({name: incoming[name] for name in incoming.files}, case)
        write_json(output / f"{case}.json", record)
        print(case, record.get("status"), flush=True)
    write_json(
        RUN / "prediction_seal.json",
        {
            p.relative_to(RUN).as_posix(): sha256(_frozen_input(p))
            for p in sorted(_frozen_glob(output))
        },
    )
    candidates = driver.hard_plans(6, 6, driver.K)
    indexed = np.asarray(candidates)
    rows = []
    references = load("input_seal.json")
    for panel in definitions:
        case = panel["case"]
        result_dir = TECHNICAL / "native_predictions" if case in verified_panels else output
        path = result_dir / f"{case}.npz"
        by_case = verified_panels.get(case) or json.loads(
            _frozen_input(path.with_suffix(".json")).read_text(encoding="utf-8")
        )
        m = {
            "case": case,
            "status": by_case.get("status"),
            "native_successful_starts": by_case.get("successes", 0),
            "residual": by_case.get("residual"),
            "fw_gap": by_case.get("fw_gap"),
            "eligibility_reuse": case in verified_panels,
        }
        if path.is_file():
            reference = f"reference/{case}.json"
            if sha256(_frozen_input(TECHNICAL / reference)) != references[reference]:
                raise ValueError("Reference identity hash changed.")
            with np.load(_frozen_input(path), allow_pickle=False) as r:
                plan = r["plan"]
                mass = 4 / 6
                if (
                    abs(float(plan.sum()) - mass) > 1e-8
                    or plan.min() < -1e-8
                    or plan.sum(0).max() > 1 / 6 + 1e-8
                    or plan.sum(1).max() > 1 / 6 + 1e-8
                ):
                    raise ValueError("Invalid native saved plan.")
            picks = driver.decode(plan, indexed)
            support, pair = scores(candidates, picks, load(reference)["reference"])
            m.update(support_f1=support, pair_f1=pair, decode_ties=len(picks))
        rows.append(m)
    write_json(RUN / "native_all_windows_scores.json", rows)


if __name__ == "__main__":
    main()
