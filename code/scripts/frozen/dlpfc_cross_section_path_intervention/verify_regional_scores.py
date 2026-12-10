"""Independently replay the sealed DLPFC regional scores from the raw label keys."""

from __future__ import annotations

# Relocated source uses explicit package/resource/output roots.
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

import h5py  # type: ignore[import-untyped]  # noqa: E402
import numpy as np  # noqa: E402

RUN = _FROZEN.run_directory()
ROOT = _FROZEN.output_root


def replay() -> None:
    """Verify input and output seals and independently check the directional readouts."""
    seals = ("input_seal.json", "reference_seal.json", "prediction_seal.json")
    seals_checked = 0
    for name in seals:
        addresses = json.loads((_frozen_input(RUN / name)).read_text(encoding="utf-8"))
        for rel, digest in addresses.items():
            assert hashlib.sha256((_frozen_input(ROOT / rel)).read_bytes()).hexdigest() == digest
            seals_checked += 1
    with (_frozen_input(RUN / "regional_scores.csv")).open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    geometry = json.loads((_frozen_input(RUN / "geometry.json")).read_text(encoding="utf-8"))
    rows = {(r["donor"], r["arm"], int(r["start"]), r["direction"]): r for r in records}
    used = 0
    error = 0.0
    exact_zero_case = True
    for case in geometry:
        donor = case["case"]
        src, tgt = case["source"], case["target"]
        pair = ROOT / "data/raw/dlpfc" / f"pair_{src}_{tgt}"
        label_lists = {}
        exposes = {}
        with np.load(_frozen_input(RUN / "reference" / f"{donor}.npz"), allow_pickle=False) as ref:
            for side, key in (("source", src), ("target", tgt)):
                xy_path = (
                    ROOT / "runs/quality/bioinformatics_phase1_001/coordinate_inputs" / f"{key}.npz"
                )
                with np.load(_frozen_input(xy_path), allow_pickle=False) as table:
                    ids = table["h5_rows"][ref[f"{side}_rows"]]
                with h5py.File(_frozen_input(pair / f"{key}_preprocessed.h5"), "r") as h5:
                    val = h5["obs/layer_guess_reordered"]
                    categories = h5[val.attrs["categories"]].asstr()[:]
                    label_lists[side] = tuple(
                        categories[j] if j >= 0 else None for j in (val[:][ids])
                    )
                exposes[side] = ref[f"{side}_exposed"].tolist()
        for arm in ("P/P", "P/S", "S/P", "S/S", "E/E"):
            folder = RUN / "predictions" / f"{donor}_{arm.lower().replace('/', '')}"
            status = json.loads((_frozen_input(folder / "status.json")).read_text(encoding="utf-8"))
            assert status["status"] == "complete"
            chosen = min(range(len(status["starts"])), key=lambda i: status["starts"][i]["loss"])
            with np.load(_frozen_input(folder / "plans.npz"), allow_pickle=False) as archive:
                plans = archive["plans"]
            if donor == "Br5292" and arm != "E/E":
                with np.load(
                    _frozen_input(RUN / "predictions/Br5292_pp/plans.npz"), allow_pickle=False
                ) as base:
                    exact_zero_case &= np.array_equal(plans, base["plans"])
            for index, plan in enumerate(plans):
                for front, back, matrix in (
                    ("source", "target", plan),
                    ("target", "source", plan.T),
                ):
                    labels, others = label_lists[front], label_lists[back]
                    subset = {
                        i
                        for i, active in enumerate(exposes[front])
                        if active and labels[i] is not None
                    }
                    i, j = np.nonzero(matrix)
                    edges = [
                        (int(a), int(b), float(matrix[a, b])) for a, b in zip(i, j, strict=True)
                    ]
                    same_edges = [
                        (a, w)
                        for a, b, w in edges
                        if labels[a] is not None and labels[a] == others[b]
                    ]
                    same = math.fsum(w for a, w in same_edges if a in subset)
                    moved = math.fsum(w for a, b, w in edges if a in subset)
                    scored = math.fsum(
                        w for a, b, w in edges if a in subset and others[b] is not None
                    )
                    full = math.fsum(w for a, w in same_edges)
                    key = (donor, arm, index, f"{front}_to_{back}")
                    row = rows[key]
                    assert row["selected"] == str(index == chosen)
                    assert len(subset) == int(row["qualified_endpoint_count"])
                    for name, expected in (
                        ("same_mass", same),
                        ("moved_mass", moved),
                        ("scoreable_mass", scored),
                        ("full_same_mass", full),
                    ):
                        error = max(error, abs(float(row[name]) - expected))
                    if subset:
                        cap = len(subset) / len(labels)
                        for name, expected in (
                            ("same_per_fixed_capacity", same / cap),
                            ("coverage_per_fixed_capacity", moved / cap),
                        ):
                            error = max(error, abs(float(row[name]) - expected))
                    else:
                        assert row["same_per_fixed_capacity"] == ""
                    used += 1
    assert used == len(records) == 90
    assert exact_zero_case and error < 1e-12
    outcome = {
        "saved_rows_independently_replayed": used,
        "max_absolute_error": error,
        "hash_records_verified": seals_checked,
        "br5292_four_graph_arms_same_start_equal_entrywise": exact_zero_case,
        "clinical_annotation_level": "expression-assisted regional labels",
    }
    with (RUN / "independent_score_verification.json").open("x", encoding="utf-8") as stream:
        json.dump(outcome, stream, indent=2)
        stream.write("\n")
    print(json.dumps(outcome), flush=True)


if __name__ == "__main__":
    replay()
