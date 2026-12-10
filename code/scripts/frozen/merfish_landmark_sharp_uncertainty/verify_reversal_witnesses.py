"""Independently verify attainable source rows and target contrast witnesses."""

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
import zipfile  # noqa: E402
from decimal import Decimal, localcontext  # noqa: E402
from fractions import Fraction as F  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, TypeAlias  # noqa: E402

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

RUN = _FROZEN.run_directory()
ROOT = _FROZEN.output_root
Point = tuple[F, F]
Float: TypeAlias = NDArray[np.float64]


def _read(path: Path) -> Any:
    return json.loads(_frozen_input(path).read_text("utf-8"))


def _fraction(points: Float) -> list[Point]:
    return [(F(float(x)), F(float(y))) for x, y in points]


def _squared(a: Point, b: Point) -> F:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def _decimal(x: F) -> Decimal:
    return Decimal(x.numerator) / Decimal(x.denominator)


def _value(a: Point, b: Point, point: Point) -> Decimal:
    return _decimal(_squared(a, point)).sqrt() - _decimal(_squared(b, point)).sqrt()


def _edge_points(a: Point, b: Point, c: Point, radius: int) -> set[Point]:
    points: set[Point] = set()
    for side in (0, 1):
        along = 1 - side
        for fixed in (c[side] - radius, c[side] + radius):
            low, high = c[along] - radius, c[along] + radius
            # Include both projections even on smooth edges. They are feasible extras.
            choices = {low, high, a[along], b[along]}
            x, y = abs(a[side] - fixed), abs(b[side] - fixed)
            if x != y:
                choices.add(a[along] + x * (a[along] - b[along]) / (y - x))
            for t in choices:
                if low <= t <= high:
                    points.add((fixed, t) if side == 0 else (t, fixed))
    return points


def _barycenters(path: Path, field: str, target: Float) -> list[Point]:
    with np.load(_frozen_input(path), allow_pickle=False) as data:
        plan = data[field]
    masses = plan.sum(axis=1)
    return _fraction(np.asarray([(plan[i] / masses[i]) @ target for i in range(len(plan))]))


def main() -> None:
    bindings = _read(RUN / "input_binding.json")
    for name, expected in bindings.items():
        assert hashlib.sha256((_frozen_input(ROOT / name)).read_bytes()).hexdigest() == expected
    with zipfile.ZipFile(_frozen_input(RUN / "source_snapshot.zip")) as archive:
        for name in archive.namelist():
            assert archive.read(name) == (_frozen_input(ROOT / name)).read_bytes()
    cfg = _read(RUN / "effective_config.json")
    old = _read(ROOT / cfg["source"] / "effective_config.json")
    base = ROOT / old["run"]
    ref = _read(base / "evaluation_bindings.json")
    with (_frozen_input(ROOT / ref["path"])).open(encoding="utf-8", newline="") as handle:
        ordered = sorted(
            (row for row in csv.DictReader(handle) if row["model"] == "identity"),
            key=lambda row: int(row["annotation_index"]),
        )
    xref, yref = (
        [(F(float(r[f"{s}_x"])), F(float(r[f"{s}_y"]))) for r in ordered]
        for s in ("source", "target")
    )
    with np.load(_frozen_input(base / "inputs/common_inputs.npz"), allow_pickle=False) as data:
        raw, target = data["source_coordinates"], data["target_coordinates"]
    sites = _fraction(raw)
    initial = _barycenters(base / f"initializations/{old['track']}.npz", old["prior"], target)
    cases = _read(RUN / "per_case_results.json")
    saved = _read(ROOT / cfg["source"] / "per_radius_results.json")
    expected_cases = {
        (row["method"], row["radius"])
        for row in saved
        if row["radius"] == cfg["sanity_radius"] or F(row["mean_euclidean_paired_lower"]) <= 0
    }
    assert {(row["method"], row["radius"]) for row in cases} == expected_cases
    predictions = {}
    witnesses = 0
    rounded_same = 0
    with localcontext() as ctx:
        ctx.prec = 80
        tolerance = Decimal("1e-68")
        for case in cases:
            method, radius = case["method"], case["radius"]
            if method not in predictions:
                predictions[method] = _barycenters(
                    base / f"cases/{old['track']}_{method}/plans.npz", "selected", target
                )
            observed_values = []
            for x, y, witness in zip(xref, yref, case["witnesses"], strict=True):
                dx, dy = map(F, witness["source_delta"])
                assert max(abs(dx), abs(dy)) <= radius
                source = x[0] + dx, x[1] + dy
                index = min(range(len(sites)), key=lambda i: (_squared(source, sites[i]), i))
                assert index == witness["atom"]
                delta = raw - np.asarray([float(v) for v in source])
                rounded_same += int(int(np.argmin(np.hypot(delta[:, 0], delta[:, 1]))) == index)
                a, b = predictions[method][index], initial[index]
                tx, ty = map(F, witness["target_point"])
                assert max(abs(tx - y[0]), abs(ty - y[1])) <= radius
                value = _value(a, b, (tx, ty))
                exhaustive = min(_value(a, b, p) for p in _edge_points(a, b, y, radius))
                assert value <= exhaustive + Decimal(2) / (1 << cfg["sqrt_bits"])
                assert value <= _decimal(F(witness["upper"])) + tolerance
                observed_values.append(value)
                witnesses += 1
            assert sum(F(v["lower"]) for v in case["witnesses"]) / len(yref) == F(case["lower"])
            assert sum(F(v["upper"]) for v in case["witnesses"]) / len(yref) == F(case["upper"])
            observed = sum(observed_values) / len(yref)
            assert observed <= _decimal(F(case["upper"])) + tolerance
            assert case["outcome"] == (
                "preserved"
                if F(case["lower"]) > 0
                else "reversed" if observed < 0 else "unresolved"
            )
    result = {
        "status": "PASS",
        "cases": len(cases),
        "source_target_witnesses": witnesses,
        "same_atom_after_float_roundtrip": rounded_same,
    }
    with (RUN / "independent_readback.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
