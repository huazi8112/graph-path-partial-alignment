"""Verify archived Xenium cross-objective gaps with exactly feasible competitors."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))
from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402
from frozen_runtime import optional_input as _frozen_optional  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import sys  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, TypeAlias  # noqa: E402

ROOT = _FROZEN.output_root
from project_runtime import prepare_runtime, sha256  # noqa: E402

prepare_runtime(ROOT)
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

Array: TypeAlias = NDArray[np.float64]
Indices: TypeAlias = NDArray[np.intp]
Hard: TypeAlias = tuple[Indices, Indices]
Table: TypeAlias = NDArray[np.object_]
Record: TypeAlias = dict[str, Any]
FIT = ROOT / "runs/research/xenium_serial_external_validation_001"
PATHS = ROOT / "runs/research/xenium_serial_path_exposure_001"
AUDIT = ROOT / "runs/research/xenium_transport_path_exposure_001"
N, K = 192, 144
MASS, CAP = Fraction(K, N), Fraction(1, N)
EPS = Fraction(1, 10**10)
TRI = np.triu_indices(N, 1)
HARD_TRI = np.triu_indices(K, 1)
ARMS = ("ambient", "nominal", "inset")


def load_json(path: Path) -> Record:
    """Read a UTF-8 JSON object."""
    value = json.loads(_frozen_input(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path.name}")
    return dict(value)


def hard_projection(plan: Array, tolerance: Fraction) -> tuple[Hard, Fraction, Fraction]:
    """Recover exactly K distinct edges and measure residuals using exact binary entries."""
    if plan.shape != (N, N) or not np.isfinite(plan).all() or np.any(plan < 0):
        raise ValueError("Archived return must be a finite nonnegative source-by-target array.")
    rows, cols = np.nonzero(plan > float(CAP / 2))
    if len(rows) != K or len(np.unique(rows)) != K or len(np.unique(cols)) != K:
        raise ValueError("The numerical return is not close to a 144-edge matching.")
    selected = [Fraction(float(value)) for value in plan[rows, cols]]
    total = sum((Fraction(float(value)) for value in plan[np.nonzero(plan)]), Fraction())
    outside = total - sum(selected)
    difference = (outside + sum((abs(value - CAP) for value in selected), Fraction())) / MASS
    if not 0 <= difference <= tolerance:
        raise ValueError("The hard-plan residual exceeds the frozen feasibility tolerance.")
    return (rows, cols), difference, total / MASS


def integer_table(matrix: Array) -> tuple[Table, int, Fraction]:
    """Represent the nonnegative binary64 distances over a common power-of-two denominator."""
    if (
        matrix.shape != (N, N)
        or not np.isfinite(matrix).all()
        or np.any(matrix < 0)
        or np.any(matrix.diagonal())
        or not np.array_equal(matrix, matrix.T)
    ):
        raise ValueError("The normalized distance table must be finite and symmetric.")
    ratios = [float(value).as_integer_ratio() for value in matrix.flat]
    denominator = max(d for _, d in ratios)
    integers = np.array([a * (denominator // d) for a, d in ratios], dtype=object)
    return integers.reshape(matrix.shape), denominator, Fraction(float(matrix.max()))


def score_hard(hard: Hard, source: Table, target: Table, denominator: int) -> Fraction:
    """Score two equal-weight hard-plan edges with exact squared distance residuals."""
    rows, cols = hard
    l, r = HARD_TRI
    residual = source[rows[l], rows[r]] - target[cols[l], cols[r]]
    twice_upper_sum = 2 * int(np.sum(residual * residual))
    return Fraction(twice_upper_sum, K**2 * denominator**2)


def sign(value: Fraction, bound: Fraction) -> int:
    """Certify the sign outside the fixed margin after allowing for score uncertainty."""
    return int(value > EPS + bound) - int(value < -EPS - bound)


def matrices(panel: str) -> list[tuple[Table, Table, int, Fraction]]:
    """Reproduce the frozen normalization, then pair distance tables by path domain."""
    result: list[list[tuple[Table, int, Fraction]]] = []
    for sample in ("Rep1", "Rep2"):
        if panel == "common":
            path = PATHS / f"{sample}_distances.npz"
            keys = ("ambient_um", "restricted_um", "inward_um")
        else:
            path = FIT / f"{sample.lower()}_{panel}_paths.npz"
            keys = ("ambient_um", "nominal_um", "inset_um")
        with np.load(_frozen_input(path), allow_pickle=False) as saved:
            scale = float(np.median(saved[keys[0]][TRI]))
            result.append([integer_table(saved[key] / scale) for key in keys])
    pairs = []
    for (dx, ax, peak_x), (dy, ay, peak_y) in zip(*result, strict=True):
        d = max(ax, ay)
        pairs.append((dx * (d // ax), dy * (d // ay), d, max(peak_x, peak_y) ** 2))
    return pairs


def verify_panel(panel: str, tolerance: Fraction) -> tuple[list[Record], list[Fraction]]:
    """Compute signs and witness bounds for every matched start and restriction."""
    table = matrices(panel)
    path = FIT / ("sealed_plans.npz" if panel == "common" else "roi_sealed_plans.npz")
    prefix = "" if panel == "common" else f"r{panel[-1]}_"
    with np.load(_frozen_input(path), allow_pickle=False) as saved:
        projections = {
            arm: [hard_projection(t, tolerance) for t in saved[prefix + arm]] for arm in ARMS
        }
    if any(len(projections[arm]) != 3 for arm in ARMS):
        raise ValueError(f"Frozen start count changed in {panel}.")
    rows = []
    for start, (ambient, ap, norm_ap) in enumerate(projections["ambient"]):
        for index, arm in enumerate(ARMS[1:], start=1):
            restricted, rp, norm_rp = projections[arm][start]
            record: Record = {"panel": panel, "start": start, "restricted_domain": arm}
            for label, specification in (("ambient", table[0]), ("restriction", table[index])):
                dx, dy, scale, loss_cap = specification
                ambient_cost = score_hard(ambient, dx, dy, scale)
                restricted_cost = score_hard(restricted, dx, dy, scale)
                gap = restricted_cost - ambient_cost
                err_a = loss_cap * ap * (norm_ap + 1)
                err_r = loss_cap * rp * (norm_rp + 1)
                record[f"gap_under_{label}_exact"] = str(gap)
                record[f"ambient_bound_under_{label}_exact"] = str(err_a)
                record[f"restricted_bound_under_{label}_exact"] = str(err_r)
                record[f"return_gap_under_{label}_sign"] = sign(gap, err_a + err_r)
                if label == "ambient":
                    record["hard_competitor_beats_ambient_return"] = -gap > EPS + err_a
                else:
                    record["hard_competitor_beats_restricted_return"] = gap > EPS + err_r
            record["strict_order_flip_certified"] = (
                record["return_gap_under_ambient_sign"]
                * record["return_gap_under_restriction_sign"]
                == -1
            )
            rows.append(record)
    return rows, [res for starts in projections.values() for _, res, _ in starts]


def main() -> None:
    """Verify historical bindings, compute the complete exact table, and save a receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    output = parser.parse_args().output
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    for filename in ("exact_contrasts.csv", "verification.json"):
        if (_frozen_optional(output / filename)).exists():
            raise ValueError("Exact-audit outputs already exist.")
    upstream_manifest = AUDIT / "SHA256SUMS.txt"
    upstream_hashes = {}
    for line in _frozen_input(upstream_manifest).read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        upstream_hashes[name] = digest
    for name in ("verification.json", "contrasts.csv"):
        if sha256(_frozen_input(AUDIT / name)) != upstream_hashes[name]:
            raise ValueError(f"Upstream exposure audit changed: {name}")
    bindings = load_json(AUDIT / "verification.json")["frozen_sources_sha256"]
    if not bindings or any(
        sha256(_frozen_input(ROOT / name)) != digest for name, digest in bindings.items()
    ):
        raise ValueError("Frozen path and plan bindings have changed.")
    config = load_json(FIT / "fit_diagnostics.json")["config"]
    roi_config = load_json(FIT / "roi_fit_diagnostics.json")["config"]
    if config["transport_mass"] != float(MASS) or config != roi_config:
        raise ValueError(
            "The archived experiments do not share the frozen fixed mass and settings."
        )
    with (_frozen_input(AUDIT / "contrasts.csv")).open(encoding="utf-8", newline="") as stream:
        expected = list(csv.DictReader(stream))
    rows, residuals = [], []
    for panel in ("common", "roi_0", "roi_1", "roi_2", "roi_3"):
        panel_rows, panel_res = verify_panel(panel, Fraction(config["feasibility_tolerance"]))
        rows.extend(panel_rows)
        residuals.extend(panel_res)
    for current, prior in zip(rows, expected, strict=True):
        if any(str(current[key]) != prior[key] for key in ("panel", "start", "restricted_domain")):
            raise ValueError("Exact and numerical contrast keys differ.")
        if current["strict_order_flip_certified"] != (prior["strict_order_flip"] == "True"):
            raise ValueError("Exact ordering does not reproduce the numerical disposition.")
    summary_keys = (
        "strict_order_flip_certified",
        "hard_competitor_beats_ambient_return",
        "hard_competitor_beats_restricted_return",
    )
    verification = {
        "contrasts": len(rows),
        "distinct_historical_returns_by_panel_arm_start": len(residuals),
        "max_unit_plan_l1_residual_exact": str(max(residuals)),
        "max_unit_plan_l1_residual": float(max(residuals)),
        "max_loss_residual_bound": max(
            float(Fraction(value))
            for row in rows
            for key, value in row.items()
            if "_bound_under_" in key
        ),
        "strict_numerical_margin_exact": str(EPS),
        "counts": {key: sum(row[key] for row in rows) for key in summary_keys},
        "upstream_manifest_sha256": sha256(_frozen_input(upstream_manifest)),
        "frozen_sources_sha256": bindings,
        "software": {"python": sys.version.split()[0], "numpy": np.__version__},
        "solves": 0,
    }
    with (output / "exact_contrasts.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "verification.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(verification, stream, indent=2, allow_nan=False)
        stream.write("\n")
    logging.info("Verified %s contrasts on the finite saved objectives.", len(rows))


if __name__ == "__main__":
    main()
