"""Run geometry-only partial GW across nested, same-section DLPFC panels."""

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


import argparse  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from collections.abc import Callable, Iterator  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, TypeAlias  # noqa: E402

ROOT = _FROZEN.output_root
RUN = _FROZEN.run_directory()
GRAPH_DIR = ROOT / "runs/quality/bioinformatics_phase1_001/sealed_graphs"
from project_runtime import prepare_runtime, sha256  # noqa: E402

prepare_runtime(ROOT)

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse.csgraph import (  # type: ignore[import-untyped]  # noqa: E402, E501; noqa: E402; noqa: E402
    connected_components,
    dijkstra,
)
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]  # noqa: E402

Array: TypeAlias = NDArray[np.float64]
Indices: TypeAlias = NDArray[np.int64]
Record: TypeAlias = dict[str, Any]


def read(path: Path) -> Any:
    """Read a JSON artifact identified by its own stage."""
    return json.loads(_frozen_input(path).read_text(encoding="utf-8"))


def write(path: Path, record: Any) -> None:
    """Write a finite stage record once."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def seal(paths: list[Path]) -> dict[str, str]:
    """Bind files to project-relative names and SHA-256 digests."""
    return {
        path.relative_to(ROOT).as_posix(): sha256(_frozen_input(path)) for path in sorted(paths)
    }


def verify(receipt: Path) -> None:
    """Reject drift before fitting or scoring."""
    for name, fingerprint in read(receipt).items():
        if sha256(_frozen_input(ROOT / name)) != fingerprint:
            raise ValueError(f"Frozen file changed: {name}")


def hash_order(ids: Indices, salt: str) -> Indices:
    """Order graph rows using only immutable row IDs and the declared salt."""
    return np.asarray(
        sorted(ids, key=lambda row: hashlib.sha256(f"{salt}|{row}".encode()).digest()),
        dtype=np.int64,
    )


def finite_metric(matrix: Array) -> Array:
    """Check metric arrays before reconciling floating-point shortest-path symmetry."""
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, rtol=1e-12, atol=1e-12):
        raise ValueError("Distances must be finite and symmetric on the selected component.")
    return np.minimum(matrix, matrix.T)


def view_rows(groups: Indices, count: int) -> tuple[Indices, Indices]:
    """Select four endpoints per view from each group of three shared and two private."""
    prefix = groups[: count // 4]
    return prefix[:, [0, 1, 2, 3]].ravel(), prefix[:, [0, 1, 2, 4]].ravel()


def prepare_section(section: str, entry: Record, cfg: Record) -> list[Record]:
    """Freeze metric arrays and keep graph-row identities in a separate scoring directory."""
    path = GRAPH_DIR / f"{section}.npz"
    if sha256(_frozen_input(path)) != entry["sha256"]:
        raise ValueError(f"Unexpected graph identity for section {section}.")
    with np.load(_frozen_input(path), allow_pickle=False) as data:
        xy = data["xy"]
        graph = csr_matrix(
            (data["weights"], data["indices"], data["indptr"]), shape=(len(xy), len(xy))
        )
    cut = float(np.median(xy[:, 0]))
    allowed = np.flatnonzero(xy[:, 0] <= cut)
    restricted = graph[allowed][:, allowed]
    _, labels = connected_components(restricted, directed=False)
    component = int(np.bincount(labels).argmax())
    pool = allowed[labels == component]
    max_size = max(entry["sizes"])
    need = max_size * 5 // 4
    if len(pool) < need:
        raise ValueError(f"Component on section {section} has {len(pool)} rather than {need} rows.")
    salt = f"{cfg['salt']}|{section}"
    chosen = hash_order(pool, f"{salt}|pool")[:need]
    groups = np.arange(need).reshape(-1, 5)
    local = np.searchsorted(allowed, chosen)
    full = finite_metric(dijkstra(graph, directed=False, indices=chosen)[:, chosen])
    crop = finite_metric(dijkstra(restricted, directed=False, indices=local)[:, local])
    direct = finite_metric(cdist(xy[chosen], xy[chosen]))
    tri = np.triu_indices(max_size, k=1)
    a, b = view_rows(groups, max_size)
    scale = float(np.median(np.concatenate([full[np.ix_(side, side)][tri] for side in (a, b)])))
    assert scale > 0
    records = []
    for n in entry["sizes"]:
        x, y = view_rows(groups, n)
        x, y = hash_order(x, f"{salt}|x"), hash_order(y, f"{salt}|y")
        original, limited = full[np.ix_(x, x)], crop[np.ix_(x, x)]
        tolerance = cfg["path_change_atol"] + cfg["path_change_rtol"] * np.abs(original)
        if np.any(limited + tolerance < original):
            raise ValueError("A restriction shortened a distance beyond tolerance.")
        changed = limited - original > tolerance
        case = f"{section}_{n}"
        np.savez_compressed(
            RUN / "case_inputs" / f"{case}.npz",
            source_p=original / scale,
            source_s=limited / scale,
            target_s=crop[np.ix_(y, y)] / scale,
            source_e=direct[np.ix_(x, x)] / scale,
            target_e=direct[np.ix_(y, y)] / scale,
        )
        shared = np.equal.outer(chosen[x], chosen[y])
        if shared.sum() != 3 * n // 4:
            raise ValueError("Constructed shared count differs from the fixed transport mass.")
        np.savez_compressed(
            RUN / "reference" / f"{case}.npz",
            source_rows=chosen[x],
            target_rows=chosen[y],
            source_incident=changed.any(axis=1),
        )
        records.append(
            {
                "case": case,
                "section": section,
                "donor": entry["donor"],
                "n": n,
                "parent_spots": len(xy),
                "crop_component": len(pool),
                "cutoff": cut,
                "scale": scale,
                "source_pairs_total": n * (n - 1) // 2,
                "source_pairs_lengthened": int(np.triu(changed, 1).sum()),
            }
        )
    return records


def prepare(cfg: Record) -> None:
    """Generate all pre-registered pairs without opening a biological reference."""
    # The adapter always resolves configurations to their explicit source file.
    # Preserve those exact bytes so downstream direct readers can verify the seal.
    target = RUN / "config.json"
    payload = _frozen_input(target).read_bytes()
    if json.loads(payload) != cfg:
        raise ValueError("Effective endpoint configuration changed before preparation.")
    if target.exists():
        if target.read_bytes() != payload:
            raise ValueError("Existing endpoint configuration bytes differ; refusing overwrite.")
    else:
        with target.open("xb") as stream:
            stream.write(payload)
    for name in ("case_inputs", "reference"):
        (RUN / name).mkdir(exist_ok=False)
    records = [
        case
        for section, entry in cfg["sections"].items()
        for case in prepare_section(section, entry, cfg)
    ]
    write(RUN / "geometry.json", records)
    protected = [RUN / "config.json", RUN / "protocol.md", RUN / "geometry.json", Path(__file__)]
    write(RUN / "input_seal.json", seal([*protected, *_frozen_glob(RUN / "case_inputs", "*.npz")]))
    write(RUN / "reference_seal.json", seal(list(_frozen_glob(RUN / "reference", "*.npz"))))


def costs(data: Any) -> dict[str, tuple[Array, Array]]:
    """Pair equal-budget cost matrices without consulting graph-row identities."""
    return {
        "P/S": (data["source_p"], data["target_s"]),
        "S/S": (data["source_s"], data["target_s"]),
        "E/E": (data["source_e"], data["target_e"]),
    }


@contextmanager
def checked_inner_budget(
    owner: Any, outer: int, inner: int, record: Callable[..., None]
) -> Iterator[None]:
    """Bind the experiment's declared budgets without changing archived solver files."""
    emd = owner.emd

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        positionals = list(args)
        received = positionals[3] if len(positionals) > 3 else kwargs.get("numItermax")
        if received != outer:
            raise ValueError(
                f"Expected POT to pass the frozen outer budget {outer}, got {received}."
            )
        if len(positionals) > 3:
            positionals[3] = inner
        else:
            kwargs["numItermax"] = inner
        answer = emd(*positionals, **kwargs)
        record(tuple(positionals), kwargs, answer)
        return answer

    owner.emd = wrapped
    try:
        yield
    finally:
        owner.emd = emd


def predict(cfg: Record) -> None:
    """Run the existing optimizer from three common starts per geometry and freeze outputs."""
    verify(RUN / "input_seal.json")
    solver = importlib.import_module("run_mosta_path_diagnostic")
    if solver.ot.__version__ != cfg["pot_version"]:
        raise RuntimeError("The declared POT version is required.")

    def bind_inner_budget(owner: Any, inner: int, record: Callable[..., None]) -> Any:
        return checked_inner_budget(owner, cfg["iterations"], inner, record)

    setattr(solver, "inner_emd_budget", bind_inner_budget)
    out = RUN / "predictions"
    out.mkdir(exist_ok=False)
    runner_source = ROOT / "code/scripts/run_mosta_path_diagnostic.py"
    budget_source = ROOT / "code/src/paper2_alignment/p07_gw_budget.py"
    write(
        RUN / "runtime.json",
        {
            "python": sys.version.split()[0],
            "pot": solver.ot.__version__,
            "numpy": np.__version__,
            "solver_sources": seal([runner_source, budget_source]),
        },
    )
    for row in read(RUN / "geometry.json"):
        case, n = row["case"], row["n"]
        initial = solver.common_starts(n, cfg["transport_mass"], cfg, int(row["section"]))
        with np.load(
            _frozen_input(RUN / "case_inputs" / f"{case}.npz"), allow_pickle=False
        ) as data:
            for arm, (left, right) in costs(data).items():
                dest = out / f"{case}_{arm.replace('/', '')}"
                dest.mkdir(exist_ok=False)
                try:
                    plans, metrics = solver.solve_branch(left, right, initial, cfg)
                except (RuntimeError, ValueError, FloatingPointError) as error:
                    write(
                        dest / "status.json",
                        {"status": "failed", "type": type(error).__name__, "error": str(error)},
                    )
                    print(case, arm, "failed", flush=True)
                    continue
                np.savez_compressed(dest / "plans.npz", plans=np.asarray(plans))
                write(dest / "status.json", {"status": "complete", "starts": metrics})
                print(case, arm, "complete", flush=True)
    files = list(_frozen_glob(out, "*/*"))
    write(RUN / "prediction_seal.json", seal([*files, RUN / "runtime.json"]))


def score_case(row: Record, cfg: Record, solver: Any) -> list[Record]:
    """Score transport mass on known same-spot identities, with an independent objective check."""
    case, mass = row["case"], cfg["transport_mass"]
    with np.load(_frozen_input(RUN / "reference" / f"{case}.npz"), allow_pickle=False) as refs:
        shared = np.equal.outer(refs["source_rows"], refs["target_rows"])
        exposed = refs["source_incident"]
    x_shared, y_shared = shared.any(axis=1), shared.any(axis=0)
    reference = shared / row["n"]
    outputs = []
    with np.load(_frozen_input(RUN / "case_inputs" / f"{case}.npz"), allow_pickle=False) as raw:
        for arm, (left, right) in costs(raw).items():
            dest = RUN / "predictions" / f"{case}_{arm.replace('/', '')}"
            saved = read(dest / "status.json")
            record = {**row, "arm": arm, "status": saved["status"]}
            if saved["status"] != "complete":
                outputs.append(record)
                continue
            reference_loss, _ = solver.loss_gradient(left, right, reference, mass)
            scores = saved["starts"]
            winner = min(range(len(scores)), key=lambda i: (scores[i]["loss"], i))
            with np.load(_frozen_input(dest / "plans.npz"), allow_pickle=False) as data:
                plans = data["plans"]
            plan = plans[winner]
            loss, _ = solver.loss_gradient(left, right, plan, mass)
            capacity = np.full(row["n"], 1 / row["n"])
            assert solver.feasible(plan, capacity, capacity, mass, cfg["feasibility_tolerance"])
            assert np.isclose(loss, scores[winner]["loss"], rtol=0, atol=1e-10)
            if arm != "P/S" and abs(reference_loss) > cfg["comparison_tolerance"]:
                raise ValueError("Identical within-view distances must give a zero reference loss.")
            record.update(
                selected_start=winner,
                loss=loss,
                reference_loss=reference_loss,
                reference_disproved=reference_loss - loss > cfg["comparison_tolerance"],
                identity_mass=float(plan[shared].sum() / mass),
                shared_source_mass=float(plan[x_shared, :].sum() / mass),
                shared_target_mass=float(plan[:, y_shared].sum() / mass),
                incident_shared_source_count=int((x_shared & exposed).sum()),
                first_order_gap=scores[winner]["first_order_gap"],
                start_identity_min=float(min(t[shared].sum() / mass for t in plans)),
                start_identity_max=float(max(t[shared].sum() / mass for t in plans)),
                seconds=sum(r["seconds"] for r in scores),
                starts=len(scores),
                warnings=sum(len(r["warnings"]) for r in scores),
            )
            outputs.append(record)
    return outputs


def score(cfg: Record) -> None:
    """Unseal same-spot scoring identities after predictions have been frozen."""
    for name in ("input_seal.json", "reference_seal.json", "prediction_seal.json"):
        verify(RUN / name)
    solver = importlib.import_module("run_mosta_path_diagnostic")
    rows = [
        result for row in read(RUN / "geometry.json") for result in score_case(row, cfg, solver)
    ]
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (RUN / "per_panel_results.csv").open("x", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=keys)
        table.writeheader()
        table.writerows(rows)
    complete = [r for r in rows if r["status"] == "complete"]
    write(
        RUN / "summary.json",
        {
            "panels": len(read(RUN / "geometry.json")),
            "completed_arm_count": len(complete),
            "status_by_arm": dict(Counter(f"{r['status']}_{r['arm']}" for r in rows)),
            "accepted_384_arms": sum(r["n"] == 384 for r in complete),
            "accepted_768_arms": sum(r["n"] == 768 for r in complete),
            "reference_excluded_count": sum(r["reference_disproved"] for r in complete),
        },
    )


def main() -> None:
    """Run one reproducible stage, each with its own sealed inputs and outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "predict", "score"))
    stage = parser.parse_args().stage
    {"prepare": prepare, "predict": predict, "score": score}[stage](read(RUN / "config.json"))


if __name__ == "__main__":
    main()
