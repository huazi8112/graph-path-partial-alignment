"""Isolate a declared path-domain intervention on three real DLPFC slice pairs."""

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
import importlib  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

ROOT = _FROZEN.output_root
RUN = _FROZEN.run_directory()
PRIOR = ROOT / "runs/research/dlpfc_endpoint_scale_002"
PHASE = ROOT / "runs/quality/bioinformatics_phase1_001"
PAIRS = [
    ("Br8100", "151673", "151674"),
    ("Br5595", "151669", "151670"),
    ("Br5292", "151509", "151510"),
]
ARMS = ("P/P", "P/S", "S/P", "S/S", "E/E")
SIZE = 384
import numpy as np  # noqa: E402
from run_endpoint_scale import read, seal, verify, write  # noqa: E402


def snapshot_paths(stage: Path, sample: str) -> tuple[Path, Path]:
    """Return the fixed left-view distance and identity archives."""
    case = f"{sample}_{SIZE}.npz"
    return stage / "case_inputs" / case, stage / "reference" / case


def prepare() -> None:
    """Seal common candidate costs and separate reference row indices."""
    endpoint: Any = importlib.import_module("run_endpoint_scale")
    verify(PRIOR / "input_seal.json")
    verify(PRIOR / "reference_seal.json")
    cfg = read(PRIOR / "config.json")
    for name in ("case_inputs", "reference"):
        (RUN / name).mkdir()
    write(
        RUN / "config.json",
        {
            **cfg,
            "pairs": PAIRS,
            "endpoint_count": SIZE,
            "arms": ARMS,
            "variant": "source_view_both",
        },
    )
    graph_hashes = dict(
        (key, value)
        for value, key in (
            line.split("  ", 1)
            for line in (_frozen_input(PHASE / "SHA256_manifest.txt")).read_text().splitlines()
        )
    )
    third = RUN / "br5292_panel"
    for path in (third / "case_inputs", third / "reference"):
        path.mkdir(parents=True)
    endpoint.RUN = third
    donor_files = {
        item["section"]: item for item in read(PRIOR / "geometry.json") if item["n"] == SIZE
    }
    for sample in PAIRS[-1][1:]:
        key = f"sealed_graphs/{sample}.npz"
        entry = {"sizes": [SIZE], "sha256": graph_hashes[key], "donor": "Br5292"}
        (meta,) = endpoint.prepare_section(sample, entry, cfg)
        donor_files[sample] = meta
    rows = []
    files = []
    references = []
    for donor, source, target in PAIRS:
        native = {}
        scoring = {}
        for side, sample in (("source", source), ("target", target)):
            meta = donor_files[sample]
            stage = third if donor == "Br5292" else PRIOR
            matrices, reference = snapshot_paths(stage, sample)
            with np.load(_frozen_input(matrices), allow_pickle=False) as costs:
                for key in ("p", "s", "e"):
                    native[f"{side}_{key}"] = costs[f"source_{key}"] * meta["scale"]
            with np.load(_frozen_input(reference), allow_pickle=False) as idx:
                scoring[f"{side}_rows"] = idx["source_rows"]
                expected = idx["source_incident"]
            orig = native[f"{side}_p"]
            restricted = native[f"{side}_s"]
            atol, rtol = cfg["path_change_atol"], cfg["path_change_rtol"]
            assert np.all(restricted >= orig - atol - rtol * np.abs(orig))
            exposure = (restricted - orig > atol + rtol * np.abs(orig)).any(axis=1)
            assert np.array_equal(exposure, expected)
            scoring[f"{side}_exposed"] = exposure
        tri = np.triu_indices(SIZE, k=1)
        factor = float(
            np.median(np.concatenate([native[key][tri] for key in ("source_p", "target_p")]))
        )
        costs_path = RUN / "case_inputs" / f"{donor}.npz"
        ref_path = RUN / "reference" / f"{donor}.npz"
        np.savez_compressed(costs_path, **{key: val / factor for key, val in native.items()})
        np.savez_compressed(ref_path, **scoring)
        files.append(costs_path)
        references.append(ref_path)
        rows.append(
            {
                "case": donor,
                "source": source,
                "target": target,
                "common_scale": factor,
                "source_changed_pairs": int(
                    np.count_nonzero(
                        (
                            (native["source_s"] - native["source_p"])
                            > atol + rtol * np.abs(native["source_p"])
                        )[tri]
                    )
                ),
                "target_changed_pairs": int(
                    np.count_nonzero(
                        (
                            (native["target_s"] - native["target_p"])
                            > atol + rtol * np.abs(native["target_p"])
                        )[tri]
                    )
                ),
                "source_exposed": int(scoring["source_exposed"].sum()),
                "target_exposed": int(scoring["target_exposed"].sum()),
            }
        )
    write(RUN / "geometry.json", rows)
    inputs = [
        RUN / "config.json",
        RUN / "protocol.md",
        RUN / "geometry.json",
        Path(__file__),
        PRIOR / "run_endpoint_scale.py",
        ROOT / "code/scripts/run_mosta_path_diagnostic.py",
        ROOT / "code/src/paper2_alignment/p07_gw_budget.py",
    ]
    write(RUN / "input_seal.json", seal([*inputs, *files]))
    write(RUN / "reference_seal.json", seal(references))


def predict() -> None:
    """Fit five frozen methods without opening reference identities or labels."""
    verify(RUN / "input_seal.json")
    endpoint: Any = importlib.import_module("run_endpoint_scale")
    solver = importlib.import_module("run_mosta_path_diagnostic")
    cfg = read(RUN / "config.json")
    if solver.ot.__version__ != cfg["pot_version"]:
        raise ValueError("The previously frozen POT version is required.")
    write(
        RUN / "runtime.json",
        {"python": sys.version.split()[0], "pot": solver.ot.__version__, "numpy": np.__version__},
    )
    setattr(
        solver,
        "inner_emd_budget",
        lambda owner, inner, record: endpoint.checked_inner_budget(
            owner, cfg["iterations"], inner, record
        ),
    )
    out = RUN / "predictions"
    out.mkdir()
    for row in read(RUN / "geometry.json"):
        donor = row["case"]
        initial = solver.common_starts(SIZE, cfg["transport_mass"], cfg, int(row["source"]))
        with np.load(
            _frozen_input(RUN / "case_inputs" / f"{donor}.npz"), allow_pickle=False
        ) as matrices:
            for arm in ARMS:
                left, right = arm.lower().split("/")
                destination = out / f"{donor}_{left}{right}"
                destination.mkdir()
                try:
                    plans, metrics = solver.solve_branch(
                        matrices[f"source_{left}"], matrices[f"target_{right}"], initial, cfg
                    )
                except (RuntimeError, ValueError, FloatingPointError) as error:
                    write(destination / "status.json", {"status": "failed", "error": repr(error)})
                    print(donor, arm, "failed", flush=True)
                    continue
                np.savez_compressed(destination / "plans.npz", plans=np.asarray(plans))
                write(destination / "status.json", {"status": "complete", "starts": metrics})
                print(donor, arm, "complete", flush=True)
    write(RUN / "prediction_seal.json", seal([RUN / "runtime.json", *_frozen_glob(out, "*/*")]))


def layer_names(
    sample: str, pair: tuple[str, str], positions: np.ndarray, raw_seal: dict[str, str]
) -> list[str | None]:
    """Map saved graph positions to published expression-assisted layer labels."""
    h5py: Any = importlib.import_module("h5py")
    h5 = ROOT / "data" / "raw" / "dlpfc" / f"pair_{pair[0]}_{pair[1]}" / f"{sample}_preprocessed.h5"
    if seal([h5])[h5.relative_to(ROOT).as_posix()] != raw_seal[h5.relative_to(ROOT).as_posix()]:
        raise ValueError("Raw sample changed.")
    coords_path = PHASE / "coordinate_inputs" / f"{sample}.npz"
    with (
        np.load(_frozen_input(coords_path), allow_pickle=False) as point_table,
        h5py.File(_frozen_input(h5), "r") as file,
    ):
        h5_rows = point_table["h5_rows"][positions]
        ids = point_table["observation_ids"][positions]
        obs = file["obs"]
        observed = obs["_index"].asstr()[:][h5_rows]
        if not np.array_equal(observed, ids):
            raise ValueError(f"Observation identity mismatch for {sample}.")
        label = obs["layer_guess_reordered"]
        classes = file[label.attrs["categories"]].asstr()[:]
        return [str(classes[index]) if index >= 0 else None for index in label[:][h5_rows]]


def scoring(
    coupling: np.ndarray, labels: list[str | None], other: list[str | None], exposed: np.ndarray
) -> dict[str, float | int | None]:
    """Validate label-resolved transport relative to the fixed eligible capacity."""
    known = np.asarray([label is not None for label in labels])
    known_other = np.asarray([label is not None for label in other])
    mask = known[:, None] & known_other[None, :]
    label_mat = np.equal.outer(labels, other) & mask
    eligible = exposed & known
    denom = int(eligible.sum()) / len(labels)
    matched = float((coupling[eligible] * label_mat[eligible]).sum())
    moved = float(coupling[eligible].sum())
    scoreable = float((coupling[eligible] * mask[eligible]).sum())
    full_same = float((coupling * label_mat).sum())
    # Independently sum over named regions, including one-sided classes.
    by_name = sum(
        float(coupling[np.ix_(np.equal(labels, name), np.equal(other, name))].sum())
        for name in set(labels) - {None}
    )
    assert np.isclose(by_name, full_same, rtol=0.0, atol=1e-12)
    return {
        "exposed_endpoint_count": int(exposed.sum()),
        "qualified_endpoint_count": int(eligible.sum()),
        "exposed_capacity": denom,
        "same_mass": matched,
        "moved_mass": moved,
        "scoreable_mass": scoreable,
        "same_per_fixed_capacity": matched / denom if denom else None,
        "coverage_per_fixed_capacity": moved / denom if denom else None,
        "scoreable_per_fixed_capacity": scoreable / denom if denom else None,
        "conditional_same": matched / scoreable if scoreable > 1e-12 else None,
        "full_same_mass": full_same,
    }


def score() -> None:
    """Read scores only after seal verification and report all starts and directions."""
    verify(RUN / "input_seal.json")
    verify(RUN / "reference_seal.json")
    verify(RUN / "prediction_seal.json")
    audit = read(PHASE / "input_freeze.json")
    raw_seal = audit["original_assets_and_history_sha256"]
    for key, expected in audit["prepared_input_sha256"].items():
        if "/coordinate_inputs/" in key and key.endswith(".npz"):
            assert seal([ROOT / key])[key] == expected
    geometry = read(RUN / "geometry.json")
    rows: list[dict[str, object]] = []
    failures = []
    for case in geometry:
        donor, s, t = case["case"], case["source"], case["target"]
        with np.load(_frozen_input(RUN / "reference" / f"{donor}.npz"), allow_pickle=False) as ref:
            src = layer_names(s, (s, t), ref["source_rows"], raw_seal)
            tgt = layer_names(t, (s, t), ref["target_rows"], raw_seal)
            source_exposed, target_exposed = ref["source_exposed"], ref["target_exposed"]
        for arm in ARMS:
            dest = RUN / "predictions" / f"{donor}_{arm.lower().replace('/', '')}"
            report = read(dest / "status.json")
            if report["status"] != "complete":
                failures.append({"donor": donor, "arm": arm, **report})
                continue
            winner = min(
                range(len(report["starts"])), key=lambda idx: report["starts"][idx]["loss"]
            )
            with np.load(_frozen_input(dest / "plans.npz"), allow_pickle=False) as data:
                plans = data["plans"]
            for index, (plan, metric) in enumerate(zip(plans, report["starts"], strict=True)):
                assert np.isfinite(plan).all() and plan.min() >= -1e-8
                assert np.abs(plan.sum() - 0.75) <= 1e-8
                assert max(plan.sum(axis=1).max(), plan.sum(axis=0).max()) <= 1.0 / SIZE + 1e-8
                definitions = (
                    ("source_to_target", plan, src, tgt, source_exposed),
                    ("target_to_source", plan.T, tgt, src, target_exposed),
                )
                for direction, coupling, labels, other, exposed in definitions:
                    rows.append(
                        {
                            "donor": donor,
                            "arm": arm,
                            "start": index,
                            "selected": index == winner,
                            "direction": direction,
                            "objective": metric["loss"],
                            "full_transport_mass": float(plan.sum()),
                            **scoring(coupling, labels, other, exposed),
                        }
                    )
    if not rows:
        raise RuntimeError("No feasible plans were available.")
    with (RUN / "regional_scores.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write(RUN / "failed_cases.json", failures)


def main() -> None:
    """Run only the named stage."""
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "predict", "score"))
    action = parser.parse_args().stage
    {"prepare": prepare, "predict": predict, "score": score}[action]()


if __name__ == "__main__":
    main()
