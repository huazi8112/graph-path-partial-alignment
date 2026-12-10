"""Replay the fixed P11 positive-mass methods on a held-out DLPFC donor."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root, sha256
from public_input_provenance import checked_path, provider_files

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from paper2_alignment.dlpfc_inputs import (  # noqa: E402
    align_columns,
    common_genes,
    read_labels,
    read_metadata,
    select_rows,
    selected_counts,
    split_features,
)
from paper2_alignment.natural_pair_inputs import array_coordinates  # noqa: E402
from run_p11_real_alignment import _run_cases  # noqa: E402

LOG = logging.getLogger(__name__)
H5_PYTHON = Path(sys.executable)
CONFIG = ROOT / "code/configs/br5595_regional_validation_v1.json"


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(value, output, indent=2, allow_nan=False)
        output.write("\n")


def _check(root: Path, hashes: dict[str, str]) -> None:
    for name, digest in hashes.items():
        path = (root / name).resolve()
        path.relative_to(root)
        if sha256(path) != digest:
            raise ValueError(f"Hash mismatch: {name}")


def _prepare(run: Path, cfg: dict[str, Any], resources: Path) -> None:
    raw = checked_path(resources, cfg["raw"])
    provider_files(
        ROOT, resources, "dlpfc", [cfg["raw"] + "/" + name for name in cfg["source_files"]]
    )
    _check(raw, cfg["source_files"])
    sx, sy = cfg["samples"]
    first = read_metadata(raw / f"{sx}_preprocessed.h5", sx)
    second = read_metadata(raw / f"{sy}_preprocessed.h5", sy)
    left, right = (select_rows(metadata, cfg) for metadata in (first, second))
    shared = common_genes(first.gene_ids, second.gene_ids)
    assert len(shared) == cfg["genes"]["expected_common_count"]
    counts = [
        align_columns(selected_counts(meta, rows), meta.gene_ids, shared)
        for meta, rows in ((first, left), (second, right))
    ]
    f = split_features(counts[0], counts[1], shared, cfg)
    assert len(f["training"]) == cfg["genes"]["expected_training_count"]
    assert len(f["heldout"]) == cfg["genes"]["expected_heldout_count"]
    n = cfg["selection"]["nodes_per_section"]
    fields = {
        "xf": f["xf"],
        "yf": f["yf"],
        "xz": array_coordinates(first.array_coordinates[left]),
        "yz": array_coordinates(second.array_coordinates[right]),
        "a": np.full(n, 1 / n),
        "b": np.full(n, 1 / n),
        "m": np.asarray(cfg["expected_mass"]),
        "genes": np.asarray(f["input_genes"]),
    }
    public = run / "inputs/public"
    private = run / "inputs/private"
    public.mkdir(parents=True, exist_ok=False)
    private.mkdir(exist_ok=False)
    with (public / "prediction.npz").open("xb") as stream:
        np.savez_compressed(stream, **fields)
    _write(
        private / "row_binding.json",
        {
            sx: {"rows": left.tolist(), "ids": [first.spot_ids[i] for i in left]},
            sy: {"rows": right.tolist(), "ids": [second.spot_ids[i] for i in right]},
        },
    )
    _write(
        run / "input_seal.json",
        {
            key: sha256(run / key)
            for key in ("inputs/public/prediction.npz", "inputs/private/row_binding.json")
        },
    )
    _write(
        run / "input_environment.json",
        {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "h5py": importlib.metadata.version("h5py"),
        },
    )


def _region_scores(
    plan: NDArray[np.float64],
    source: NDArray[np.integer[Any]],
    target: NDArray[np.integer[Any]],
    size: int,
    mass: float,
) -> dict[str, Any]:
    """Score known class agreement and retain a final unknown class in the table."""
    indices = source[:, None] * (size + 1) + target[None, :]
    table = np.bincount(indices.ravel(), weights=plan.ravel(), minlength=(size + 1) ** 2).reshape(
        (size + 1, size + 1)
    )
    cap_x = np.bincount(source, minlength=size + 1) / len(source)
    cap_y = np.bincount(target, minlength=size + 1) / len(target)
    rows, cols = table.sum(axis=1), table.sum(axis=0)
    correct = np.diag(table)[:size]
    diagonal = float(correct.sum())
    valid = float(table[:size, :size].sum())
    ceiling = float(np.minimum(rows[:size], cols[:size]).sum())
    macro = None
    if np.all(cap_x[:size] > 0) and np.all(cap_y[:size] > 0):
        macro = float(np.mean((correct / cap_x[:size] + correct / cap_y[:size]) / 2))
    complete = size not in source and size not in target
    return {
        "same_region_fraction": diagonal / mass,
        "balanced_regional_recovery": macro,
        "same_region_mass": diagonal,
        "evaluable_mass": valid,
        "unknown_label_mass": 0.0 if complete else float(plan.sum()) - valid,
        "same_marginal_independent_fraction": float(rows[:size] @ cols[:size]) / mass**2,
        "marginal_mismatch_mass": mass - ceiling if complete else None,
        "pairing_gap_mass": ceiling - diagonal if complete else None,
        "class_table": table.tolist(),
        "source_capacities": cap_x.tolist(),
        "target_capacities": cap_y.tolist(),
        "source_transported": rows.tolist(),
        "target_transported": cols.tolist(),
    }


def _evaluate(run: Path, cfg: dict[str, Any], resources: Path) -> None:
    _check(run, _read(run / "input_seal.json"))
    _check(run, _read(run / "prediction_seal.json"))
    raw = checked_path(resources, cfg["raw"])
    _check(raw, cfg["source_files"])
    mapping = _read(run / "inputs/private/row_binding.json")
    refs = []
    for sample in cfg["samples"]:
        path = raw / f"{sample}_preprocessed.h5"
        rows = np.asarray(mapping[sample]["rows"])
        meta = read_metadata(path, sample)
        assert [meta.spot_ids[i] for i in rows] == mapping[sample]["ids"]
        assert np.array_equal(rows, select_rows(meta, cfg))
        refs.append(read_labels(path, rows))
    classes = cfg["classes"]
    category = {name: i for i, name in enumerate(classes)}
    if any(label not in (*classes, "") for labels in refs for label in labels):
        raise ValueError("Unregistered region label.")
    source, target = (np.asarray([category.get(v, len(classes)) for v in seq]) for seq in refs)
    _write(run / "inputs/private/labels.json", dict(zip(cfg["samples"], refs, strict=True)))
    methods = {}
    for case in _read(run / "case_index.json"):
        output = run / case["path"]
        status = _read(output / "status.json")["status"]
        if status != "PASS":
            methods[case["method"]] = {"status": status}
            continue
        plan = np.load(output / "plan.npy", allow_pickle=False)
        score = _region_scores(plan, source, target, len(classes), cfg["expected_mass"])
        methods[case["method"]] = {"status": status, **score}
    candidate = methods[cfg["candidate"]]
    metric = cfg["primary"]
    controls = {
        k: v[metric] for k, v in methods.items() if k != cfg["candidate"] and v["status"] == "PASS"
    }
    best = max(controls, key=controls.__getitem__) if controls else None
    lead = candidate[metric] - controls[best] if candidate["status"] == "PASS" and best else None
    _write(
        run / "regional_results.json",
        {
            "methods": methods,
            "primary": metric,
            "best_control": best,
            "candidate_gain": lead,
            "complete_comparison": all(v["status"] == "PASS" for v in methods.values()),
        },
    )


def run(directory: Path, stage: str, resource_root: Path | None = None) -> None:
    """Execute in an allocated versioned run, keeping raw-label access in the scorer."""
    directory = directory.resolve()
    directory.relative_to(ROOT / "runs/research")
    if not (directory / "run_metadata.json").is_file():
        raise ValueError("Expected an allocated run.")
    resources = ROOT if resource_root is None else resource_root.resolve()
    cfg = _read(CONFIG)
    _check(ROOT, {cfg["baseline_config"]: cfg["baseline_config_sha256"]})
    frozen = directory / "frozen_config.json"
    if not frozen.exists():
        _write(frozen, cfg)
    elif _read(frozen) != cfg:
        raise ValueError("Scientific configuration differs from the prepared run.")
    source_seal = directory / "pre_execution_seal.json"
    if not source_seal.exists():
        _write(source_seal, {"frozen_config.json": sha256(frozen)})
        _write(
            directory / "source_seal.json",
            {
                path.relative_to(ROOT).as_posix(): sha256(path)
                for path in (
                    CONFIG,
                    Path(__file__),
                    ROOT / "code/scripts/run_p11_real_alignment.py",
                )
            },
        )
    _check(directory, _read(source_seal))
    _check(ROOT, _read(directory / "source_seal.json"))
    if stage == "prepare":
        _prepare(directory, cfg, resources)
        return
    if stage == "score":
        _evaluate(directory, cfg, resources)
        return
    logging.basicConfig(
        filename=directory / "run.log", filemode="x", encoding="utf-8", level=logging.INFO
    )
    if not H5_PYTHON.is_file():
        raise FileNotFoundError("The registered local HDF5 reader is unavailable.")
    base = [str(H5_PYTHON), "-B", str(Path(__file__).resolve()), "--run-directory", str(directory)]
    base += ["--resource-root", str(resources)]
    if not (directory / "input_seal.json").exists():
        subprocess.run([*base, "--stage", "prepare"], cwd=ROOT, check=True)
    if (directory / "prediction_seal.json").exists():
        raise FileExistsError("Predictions are already sealed; use a new run.")
    _check(directory, _read(directory / "input_seal.json"))
    config = _read(ROOT / cfg["baseline_config"])
    track = "supplied_075"
    dataset = cfg["dataset"]
    public = (directory / "inputs/public/prediction.npz").relative_to(ROOT).as_posix()
    assert config["supplied_mass"] == cfg["expected_mass"]
    config.update(datasets={dataset: public}, tracks=[track])
    _write(directory / "effective_config.json", config)
    _write(
        directory / "environment.json",
        {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": importlib.metadata.version("scipy"),
            "pot": importlib.metadata.version("POT"),
            "threads": 2,
        },
    )
    cases = [
        {
            "dataset": dataset,
            "track": track,
            "method": method,
            "input": public,
            "path": f"{dataset}/{track}/{method}",
        }
        for method in config["methods"]
    ]
    _write(directory / "case_index.json", cases)
    _run_cases(directory, cases, config)
    _check(directory, _read(directory / "input_seal.json"))
    paths = ["case_index.json", "effective_config.json", "input_seal.json"]
    for case in cases:
        status = case["path"] + "/status.json"
        paths.append(status)
        if _read(directory / status)["status"] == "PASS":
            paths.extend(case["path"] + "/" + name for name in ("plan.npy", "metrics.json"))
    _write(directory / "prediction_seal.json", {p: sha256(directory / p) for p in paths})
    LOG.info("Sealed all case statuses and available plans before opening per-spot labels.")
    if stage == "run":
        subprocess.run([*base, "--stage", "score"], cwd=ROOT, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--stage", choices=("run", "prepare", "fit", "score"), default="run")
    parser.add_argument("--resource-root", type=Path, default=ROOT)
    args = parser.parse_args()
    run(args.run_directory, args.stage, args.resource_root)
