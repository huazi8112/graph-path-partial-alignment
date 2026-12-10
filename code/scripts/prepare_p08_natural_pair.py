"""Prepare one source-bound 300x300 natural-section pair; never import an OT solver."""

from __future__ import annotations

import argparse
import json
import logging
import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime, project_root, sha256
from public_input_provenance import write_public_protocol

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import h5py  # type: ignore[import-untyped]  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # type: ignore[import-untyped]  # noqa: E402
from scipy.sparse import save_npz  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.natural_pair_inputs import (  # noqa: E402
    array_coordinates,
    prepare_feature_split,
    read_selected_counts,
    select_nodes,
)
from public_mouse_inputs import read_public_mouse_pair  # noqa: E402


def save_json(path: Path, data: Any) -> None:
    """Create new evidence; never replace an existing result."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def prepare(output: Path, config_path: Path, resource_root: Path | None = None) -> dict[str, Any]:
    """Create public prediction/private provenance/isolated heldout evaluator inputs."""
    config = json.loads(config_path.read_text("utf-8"))
    if config["stage"] != "INPUT_PREPARATION_ONLY_NO_SOLVER":
        raise ValueError("This entry point supports input preparation only")
    resources = ROOT if resource_root is None else resource_root.resolve()
    metadata = read_public_mouse_pair(ROOT, resources)
    if (
        config["nodes_per_section"] != 300
        or config["analysis_mass"] != 0.75
        or config["selected_genes_maximum"] != 2000
        or config["input_gene_fraction"] != 0.8
    ):
        raise ValueError("Input design differs from the finite draft")
    output.mkdir(parents=True, exist_ok=True)
    write_public_protocol(output, config, "Frozen 300-by-300 natural-section Mouse input design.")
    protocol = output / "protocol.md"
    for name in ("public", "evaluation", "private", "source_snapshot"):
        (output / name).mkdir(exist_ok=False)
    save_json(output / "effective_config.json", config)
    shutil.copyfile(protocol, output / "source_snapshot" / protocol.name)
    shutil.copyfile(config_path, output / "source_snapshot" / config_path.name)
    sources = [
        ROOT / "code/src/paper2_alignment/natural_pair_inputs.py",
        Path(__file__),
        ROOT / "code/src/paper2_alignment/p07_inputs.py",
        ROOT / "code/src/paper2_alignment/p07_contracts.py",
        ROOT / "code/scripts/public_mouse_inputs.py",
        ROOT / "code/scripts/public_input_provenance.py",
    ]
    code_records = []
    for source in sources:
        shutil.copyfile(source, output / "source_snapshot" / source.name)
        code_records.append({"path": source.relative_to(ROOT).as_posix(), "sha256": sha256(source)})
    if metadata[0].gene_ids != metadata[1].gene_ids:
        raise ValueError("Expected verified identical gene order; stop rather than silently merge")
    selections = [select_nodes(meta) for meta in metadata]
    # Selection is saved before reading any expression values.
    selection_record = {f"section{i + 1}": item[1] for i, item in enumerate(selections)}
    save_json(output / "private/selected_nodes_before_counts.json", selection_record)
    logging.info("Source-bound node selections sealed; no counts used to select nodes")
    counts = [read_selected_counts(meta, item[0]) for meta, item in zip(metadata, selections)]
    for index, values in enumerate(counts):
        save_npz(output / f"private/section{index + 1}_original_selected_counts.npz", values)
    split = prepare_feature_split(counts[0], counts[1], metadata[0].gene_ids)
    coordinates = [
        array_coordinates(meta.positions[item[0], 1:3]) for meta, item in zip(metadata, selections)
    ]
    public = {
        "xf": split["xf"],
        "yf": split["yf"],
        "xz": coordinates[0],
        "yz": coordinates[1],
        "a": np.full(300, 1 / 300, dtype=np.float64),
        "b": np.full(300, 1 / 300, dtype=np.float64),
        "m": np.asarray(0.75, dtype=np.float64),
        "genes": np.asarray(split["input_gene_ids"]),
    }
    if set(public) != set(config["ordinary_prediction_fields"]):
        raise ValueError("Public predictor whitelist differs")
    with (output / "public/prediction.npz").open("xb") as stream:
        np.savez_compressed(stream, **public)
    with (output / "evaluation/heldout_expression.npz").open("xb") as stream:
        np.savez_compressed(
            stream, xh=split["xh"], yh=split["yh"], genes=np.asarray(split["heldout_gene_ids"])
        )
    save_json(
        output / "private/gene_split.json",
        {
            "original_gene_ids": list(metadata[0].gene_ids),
            "input_universe_original_columns": split["train_indices"].tolist(),
            "heldout_original_columns": split["heldout_indices"].tolist(),
            "selected_input_original_columns": split["selected_indices"].tolist(),
        },
    )
    with (output / "private/normalization_libraries.npz").open("xb") as stream:
        np.savez_compressed(
            stream, **{key: value for key, value in split.items() if "libraries" in key}
        )
    checks: dict[str, Any] = {}
    with np.load(output / "public/prediction.npz", allow_pickle=False) as stored:
        if set(stored.files) != set(public):
            raise ValueError("Saved public fields differ")
        for name, value in public.items():
            if not np.array_equal(stored[name], value):
                raise ValueError("Saved public input read-back mismatch")
    selected_genes, evaluation_genes = set(split["input_gene_ids"]), set(split["heldout_gene_ids"])
    if selected_genes & evaluation_genes:
        raise ValueError("Heldout genes leaked into predictor")
    for side, label in enumerate(("source", "target")):
        indices, meta = selections[side][0], metadata[side]
        px = split["xf" if side == 0 else "yf"]
        eh = split["xh" if side == 0 else "yh"]
        if px.shape != (300, len(selected_genes)) or not np.isfinite(px).all() or np.any(px < 0):
            raise ValueError("Invalid public expression")
        array = meta.positions[:, 1:3]
        grid = set(map(tuple, array.tolist()))
        offsets = ((0, 2), (0, -2), (1, 1), (1, -1), (-1, 1), (-1, -1))
        neighbor_counts = [sum((r + dr, c + dc) in grid for dr, dc in offsets) for r, c in grid]
        array_coordinates(array)  # validates original array parity, independent of sampling
        checks[label] = {
            "eligible_nodes": selections[side][1]["eligible_nodes"],
            "selected_nodes": len(indices),
            "input_genes": px.shape[1],
            "heldout_genes": eh.shape[1],
            "zero_heldout_vectors": int(np.sum(np.linalg.norm(eh, axis=1) == 0)),
            "array_nodes_with_at_least_one_six_neighbor": int(
                np.sum(np.asarray(neighbor_counts) > 0)
            ),
            "coordinate_unit": config["coordinate_unit"],
            "shape_original_counts": list(counts[side].shape),
            "counts_dtype": str(counts[side].dtype),
            "sources": meta.sources,
        }
    report = {
        "status": "INPUTS_SAVED_PENDING_INDEPENDENT_READBACK",
        "source_target_direction": "Section 1 -> Section 2",
        "scope": (
            "Exploratory natural-section pair, "
            "not proven adjacent or an independent validation cohort"
        ),
        "input_genes_universe": len(split["train_indices"]),
        "heldout_genes": len(split["heldout_indices"]),
        "selected_genes": len(selected_genes),
        "train_heldout_overlap": 0,
        "sides": checks,
        "mass": 0.75,
        "mass_is_ground_truth": False,
        "coordinate_convention": (
            "array column/2, sqrt(3)*array row/2; pitch units, not micrometers"
        ),
        "evaluation": (
            "heldout expression pairwise cosine disagreement; "
            "not prediction accuracy or correspondence truth"
        ),
        "shared_support_or_spot_truth": "unavailable; no barcode matching across sections",
        "private_paths_are_not_os_security_isolation": True,
        "graphs_constructed": False,
        "ot_calls": 0,
        "training_calls": 0,
        "scientific_review": {
            "N0_N1": (
                "Historical adapters force KL. Squared-Euclidean M requires explicit "
                "matrix-level binding; no silent reuse."
            ),
            "N1_budget": (
                "Frozen cached PASTE2 has a distinct native inner EMD budget; no same-budget claim."
            ),
            "graph_geometry": (
                "Sampling changes paths; feature-chord graph paths "
                "are not established tissue geodesics."
            ),
            "histology": (
                "Model-assisted descriptions only; " "no professional anatomical ground truth."
            ),
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "h5py": h5py.__version__,
        },
        "code": code_records,
        "dense_public_features_bytes": int(split["xf"].nbytes + split["yf"].nbytes),
        "dense_heldout_features_bytes": int(split["xh"].nbytes + split["yh"].nbytes),
    }
    save_json(output / "preparation.json", report)
    summary = f"""# P08 自然双切片输入已准备

实际完成Section 1/2各300点的独立哈希选样、匿名行顺序、输入/评价基因划分及独立文库归一化。
输入基因总体{report['input_genes_universe']}，源侧筛选后{report['selected_genes']}，留出{report['heldout_genes']}；交集0。
公共预测文件public/prediction.npz不含barcode、原H5行号、留出基因或支持标签；评价文件在evaluation/，来源映射与原始整数counts在private/。

本轮只准备输入，没有构图、OT、训练或恢复指标。详细数据见preparation.json。
尚需独立读回验证后才可采用该输入。隔离是接口/文件约定，不是操作系统访问控制。

科学审核：m=0.75是分析条件，不是真实重叠率；留出余弦成本是表达配对一致性而非点准确率。
旧P07的N0/N1适配固定KL，不能直接执行草案中的平方欧氏M；未来须显式绑定矩阵接口。
不因没有专业标签而伪造SupportAP或点对应真值。专业标注与计算先导并行准备。
下一步是一次性完成四基线矩阵级绑定和受控执行，不重新做标注软件测试或P05/P07实验。
"""
    (output / "report.md").write_text(summary, encoding="utf-8")
    artifact_files = [item for item in sorted(output.rglob("*")) if item.is_file()]
    save_json(
        output / "input_manifest.json",
        {
            "self_excluded": True,
            "files": {item.relative_to(output).as_posix(): sha256(item) for item in artifact_files},
        },
    )
    return report


def main() -> int:
    """Allocate an exclusive preparation output and preserve any failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, default=ROOT)
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    output = new_artifact_directory(args.output_root, "research", "p08_natural_pair_inputs")
    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(output / "preparation.log", encoding="utf-8"),
        ],
    )
    try:
        report = prepare(
            output, ROOT / "code/configs/p08_natural_pair_pilot_v1.json", args.resource_root
        )
    except Exception:
        logging.exception("Input preparation failed; no solver was called")
        save_json(output / "failure.json", {"status": "INPUT_PREPARATION_FAILED_NO_SOLVER"})
        return 1
    print(
        json.dumps(
            {
                "output": output.relative_to(args.output_root.resolve()).as_posix(),
                "status": report["status"],
                "genes": report["selected_genes"],
                "ot_calls": 0,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
