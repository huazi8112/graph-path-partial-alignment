"""E03-D独立微型参照：直接四指标目标与按ID连接评分，不调用求解器。"""

from __future__ import annotations

from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

FloatArray: TypeAlias = NDArray[np.float64]


def identity_reference(pair: dict[str, NDArray[Any]]) -> FloatArray:
    """仅评价时构造真值计划；每个共享ID继承其源容量。"""
    lookup = {int(value): j for j, value in enumerate(pair["target_ids"])}
    plan = np.zeros(pair["feature_cost"].shape, dtype=np.float64)
    for i, value in enumerate(pair["source_ids"]):
        if int(value) in lookup:
            plan[i, lookup[int(value)]] = pair["source_mass"][i]
    return plan


def score_plan(plan: FloatArray, pair: dict[str, NDArray[Any]]) -> dict[str, float]:
    """按保存的行列ID连接，独立计算身份、共享召回与非共享拒绝。

    本实验两侧均有共享和非共享点；对缺少任一集合的输入显式报错。
    """
    target_lookup = {int(value): j for j, value in enumerate(pair["target_ids"])}
    source_lookup = {int(value): i for i, value in enumerate(pair["source_ids"])}
    shared_a = [i for value, i in source_lookup.items() if value in target_lookup]
    shared_b = [j for value, j in target_lookup.items() if value in source_lookup]
    nonshared_a = [i for value, i in source_lookup.items() if value not in target_lookup]
    nonshared_b = [j for value, j in target_lookup.items() if value not in source_lookup]
    if not all((shared_a, shared_b, nonshared_a, nonshared_b)) or plan.sum() <= 0:
        raise ValueError("Expected positive mass and nonempty shared/nonshared sets.")
    correct = sum(
        plan[i, target_lookup[value]]
        for value, i in source_lookup.items()
        if value in target_lookup
    )
    rows, columns = plan.sum(axis=1), plan.sum(axis=0)
    return {
        "correct": float(correct / plan.sum()),
        "source_recall": float(rows[shared_a].sum() / pair["source_mass"][shared_a].sum()),
        "target_recall": float(columns[shared_b].sum() / pair["target_mass"][shared_b].sum()),
        "source_rejection": float(
            1 - rows[nonshared_a].sum() / pair["source_mass"][nonshared_a].sum()
        ),
        "target_rejection": float(
            1 - columns[nonshared_b].sum() / pair["target_mass"][nonshared_b].sum()
        ),
    }


def direct_structure(plan: FloatArray, source: FloatArray, target: FloatArray) -> float:
    """仅用于10点审计，直接形成(i,k,j,l)平方差，独立于矩阵展开式。"""
    difference = source[:, :, None, None] - target[None, None, :, :]
    return float(np.sum(difference**2 * plan[:, None, :, None] * plan[None, :, None, :]))


def direct_objective(
    plan: FloatArray,
    pair: dict[str, NDArray[Any]],
    relation: tuple[FloatArray, FloatArray] | None,
    config: dict[str, Any],
) -> float:
    """从保存数组计算冻结目标；不调用生产目标或梯度实现。"""
    mass = float(pair["mass"])
    value = float(np.sum(pair["feature_cost"] * plan) / mass)
    value += (
        config["geometry_weight"]
        * direct_structure(plan, pair["source_geometry"], pair["target_geometry"])
        / mass**2
    )
    if relation is not None:
        value += config["communication_weight"] * direct_structure(plan, *relation) / mass**2
    return float(value)


def capacity_residual(plan: FloatArray, pair: dict[str, NDArray[Any]]) -> float:
    """独立计算负值、两侧容量和固定质量残差的最大值。"""
    if not np.isfinite(plan).all():
        return float("inf")
    return max(
        0.0,
        float(-plan.min()),
        float(np.max(plan.sum(axis=1) - pair["source_mass"])),
        float(np.max(plan.sum(axis=0) - pair["target_mass"])),
        float(abs(plan.sum() - float(pair["mass"]))),
    )


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """种子内先配对，再描述跨种子均值；不把启动当独立重复。"""
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    fields = ("stage", "geometry", "mode", "pool", "condition")
    for row in rows:
        groups.setdefault(tuple(row[field] for field in fields), []).append(row)
    result = []
    for key, values in groups.items():
        record: dict[str, Any] = dict(zip(fields, key))
        record["seed_count"] = len(values)
        for field in (
            "final_correct",
            "best_initial_correct",
            "selected_initial_correct",
            "selected_start_correct",
            "same_start_gain",
            "beyond_best_initial_gain",
        ):
            record[field + "_mean"] = float(np.mean([row[field] for row in values]))
        record["all_selected_converged"] = all(row["converged"] for row in values)
        result.append(record)
    return result


def primary_evidence(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    """固定主比较的描述性门槛；不是显著性检验或创新性认证。"""
    thresholds = config["diagnostic_thresholds"]
    pairs = []
    for stage in ("development", "validation"):
        for seed in config[stage + "_seeds"]:
            selected = {
                row["condition"]: row
                for row in rows
                if row["stage"] == stage
                and row["seed"] == seed
                and row["geometry"] == "regular"
                and row["mode"] == "conserved"
                and row["pool"] == "blind_full"
            }
            directed, none, symmetric = (selected[k] for k in ("directed", "none", "symmetric"))
            delta_none = directed["final_correct"] - none["final_correct"]
            delta_symmetric = directed["final_correct"] - symmetric["final_correct"]
            passed = bool(
                directed["converged"]
                and directed["final_correct"] >= thresholds["recovered"]
                and delta_none >= thresholds["delta_vs_none_min"]
                and delta_symmetric >= thresholds["delta_vs_symmetric_min"]
            )
            pairs.append(
                {
                    "stage": stage,
                    "seed": seed,
                    "directed": directed["final_correct"],
                    "none": none["final_correct"],
                    "symmetric": symmetric["final_correct"],
                    "delta_none": delta_none,
                    "delta_symmetric": delta_symmetric,
                    "best_initial": directed["best_initial_correct"],
                    "direction_threshold_met": passed,
                    "beyond_coverage_threshold_met": bool(
                        passed and directed["best_initial_correct"] < thresholds["recovered"]
                    ),
                }
            )
    validation = [row for row in pairs if row["stage"] == "validation"]
    return {
        "scope": (
            "six simulation seeds; fixed synthetic mechanism and oracle mass; descriptive only"
        ),
        "primary": "regular/conserved/blind_full",
        "seed_pairs": pairs,
        "validation_direction_supported": sum(row["direction_threshold_met"] for row in validation)
        >= thresholds["min_validation_seed_wins"],
        "validation_beyond_coverage_supported": sum(
            row["beyond_coverage_threshold_met"] for row in validation
        )
        >= thresholds["min_validation_seed_wins"],
    }
