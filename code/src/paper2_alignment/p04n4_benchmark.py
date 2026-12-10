"""P04N-4固定参考预测：只接受白名单观测，不接收ID、种子或关系模式。"""

from __future__ import annotations

import time
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray
from ot.partial import partial_wasserstein  # type: ignore[import-untyped]

from .anchor_proposals import anchor_initial_plans
from .e03e_diagnostics import direct_structure_gradient, independent_fw_oracle
from .e03g_controls import official_scaling
from .masked_relations import masked_feature_pair
from .node_transport import NodeAttributeObjective, solve_node_paste2
from .objective import AlignmentObjective
from .partial_transport import SolverResult, solve_partial

FloatArray: TypeAlias = NDArray[np.float64]
OBSERVATION_KEYS = frozenset(
    {
        "source_coordinates",
        "target_coordinates",
        "source_features",
        "target_features",
        "feature_cost",
        "source_geometry",
        "target_geometry",
        "source_relation",
        "target_relation",
        "source_mask",
        "target_mask",
        "source_mass",
        "target_mass",
        "mass",
    }
)
METHODS = (
    "feature",
    "geometry",
    "feature_geometry",
    "official_paste2",
    "full_fixed",
    "full_candidate",
    "node_potential",
    "node_strength",
    "node_combined",
    "node_distribution",
)
SETTING_KEYS = frozenset(
    {
        "candidate_count",
        "relative_edge_tolerance",
        "max_edge_pairs",
        "geometry_weight",
        "communication_weight",
        "node_weight",
        "contrast",
        "max_iterations",
        "tolerance",
        "feasibility_tolerance",
        "time_budget_seconds",
        "node_rounds",
        "node_inner_iterations",
        "audit_tolerance",
    }
)


class PredictionFailure(RuntimeError):
    """携带已完成计划和记录，供入口保留失败证据，不在模块内写文件。"""

    def __init__(
        self, message: str, plans: list[FloatArray], attempts: list[dict[str, Any]]
    ) -> None:
        super().__init__(message)
        self.plans = plans
        self.attempts = attempts


def validate_observation(observation: dict[str, Any], settings: dict[str, Any]) -> None:
    """拒绝额外键，阻断将生成器ID、模式或种子传给预测接口。"""
    if set(observation) != OBSERVATION_KEYS or set(settings) != SETTING_KEYS:
        raise ValueError("Prediction accepts only frozen observation and setting keys.")
    n, q = observation["feature_cost"].shape
    for side, count in (("source", n), ("target", q)):
        if observation[side + "_coordinates"].shape != (count, 2):
            raise ValueError("Expected two-dimensional observed coordinates.")
        if (
            observation[side + "_mask"].shape != (count, count)
            or not observation[side + "_mask"].all()
        ):
            raise ValueError("This pilot requires complete observed relations.")
        if observation[side + "_mass"].shape != (count,):
            raise ValueError("Capacity shape mismatch.")
    if not all(np.isfinite(np.asarray(value)).all() for value in observation.values()):
        raise ValueError("All observation entries must be finite.")


def _audit_plan(
    plan: FloatArray, objective: Any, pair: dict[str, Any], settings: dict[str, Any]
) -> dict[str, float]:
    """直接四指标及节点偏移重算目标/梯度，再独立LP核对一阶状态。"""
    m = float(pair["mass"])
    residual = max(
        0.0,
        float(-plan.min()),
        float(np.max(plan.sum(1) - pair["source_mass"])),
        float(np.max(plan.sum(0) - pair["target_mass"])),
        abs(float(plan.sum()) - m),
    )
    if not np.isfinite(plan).all() or residual > settings["feasibility_tolerance"]:
        raise RuntimeError("Invalid selected plan.")
    base = objective.base if isinstance(objective, NodeAttributeObjective) else objective
    value = float(np.sum(base.feature_cost * plan) / m)
    gradient = base.feature_cost / m
    for _, left, right, weight in base.relations:
        term, derivative = direct_structure_gradient(plan, left, right)
        value += weight * term / m**2
        gradient = gradient + weight * derivative / m**2
    if isinstance(objective, NodeAttributeObjective):
        difference = objective.difference
        offset = np.sum(plan[:, :, None] * difference, axis=(0, 1)) / float(plan.sum())
        cost = np.mean((difference - offset) ** 2, axis=2)
        value += objective.weight * float(np.sum(plan * cost)) / m
        gradient = gradient + objective.weight * cost / m
    observed, produced_gradient, _ = objective.evaluate(plan)
    error = max(abs(value - observed), float(np.max(np.abs(gradient - produced_gradient))))
    if error > settings["audit_tolerance"]:
        raise RuntimeError("Independent objective/gradient mismatch.")
    lp = independent_fw_oracle(plan, gradient, pair["source_mass"], pair["target_mass"], m, 1e-9)
    return {
        "objective": value,
        "objective_gradient_error": error,
        "capacity_residual": residual,
        "independent_fw_gap": float(lp["gap"]),
    }


def predict_observation(
    observation: dict[str, Any], settings: dict[str, Any], official: Any
) -> dict[str, Any]:
    """按冻结参考方法预测；返回候选、全部启动、所选计划与审计，不计算正确率。

    observation 严格限制 OBSERVATION_KEYS；settings 严格限制 SETTING_KEYS。
    official 为经入口版本/哈希核验的本地官方PASTE2模块。
    """
    validate_observation(observation, settings)
    pair = observation
    mass = float(pair["mass"])
    a, b = pair["source_mass"], pair["target_mass"]
    began = time.perf_counter()
    candidates, metadata = anchor_initial_plans(
        pair["source_coordinates"], pair["target_coordinates"], a, b, mass, settings
    )
    starts = {"uniform": mass * np.outer(a, b), **candidates}
    initial = np.stack(list(starts.values()))
    initialization_seconds = time.perf_counter() - began
    if len(starts) != 9:
        raise RuntimeError("Expected the frozen nine starts.")
    geometry = (
        "geometry",
        pair["source_geometry"],
        pair["target_geometry"],
        settings["geometry_weight"],
    )
    base = AlignmentObjective(pair["feature_cost"], [geometry], mass)
    full = AlignmentObjective(
        pair["feature_cost"],
        [
            geometry,
            (
                "relation",
                pair["source_relation"],
                pair["target_relation"],
                settings["communication_weight"],
            ),
        ],
        mass,
    )
    objectives: dict[str, Any] = {
        "feature": AlignmentObjective(pair["feature_cost"], [], mass),
        "geometry": AlignmentObjective(np.zeros_like(pair["feature_cost"]), [geometry], mass),
        "feature_geometry": base,
        "official_paste2": base,
        "full_fixed": full,
        "full_candidate": full,
    }
    for kind in ("potential", "strength", "combined", "distribution"):
        left, right = masked_feature_pair(
            pair["source_relation"],
            pair["target_relation"],
            pair["source_mask"],
            pair["target_mask"],
            settings["contrast"],
            kind,
        )
        objectives["node_" + kind] = NodeAttributeObjective(
            base, left, right, settings["node_weight"]
        )
    all_plans: list[FloatArray] = []
    attempts: list[dict[str, Any]] = []
    selected: list[FloatArray] = []
    audits: dict[str, Any] = {}
    alpha, scale = official_scaling(mass, settings["geometry_weight"])
    try:
        for method in METHODS:
            objective = objectives[method]
            if method == "full_candidate":
                choices = list(starts.values())
                indices = [-1] * len(choices)
            else:
                choices = []
                indices = []
                for start_name, start in starts.items():
                    if method == "feature" and start_name != "uniform":
                        continue
                    clock = time.perf_counter()
                    if method == "feature":
                        plan = partial_wasserstein(
                            a,
                            b,
                            np.ascontiguousarray(pair["feature_cost"] + 1.0),
                            m=mass,
                            nb_dummies=1,
                            numItermax=200000,
                        )
                        result: dict[str, Any] | SolverResult = {
                            "plan": plan,
                            "status": "linear_oracle",
                            "history": [],
                        }
                    elif method == "official_paste2":
                        plan, log = official.partial_fused_gromov_wasserstein(
                            pair["feature_cost"].copy(),
                            pair["source_geometry"].copy(),
                            pair["target_geometry"].copy(),
                            a.copy(),
                            b.copy(),
                            alpha,
                            m=mass,
                            G0=start.copy(),
                            log=True,
                            verbose=False,
                            armijo=False,
                            numItermax=settings["max_iterations"],
                            stopThr=1e-9,
                            stopThr2=1e-9,
                        )
                        if (
                            abs(
                                objective.evaluate(plan)[0] - scale * float(log["partial_fgw_cost"])
                            )
                            > settings["audit_tolerance"]
                        ):
                            raise RuntimeError("Official FGW scaling mismatch.")
                        result = {
                            "plan": plan,
                            "status": "objective_change_or_iteration_limit",
                            "history": {"loss": [float(x) for x in log["loss"]]},
                        }
                    elif isinstance(objective, NodeAttributeObjective):
                        result = solve_node_paste2(objective, a, b, start, official, settings)
                    else:
                        result = solve_partial(
                            objective,
                            a,
                            b,
                            initial_plan=start,
                            max_iterations=settings["max_iterations"],
                            tolerance=settings["tolerance"],
                            feasibility_tolerance=settings["feasibility_tolerance"],
                            time_budget_seconds=settings["time_budget_seconds"],
                        )
                    plan = np.asarray(result["plan"], dtype=np.float64)
                    residual = max(
                        0.0,
                        float(-plan.min()),
                        float(np.max(plan.sum(1) - a)),
                        float(np.max(plan.sum(0) - b)),
                        abs(float(plan.sum()) - mass),
                    )
                    value = float(objective.evaluate(plan)[0])
                    if (
                        not np.isfinite(plan).all()
                        or not np.isfinite(value)
                        or residual > settings["feasibility_tolerance"]
                    ):
                        raise RuntimeError("Nonfinite or infeasible restart output.")
                    indices.append(len(all_plans))
                    all_plans.append(plan)
                    choices.append(plan)
                    attempts.append(
                        {
                            "method": method,
                            "start": start_name,
                            "objective": value,
                            "status": result["status"],
                            "seconds": time.perf_counter() - clock,
                            "capacity_residual": residual,
                            "history": result["history"],
                        }
                    )
            values = [float(objective.evaluate(plan)[0]) for plan in choices]
            index = int(np.argmin(values))
            best = choices[index]
            audits[method] = {
                **_audit_plan(best, objective, pair, settings),
                "chosen_start_index": index,
                "all_plan_index": indices[index],
            }
            selected.append(best)
    except Exception as error:
        raise PredictionFailure(str(error), all_plans, attempts) from error
    return {
        "initial": initial,
        "predicted": np.stack(selected),
        "all_plans": np.stack(all_plans),
        "attempts": attempts,
        "audits": audits,
        "candidate_metadata": metadata,
        "initialization_seconds": initialization_seconds,
    }
