"""Compute Tables S4/S5 from exact finite verifiers, without saved-result inputs.

These checks cover the declared finite cases and selected rational soft plans.
They do not prove the all-k or full real-valued feasible-domain statements.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Any

from paper2_alignment import exact_complete_rejection as complete
from paper2_alignment import exact_sparse_shortcut as shortcut
from paper2_alignment import exact_support_transition as transition

Record = dict[str, Any]
Progress = Callable[[str, int, int], None]

FINITE_CHECK_SPEC: Record = {
    "schema_version": 1,
    "complete_rejection": {"k": [2, 3, 4, 7], "powers": [1, 2], "hard_max_k": 3},
    "sparse_shortcut": {
        "k": [3, 4, 7],
        "powers": [1, 2],
        "hard_max_k": 4,
        "soft_weight_denominator": 17,
    },
    "support_transition": {
        "k": [3, 4, 7],
        "powers": [1, 2],
        "bisection_steps": 64,
        "ordinary_distance_bracket": ["4", "6"],
        "closed_legs": ["13/4", "7/2", "7"],
        "mixed_weights": ["1/17", "1/2", "16/17"],
    },
    "table_s5": {"bracket_significant_digits": 4, "scale_significant_digits": 3},
}


def validate_spec(spec: Mapping[str, Any]) -> None:
    """Reject parameter drift from the complete, adopted finite-check protocol.

    The underlying verifier functions accept k and power individually. This
    table-producing protocol fixes their complete published selection and the
    original hard-enumeration limits, rational weights and bisection budget.
    """
    if dict(spec) != FINITE_CHECK_SPEC:
        raise ValueError("Configuration differs from the declared full finite-check protocol.")
    if not __debug__:
        raise RuntimeError("Exact verifiers require assertions; do not use Python -O or -OO.")


def scientific(value: Fraction, significant_digits: int) -> str:
    """Format a rational number only at the final display boundary.

    The 80-digit decimal context exceeds the precision needed for the fixed
    published scales. Exact rational values remain in the machine-readable rows.
    """
    if significant_digits < 1:
        raise ValueError("At least one significant digit is required.")
    with localcontext() as context:
        context.prec = 80
        decimal = Decimal(value.numerator) / Decimal(value.denominator)
        return format(decimal, f".{significant_digits - 1}E").lower()


def switch_scales(record: Mapping[str, Any]) -> Record:
    """Derive a Table S5 row from a freshly computed rational switch certificate.

    Shortening is in ordinary graph-length units. The exact root lies in the
    certified bracket, so its shortening lies in the reversed interval below.
    rho_cross bounds entrywise squared-loss coefficient perturbations, under
    the continuity, symmetry, nonnegativity, zero-diagonal and fixed-capacity
    assumptions of the analytic persistence result. It is a strict sufficient
    bound, not an empirical noise tolerance.
    """
    k, power = int(record["k"]), int(record["power"])
    low, high = Fraction(record["threshold_lower"]), Fraction(record["threshold_upper"])
    energy = Fraction(record["private_loss_unnormalized"]) / 2
    spacing = Fraction(1, 10 * (k * (k - 1) // 2))
    alpha, beta = Fraction(k - 1, k), Fraction(2 * (k - 1), k**2)
    cross_floor = spacing**2 / 4
    private_value = 2 * energy / k**2
    exclusion = (beta * cross_floor - private_value) / (alpha + beta)
    closed_sign = energy / (k * (k - 1))
    active_sign = ((6**power - 4**power) ** 2 - energy) / (k * (k - 1))
    rho = min(exclusion, closed_sign, active_sign)
    shortening_lower, shortening_upper = 6 - high, 6 - low
    if not (0 < shortening_lower < shortening_upper and rho > 0):
        raise ValueError("Switch scales fail the positive strict-bound assumptions.")
    shortening = scientific((shortening_lower + shortening_upper) / 2, 3)
    if not (scientific(shortening_lower, 3) == shortening == scientific(shortening_upper, 3)):
        raise ArithmeticError("Threshold bracket does not certify the displayed shortening.")
    return {
        "k": k,
        "power": power,
        "active_metric_points": record["active_metric_points"],
        "closed_metric_points": record["closed_metric_points"],
        "mixed_plan_checks": record["mixed_plan_checks"],
        "threshold_lower": str(low),
        "threshold_upper": str(high),
        "bracket_width_exact": str(high - low),
        "bracket_width_display": scientific(high - low, 4),
        "U_p_exact": str(energy),
        "h_0_exact": str(spacing),
        "critical_shortening_lower_exact": str(shortening_lower),
        "critical_shortening_upper_exact": str(shortening_upper),
        "critical_shortening_display": shortening,
        "rho_exclusion_exact": str(exclusion),
        "rho_closed_endpoint_exact": str(closed_sign),
        "rho_active_endpoint_exact": str(active_sign),
        "rho_cross_exact": str(rho),
        "rho_cross_display": scientific(rho, 3),
    }


def summarize_checks(cases: Mapping[str, list[Record]]) -> list[Record]:
    """Aggregate Table S4 counts from evaluated cases, never stored table totals."""
    complete_rows = cases["complete_rejection"]
    shortcut_rows = cases["sparse_shortcut"]
    switch_rows = cases["support_transition"]
    return [
        {
            "construction": "complete_rejection",
            "case_count": len(complete_rows),
            "k_values": "2;3;4;7",
            "powers": "1;2",
            "unordered_edge_pairs": sum(
                r["distinct_unordered_edge_pairs_checked"] for r in complete_rows
            ),
            "hard_plan_evaluations": sum(r["enumerated_hard_plans"] or 0 for r in complete_rows),
            "hard_enumerated_k": "2;3",
            "selected_rational_soft_checks": None,
            "parameter_metric_checks": None,
            "threshold_brackets": None,
            "boundary_k2_hard_minimizers_per_power": ";".join(
                str(r["enumerated_hard_minimizers"]) for r in complete_rows if r["k"] == 2
            ),
        },
        {
            "construction": "sparse_shortcut",
            "case_count": len(shortcut_rows),
            "k_values": "3;4;7",
            "powers": "1;2",
            "unordered_edge_pairs": sum(r["unordered_edge_pairs"] for r in shortcut_rows),
            "hard_plan_evaluations": sum(r.get("hard_plans", 0) for r in shortcut_rows),
            "hard_enumerated_k": "3;4",
            "selected_rational_soft_checks": sum(r["soft_checks"] for r in shortcut_rows),
            "parameter_metric_checks": None,
            "threshold_brackets": None,
            "boundary_k2_hard_minimizers_per_power": None,
        },
        {
            "construction": "support_transition",
            "case_count": len(switch_rows),
            "k_values": "3;4;7",
            "powers": "1;2",
            "unordered_edge_pairs": None,
            "hard_plan_evaluations": None,
            "hard_enumerated_k": None,
            "selected_rational_soft_checks": sum(r["mixed_plan_checks"] for r in switch_rows),
            "parameter_metric_checks": sum(
                r["active_metric_points"] + r["closed_metric_points"] for r in switch_rows
            ),
            "threshold_brackets": len(switch_rows),
            "boundary_k2_hard_minimizers_per_power": None,
        },
    ]


def compute_tables(spec: Mapping[str, Any], progress: Progress | None = None) -> Record:
    """Run all 20 exact cases and return detailed certificates and both table rows.

    No files, saved results, manuscripts, graph images, numerical solvers or
    third-party packages are read. Assertions in the three verifiers are part
    of the computation; optimized Python execution is rejected.
    """
    validate_spec(spec)
    cases: dict[str, list[Record]] = {}
    verifiers: tuple[tuple[str, Callable[[int, int], Mapping[str, Any]]], ...] = (
        ("complete_rejection", complete.verify_case),
        ("sparse_shortcut", shortcut.verify),
        ("support_transition", transition.check_case),
    )
    for family, verifier in verifiers:
        rows: list[Record] = []
        for k in spec[family]["k"]:
            for power in spec[family]["powers"]:
                if progress is not None:
                    progress(family, k, power)
                rows.append(dict(verifier(k, power)))
        cases[family] = rows
    return {
        "schema_version": 1,
        "status": "PASS",
        "case_results": cases,
        "table_s4": summarize_checks(cases),
        "table_s5": [switch_scales(record) for record in cases["support_transition"]],
        "scope": {
            "arithmetic": "Exact integers and fractions; decimal rounding only for display",
            "complete_hard_enumeration_k": [2, 3],
            "shortcut_hard_enumeration_k": [3, 4],
            "soft_plans": "Selected rational feasible plans; not a full real-valued enumeration",
            "proof_scope": "Finite checks do not replace all-k or full feasible-domain proofs",
            "rho_cross": (
                "Strict sufficient loss-coefficient bound under stated analytic assumptions"
            ),
            "new_model_fits": 0,
            "saved_result_inputs": False,
        },
    }
