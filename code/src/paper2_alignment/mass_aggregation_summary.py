"""Common-reference summaries for a fixed sensitivity grid, without fitting or file access."""

from __future__ import annotations

from typing import Any

import numpy as np


def average_ranks(values: list[float], tolerance: float = 1e-10) -> list[float]:
    """Rank smaller finite scores first, using average ranks for fixed absolute ties.

    Adjacent scores are grouped only while their span from the group's smallest
    value is at most tolerance. This avoids transitive tolerance chaining.
    """
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not np.isfinite(array).all() or tolerance < 0:
        raise ValueError("Require a finite score vector and nonnegative tie tolerance.")
    order = np.argsort(array, kind="stable")
    ranks = np.empty(len(array))
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and array[order[end]] - array[order[start]] <= tolerance:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return ranks.tolist()


def summarize_grid(
    records: list[dict[str, Any]], methods: list[str], tolerance: float = 1e-10
) -> dict[str, Any]:
    """Add paired-common scores without treating rejected queries as observed errors.

    Each record contains atoms, mass, method and forward/reverse error lists of
    equal nonzero length, with None for rejection. Failed configurations omit
    those lists. Every setting must list every declared method, including failed
    ones; failed settings have no ranking. Errors remain descriptive within one
    biological pair. Complete-grid common sets are reported separately.
    """
    grouped: dict[tuple[int, float], list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault((record["atoms"], record["mass"]), []).append(record)
    valid: list[dict[str, Any]] = []
    settings = []
    for (atoms, mass), members in sorted(grouped.items()):
        if len(members) != len(methods) or {r["method"] for r in members} != set(methods):
            raise ValueError("Every declared configuration, including failures, must be present.")
        complete = all("forward_errors" in row and "reverse_errors" in row for row in members)
        setting: dict[str, Any] = {"atoms": atoms, "mass": mass, "complete": complete}
        if not complete:
            settings.append(setting)
            continue
        lengths = {
            len(row[direction + "_errors"])
            for row in members
            for direction in ("forward", "reverse")
        }
        if len(lengths) != 1 or not next(iter(lengths)):
            raise ValueError("All configurations must query the same nonempty reference universe.")
        n = next(iter(lengths))
        forward = [i for i in range(n) if all(r["forward_errors"][i] is not None for r in members)]
        both = [i for i in forward if all(r["reverse_errors"][i] is not None for r in members)]
        setting.update(forward_reference_indices=forward, bidirectional_reference_indices=both)
        for row in members:
            row["common_forward_count"] = len(forward)
            row["common_bidirectional_count"] = len(both)
            row["common_forward_mean"] = (
                float(np.mean([row["forward_errors"][i] for i in forward])) if forward else None
            )
            row["common_bidirectional_mean"] = (
                float(
                    np.mean([row[d + "_errors"][i] for d in ("forward", "reverse") for i in both])
                )
                if both
                else None
            )
        for field in ("forward_all_reference_loss", "common_forward_mean"):
            if all(row[field] is not None for row in members):
                ranks = average_ranks([row[field] for row in members], tolerance)
                for row, rank in zip(members, ranks, strict=True):
                    row[field + "_rank"] = rank
        valid.extend(members)
        settings.append(setting)
    if valid:
        n = len(valid[0]["forward_errors"])
        global_forward = [
            i for i in range(n) if all(r["forward_errors"][i] is not None for r in valid)
        ]
        global_both = [
            i for i in global_forward if all(r["reverse_errors"][i] is not None for r in valid)
        ]
    else:
        global_forward, global_both = [], []
    for row in valid:
        row["global_common_forward_mean"] = (
            float(np.mean([row["forward_errors"][i] for i in global_forward]))
            if global_forward
            else None
        )
    return {
        "records": records,
        "settings": settings,
        "global_common_forward_indices": global_forward,
        "global_common_bidirectional_indices": global_both,
        "global_scope": "All complete settings only; incomplete settings are explicitly excluded",
        "independent_pairs": 1,
        "independent_validation": False,
    }
