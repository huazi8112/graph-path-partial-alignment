"""Repository-local geometric checks for explicitly declared Matplotlib panels.

This implementation checks panel rectangles and declared comparable groups. It
does not certify annotation collisions, scientific content or visual quality.
No external application, account, network service or editor skill is required.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from html import escape
from pathlib import Path
from typing import Any

from matplotlib.axes import Axes
from matplotlib.figure import Figure


def _write_report(path: Path, report: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def require_matplotlib_panel_alignment(
    figure: Figure,
    *,
    axes: Sequence[Axes] | None = None,
    panel_ids: Sequence[object] | None = None,
    row_groups: Sequence[Mapping[str, Any]] | None = None,
    column_groups: Sequence[Mapping[str, Any]] | None = None,
    exemptions: Sequence[Mapping[str, Any]] | None = None,
    require_panel_labels: bool = False,
    strict: bool = True,
    json_out: str | Path | None = None,
    overlay_svg: str | Path | None = None,
    tolerance_mm: float = 0.25,
) -> dict[str, Any]:
    """Check actual panel rectangles in millimeters after drawing the canvas.

    Row groups compare widths, heights, baselines and horizontal gutters; column
    groups compare widths, heights, left edges and vertical gutters. An exemption
    must identify panels, check names and a nonempty scientific/layout reason.
    Empty group lists deliberately disable comparisons, not rectangle validation.
    A strict failure raises ValueError after writing any requested JSON report.
    """
    if tolerance_mm < 0:
        raise ValueError("Alignment tolerance must be nonnegative.")
    selected = list(figure.axes if axes is None else axes)
    ids = (
        [str(ax.get_label()) for ax in selected]
        if panel_ids is None
        else [str(value) for value in panel_ids]
    )
    if len(ids) != len(selected) or len(ids) != len(set(ids)) or not selected:
        raise ValueError("Panel identifiers must uniquely match a nonempty axes list.")
    if any(ax.figure is not figure for ax in selected):
        raise ValueError("All inspected axes must belong to the selected figure.")
    figure.canvas.draw()
    width, height = (float(value) * 25.4 for value in figure.get_size_inches())
    boxes = {
        name: [
            float(ax.get_position().x0) * width,
            float(ax.get_position().y0) * height,
            float(ax.get_position().width) * width,
            float(ax.get_position().height) * height,
        ]
        for name, ax in zip(ids, selected, strict=True)
    }
    checks: list[dict[str, Any]] = []
    exempt = list(exemptions or [])
    for entry in exempt:
        if not str(entry.get("reason", "")).strip():
            raise ValueError("Every alignment exemption requires a reason.")
        if not set(entry.get("panels", [])).issubset(ids):
            raise ValueError("An exemption names an unknown panel.")

    def record(name: str, panels: list[str], values: list[float]) -> None:
        active = [
            value
            for panel, value in zip(panels, values, strict=True)
            if not any(
                panel in entry.get("panels", []) and name in entry.get("checks", [])
                for entry in exempt
            )
        ]
        spread = max(active) - min(active) if active else 0.0
        checks.append(
            {
                "check": name,
                "panels": panels,
                "values_mm": values,
                "spread_mm": spread,
                "status": "PASS" if spread <= tolerance_mm else "FAIL",
                "compared_count_after_exemptions": len(active),
            }
        )

    for name, (left, bottom, panel_width, panel_height) in boxes.items():
        inside = (
            left >= -tolerance_mm
            and bottom >= -tolerance_mm
            and panel_width > 0
            and panel_height > 0
            and left + panel_width <= width + tolerance_mm
            and bottom + panel_height <= height + tolerance_mm
        )
        checks.append(
            {
                "check": "panel-within-canvas",
                "panels": [name],
                "status": "PASS" if inside else "FAIL",
            }
        )
    for direction, groups in (("row", row_groups or []), ("column", column_groups or [])):
        for group in groups:
            panels = list(group["panels"])
            if not panels or not set(panels).issubset(ids):
                raise ValueError("A comparison group must name known panels.")
            record("panel-width", panels, [boxes[name][2] for name in panels])
            record("panel-height", panels, [boxes[name][3] for name in panels])
            index = 1 if direction == "row" else 0
            record(
                "bottom-baseline" if direction == "row" else "left-edge",
                panels,
                [boxes[name][index] for name in panels],
            )
            ordered = sorted(panels, key=lambda name: boxes[name][0 if direction == "row" else 1])
            if len(ordered) > 2:
                axis, size = (0, 2) if direction == "row" else (1, 3)
                gaps = [
                    boxes[right][axis] - boxes[left][axis] - boxes[left][size]
                    for left, right in zip(ordered[:-1], ordered[1:], strict=True)
                ]
                record(
                    "horizontal-gutter" if direction == "row" else "vertical-gutter",
                    ordered[1:],
                    gaps,
                )
    if require_panel_labels:
        labels = {
            text.get_text().strip().rstrip(".)") for text in figure.texts if text.get_visible()
        }
        labels.update(
            text.get_text().strip().rstrip(".)")
            for ax in selected
            for text in ax.texts
            if text.get_visible()
        )
        for name in ids:
            checks.append(
                {
                    "check": "panel-label",
                    "panels": [name],
                    "status": "PASS" if name in labels else "FAIL",
                }
            )
    report = {
        "status": "FAIL" if any(row["status"] == "FAIL" for row in checks) else "PASS",
        "scope": (
            "Declared axes rectangles and groups only; "
            "annotation collisions and visual review are separate."
        ),
        "implementation": "repository_local_geometry_v1",
        "tolerance_mm": tolerance_mm,
        "canvas_mm": [width, height],
        "panels": boxes,
        "exemptions": exempt,
        "checks": checks,
    }
    if json_out is not None:
        _write_report(Path(json_out), report)
    if overlay_svg is not None:
        path = Path(overlay_svg)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">']
        for name, (x, y, w, h) in boxes.items():
            rows.append(
                f'<rect x="{x}" y="{height-y-h}" width="{w}" height="{h}" '
                'fill="none" stroke="red" stroke-width="0.2"/>'
            )
            rows.append(
                f'<text x="{x}" y="{height-y-h+2}" font-size="2">{escape(str(name))}</text>'
            )
        path.write_text("\n".join([*rows, "</svg>"]), encoding="utf-8")
    if strict and report["status"] == "FAIL":
        raise ValueError("Declared panel alignment failed; inspect the alignment report.")
    return report
