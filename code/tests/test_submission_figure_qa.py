"""Synthetic geometry/PDF checks for the portable figure QA helpers."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
from matplotlib.figure import Figure

from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment
from figure_qa.portable_checks import collision_report, pdf_text_report


def _panels() -> Figure:
    figure = plt.figure(figsize=(4, 2))
    figure.add_axes((0.1, 0.2, 0.3, 0.6), label="a")
    figure.add_axes((0.6, 0.2, 0.3, 0.6), label="b")
    return figure


def test_declared_equal_panel_geometry_passes() -> None:
    figure = _panels()
    try:
        result = require_matplotlib_panel_alignment(figure, row_groups=[{"panels": ["a", "b"]}])
        assert result["status"] == "PASS"
        assert "annotation collisions" in result["scope"]
    finally:
        plt.close(figure)


def test_width_mismatch_writes_failure_before_raising(tmp_path: Path) -> None:
    figure = _panels()
    figure.axes[1].set_position((0.6, 0.2, 0.25, 0.6))
    report = tmp_path / "qa.json"
    try:
        with pytest.raises(ValueError, match="alignment"):
            require_matplotlib_panel_alignment(
                figure, row_groups=[{"panels": ["a", "b"]}], json_out=report
            )
        saved = json.loads(report.read_text())
        assert saved["status"] == "FAIL"
        assert any(
            row["check"] == "panel-width" and row["status"] == "FAIL" for row in saved["checks"]
        )
    finally:
        plt.close(figure)


def test_reasoned_width_exemption_does_not_exempt_baseline() -> None:
    figure = _panels()
    figure.axes[1].set_position((0.6, 0.3, 0.25, 0.6))
    try:
        result = require_matplotlib_panel_alignment(
            figure,
            row_groups=[{"panels": ["a", "b"]}],
            exemptions=[
                {"panels": ["b"], "checks": ["panel-width"], "reason": "Different modality aspect"}
            ],
            strict=False,
        )
        assert result["status"] == "FAIL"
        assert any(
            row["check"] == "bottom-baseline" and row["status"] == "FAIL"
            for row in result["checks"]
        )
    finally:
        plt.close(figure)


def test_panel_labels_are_checked_when_requested() -> None:
    figure = _panels()
    figure.text(0.1, 0.9, "a")
    try:
        with pytest.raises(ValueError, match="alignment"):
            require_matplotlib_panel_alignment(figure, require_panel_labels=True)
        figure.text(0.6, 0.9, "b")
        assert (
            require_matplotlib_panel_alignment(figure, require_panel_labels=True)["status"]
            == "PASS"
        )
    finally:
        plt.close(figure)


def test_unknown_panel_or_unreasoned_exemption_is_rejected() -> None:
    figure = _panels()
    try:
        with pytest.raises(ValueError, match="known panels"):
            require_matplotlib_panel_alignment(figure, row_groups=[{"panels": ["a", "missing"]}])
        with pytest.raises(ValueError, match="requires a reason"):
            require_matplotlib_panel_alignment(
                figure, exemptions=[{"panels": ["a"], "checks": ["panel-width"]}]
            )
    finally:
        plt.close(figure)


def _pdf(path: Path, sizes: list[float], overlap: bool = False) -> None:
    fitz = importlib.import_module("pymupdf")
    with fitz.open() as document:
        page = document.new_page(width=200, height=150)
        for index, size in enumerate(sizes):
            page.insert_text((20, 30 if overlap else 30 + index * 20), "Synthetic", fontsize=size)
        document.save(path)


def test_pdf_text_size_check_uses_actual_spans(tmp_path: Path) -> None:
    path = tmp_path / "font.pdf"
    _pdf(path, [8.0, 5.0])
    result = pdf_text_report(path, 6.5)
    assert result["status"] == "FAIL" and result["findings"]
    assert pdf_text_report(path, 4.0)["status"] == "PASS"


def test_collision_candidates_never_claim_full_visual_pass(tmp_path: Path) -> None:
    path = tmp_path / "overlap.pdf"
    _pdf(path, [8.0, 8.0], overlap=True)
    result = collision_report(path)
    assert result["status"] == "WARNING"
    assert result["text_overlap_candidates"] and result["visual_review_required"]
