"""Small local source/PDF checks with explicit, limited coverage.

These checks are independent of editor skills. Candidate overlaps require visual
review; they are never promoted to a proof that a figure has no collisions.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
from pathlib import Path
from typing import Any


def source_report(path: Path) -> dict[str, Any]:
    """Parse a plotting source and report embedded private absolute paths."""
    content = path.read_text(encoding="utf-8-sig")
    ast.parse(content, filename=path.name)
    locations = [
        content.count("\n", 0, match.start()) + 1
        for match in re.finditer(r"(?i)[A-Z]:[\\/]+Users[\\/]+[A-Za-z0-9_.-]+", content)
    ]
    return {
        "status": "FAIL" if locations else "PASS",
        "scope": (
            "Python syntax and personal absolute-path patterns only; "
            "no scientific or runtime certification."
        ),
        "private_path_lines": locations,
    }


def pdf_text_report(path: Path, minimum_pt: float) -> dict[str, Any]:
    """Check extractable PDF text sizes and page containment using PyMuPDF."""
    if minimum_pt <= 0:
        raise ValueError("Minimum font size must be positive.")
    fitz = importlib.import_module("pymupdf")
    findings = []
    count = 0
    with fitz.open(path) as document:
        for page in document:
            for block in page.get_text("dict")["blocks"]:
                for line in block.get("lines", []):
                    for span in line["spans"]:
                        if not span["text"].strip():
                            continue
                        count += 1
                        box = fitz.Rect(span["bbox"])
                        if float(span["size"]) < minimum_pt - 0.05:
                            findings.append(
                                {
                                    "page": page.number + 1,
                                    "check": "minimum-font-size",
                                    "size_pt": float(span["size"]),
                                    "bbox": list(box),
                                }
                            )
                        if not page.rect.contains(box):
                            findings.append(
                                {
                                    "page": page.number + 1,
                                    "check": "text-within-page",
                                    "bbox": list(box),
                                }
                            )
    return {
        "status": "PASS" if count and not findings else "FAIL",
        "scope": (
            "Extractable span sizes and page bounds; mathematical scripts may need "
            "a documented exception; font embedding is checked separately."
        ),
        "text_spans": count,
        "minimum_pt": minimum_pt,
        "findings": findings,
    }


def collision_report(path: Path) -> dict[str, Any]:
    """Report text-box overlap candidates; drawings and raster collisions are not covered."""
    fitz = importlib.import_module("pymupdf")
    outside = []
    candidates = []
    word_count = 0
    with fitz.open(path) as document:
        for page in document:
            words = page.get_text("words")
            word_count += len(words)
            for index, first in enumerate(words):
                box = fitz.Rect(first[:4])
                if not page.rect.contains(box):
                    outside.append(
                        {"page": page.number + 1, "word_index": index, "bbox": list(box)}
                    )
                for other, second in enumerate(words[index + 1 :], index + 1):
                    intersection = box & fitz.Rect(second[:4])
                    if (
                        not intersection.is_empty
                        and intersection.width > 0.5
                        and intersection.height > 0.5
                    ):
                        candidates.append(
                            {
                                "page": page.number + 1,
                                "word_indices": [index, other],
                                "intersection_pt": list(intersection),
                            }
                        )
    return {
        "status": "FAIL" if outside or not word_count else "WARNING",
        "scope": (
            "Extractable word bounds and pairwise overlap candidates only. Visual review "
            "of labels, drawings, legends and raster content is required even when no "
            "text overlap is detected."
        ),
        "extractable_words": word_count,
        "outside_page": outside,
        "text_overlap_candidates": candidates,
        "visual_review_required": True,
    }


def emit(report: dict[str, Any], output: Path | None = None) -> int:
    """Print a JSON report and return failure only for an actual failed check."""
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    return int(report["status"] == "FAIL")
