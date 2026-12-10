# Source distribution omits embedded manuscript/caption prose; computation is retained.
"""Raise sealed figure text to 6.5 pt without replaying experiments or plot data.

The five selected PDFs contain one text trace per BT/ET object. A local affine
transform enlarges each undersized object about its own center. Every original
operator, image, path, font and character is retained. S11 is uniformly scaled
to 178 mm; no panel, axis, mark, label content or data value is redesigned.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime, project_root

ROOT = project_root()
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

import numpy as np  # noqa: E402
import pymupdf as fitz  # noqa: E402
from pypdf import PdfReader, PdfWriter  # noqa: E402
from pypdf.generic import ContentStream, FloatObject  # noqa: E402

from figure_qa.portable_checks import collision_report  # noqa: E402
from paper2_alignment.figure_validation import validate_exported_files  # noqa: E402
from paper2_alignment.publication_figures import file_digest, load_profile  # noqa: E402

FINAL = ROOT / "runs/quality/figure_set_finalization_004/manuscript/source/figures"
FIGURES = {
    "s1": (
        "redesigned/fig_s_workflow_control.pdf",
        "figure_one_redesign_007/supplementary_control",
    ),
    "s5": (
        "controlled_noise/retained_controls.pdf",
        "controlled_missingness_noise_001/retained_controls",
    ),
    "s6": (
        "revised_supplement/figure_04.pdf",
        "paper2_workflow_figures_001/release_004/figure_04",
    ),
    "s7": (
        "seven_main/fig_04.pdf",
        "paper2_seven_figure_experiments_001/publication_003/figure_04",
    ),
    "s11": (
        "aggregate_diagnostics/fig_xenium_exposure_coverage_counts.pdf",
        "natural_aggregate_diagnostics_001/publication/fig_xenium_exposure_coverage_counts",
    ),
}


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def text_value(trace: dict[str, Any]) -> str:
    return "".join(chr(char[0]) for char in trace["chars"])


def enlarge(source: Path, target: Path, key: str) -> dict[str, Any]:
    """Preserve all original PDF operators; insert text-only transformations.

    Coordinates are PDF points. A failed one-trace-per-object assertion aborts
    rather than guessing how to edit a compound mathematical text object.
    """
    reader = PdfReader(source)
    writer = PdfWriter()
    writer.add_page(reader.pages[0])
    page = writer.pages[0]
    content = ContentStream(page.get_contents(), writer)
    document = fitz.open(source)
    traces = document[0].get_texttrace()
    assert sum(op == b"BT" for _, op in content.operations) == len(traces)
    width = document[0].rect.width
    height = document[0].rect.height
    page_scale = (178 * 72 / 25.4) / width
    minimum = 6.50002 / page_scale
    matrix = fitz.Matrix(1, 1)
    stack: list[Any] = []
    operations = []
    index = 0
    factor = 1.0
    enlarged = 0
    offsets = []
    for operands, operator in content.operations:
        if operator == b"q":
            stack.append(matrix)
        elif operator == b"Q":
            matrix = stack.pop()
        elif operator == b"cm":
            matrix = fitz.Matrix(*map(float, operands)) * matrix
        if operator == b"BT":
            trace = traces[index]
            index += 1
            factor = max(1.0, minimum / trace["size"])
            offset = fitz.Point(0, 0)
            # Small label clearances compensate for larger type; no plot moves.
            if (
                key == "s5"
                and trace["bbox"][0] > 320
                and text_value(trace)
                in {"Restricted graph GW", "Native PASTE2", "Euclidean GW", "Partial FGW"}
                and 210 < trace["bbox"][1] < 340
            ):
                offset.x = 2.4
            if (
                key == "s11"
                and trace["bbox"][1] > 165
                and text_value(trace) in {"1 to 2", "2 to 1"}
            ):
                offset.y = 0.9
            offsets.append([offset.x, offset.y])
            if factor > 1:
                box = trace["bbox"]
                center = fitz.Point((box[0] + box[2]) / 2, height - (box[1] + box[3]) / 2)
                local = center * ~matrix
                local_delta = fitz.Point(
                    offset.x / page_scale, -offset.y / page_scale
                ) * ~fitz.Matrix(matrix.a, matrix.b, matrix.c, matrix.d, 0, 0)
                transform = [
                    factor,
                    0,
                    0,
                    factor,
                    (1 - factor) * local.x + local_delta.x,
                    (1 - factor) * local.y + local_delta.y,
                ]
                operations.extend([([], b"q"), ([FloatObject(x) for x in transform], b"cm")])
                enlarged += 1
        operations.append((operands, operator))
        if operator == b"ET" and factor > 1:
            operations.append(([], b"Q"))
    assert not stack
    # Filtering inserted operations recovers every original operator byte-for-byte
    # at the parsed operand level; graphics and text content are never rewritten.
    content.operations = operations
    page.replace_contents(content)
    page.scale_by(page_scale)
    writer.write(target)
    with fitz.open(target) as updated:
        after = updated[0].get_texttrace()
        assert [text_value(t) for t in traces] == [text_value(t) for t in after]
        assert len(document[0].get_drawings()) == len(updated[0].get_drawings())
        for old, new in zip(document[0].get_drawings(), updated[0].get_drawings()):
            np.testing.assert_allclose(
                np.asarray(old["rect"]) * page_scale, new["rect"], atol=0.0002, rtol=1e-6
            )
            for key in ["type", "fill_opacity", "stroke_opacity"]:
                assert old[key] == new[key], key
            for key in ["color", "fill"]:
                if old[key] is None:
                    assert new[key] is None
                else:
                    np.testing.assert_allclose(old[key], new[key], atol=1e-7, rtol=0)
        old_images = document[0].get_image_info(hashes=True)
        new_images = updated[0].get_image_info(hashes=True)
        assert [x["digest"] for x in old_images] == [x["digest"] for x in new_images]
        assert min(t["size"] for t in after) >= 6.5
        assert all("Arial" in t["font"] for t in after)
        centers = []
        for old, new, delta in zip(traces, after, offsets):
            a, b = np.array(old["bbox"]) * page_scale, np.array(new["bbox"])
            centers.append(float(np.max(np.abs((a[:2] + a[2:]) / 2 + delta - (b[:2] + b[2:]) / 2))))
        assert max(centers) < 0.01
        result = {
            "status": "PASS",
            "width_mm": updated[0].rect.width * 25.4 / 72,
            "height_mm": updated[0].rect.height * 25.4 / 72,
            "minimum_actual_pt": min(t["size"] for t in after),
            "text_objects": len(traces),
            "enlarged_objects": enlarged,
            "maximum_unplanned_text_center_shift_pt": max(centers),
            "label_clearance_offsets_pt": [delta for delta in offsets if any(delta)],
            "all_characters_unchanged": True,
            "drawing_objects": len(updated[0].get_drawings()),
            "drawing_geometry_and_colors_unchanged_except_uniform_page_scale": True,
            "embedded_image_pixels_unchanged": True,
            "page_scale": page_scale,
            "original_operators_retained": len(content.operations) - 3 * enlarged,
        }
    document.close()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="+", choices=list(FIGURES), default=list(FIGURES))
    args = parser.parse_args()

    for key in args.figures:
        relative, original = FIGURES[key]
        source = FINAL / relative
        historical = ROOT / "runs/figures/other" / original / "figure_manifest.json"
        base = json.loads(historical.read_text(encoding="utf-8"))
        old_pdf = historical.parent / (base["figure_id"] + ".pdf")
        assert file_digest(source) == file_digest(old_pdf)
        run = new_artifact_directory(ROOT, "figures", "supplement_" + key + "_typography")
        artwork = run / "artwork"
        artwork.mkdir()
        qa = run / "qa"
        qa.mkdir()
        figure_id = "fig_" + key
        target = artwork / (figure_id + ".pdf")
        identity = enlarge(source, target, key)
        with fitz.open(target) as document:
            page = document[0]
            svg = ET.fromstring(page.get_svg_image(text_as_path=False))
            svg.set("width", "178mm")
            svg.set("height", f"{identity['height_mm']:.8f}mm")
            for item in svg.iter():
                if "font-family" in item.attrib:
                    assert "Arial" in item.attrib["font-family"]
                    item.set("font-family", "Arial")
            ET.ElementTree(svg).write(artwork / (figure_id + ".svg"), encoding="utf-8")
            page.get_pixmap(dpi=450).save(artwork / (figure_id + ".png"))
            page.get_pixmap(dpi=180).save(run / "figure_preview.png")
        profile = replace(
            load_profile(),
            double_width_mm=178,
            max_height_mm=225,
            min_font_pt=6.5,
            preview_dpi=450,
        )
        checks = validate_exported_files(artwork, figure_id, profile)
        assert not [c for c in checks if c.status == "FAIL"], checks
        sources = {
            p.relative_to(ROOT).as_posix(): file_digest(p)
            for p in [source, historical, Path(__file__)]
        }
        manifest = {
            "schema_version": 1,
            "figure_id": figure_id,
            "profile": asdict(profile),
            "status": "WARNING",
            "purpose": "Typography-only supplementary revision; manual review required",
            "metadata": base["metadata"],
            "sources": sources,
            "outputs": {p.name: file_digest(p) for p in artwork.iterdir()},
            "checks": [asdict(c) for c in checks],
        }
        write(artwork / "figure_manifest.json", manifest)
        write(run / "source_identity.json", {"sources": sources, "identity": identity})
        raw = collision_report(target)
        write(qa / "collision_word_boxes.json", raw)
        write(
            qa / "results.json",
            {
                "identity": identity,
                "text_box_check": raw["status"],
                "text_overlap_candidates": len(raw["text_overlap_candidates"]),
                "coverage": raw["scope"],
                "manual_review": "PENDING",
            },
        )
        (run / "caption.md").write_text(base["metadata"]["caption"] + "\n", encoding="utf-8")
        (run / "review_notes.md").write_text(
            "",
            encoding="utf-8",
        )
        print(
            json.dumps(
                {
                    "run": str(run.relative_to(ROOT)),
                    "identity": identity,
                    "collisions": raw["status"],
                }
            )
        )


if __name__ == "__main__":
    main()
