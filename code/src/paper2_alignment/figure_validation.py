"""检查真实导出文件，不以扩展名或保存参数代替文件内容验证。"""

from __future__ import annotations

import hashlib
import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image
from pypdf import PdfReader

from .publication_figures import FigureCheck, FigureProfile, file_digest
from .run_paths import resolve_project_path


def pdf_font_checks(resources: Any) -> list[tuple[str, bool, bool]]:
    """读取字体描述符，返回名称、嵌入状态及是否Type3；递归检查Form资源。"""
    found = []
    resources = resources.get_object()
    font_resources = resources["/Font"] if "/Font" in resources else {}
    for reference in font_resources.values():
        font = reference.get_object()
        name = str(font.get("/BaseFont", "unknown"))
        descriptor = font.get("/FontDescriptor")
        if descriptor is None and font.get("/DescendantFonts"):
            descriptor = font["/DescendantFonts"][0].get_object().get("/FontDescriptor")
        descriptor = descriptor.get_object() if descriptor is not None else {}
        embedded = any(key in descriptor for key in ["/FontFile", "/FontFile2", "/FontFile3"])
        found.append((name, embedded, font.get("/Subtype") == "/Type3"))
    xobjects = resources["/XObject"] if "/XObject" in resources else {}
    for reference in xobjects.values():
        item = reference.get_object()
        if item.get("/Subtype") == "/Form" and "/Resources" in item:
            found.extend(pdf_font_checks(item["/Resources"]))
    return found


def svg_length_mm(value: str) -> float:
    """解析SVG物理单位；不带单位按CSS像素96 dpi解释。"""
    match = re.fullmatch(r"([0-9.]+)(pt|mm|cm|in|px)?", value)
    if match is None:
        raise ValueError("Unrecognized SVG dimension: " + value)
    factors = {"pt": 25.4 / 72, "mm": 1, "cm": 10, "in": 25.4, "px": 25.4 / 96}
    return float(match[1]) * factors[match[2] or "px"]


def validate_exported_files(
    directory: Path, figure_id: str, profile: FigureProfile
) -> list[FigureCheck]:
    """检查PDF字体/文字、SVG文本与尺寸、PNG实际像素和dpi；异常逐项记FAIL。"""
    checks = []
    pdf_width = pdf_height = None
    try:
        path = directory / (figure_id + ".pdf")
        reader = PdfReader(path)
        page = reader.pages[0]
        pdf_width = float(page.mediabox.width) * 25.4 / 72
        pdf_height = float(page.mediabox.height) * 25.4 / 72
        size_ok = (
            len(reader.pages) == 1
            and 0 < pdf_width <= profile.double_width_mm + 0.1
            and 0 < pdf_height <= profile.max_height_mm
        )
        checks.append(
            FigureCheck(
                "pdf_size",
                "PASS" if size_ok else "FAIL",
                f"{pdf_width:.3f} x {pdf_height:.3f} mm",
                path.name,
            )
        )
        fonts = pdf_font_checks(page["/Resources"])
        valid = bool(fonts) and all(embedded and not type3 for _, embedded, type3 in fonts)
        checks.append(
            FigureCheck("pdf_embedded_fonts", "PASS" if valid else "FAIL", repr(fonts), path.name)
        )
        family = profile.font_family.lower()
        matches = bool(fonts) and all(family in name.lower() for name, _, _ in fonts)
        checks.append(
            FigureCheck(
                "pdf_font_family",
                "PASS" if matches else "WARNING",
                "Actual font names: " + repr([name for name, _, _ in fonts]),
                path.name,
            )
        )
        text_present = bool((page.extract_text() or "").strip())
        checks.append(
            FigureCheck(
                "pdf_extractable_text",
                "PASS" if text_present else "FAIL",
                "Text extraction is a content check, not an editor round-trip guarantee.",
                path.name,
            )
        )
    except Exception as error:
        checks.append(FigureCheck("pdf_read", "FAIL", type(error).__name__ + ": " + str(error)))
    try:
        path = directory / (figure_id + ".svg")
        svg = ET.parse(path).getroot()
        texts = svg.findall(".//{http://www.w3.org/2000/svg}text")
        width, height = svg_length_mm(svg.attrib["width"]), svg_length_mm(svg.attrib["height"])
        size_ok = (
            pdf_width is not None
            and pdf_height is not None
            and abs(width - pdf_width) < 0.1
            and abs(height - pdf_height) < 0.1
        )
        checks.append(
            FigureCheck(
                "svg_editable_text",
                "PASS" if texts else "FAIL",
                f"{len(texts)} text nodes",
                path.name,
            )
        )
        checks.append(
            FigureCheck(
                "svg_size",
                "PASS" if size_ok else "FAIL",
                f"{width:.3f} x {height:.3f} mm",
                path.name,
            )
        )
        external = [
            value
            for element in svg.iter()
            for key, value in element.attrib.items()
            if key.endswith("href") and not value.startswith(("#", "data:"))
        ]
        checks.append(
            FigureCheck(
                "svg_embedded_assets",
                "FAIL" if external else "PASS",
                "External linked assets: " + repr(external),
                path.name,
            )
        )
    except Exception as error:
        checks.append(FigureCheck("svg_read", "FAIL", type(error).__name__ + ": " + str(error)))
    try:
        path = directory / (figure_id + ".png")
        with Image.open(path) as image:
            image.load()
            dpi = image.info.get("dpi", (0, 0))
            resolution_ok = min(dpi) >= profile.preview_dpi - 1
            size_ok = (
                pdf_width is not None
                and pdf_height is not None
                and min(dpi) > 0
                and abs(image.width / dpi[0] * 25.4 - pdf_width) < 0.2
                and abs(image.height / dpi[1] * 25.4 - pdf_height) < 0.2
            )
            valid = image.format == "PNG" and image.mode in {"RGB", "RGBA"}
            checks.append(
                FigureCheck(
                    "png_content",
                    "PASS" if valid else "FAIL",
                    f"{image.format}; {image.mode}; {image.size}",
                    path.name,
                )
            )
            checks.append(
                FigureCheck(
                    "png_resolution",
                    "PASS" if resolution_ok and size_ok else "FAIL",
                    f"dpi={dpi}; matches physical size={size_ok}",
                    path.name,
                )
            )
    except Exception as error:
        checks.append(FigureCheck("png_read", "FAIL", type(error).__name__ + ": " + str(error)))
    return checks


def preflight_manifest(manifest_path: Path, root: Path) -> list[FigureCheck]:
    """重新读取实际文件与哈希；不重绘、不改变源实验数据或旧检查记录。"""
    root = root.resolve()
    manifest_path = resolve_project_path(root, manifest_path)
    if not manifest_path.is_relative_to(root):
        raise ValueError("Manifest must be inside the selected project.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    profile = FigureProfile(**manifest["profile"])
    checks = validate_exported_files(manifest_path.parent, manifest["figure_id"], profile)
    failed_at_export = [item["code"] for item in manifest["checks"] if item["status"] == "FAIL"]
    checks.append(
        FigureCheck(
            "recorded_export_checks",
            "FAIL" if failed_at_export else "PASS",
            "Export-time checks, not rerun: " + repr(failed_at_export),
        )
    )
    for relative, expected in manifest["sources"].items():
        path = resolve_project_path(root, relative)
        valid = path.is_relative_to(root) and path.is_file() and file_digest(path) == expected
        if not valid and relative in manifest.get("archived_sources", []):
            try:
                archive_path = manifest_path.parent / "code_and_style_snapshot.zip"
                with zipfile.ZipFile(archive_path) as archive:
                    valid = hashlib.sha256(archive.read(relative)).hexdigest() == expected
                checks.append(
                    FigureCheck(
                        "current_code_drift",
                        "WARNING",
                        "Checking retained original code/config: " + relative,
                    )
                )
            except (OSError, KeyError, zipfile.BadZipFile) as error:
                checks.append(FigureCheck("archived_source_read", "FAIL", str(error)))
        checks.append(FigureCheck("source_identity", "PASS" if valid else "FAIL", relative))
    for name, expected in manifest["outputs"].items():
        path = (manifest_path.parent / name).resolve()
        valid = (
            path.parent == manifest_path.parent and path.is_file() and file_digest(path) == expected
        )
        checks.append(FigureCheck("output_identity", "PASS" if valid else "FAIL", name))
    checks.append(
        FigureCheck(
            "manual_semantic_review",
            "WARNING",
            "Human review and target journal verification remain required; see caption and guide.",
        )
    )
    return checks
