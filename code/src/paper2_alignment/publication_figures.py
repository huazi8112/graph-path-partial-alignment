"""科研图的版面、稳定配色和可追溯导出；不运行实验或调整输入数据。"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import platform
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.figure import Figure
from PIL import Image

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "figure_style.json"


@dataclass(frozen=True)
class FigureProfile:
    """最终排版尺寸采用mm，文字/线宽采用pt；预览分辨率采用dpi。"""

    name: str
    single_width_mm: float
    double_width_mm: float
    max_height_mm: float
    font_family: str
    min_font_pt: float
    max_font_pt: float
    body_font_pt: float
    tick_font_pt: float
    panel_font_pt: float
    line_width_pt: float
    preview_dpi: int
    submission_note: str


@dataclass(frozen=True)
class FigureCheck:
    """一项检查及其证据；WARNING表示未能自动认证或需要人工判断。"""

    code: str
    status: str
    detail: str
    evidence: str = ""


def load_profile(name: str = "nature_main", config_path: Path = DEFAULT_CONFIG) -> FigureProfile:
    """读取期刊配置，拒绝未知名称、非法尺寸或不支持的默认字号。"""
    data = json.loads(config_path.read_text(encoding="utf-8"))
    profile = FigureProfile(name=name, **data["profiles"][name])
    numeric = [
        profile.single_width_mm,
        profile.double_width_mm,
        profile.max_height_mm,
        profile.body_font_pt,
        profile.tick_font_pt,
        profile.line_width_pt,
        profile.preview_dpi,
    ]
    if not all(math.isfinite(value) and value > 0 for value in numeric):
        raise ValueError(
            "Profile dimensions, typography and resolution must be positive and finite."
        )
    if not (
        0 < profile.min_font_pt <= profile.tick_font_pt <= profile.max_font_pt
        and profile.min_font_pt <= profile.body_font_pt <= profile.max_font_pt
    ):
        raise ValueError("Body/tick fonts must be within the declared profile range.")
    return profile


def set_publication_style(profile: FigureProfile) -> None:
    """显式设置本进程样式；调用方可放在matplotlib.rc_context内避免向外传播。

    字体缺失时直接报错，不静默替换。其他期刊字号规则需扩展配置校验并验证。
    """
    font_manager.findfont(
        font_manager.FontProperties(family=profile.font_family), fallback_to_default=False
    )
    mpl.rcParams.update(
        {
            "font.family": profile.font_family,
            "font.size": profile.body_font_pt,
            "axes.labelsize": profile.body_font_pt,
            "axes.titlesize": profile.body_font_pt,
            "xtick.labelsize": profile.tick_font_pt,
            "ytick.labelsize": profile.tick_font_pt,
            "legend.fontsize": profile.tick_font_pt,
            "legend.title_fontsize": profile.tick_font_pt,
            "axes.linewidth": profile.line_width_pt,
            "lines.linewidth": profile.line_width_pt,
            "lines.markersize": 2.8,
            "xtick.major.width": profile.line_width_pt,
            "ytick.major.width": profile.line_width_pt,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "text.color": "black",
            "axes.labelcolor": "black",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.transparent": False,
        }
    )


def get_method_colors(methods: list[str], config_path: Path = DEFAULT_CONFIG) -> dict[str, str]:
    """返回固定方法颜色，顺序变化不重分配；未知方法必须先登记。"""
    mapping = json.loads(config_path.read_text(encoding="utf-8"))["method_colors"]
    missing = set(methods) - set(mapping)
    if missing:
        raise ValueError("Register colors for unknown methods: " + ", ".join(sorted(missing)))
    return {method: str(mapping[method]) for method in methods}


def validate_figure(figure: Figure, profile: FigureProfile) -> list[FigureCheck]:
    """检查可自动核实的版面属性；不推断统计正确性或生物含义。"""
    from matplotlib.text import Text

    checks: list[FigureCheck] = []
    width, height = figure.get_size_inches() * 25.4
    size_ok = 0 < width <= profile.double_width_mm + 0.1 and 0 < height <= profile.max_height_mm
    checks.append(
        FigureCheck(
            "physical_size",
            "PASS" if size_ok else "FAIL",
            f"{width:.3f} x {height:.3f} mm; profile={profile.name}",
        )
    )
    figure.canvas.draw()
    renderer_factory = getattr(figure.canvas, "get_renderer", None)
    renderer = renderer_factory() if renderer_factory is not None else None
    # Matplotlib可能为视野外刻度生成Text对象；它们不实际显示，不能误报裁切。
    outside_tick_ids: set[int] = set()
    for axis in figure.axes:
        for positions, labels, limits in [
            (axis.get_xticks(), axis.get_xticklabels(), axis.get_xlim()),
            (axis.get_yticks(), axis.get_yticklabels(), axis.get_ylim()),
        ]:
            lower, upper = sorted(limits)
            outside_tick_ids.update(
                id(label)
                for position, label in zip(positions, labels)
                if position < lower or position > upper
            )
    typography_errors, boundary_errors = [], []
    texts = [
        text
        for text in figure.findobj(match=Text)
        if isinstance(text, Text)
        and text.get_visible()
        and text.get_text().strip()
        and id(text) not in outside_tick_ids
    ]
    for text in texts:
        panel = text.get_gid() == "panel_label"
        point_size = float(text.get_fontsize())
        valid = (
            abs(point_size - profile.panel_font_pt) < 1e-6
            if panel
            else profile.min_font_pt <= point_size <= profile.max_font_pt
        )
        if panel:
            valid = valid and text.get_text().islower() and len(text.get_text()) == 1
            valid = valid and text.get_fontweight() in {"bold", 700}
        if not valid:
            typography_errors.append(text.get_text()[:40])
        if renderer is not None:
            bounds = text.get_window_extent(renderer)
            canvas = figure.bbox
            if (
                bounds.x0 < canvas.x0 - 1
                or bounds.y0 < canvas.y0 - 1
                or bounds.x1 > canvas.x1 + 1
                or bounds.y1 > canvas.y1 + 1
            ):
                boundary_errors.append(text.get_text()[:40])
    checks.append(
        FigureCheck(
            "font_sizes",
            "FAIL" if typography_errors else "PASS",
            "Invalid labels: " + repr(typography_errors),
        )
    )
    checks.append(
        FigureCheck(
            "text_canvas_bounds",
            "FAIL" if boundary_errors else "PASS" if renderer is not None else "WARNING",
            "Outside labels: " + repr(boundary_errors),
        )
    )
    colorbar_axes: set[int] = set()
    for axis in figure.axes:
        for artist in list(axis.images) + list(axis.collections):
            colorbar = getattr(artist, "colorbar", None)
            if colorbar is not None:
                colorbar_axes.add(id(colorbar.ax))
    missing_labels = []
    for index, axis in enumerate(figure.axes):
        has_labels = (
            bool(axis.get_xlabel() or axis.get_ylabel())
            if id(axis) in colorbar_axes
            else bool(axis.get_xlabel() and axis.get_ylabel())
        )
        if axis.axison and not has_labels:
            missing_labels.append(str(index))
    checks.append(
        FigureCheck(
            "axis_labels",
            "FAIL" if missing_labels else "PASS",
            "Axes requiring labels or explicit image-axis handling: " + repr(missing_labels),
        )
    )
    bad_lines = [
        line.get_linewidth()
        for axis in figure.axes
        for line in axis.lines
        if line.get_visible()
        and line.get_linestyle() not in {"None", "", " "}
        and not 0.25 <= line.get_linewidth() <= 1
    ]
    checks.append(FigureCheck("data_line_widths", "FAIL" if bad_lines else "PASS", repr(bad_lines)))
    bad_maps = []
    for axis in figure.axes:
        for artist in list(axis.images) + list(axis.collections):
            color_map = getattr(artist, "cmap", None)
            if color_map is not None and color_map.name in {
                "jet",
                "rainbow",
                "gist_rainbow",
                "hsv",
            }:
                bad_maps.append(color_map.name)
    checks.append(
        FigureCheck("continuous_colormaps", "FAIL" if bad_maps else "PASS", repr(bad_maps))
    )
    checks.append(
        FigureCheck(
            "human_review",
            "WARNING",
            "Review overlaps, legend occlusion, units, color semantics, statistics, "
            "spatial transforms and scientific interpretation at final size.",
        )
    )
    if any(axis.images for axis in figure.axes):
        checks.append(
            FigureCheck(
                "source_image_resolution",
                "WARNING",
                "Export dpi cannot prove source resolution; inspect source pixels and crops.",
            )
        )
    return checks


def file_digest(path: Path) -> str:
    """追溯文件字节身份，不据此判断数据生物学身份。"""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_publication_figure(
    figure: Figure,
    output_directory: Path,
    *,
    root: Path,
    figure_id: str,
    profile: FigureProfile,
    sources: list[Path],
    plot_script: Path,
    metadata: dict[str, Any],
    config_path: Path = DEFAULT_CONFIG,
    include_tiff: bool = False,
) -> Path:
    """导出PDF/SVG/PNG、来源与检查记录；输出目录存在时拒绝覆盖。

    sources必须是项目内实际输入；metadata显式记录统计单位、选择及变换。
    不复制大型输入；配置、脚本和数据按相对路径及SHA256绑定。
    传入数据内容不会被修改。任何失败产物留在新目录供检查。
    """
    from .figure_validation import validate_exported_files

    required = {
        "dataset_kind",
        "repeat_unit",
        "sample_size",
        "metrics",
        "statistics",
        "data_selection",
        "transforms",
        "axes_units",
        "caption",
    }
    if not required.issubset(metadata) or not sources:
        raise ValueError("Explicit data provenance and statistical metadata are required.")
    if not figure_id.startswith("fig_") or any(
        char not in "abcdefghijklmnopqrstuvwxyz0123456789_" for char in figure_id
    ):
        raise ValueError(
            "Use a stable fig_ identifier with lowercase ASCII, digits and underscores."
        )
    import project_runtime

    runtime_source = project_runtime.__file__
    if runtime_source is None:
        raise ValueError("The loaded runtime helper must have an actual source file.")
    root, output_directory = root.resolve(), output_directory.resolve()
    archived_paths = [
        plot_script,
        config_path,
        Path(__file__),
        Path(__file__).with_name("figure_validation.py"),
        Path(runtime_source),
    ]
    paths = sources + archived_paths
    if not output_directory.is_relative_to(root):
        raise ValueError("Output must remain inside the selected project.")
    for path in paths:
        if not path.resolve().is_relative_to(root) or not path.is_file():
            raise ValueError(
                "Source/code paths must be existing files inside the selected project."
            )
    output_directory.mkdir(parents=True, exist_ok=False)
    memory_checks = validate_figure(figure, profile)
    formats = ["pdf", "svg", "png"] + (["tiff"] if include_tiff else [])
    for extension in formats:
        temporary = output_directory / ("." + figure_id + "." + extension + ".tmp")
        figure.savefig(
            temporary,
            format=extension,
            dpi=profile.preview_dpi,
            facecolor="white",
            transparent=False,
            bbox_inches=None,
        )
        temporary.replace(output_directory / (figure_id + "." + extension))
    # PNG预览使用不透明RGB，保持已有像素与dpi，不做上采样。
    png = output_directory / (figure_id + ".png")
    with Image.open(png) as original:
        rgb = original.convert("RGB")
        rgb.save(png, dpi=(profile.preview_dpi, profile.preview_dpi))
    (output_directory / "caption.md").write_text(str(metadata["caption"]) + "\n", encoding="utf-8")
    with zipfile.ZipFile(
        output_directory / "code_and_style_snapshot.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for path in archived_paths:
            archive.write(path, path.resolve().relative_to(root).as_posix())
    checks = memory_checks + validate_exported_files(output_directory, figure_id, profile)
    statuses = [check.status for check in checks]
    overall = "FAIL" if "FAIL" in statuses else "WARNING" if "WARNING" in statuses else "PASS"
    manifest = {
        "schema_version": 1,
        "figure_id": figure_id,
        "profile": asdict(profile),
        "status": overall,
        "purpose": "Working archive and preview; manual/submission review required",
        "metadata": metadata,
        "sources": {
            path.resolve().relative_to(root).as_posix(): file_digest(path) for path in paths
        },
        "archived_sources": [
            path.resolve().relative_to(root).as_posix() for path in archived_paths
        ],
        "outputs": {
            path.name: file_digest(path) for path in output_directory.iterdir() if path.is_file()
        },
        "checks": [asdict(check) for check in checks],
        "software": {
            "python": platform.python_version(),
            **{
                name: importlib.metadata.version(name)
                for name in ["numpy", "matplotlib", "Pillow", "pypdf"]
            },
        },
    }
    manifest_path = output_directory / "figure_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return manifest_path
