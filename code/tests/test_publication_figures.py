from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import pytest

import project_runtime
from paper2_alignment import publication_figures as exporter
from paper2_alignment.figure_validation import preflight_manifest
from paper2_alignment.publication_figures import (
    get_method_colors,
    load_profile,
    save_publication_figure,
    set_publication_style,
    validate_figure,
)
from project_runtime import project_root

ROOT = project_root()


def _metadata() -> dict[str, Any]:
    return {
        "dataset_kind": "synthetic unit-test fixture",
        "repeat_unit": "fixture observation",
        "sample_size": 2,
        "metrics": "test quantity",
        "statistics": "no inference",
        "data_selection": "all fixture rows",
        "transforms": "none",
        "axes_units": "seconds and arbitrary test units",
        "caption": "Synthetic export test.",
    }


def test_method_colors_do_not_depend_on_order() -> None:
    forward = get_method_colors(["none", "directed"])
    reverse = get_method_colors(["directed", "none"])
    assert forward == reverse
    with pytest.raises(ValueError, match="Register colors"):
        get_method_colors(["unregistered_method"])


def test_invalid_labels_and_clipped_text_are_detected() -> None:
    profile = load_profile()
    with mpl.rc_context():
        set_publication_style(profile)
        figure, axis = plt.subplots(figsize=(89 / 25.4, 50 / 25.4))
        axis.text(2, 2, "outside", transform=axis.transAxes, fontsize=12)
        checks = {check.code: check.status for check in validate_figure(figure, profile)}
        plt.close(figure)
    assert checks["font_sizes"] == "FAIL"
    assert checks["text_canvas_bounds"] == "FAIL"
    assert checks["axis_labels"] == "FAIL"


def test_rainbow_heatmap_is_detected() -> None:
    profile = load_profile()
    with mpl.rc_context():
        set_publication_style(profile)
        figure, axis = plt.subplots(figsize=(89 / 25.4, 50 / 25.4))
        axis.imshow([[0, 1], [2, 3]], cmap="jet")
        checks = {check.code: check.status for check in validate_figure(figure, profile)}
        plt.close(figure)
    assert checks["continuous_colormaps"] == "FAIL"


def test_colorbar_requires_its_value_label_without_fake_second_axis_label() -> None:
    profile = load_profile()
    with mpl.rc_context():
        set_publication_style(profile)
        figure, axis = plt.subplots(figsize=(89 / 25.4, 65 / 25.4), layout="constrained")
        image = axis.imshow([[0, 1], [2, 3]], cmap="viridis")
        axis.set_xlabel("Column index")
        axis.set_ylabel("Row index")
        colorbar = figure.colorbar(image, ax=axis)
        colorbar.set_label("Value (a.u.)")
        checks = {check.code: check.status for check in validate_figure(figure, profile)}
        plt.close(figure)
    assert checks["axis_labels"] == "PASS"


def _isolated_export_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Copy only provenance dependencies into the external synthetic project."""
    source_module = tmp_path / "code/src/paper2_alignment/publication_figures.py"
    validation_module = source_module.with_name("figure_validation.py")
    runtime_module = tmp_path / "code/scripts/project_runtime.py"
    style = tmp_path / "code/configs/figure_style.json"
    for destination, original in (
        (source_module, Path(exporter.__file__)),
        (validation_module, Path(exporter.__file__).with_name("figure_validation.py")),
        (runtime_module, Path(project_runtime.__file__)),
        (style, exporter.DEFAULT_CONFIG),
    ):
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, destination)
    monkeypatch.setattr(exporter, "__file__", str(source_module))
    monkeypatch.setattr(project_runtime, "__file__", str(runtime_module))
    return style


def test_exports_preserve_text_dimensions_and_detect_changed_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    style = _isolated_export_sources(tmp_path, monkeypatch)
    _check_export_fixture(tmp_path, style)


def _check_export_fixture(tmp_path: Path, style: Path) -> None:
    profile = load_profile(config_path=style)
    source = tmp_path / "fixture.csv"
    source.write_text("time,value\n0,0\n1,1\n", encoding="utf-8")
    plot_script = tmp_path / "fixture_plot.py"
    plot_script.write_text("# Synthetic plot-code provenance fixture.\n", encoding="utf-8")
    with mpl.rc_context():
        set_publication_style(profile)
        figure, axis = plt.subplots(figsize=(89 / 25.4, 55 / 25.4), layout="constrained")
        axis.plot([0, 1], [0, 1])
        axis.set_xlabel("Time (s)")
        axis.set_ylabel("Test quantity (a.u.)")
        directory = tmp_path / "export"
        manifest = save_publication_figure(
            figure,
            directory,
            root=tmp_path,
            figure_id="fig_fixture",
            profile=profile,
            sources=[source],
            plot_script=plot_script,
            config_path=style,
            metadata=_metadata(),
        )
        with pytest.raises(FileExistsError):
            save_publication_figure(
                figure,
                directory,
                root=tmp_path,
                figure_id="fig_fixture",
                profile=profile,
                sources=[source],
                plot_script=plot_script,
                config_path=style,
                metadata=_metadata(),
            )
        plt.close(figure)
    report = json.loads(manifest.read_text(encoding="utf-8"))
    assert not [check for check in report["checks"] if check["status"] == "FAIL"]
    assert report["status"] == "WARNING"
    assert not [check for check in preflight_manifest(manifest, tmp_path) if check.status == "FAIL"]
    plot_script.write_text("# Deliberately changed fixture code.\n", encoding="utf-8")
    checks = preflight_manifest(manifest, tmp_path)
    assert any(check.code == "current_code_drift" and check.status == "WARNING" for check in checks)
    assert not [check for check in checks if check.status == "FAIL"]
    report["checks"].append({"code": "fixture_export_failure", "status": "FAIL"})
    manifest.write_text(json.dumps(report), encoding="utf-8")
    checks = preflight_manifest(manifest, tmp_path)
    assert any(
        check.code == "recorded_export_checks" and check.status == "FAIL" for check in checks
    )
    source.write_text("time,value\n0,0\n1,2\n", encoding="utf-8")
    checks = preflight_manifest(manifest, tmp_path)
    assert any(check.code == "source_identity" and check.status == "FAIL" for check in checks)


def test_provenance_is_required_before_export(tmp_path: Path) -> None:
    profile = load_profile()
    with mpl.rc_context():
        set_publication_style(profile)
        figure, _ = plt.subplots()
        with pytest.raises(ValueError, match="provenance"):
            save_publication_figure(
                figure,
                tmp_path / "invalid",
                root=ROOT,
                figure_id="fig_fixture",
                profile=profile,
                sources=[],
                plot_script=Path(__file__),
                metadata={},
            )
        plt.close(figure)


def test_external_output_root_archives_the_loaded_runtime_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Export real files when source/output share an ancestor without a code tree."""
    source_package = tmp_path / "source_package"
    source_module = source_package / "code/src/paper2_alignment/publication_figures.py"
    validation_module = source_module.with_name("figure_validation.py")
    runtime_module = source_package / "code/scripts/project_runtime.py"
    style = source_package / "code/configs/figure_style.json"
    for destination, original in (
        (source_module, Path(exporter.__file__)),
        (validation_module, Path(exporter.__file__).with_name("figure_validation.py")),
        (runtime_module, Path(project_runtime.__file__)),
        (style, exporter.DEFAULT_CONFIG),
    ):
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, destination)
    source = source_package / "fixture.csv"
    source.write_text("x,y\n0,0\n1,1\n", encoding="utf-8")
    plot = source_package / "fixture_plot.py"
    plot.write_text("# Synthetic plotted-source fixture.\n", encoding="utf-8")
    monkeypatch.setattr(exporter, "__file__", str(source_module))
    monkeypatch.setattr(project_runtime, "__file__", str(runtime_module))
    assert not (tmp_path / "code").exists()
    profile = load_profile(config_path=style)
    with mpl.rc_context():
        set_publication_style(profile)
        figure, axis = plt.subplots(figsize=(89 / 25.4, 55 / 25.4), layout="constrained")
        axis.plot([0, 1], [0, 1])
        axis.set_xlabel("Time (s)")
        axis.set_ylabel("Test quantity (a.u.)")
        try:
            manifest = save_publication_figure(
                figure,
                tmp_path / "outside_source/export",
                root=tmp_path,
                figure_id="fig_external",
                profile=profile,
                sources=[source],
                plot_script=plot,
                config_path=style,
                metadata=_metadata(),
            )
        finally:
            plt.close(figure)
    report = json.loads(manifest.read_text(encoding="utf-8"))
    relative_runtime = runtime_module.relative_to(tmp_path).as_posix()
    assert relative_runtime in report["archived_sources"]
    assert not any(check["status"] == "FAIL" for check in report["checks"])
    with zipfile.ZipFile(manifest.parent / "code_and_style_snapshot.zip") as archive:
        assert archive.read(relative_runtime) == runtime_module.read_bytes()
    assert all(
        (manifest.parent / ("fig_external." + suffix)).is_file() for suffix in ("pdf", "svg", "png")
    )
    assert not (tmp_path / "code").exists()
