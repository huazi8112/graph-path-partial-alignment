"""Path isolation and missing-resource regressions, without running experiments."""

from __future__ import annotations

from pathlib import Path

import pytest

import frozen_runtime as runtime


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "package"
    (root / "code/src").mkdir(parents=True)
    (root / "code/scripts/frozen/example").mkdir(parents=True)
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    helper = root / "code/scripts/frozen_runtime.py"
    helper.touch()
    source = root / "code/scripts/frozen/example/verify.py"
    source.touch()
    monkeypatch.setattr(runtime, "__file__", str(helper))
    monkeypatch.setattr(
        runtime, "RUN_DIRECTORIES", {"example/verify.py": "runs/quality/example_001"}
    )
    monkeypatch.setattr(
        runtime,
        "SOURCE_FILES",
        {"runs/quality/example_001/verify.py": "code/scripts/frozen/example/verify.py"},
    )
    for name in (
        "PAPER_RESOURCE_ROOT",
        "PAPER_OUTPUT_ROOT",
        "PAPER_FROZEN_CONFIG",
        "PAPER_FROZEN_TASK",
    ):
        monkeypatch.delenv(name, raising=False)
    return root


def test_default_roots_are_inside_selected_package(package: Path) -> None:
    source = package / "code/scripts/frozen/example/verify.py"
    context = runtime.bootstrap(source)
    assert context.package == context.output_root == context.resource_root == package
    assert context.run_directory() == package / "runs/quality/example_001"
    assert not context.run_directory().exists()


def test_incomplete_nested_package_cannot_fall_back_to_outer_project(package: Path) -> None:
    nested = package / "nested"
    nested.mkdir()
    (nested / "pyproject.toml").touch()
    with pytest.raises(FileNotFoundError, match="nearest package"):
        runtime.package_root(nested / "code/scripts/task.py")


def test_outer_project_input_is_never_used_implicitly(package: Path) -> None:
    outer = package.parent / "data/raw/observation.csv"
    outer.parent.mkdir(parents=True)
    outer.write_text("fixture", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="not bundled"):
        runtime.input_path(package / "data/raw/observation.csv")


def test_explicit_resources_are_read_but_outputs_stay_separate(
    package: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resources = tmp_path / "resources"
    existing = resources / "runs/quality/example_001/scores.csv"
    existing.parent.mkdir(parents=True)
    existing.write_text("fixture", encoding="utf-8")
    output = tmp_path / "new_output"
    monkeypatch.setenv("PAPER_RESOURCE_ROOT", str(resources))
    monkeypatch.setenv("PAPER_OUTPUT_ROOT", str(output))
    context = runtime.bootstrap(package / "code/scripts/frozen/example/verify.py")
    assert runtime.input_path(context.run_directory() / "scores.csv") == existing
    context.prepare_output()
    assert context.run_directory().is_dir()
    assert not (existing.parent / "verification.json").exists()


def test_shipped_configuration_is_read_from_config_group(package: Path) -> None:
    config = package / "code/configs/frozen/example/config.json"
    config.parent.mkdir(parents=True)
    config.write_text('{"mass": 0.75}', encoding="utf-8")
    assert runtime.input_path(package / "runs/quality/example_001/config.json") == config


def test_explicit_configuration_overrides_only_selected_task(
    package: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "chosen.json"
    config.write_text('{"mass": 0.5}', encoding="utf-8")
    monkeypatch.setenv("PAPER_FROZEN_CONFIG", str(config))
    monkeypatch.setenv("PAPER_FROZEN_TASK", "example/verify.py")
    assert runtime.input_path(package / "runs/quality/example_001/config.json") == config


def test_historical_source_is_loaded_from_code_group(package: Path) -> None:
    assert runtime.source_file(package / "runs/quality/example_001/verify.py") == (
        package / "code/scripts/frozen/example/verify.py"
    )


def test_optional_input_absence_remains_false(package: Path) -> None:
    absent = package / "runs/quality/example_001/missing.json"
    assert not runtime.input_exists(absent)
    assert runtime.optional_input(absent) == absent


def test_task_path_cannot_escape_source_group(package: Path) -> None:
    context = runtime.bootstrap(package / "code/scripts/frozen/example/verify.py")
    with pytest.raises(ValueError, match="escapes"):
        context.source_group("../../../../../outside")


def test_resource_glob_preserves_logical_seal_addresses(
    package: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resources = tmp_path / "resources"
    actual = resources / "runs/quality/example_001/inputs"
    actual.mkdir(parents=True)
    (actual / "first.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("PAPER_RESOURCE_ROOT", str(resources))
    logical = package / "runs/quality/example_001/inputs"
    paths = list(runtime.input_glob(logical, "*.json"))
    assert paths == [logical / "first.json"]
    assert paths[0].relative_to(package).as_posix().startswith("runs/")
    assert runtime.input_path(paths[0]).read_text(encoding="utf-8") == "{}"


def test_config_override_applies_to_every_entrypoint_in_one_run(
    package: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        runtime,
        "RUN_DIRECTORIES",
        {
            "example/prepare.py": "runs/quality/example_001",
            "example/verify.py": "runs/quality/example_001",
        },
    )
    supplied = tmp_path / "custom.json"
    supplied.write_text("{}", encoding="utf-8")
    monkeypatch.setenv("PAPER_FROZEN_TASK", "example/verify.py")
    monkeypatch.setenv("PAPER_FROZEN_CONFIG", str(supplied))
    assert runtime.input_path(package / "runs/quality/example_001/config.json") == supplied


def test_fresh_output_configuration_precedes_the_shipped_fallback(
    package: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    template = package / "code/configs/frozen/example/effective_config.json"
    template.parent.mkdir(parents=True)
    template.write_text('{"origin":"template"}', encoding="utf-8")
    output = tmp_path / "fresh"
    actual = output / "runs/quality/example_001/effective_config.json"
    actual.parent.mkdir(parents=True)
    actual.write_text('{"origin":"actual_preparation"}', encoding="utf-8")
    monkeypatch.setenv("PAPER_OUTPUT_ROOT", str(output))
    assert runtime.input_path(actual) == actual
    assert runtime.input_path(package / "runs/quality/example_001/effective_config.json") == actual


def test_explicit_effective_config_then_output_then_resource_precede_template(
    package: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    template = package / "code/configs/frozen/example/effective_config.json"
    template.parent.mkdir(parents=True)
    template.write_text('{"origin":"template"}', encoding="utf-8")
    resources = tmp_path / "resources"
    stored = resources / "runs/quality/example_001/effective_config.json"
    stored.parent.mkdir(parents=True)
    stored.write_text('{"origin":"resource"}', encoding="utf-8")
    output = tmp_path / "outputs"
    monkeypatch.setenv("PAPER_RESOURCE_ROOT", str(resources))
    monkeypatch.setenv("PAPER_OUTPUT_ROOT", str(output))
    logical = output / "runs/quality/example_001/effective_config.json"
    assert runtime.input_path(logical) == stored
    logical.parent.mkdir(parents=True)
    logical.write_text('{"origin":"fresh"}', encoding="utf-8")
    assert runtime.input_path(logical) == logical
    chosen = tmp_path / "explicit.json"
    chosen.write_text('{"origin":"explicit"}', encoding="utf-8")
    monkeypatch.setenv("PAPER_FROZEN_CONFIG", str(chosen))
    monkeypatch.setenv("PAPER_FROZEN_TASK", "example/verify.py")
    assert runtime.input_path(logical) == chosen


@pytest.mark.parametrize("shadow", ["package", "output", "resource"])
def test_initialization_seed_cannot_be_shadowed_by_existing_different_config(
    package: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shadow: str
) -> None:
    """Initialization compares destination bytes against the independent shipped seed."""
    template = package / "code/configs/frozen/example/config.json"
    template.parent.mkdir(parents=True)
    template.write_bytes(b'{"origin":"initialization_seed"}\n')
    output, resource = tmp_path / "output", tmp_path / "resource"
    roots = {"package": package, "output": output, "resource": resource}
    existing = roots[shadow] / "runs/quality/example_001/config.json"
    existing.parent.mkdir(parents=True)
    different = b'{"origin":"conflicting_destination"}\n'
    existing.write_bytes(different)
    monkeypatch.setenv("PAPER_OUTPUT_ROOT", str(output))
    monkeypatch.setenv("PAPER_RESOURCE_ROOT", str(resource))
    logical = (package if shadow == "package" else output) / "runs/quality/example_001/config.json"
    assert runtime.input_path(logical) == template
    assert existing.read_bytes() == different
    chosen = tmp_path / "chosen.json"
    chosen.write_bytes(b'{"origin":"explicit_choice"}\n')
    monkeypatch.setenv("PAPER_FROZEN_CONFIG", str(chosen))
    monkeypatch.setenv("PAPER_FROZEN_TASK", "example/verify.py")
    assert runtime.input_path(logical) == chosen
