"""Independent contract checks for public initialization, identity seals and source isolation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

import frozen_runtime
from workflow_initialization import initialize_task, seal_directory


@pytest.fixture
def public_package(tmp_path: Path) -> Path:
    package = tmp_path / "package"
    (package / "code/configs").mkdir(parents=True)
    (package / "code/scripts").mkdir()
    (package / "code/scripts/producer.py").write_text("# producer\n", encoding="utf-8")
    (package / "code/configs/design.json").write_text('{"mass": 0.75}', encoding="utf-8")
    tasks = {
        "direct": {
            "entrypoint": "code/scripts/producer.py",
            "adapter": "direct",
            "run_directory": "runs/research/example_001",
            "configurations": ["code/configs/design.json"],
            "stages": [{"name": "fit", "arguments": []}],
        },
        "frozen": {
            "entrypoint": "code/scripts/producer.py",
            "adapter": "frozen",
            "run_directory": "runs/quality/frozen_001",
            "configurations": ["code/configs/design.json"],
        },
    }
    (package / "code/configs/reproduction_tasks.json").write_text(
        json.dumps({"tasks": tasks}), encoding="utf-8"
    )
    return package


def test_new_run_binds_actual_config_without_invented_review(public_package: Path) -> None:
    run = initialize_task(public_package, "direct")
    metadata = json.loads((run / "run_metadata.json").read_text("utf-8"))
    binding = json.loads((run / "initialization.json").read_text("utf-8"))
    assert metadata["sequence"] == 1
    assert metadata["directory"] == "runs/research/example_001"
    assert binding["configurations"]["code/configs/design.json"] == {"mass": 0.75}
    assert binding["current_source_and_config_sha256"]["code/configs/design.json"] == (
        hashlib.sha256(b'{"mass": 0.75}').hexdigest()
    )
    assert binding["review_status"] == "not_performed_by_initializer"
    assert binding["historical_preregistration_claimed"] is False
    assert not (run / "effective_config.json").exists()
    assert not (run / "results.json").exists()
    before = (run / "protocol.md").read_bytes()
    with pytest.raises(FileExistsError):
        initialize_task(public_package, "direct")
    assert (run / "protocol.md").read_bytes() == before


def test_missing_config_fails_before_run_creation(public_package: Path) -> None:
    (public_package / "code/configs/design.json").unlink()
    with pytest.raises(FileNotFoundError):
        initialize_task(public_package, "direct")
    assert not (public_package / "runs").exists()


def test_direct_task_cannot_silently_redirect_root(public_package: Path, tmp_path: Path) -> None:
    output = tmp_path / "external"
    with pytest.raises(ValueError, match="Direct"):
        initialize_task(public_package, "direct", output)
    assert not output.exists()


def test_frozen_init_writes_only_selected_output_root(public_package: Path, tmp_path: Path) -> None:
    output = tmp_path / "external"
    run = initialize_task(public_package, "frozen", output)
    assert run == output / "runs/quality/frozen_001"
    assert not (public_package / "runs").exists()
    assert json.loads((run / "initialization.json").read_text("utf-8"))["task"] == "frozen"


def test_seal_hashes_actual_bytes_and_excludes_append_only_logs(tmp_path: Path) -> None:
    (tmp_path / "values.csv").write_bytes(b"x\n1\n")
    (tmp_path / "execution.log").write_text("running", encoding="utf-8")
    sealed = seal_directory(tmp_path)
    assert sealed == {"values.csv": hashlib.sha256(b"x\n1\n").hexdigest()}
    assert (tmp_path / "SHA256SUMS.txt").read_text("utf-8") == (
        hashlib.sha256(b"x\n1\n").hexdigest() + "  values.csv\n"
    )
    with pytest.raises(FileExistsError):
        seal_directory(tmp_path)


def test_seal_extension_rejects_tampering_before_rewriting_identity(tmp_path: Path) -> None:
    values = tmp_path / "values.csv"
    values.write_bytes(b"original")
    seal_directory(tmp_path)
    before = (tmp_path / "sha256_manifest.json").read_bytes()
    values.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        seal_directory(tmp_path, extend=True)
    assert (tmp_path / "sha256_manifest.json").read_bytes() == before


def test_seal_can_add_genuinely_new_stage_outputs(tmp_path: Path) -> None:
    (tmp_path / "input.json").write_bytes(b"input")
    original = seal_directory(tmp_path)
    (tmp_path / "prediction.npz").write_bytes(b"prediction fixture")
    extended = seal_directory(tmp_path, extend=True)
    assert extended["input.json"] == original["input.json"]
    assert extended["prediction.npz"] == hashlib.sha256(b"prediction fixture").hexdigest()


def test_seal_keeps_nested_input_manifest_even_under_local_output_parent(tmp_path: Path) -> None:
    run = tmp_path / ".local/run"
    (run / "inputs").mkdir(parents=True)
    nested = run / "inputs/sha256_manifest.json"
    nested.write_bytes(b'{"binding": "scientific input"}')
    sealed = seal_directory(run)
    assert sealed == {
        "inputs/sha256_manifest.json": hashlib.sha256(nested.read_bytes()).hexdigest()
    }


def test_fresh_source_seal_resolves_submission_source_before_old_resource(
    public_package: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (public_package / "pyproject.toml").touch()
    (public_package / "code/src").mkdir()
    resources = tmp_path / "resources"
    logical = "runs/quality/example_001/producer.py"
    old_source = resources / logical
    old_source.parent.mkdir(parents=True)
    old_source.write_text("old unreviewed source", encoding="utf-8")
    monkeypatch.setattr(
        frozen_runtime, "__file__", str(public_package / "code/scripts/frozen_runtime.py")
    )
    monkeypatch.setattr(frozen_runtime, "SOURCE_FILES", {logical: "code/scripts/producer.py"})
    monkeypatch.setenv("PAPER_RESOURCE_ROOT", str(resources))
    monkeypatch.delenv("PAPER_OUTPUT_ROOT", raising=False)
    actual = frozen_runtime.input_path(public_package / logical)
    assert actual == public_package / "code/scripts/producer.py"
    assert actual.read_text("utf-8") == "# producer\n"
