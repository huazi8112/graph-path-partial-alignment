"""Check cache ownership across import-time setup and real child processes."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
import reproduce

from project_runtime import cache_root_from_arguments, prepare_runtime, sha256


def clean_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove inherited cache selectors without changing system settings."""
    for key in ("PAPER2_CACHE_ROOT", "PAPER_OUTPUT_ROOT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(sys, "argv", ["fixture.py"])


def test_explicit_cache_survives_nested_setup_for_different_source_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_runtime(monkeypatch)
    selected = tmp_path / "external_cache"
    monkeypatch.setenv("PAPER2_CACHE_ROOT", str(selected))
    # Capture process environment writes so the fixture cannot leak to later tests.
    monkeypatch.setattr(os, "environ", dict(os.environ))
    for source in (tmp_path / "source_a", tmp_path / "source_b"):
        prepare_runtime(source)
        assert not source.exists()
        for key in (
            "TEMP",
            "TMP",
            "TMPDIR",
            "MPLCONFIGDIR",
            "BLACK_CACHE_DIR",
            "MYPY_CACHE_DIR",
            "XDG_CACHE_HOME",
        ):
            assert Path(os.environ[key]).is_relative_to(selected)
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert os.environ["POT_BACKEND_DISABLE_PYTORCH"] == "1"


@pytest.mark.parametrize("value", ["", "relative/cache"])
def test_invalid_explicit_cache_fails_before_creating_a_source_directory(
    value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_runtime(monkeypatch)
    monkeypatch.setenv("PAPER2_CACHE_ROOT", value)
    with pytest.raises(ValueError, match="absolute"):
        prepare_runtime(tmp_path / "source")
    assert not (tmp_path / "source").exists()


def test_output_directory_cache_does_not_reserve_the_new_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_runtime(monkeypatch)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    output = tmp_path / "new_output"
    monkeypatch.setattr(sys, "argv", ["fixture.py", "--output", str(output)])
    prepare_runtime(tmp_path / "source")
    assert not output.exists()
    assert not (tmp_path / "source").exists()
    assert Path(os.environ["MPLCONFIGDIR"]) == tmp_path / ".local/new_output/matplotlib"
    output.mkdir(exist_ok=False)
    # A child/imported script with rewritten argv still inherits the original choice.
    monkeypatch.setattr(sys, "argv", ["child.py"])
    prepare_runtime(tmp_path / "other_source")
    assert not (tmp_path / "other_source").exists()


def test_cache_argument_forms_resolve_from_the_child_working_directory(tmp_path: Path) -> None:
    assert cache_root_from_arguments(["--output-root=generated"], tmp_path) == (
        tmp_path / "generated/.local"
    )
    assert cache_root_from_arguments(["--work-dir", "checks"], tmp_path) == (
        tmp_path / "checks/runtime"
    )
    assert cache_root_from_arguments(["--run-directory", "runs/selected"], tmp_path) == (
        tmp_path / "runs/.local/selected"
    )
    assert cache_root_from_arguments(["--resource-root", "read_only"], tmp_path) is None
    with pytest.raises(ValueError, match="path"):
        cache_root_from_arguments(["--output-root"], tmp_path)


def test_frozen_output_root_is_used_after_the_wrapper_rewrites_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_runtime(monkeypatch)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    output = tmp_path / "frozen_outputs"
    monkeypatch.setenv("PAPER_OUTPUT_ROOT", str(output))
    prepare_runtime(tmp_path / "source")
    assert Path(os.environ["MPLCONFIGDIR"]) == output / ".local/matplotlib"
    assert not (tmp_path / "source").exists()


def test_default_runtime_location_remains_compatible(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_runtime(monkeypatch)
    monkeypatch.setattr(os, "environ", dict(os.environ))
    prepare_runtime(tmp_path)
    assert Path(os.environ["MPLCONFIGDIR"]) == tmp_path / ".local/matplotlib"


def test_dispatch_propagates_external_cache_to_a_real_child_and_font_io(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clean_runtime(monkeypatch)
    source = tmp_path / "source"
    scripts = source / "code/scripts"
    scripts.mkdir(parents=True)
    (scripts / "project_runtime.py").write_bytes(
        (reproduce.ROOT / "code/scripts/project_runtime.py").read_bytes()
    )
    child = source / "child.py"
    child.write_text(
        "import json, os, sys\nfrom pathlib import Path\n"
        "from project_runtime import prepare_runtime\n"
        "prepare_runtime(Path.cwd())\n"
        "import matplotlib.font_manager as fonts\n"
        "receipt=Path(sys.argv[sys.argv.index('--receipt')+1])\n"
        "receipt.write_text(json.dumps({'cache':os.environ['MPLCONFIGDIR'],"
        "'font':bool(fonts.findfont('DejaVu Sans'))}),encoding='utf-8')\n",
        encoding="utf-8",
    )
    output = tmp_path / "external"
    receipt = tmp_path / "child_result.json"
    before = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    assert (
        reproduce.execute(
            [
                sys.executable,
                "-B",
                str(child),
                "--output-root",
                str(output),
                "--receipt",
                str(receipt),
            ],
            source,
        )
        == 0
    )
    result = json.loads(receipt.read_text(encoding="utf-8"))
    assert Path(result["cache"]) == output / ".local/matplotlib"
    assert result["font"]
    after = {p.relative_to(source): p.read_bytes() for p in source.rglob("*") if p.is_file()}
    assert after == before
    assert not (source / ".local").exists()


def test_runtime_hash_streams_large_input_without_read_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"0123456789abcdef" * 327681
    source = tmp_path / "large_fixture.bin"
    source.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()

    def reject_whole_file_read(path: Path) -> bytes:
        raise AssertionError("Whole-file read_bytes must not be used for input hashes.")

    monkeypatch.setattr(Path, "read_bytes", reject_whole_file_read)
    assert sha256(source) == expected
