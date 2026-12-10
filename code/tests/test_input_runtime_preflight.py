"""Runtime-only entrypoints must not read observations or start an experiment."""

from __future__ import annotations

import json
import sys
from typing import Any

import pytest

import prepare_p11_real_inputs as inputs
import run_merfish_native_paste2 as native


def test_hdf5_runtime_preflight_reads_no_data(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def forbidden() -> Any:
        raise AssertionError("Runtime-only mode must not read observations")

    monkeypatch.setattr(inputs, "require_runtime", lambda profile: {"profile": profile})
    monkeypatch.setattr(inputs, "prepare_dlpfc", forbidden)
    monkeypatch.setattr(inputs, "prepare_mouse", forbidden)
    monkeypatch.setattr(sys, "argv", ["prepare_p11_real_inputs.py", "--check-runtime"])
    assert inputs.main() == 0
    assert json.loads(capsys.readouterr().out)["runtime"] == "PASS"


def test_failed_runtime_preflight_does_not_prepare_an_experiment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(profile: str) -> Any:
        raise RuntimeError("Synthetic absent runtime")

    monkeypatch.setattr(inputs, "require_runtime", unavailable)
    monkeypatch.setattr(sys, "argv", ["prepare_p11_real_inputs.py", "--run", "missing-run"])
    with pytest.raises(RuntimeError, match="Synthetic absent runtime"):
        inputs.main()


def test_native_runtime_preflight_never_preprocesses_counts(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def forbidden(*args: Any) -> None:
        raise AssertionError("Runtime-only mode must not preprocess counts or fit plans")

    monkeypatch.setattr(native, "load_paste2", lambda root: (object(), {"fixture": True}))
    monkeypatch.setattr(native, "preprocess", forbidden)
    monkeypatch.setattr(native, "prepare_sources", forbidden)
    monkeypatch.setattr(sys, "argv", ["run_merfish_native_paste2.py", "--check-runtime"])
    assert native.main() == 0
    assert json.loads(capsys.readouterr().out)["runtime"] == "PASS"
