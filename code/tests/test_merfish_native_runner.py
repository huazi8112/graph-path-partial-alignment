"""Native stage status must be supported by observed subprocess completion."""

from pathlib import Path

from run_merfish_native_paste2 import stage_allowed


def test_saved_native_pass_is_not_enough(tmp_path: Path) -> None:
    (tmp_path / "status.json").write_text('{"execution":"PASS"}', encoding="utf-8")
    assert not stage_allowed(tmp_path, {"returncode": 1, "timed_out": False})
    assert not stage_allowed(tmp_path, {"returncode": 0, "timed_out": True})
    assert stage_allowed(tmp_path, {"returncode": 0, "timed_out": False})


def test_missing_native_status_cannot_pass(tmp_path: Path) -> None:
    assert not stage_allowed(tmp_path, {"returncode": 0, "timed_out": False})
