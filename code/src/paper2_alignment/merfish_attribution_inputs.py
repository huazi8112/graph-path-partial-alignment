"""Resolve independently checked MERFISH attribution with numerical-source identity."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

DEFAULT_VERIFICATION = "runs/quality/merfish_complete_verification_001"


def _digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _read(path: Path) -> Any:
    return json.loads(path.read_text("utf-8"))


def _member(root: Path, name: str) -> Path:
    logical = PurePosixPath(name)
    path = (root / name).resolve()
    if logical.is_absolute() or ".." in logical.parts or ":" in name or "\\" in name:
        raise ValueError("Expected a portable relative verification member.")
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Verification input escapes the selected resource root.")
    return path


def resolve_attribution(
    resource_root: Path,
    common_run: Path,
    verification_run: Path | None = None,
    *,
    allow_legacy: bool = False,
) -> tuple[Path, dict[str, Any], dict[str, str]]:
    """Return attribution only after its seal and all numerical inputs are checked.

    Legacy replay must be explicitly requested and requires attribution already in
    the historical common-run seal. Fresh runs always require the separate producer.
    Returned bindings include the independent report and every checked source byte.
    """
    root, common = resource_root.resolve(), common_run.resolve()
    if not common.is_relative_to(root / "runs/research"):
        raise ValueError("Common source must be within the selected research runs.")
    source_seal = common / "sha256_manifest.json"
    if allow_legacy:
        if verification_run is not None:
            raise ValueError("Do not combine an explicit verifier with legacy replay.")
        path = common / "objective_reference_attribution.csv"
        seal = _read(source_seal)
        if seal.get(path.name) != _digest(path):
            raise ValueError("Legacy attribution is not part of the existing common seal.")
        binds = {p.relative_to(root).as_posix(): _digest(p) for p in (path, source_seal)}
        return path, {"mode": "legacy_sealed_common_replay"}, binds
    verification = (
        _member(root, DEFAULT_VERIFICATION)
        if verification_run is None
        else (
            verification_run.resolve()
            if verification_run.is_absolute()
            else _member(root, verification_run.as_posix())
        )
    )
    if not verification.is_relative_to(root / "runs/quality"):
        raise ValueError("Independent verification must be within the selected quality runs.")
    seal_path = verification / "sha256_manifest.json"
    seal = _read(seal_path)
    binds = {seal_path.relative_to(root).as_posix(): _digest(seal_path)}
    for name in (
        "independent_verification.json",
        "objective_reference_attribution.csv",
        "status.json",
    ):
        path = _member(verification, name)
        if seal.get(name) != _digest(path):
            raise ValueError("Independent verification output identity changed: " + name)
        binds[path.relative_to(root).as_posix()] = _digest(path)
    report = _read(verification / "independent_verification.json")
    if report["status"] != "PASS" or _read(verification / "status.json")["execution"] != "PASS":
        raise ValueError("Independent verification did not pass.")
    if report["source_run"] != common.relative_to(root).as_posix():
        raise ValueError("Independent attribution belongs to a different common run.")
    if report["source_seal_sha256"] != _digest(source_seal):
        raise ValueError("Common source seal changed after independent verification.")
    source_manifest = _read(source_seal)
    for name, expected in source_manifest.items():
        if _digest(_member(common, name)) != expected:
            raise ValueError("Sealed common numerical source changed: " + name)
    inputs = report["inputs"]
    required = [
        "plans_frozen.json",
        "inputs/common_inputs.npz",
        "cases.json",
        "input_bindings.json",
        "per_landmark_results.csv",
        "landmark_summary.csv",
    ]
    for case in _read(common / "cases.json"):
        required.extend(
            [f"cases/{case['case_id']}/plans.npz", f"cases/{case['case_id']}/result.json"]
        )
    for name in required:
        relative = (common / name).relative_to(root).as_posix()
        if inputs.get(relative) != _digest(_member(common, name)):
            raise ValueError("Independent report lacks a numerical source binding: " + name)
    if inputs.get(source_seal.relative_to(root).as_posix()) != _digest(source_seal):
        raise ValueError("Independent input bindings lack the common seal identity.")
    for name, expected in inputs.items():
        path = _member(root, name)
        if _digest(path) != expected:
            raise ValueError("Independent numerical input changed: " + name)
        binds[name] = expected
    attribution = verification / "objective_reference_attribution.csv"
    if report["posthoc_attribution_sha256"] != _digest(attribution):
        raise ValueError("Attribution differs from the independently computed report.")
    return (
        attribution,
        {
            "mode": "fresh_independent_verification",
            "verification_run": verification.relative_to(root).as_posix(),
        },
        binds,
    )
