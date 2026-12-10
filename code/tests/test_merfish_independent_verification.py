"""Independent algebra checks and numerical-source tampering rejection."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

import verify_merfish_complete_baselines as verifier
from paper2_alignment.merfish_attribution_inputs import resolve_attribution
from workflow_initialization import digest, seal_directory


def test_partial_quadratic_and_gradient_against_literal() -> None:
    """Use nonuniform partial marginals and a direct four-index sum."""
    p = np.array([[0.12, 0.08], [0.0, 0.3]])
    dx = np.array([[0.0, 2.0], [2.0, 0.0]])
    dy = np.array([[0.0, 3.0], [3.0, 0.0]])
    e = np.array([[0.2, 0.7], [0.8, 0.1]])
    mass, alpha = 0.5, 0.37
    literal = (
        sum(
            (dx[i, k] - dy[j, v]) ** 2 * p[i, j] * p[k, v]
            for i in range(2)
            for j in range(2)
            for k in range(2)
            for v in range(2)
        )
        / mass**2
    )
    components = verifier.quadratic(p, e, dx, dy, mass)
    assert components[1] == pytest.approx(literal, abs=1e-13)
    direction = np.array([[0.02, -0.01], [0.03, -0.04]])
    step = 1e-4
    difference = (
        verifier.objective(verifier.quadratic(p + step * direction, e, dx, dy, mass), alpha)
        - verifier.objective(verifier.quadratic(p - step * direction, e, dx, dy, mass), alpha)
    ) / (2 * step)
    derivative: np.float64 = np.sum(
        verifier.independent_gradient(p, e, dx, dy, mass, alpha) * direction
    )
    assert derivative == pytest.approx(difference, abs=2e-11)


def test_direct_tangent_lp_certifies_known_expression_minimum() -> None:
    """The diagonal plan is the exact minimum of the declared tiny linear cost."""
    p = np.diag([0.2, 0.3])
    a, b = np.array([0.2, 0.3]), np.array([0.2, 0.3])
    e = np.array([[0.0, 3.0], [2.0, 0.0]])
    d = np.zeros((2, 2))
    verifier.verify_tangent("tiny", p, e, d, d, a, b, 0.5, 0.0, {"fw_gap": 0.0}, 1e-8)
    cert = verifier.TANGENT_CERTS["tiny"]
    assert cert["primal_objective"] == 0
    assert cert["corrected_lower_bound"] == 0
    assert cert["primal_residual"] < 1e-12


def _json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _fixture(root: Path) -> tuple[Path, Path]:
    common = root / "runs/research/example_001"
    required: dict[str, object] = {
        "plans_frozen.json": {},
        "inputs/common_inputs.npz": {},
        "cases.json": [],
        "input_bindings.json": {},
        "per_landmark_results.csv": [],
        "landmark_summary.csv": [],
    }
    for name, value in required.items():
        _json(common / name, value)
    seal_directory(common)
    verification = root / "runs/quality/merfish_complete_verification_001"
    _json(verification / "status.json", {"execution": "PASS"})
    attribution = verification / "objective_reference_attribution.csv"
    attribution.write_text("case_id,value\na,1\n", encoding="utf-8")
    inputs = {p.relative_to(root).as_posix(): digest(p) for p in common.rglob("*") if p.is_file()}
    _json(
        verification / "independent_verification.json",
        {
            "status": "PASS",
            "source_run": common.relative_to(root).as_posix(),
            "source_seal_sha256": digest(common / "sha256_manifest.json"),
            "inputs": inputs,
            "posthoc_attribution_sha256": digest(attribution),
        },
    )
    seal_directory(verification)
    return common, verification


def test_attribution_resolver_rejects_changed_scientific_source(tmp_path: Path) -> None:
    """A still-sealed CSV cannot authorize attribution for altered numerical plans."""
    common, verification = _fixture(tmp_path)
    path, record, bindings = resolve_attribution(tmp_path, common)
    assert path.name == "objective_reference_attribution.csv"
    assert record["mode"] == "fresh_independent_verification"
    assert (common / "plans_frozen.json").relative_to(tmp_path).as_posix() in bindings
    (common / "inputs/common_inputs.npz").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="common numerical source changed"):
        resolve_attribution(tmp_path, common, verification)


def test_attribution_resolver_rejects_changed_output(tmp_path: Path) -> None:
    common, verification = _fixture(tmp_path)
    (verification / "objective_reference_attribution.csv").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="output identity changed"):
        resolve_attribution(tmp_path, common)


def test_legacy_attribution_requires_explicit_existing_seal(tmp_path: Path) -> None:
    common = tmp_path / "runs/research/example_001"
    common.mkdir(parents=True)
    (common / "objective_reference_attribution.csv").write_text("case_id\na\n", encoding="utf-8")
    seal_directory(common)
    with pytest.raises(FileNotFoundError):
        resolve_attribution(tmp_path, common)
    _, record, _ = resolve_attribution(tmp_path, common, allow_legacy=True)
    assert record["mode"] == "legacy_sealed_common_replay"


def test_source_snapshot_preserves_fitting_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later source repair is reported while the sealed fitting bytes are checked."""
    run = tmp_path / "runs/research/example_001"
    run.mkdir(parents=True)
    source = tmp_path / "code/scripts/runtime.py"
    source.parent.mkdir(parents=True)
    source.write_text("current repair", encoding="utf-8")
    original = b"fitting epoch"
    import hashlib

    expected = hashlib.sha256(original).hexdigest()
    with ZipFile(run / "source_snapshot.zip", "x") as archive:
        archive.writestr("code/scripts/runtime.py", original)
    monkeypatch.setattr(verifier, "ROOT", tmp_path)
    monkeypatch.setattr(verifier, "RUN", run)
    verifier.SOURCE_EPOCH_CHANGES.clear()
    verifier.verify_frozen_source_binding({"code/scripts/runtime.py": expected})
    assert (
        verifier.SOURCE_EPOCH_CHANGES["code/scripts/runtime.py"]["fitting_snapshot_sha256"]
        == expected
    )


@pytest.mark.parametrize("mode", ["tampered", "missing"])
def test_source_snapshot_rejects_tamper_or_missing_member(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    run = tmp_path / "runs/research/example_001"
    run.mkdir(parents=True)
    with ZipFile(run / "source_snapshot.zip", "x") as archive:
        if mode == "tampered":
            archive.writestr("code/scripts/runtime.py", b"wrong bytes")
    monkeypatch.setattr(verifier, "ROOT", tmp_path)
    monkeypatch.setattr(verifier, "RUN", run)
    with pytest.raises(AssertionError, match="fitting_snapshot"):
        verifier.verify_frozen_source_binding({"code/scripts/runtime.py": "0" * 64})
