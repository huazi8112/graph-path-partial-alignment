"""Keep optional PASTE2 tests explicit without hiding incompatible environments."""

from __future__ import annotations

import importlib.metadata
import sys

import pytest

# These are the optional libraries used by the production paste2 runtime profile.
# Core numerical dependencies remain mandatory for the entire test suite.
_OPTIONAL = {
    "h5py": "3.11.0",
    "anndata": "0.9.2",
    "scanpy": "1.9.8",
    "statsmodels": "0.14.2",
}
_CORE = {"numpy": "1.26.4", "scipy": "1.13.1", "POT": "0.9.6.post1"}


def _dependency_state() -> tuple[list[str], list[str]]:
    missing, mismatched = [], []
    if sys.version_info[:2] != (3, 10):
        mismatched.append("Python 3.10 is required")
    for name, expected in {**_CORE, **_OPTIONAL}.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            if name in _OPTIONAL:
                missing.append(f"{name}=={expected}")
            else:
                mismatched.append(f"Mandatory dependency {name}=={expected} is missing")
        else:
            if actual != expected:
                mismatched.append(f"{name}=={expected} required; found {actual}")
    return missing, mismatched


def pytest_addoption(parser: pytest.Parser) -> None:
    """Require optional tests instead of allowing explicitly reported skips."""
    parser.addoption(
        "--require-optional",
        action="store_true",
        default=False,
        help=(
            "Fail immediately if a PASTE2 optional dependency is missing; "
            "allow no missing-lib skips."
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    """Missing dependencies are a usage error in strict optional-validation mode."""
    missing, _ = _dependency_state()
    if config.getoption("--require-optional") and missing:
        raise pytest.UsageError(
            "--require-optional: selected interpreter lacks "
            + ", ".join(missing)
            + ". Select the declared PASTE2 test environment explicitly."
        )


def pytest_report_header(config: pytest.Config) -> str:
    """Show why optional tests are excluded or why an incompatible runtime must fail."""
    missing, mismatched = _dependency_state()
    if mismatched:
        return "PASTE2 version mismatches are NOT skipped: " + "; ".join(mismatched)
    if missing:
        return "PASTE2 optional tests need: " + ", ".join(missing)
    return "PASTE2 optional dependency versions are available in the selected interpreter."


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Only missing optional libraries may skip tests marked paste2.

    Present-but-incompatible versions never cause a skip: production version and
    numerical checks run and expose those failures. Test assertions are retained.
    """
    missing, mismatched = _dependency_state()
    if not missing or mismatched or config.getoption("--require-optional"):
        return
    marker = pytest.mark.skip(
        reason=(
            "PASTE2 optional runtime missing: "
            + ", ".join(missing)
            + "; rerun in the declared environment with --require-optional"
        )
    )
    for item in items:
        if item.get_closest_marker("paste2") is not None:
            item.add_marker(marker)
