"""Check the submission distribution locally, without printing secret values.

This is a structural and pattern-based preflight, not a proof that arbitrary text
contains no confidential information. Review source comments and literals too.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT_FILES = {
    ".editorconfig",
    ".flake8",
    ".gitignore",
    "README.md",
    "pyproject.toml",
    "requirements.txt",
    "reproduce.py",
    "LICENSE",
    "MANIFEST.sha256",
}
CODE_SUFFIXES = {".py", ".ps1", ".mjs", ".cs", ".html"}
FORBIDDEN_DIRECTORIES = {
    ".git",
    ".local",
    ".venv",
    "__pycache__",
    "manuscript",
    "runs",
}
PATTERNS = {
    "credential_token": re.compile(
        r"(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,}"
        r"|sk-(?:proj-)?[A-Za-z0-9_-]{32,}|AKIA[0-9A-Z]{16})"
    ),
    "private_key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "personal_home_path": re.compile(
        r"(?i)(?:[A-Z]:[\\/]+Users[\\/]+[A-Za-z0-9_. -]+[\\/]" r"|/(?:home|Users)/[A-Za-z0-9_.-]+/)"
    ),
    "credential_url": re.compile(r"https?://[^\s/\"'<>:@]+:[^\s/\"'<>@]+@[^\s\"'<>]+"),
    "credential_assignment": re.compile(
        r"(?i)(?:api[_-]?key|access[_-]?token|client[_-]?secret|password)"
        r"\s*[=:]\s*[\"'][^\"'\r\n]{6,}[\"']"
    ),
    "embedded_payload": re.compile(r"(?:data:[^\s,;]+;base64,)[A-Za-z0-9+/=]{256,}"),
}
RESULT_KEYS = {"grid_scores", "calibration_scores", "observed_plan_mass", "slice_order"}
EXAMPLE_MANIFEST_SHA256 = "1ba8ec142b2bb169dbfdfec96848f5608661497b38e6c84725fec06cc94311e0"
REVIEWED_DOCUMENTATION_ASSETS = {
    "docs/assets/graphical_abstract.png": (
        "1221f71c2b0d5684d37334ca0f2256b348f36d63b5bcba4dece7c53e4c85a197"
    ),
}
PUBLIC_DIRECTORIES = {"code", "docs", "data", "examples", "results"}


@dataclass(frozen=True)
class Finding:
    """A location and category only; the matched content is deliberately omitted."""

    path: str
    category: str
    line: int = 0


def _permitted_file(relative: Path) -> bool:
    parts = relative.parts
    if len(parts) == 1:
        return relative.name in ROOT_FILES
    if parts[0] == "docs":
        return relative.as_posix() in REVIEWED_DOCUMENTATION_ASSETS or (
            relative.suffix == ".md" and not any(p.startswith(".") for p in parts)
        )
    if parts[0] in {"data", "results", "examples"} and len(parts) == 2:
        return relative.name == "README.md"
    if len(parts) < 3 or parts[0] != "code":
        return False
    if parts[1] not in {"src", "scripts", "configs", "tests"}:
        return False
    if any(part.startswith(".") for part in parts):
        return False
    if relative.suffix in CODE_SUFFIXES:
        return True
    if parts[1] == "configs" and relative.suffix in {".json", ".txt"}:
        return True
    return relative.as_posix() == "code/src/third_party/paste2/LICENSE"


def _is_link(path: Path) -> bool:
    info = path.lstat()
    return path.is_symlink() or bool(
        (getattr(info, "st_file_attributes", 0) or 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _result_keys(value: object) -> bool:
    if isinstance(value, dict):
        return bool(RESULT_KEYS.intersection(value)) or any(_result_keys(v) for v in value.values())
    if isinstance(value, list):
        return any(_result_keys(v) for v in value)
    return False


def _synthetic_negative_test(relative: str, category: str, match: str) -> bool:
    # Exact, reviewed rejection fixture; other content in the same file is scanned.
    example = "https://" + "user:pass@" + "zenodo.org/file"
    return (
        relative == "code/tests/test_merfish_expression_acquisition.py"
        and category == "credential_url"
        and match == example
    )


def _raise_walk_error(error: OSError) -> None:
    raise error


def _reviewed_example(root: Path) -> dict[str, str]:
    """Return only the exact, previously reviewed projected replay members."""
    folder = root / "examples/offline_replay"
    manifest = folder / "SHA256SUMS.txt"
    if not manifest.is_file() or _is_link(folder) or _is_link(manifest):
        return {}
    payload = manifest.read_bytes()
    if hashlib.sha256(payload).hexdigest() != EXAMPLE_MANIFEST_SHA256:
        return {}
    members = {"examples/offline_replay/SHA256SUMS.txt": EXAMPLE_MANIFEST_SHA256}
    for line in payload.decode("utf-8").splitlines():
        expected, name = line.split("  ", 1)
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or ":" in name or "\\" in name:
            raise ValueError("Invalid member in the reviewed example manifest.")
        members["examples/offline_replay/" + relative.as_posix()] = expected
    return members


def scan_source(root: Path) -> tuple[int, list[Finding]]:
    """Scan a selected directory without following links or executing its contents.

    Returns the number of inspected regular files and all detected findings.
    Filesystem errors propagate; unreadable files must never produce a false pass.
    """
    root = root.absolute()
    if _is_link(root) or not root.is_dir():
        raise ValueError("The distribution root must be a regular directory.")
    findings: list[Finding] = []
    count = 0
    reviewed_example = _reviewed_example(root)
    for base, directories, files in os.walk(root, followlinks=False, onerror=_raise_walk_error):
        directory = Path(base)
        for name in list(directories):
            child = directory / name
            relative = child.relative_to(root)
            if _is_link(child):
                findings.append(Finding(relative.as_posix(), "linked_directory"))
                directories.remove(name)
            elif name in FORBIDDEN_DIRECTORIES or (
                directory == root and name not in PUBLIC_DIRECTORIES
            ):
                findings.append(Finding(relative.as_posix(), "non_source_directory"))
                directories.remove(name)
        for name in files:
            path = directory / name
            relative = path.relative_to(root)
            label = relative.as_posix()
            if _is_link(path):
                findings.append(Finding(label, "linked_file"))
                continue
            if path.stat().st_nlink > 1:
                findings.append(Finding(label, "hard_linked_file"))
            count += 1
            sealed = label in reviewed_example
            if not _permitted_file(relative) and not sealed:
                findings.append(Finding(label, "non_source_file"))
            payload = path.read_bytes()
            asset_hash = REVIEWED_DOCUMENTATION_ASSETS.get(label)
            if asset_hash is not None:
                if hashlib.sha256(payload).hexdigest() == asset_hash:
                    # Only this exact, explicitly released figure is admitted as binary.
                    continue
                findings.append(Finding(label, "reviewed_documentation_asset_hash_mismatch"))
            if sealed and hashlib.sha256(payload).hexdigest() != reviewed_example[label]:
                findings.append(Finding(label, "reviewed_example_hash_mismatch"))
                sealed = False
            if sealed and relative.suffix == ".npz":
                # This exact payload was reviewed as three numeric 6x6 cost matrices.
                # New or changed binary examples require another explicit content review.
                continue
            try:
                content = payload.decode("utf-8-sig")
            except UnicodeDecodeError:
                findings.append(Finding(label, "non_utf8_payload"))
                continue
            if "\x00" in content or payload.startswith((b"PK\x03\x04", b"%PDF-")):
                findings.append(Finding(label, "binary_or_document_payload"))
            for category, pattern in PATTERNS.items():
                for match in pattern.finditer(content):
                    if not _synthetic_negative_test(label, category, match.group()):
                        findings.append(
                            Finding(label, category, content.count("\n", 0, match.start()) + 1)
                        )
            if relative.suffix == ".json" and not sealed:
                try:
                    value = json.loads(content)
                except json.JSONDecodeError:
                    findings.append(Finding(label, "invalid_json"))
                else:
                    if _result_keys(value):
                        findings.append(Finding(label, "stored_result_fields"))
    return count, sorted(findings, key=lambda item: (item.path, item.line, item.category))


def manifest_findings(root: Path) -> list[Finding]:
    """Validate exact declared bytes and file coverage without following escaping paths.

    The manifest excludes itself. Missing, duplicate, changed and unlisted files
    are failures; a complete inventory is separate from scientific reproduction.
    """
    root = root.resolve()
    manifest = root / "MANIFEST.sha256"
    if not manifest.is_file() or _is_link(manifest):
        return [Finding("MANIFEST.sha256", "missing_or_linked_manifest")]
    findings: list[Finding] = []
    names: set[str] = set()
    for number, line in enumerate(manifest.read_text("utf-8").splitlines(), 1):
        fields = line.split("  ", 1)
        if len(fields) != 2 or re.fullmatch(r"[0-9a-f]{64}", fields[0]) is None:
            findings.append(Finding("MANIFEST.sha256", "invalid_manifest_entry", number))
            continue
        expected, name = fields
        relative = Path(name)
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or ":" in name
            or "\\" in name
            or relative.as_posix() != name
            or name == "MANIFEST.sha256"
        ):
            findings.append(Finding("MANIFEST.sha256", "unsafe_or_circular_manifest_entry", number))
            continue
        if name.casefold() in {item.casefold() for item in names}:
            findings.append(Finding(name, "duplicate_manifest_entry", number))
            continue
        names.add(name)
        path = root / relative
        if not path.resolve().is_relative_to(root):
            findings.append(Finding(name, "escaping_manifest_member", number))
            continue
        if not path.is_file() or _is_link(path):
            findings.append(Finding(name, "missing_or_linked_manifest_member", number))
            continue
        if path.stat().st_nlink > 1:
            findings.append(Finding(name, "hard_linked_manifest_member", number))
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            findings.append(Finding(name, "manifest_hash_mismatch", number))
    actual: set[str] = set()
    for base, directories, files in os.walk(root, followlinks=False, onerror=_raise_walk_error):
        folder = Path(base)
        directories[:] = [name for name in directories if not _is_link(folder / name)]
        actual.update((folder / name).relative_to(root).as_posix() for name in files)
    for name in sorted(actual - names - {"MANIFEST.sha256"}):
        findings.append(Finding(name, "unlisted_manifest_member"))
    return findings


def main() -> int:
    """Inspect this distribution only, using no network or external dependencies."""
    root = Path(__file__).absolute().parents[2]
    count, findings = scan_source(root)
    findings.extend(manifest_findings(root))
    print(
        json.dumps(
            {
                "status": "FAIL" if findings else "PASS",
                "scope": (
                    "exact manifest, submission file scope and known privacy patterns; "
                    "manual review also required"
                ),
                "files_scanned": count,
                "findings": [asdict(item) for item in findings],
            },
            ensure_ascii=True,
            indent=2,
        )
    )
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
