"""Validate an explicitly selected local figure manifest without regenerating it."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from project_runtime import new_artifact_directory, prepare_runtime, project_root


def main() -> int:
    """Report FAIL on a failed required export check; warnings retain their scope."""
    root = project_root()
    prepare_runtime(root)
    sys.path.insert(0, str(root / "code/src"))
    from paper2_alignment.figure_validation import preflight_manifest

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    if not manifest.is_relative_to(root) or not manifest.is_file():
        raise ValueError("Select an existing figure manifest inside this working repository.")
    checks = preflight_manifest(manifest, root)
    statuses = [check.status for check in checks]
    status = "FAIL" if "FAIL" in statuses else "WARNING" if "WARNING" in statuses else "PASS"
    output = new_artifact_directory(root, "quality", "figure_preflight")
    report = {
        "status": status,
        "manifest": manifest.relative_to(root).as_posix(),
        "checks": [asdict(check) for check in checks],
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": status, "report": str(output / "report.json")}))
    return 1 if status == "FAIL" else 0


if __name__ == "__main__":
    raise SystemExit(main())
