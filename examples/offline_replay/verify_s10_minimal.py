"""Run the two frozen S10 analyses using only the projected replay inputs."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path, PurePosixPath

TASKS = {
    "restart_sensitivity": (
        "audit_saved_starts.py",
        ("per_start.csv", "summary.csv", "input_fingerprints.json"),
    ),
    "feature_weight_witness": ("score_weights.py", ("per_panel.csv", "summary.json")),
}


def digest(path: Path) -> str:
    """Hash the actual archived member extracted on disk."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def member(root: Path, name: str) -> Path:
    """Resolve a bundle member without leaving the extracted review directory."""
    relative = PurePosixPath(name)
    if relative.is_absolute() or "\\" in name or ":" in name or relative.as_posix() != name:
        raise ValueError(f"Invalid bundle member: {name}")
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root) or ".." in relative.parts:
        raise ValueError(f"Bundle member escapes the extraction directory: {name}")
    return resolved


def preflight(root: Path) -> int:
    """Verify the sealed input bytes before opening the output directory."""
    manifest = root / "SHA256SUMS.txt"
    names: set[str] = set()
    for row in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = row.split("  ", 1)
        if name in names or digest(member(root, name)) != expected:
            raise ValueError(f"Archive member sha256 mismatch: {name}")
        names.add(name)
    expected_provenance = "expected/feature_weight_witness/projected_source_hashes.json"
    if expected_provenance not in names or "projection_binding.json" not in names:
        raise ValueError("The projected provenance and source binding are required.")
    return len(names)


def run(root: Path, output: Path) -> None:
    """Run the unmodified audit scripts and match all numeric and provenance outputs."""
    verified = preflight(root)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    matches: dict[str, str] = {}
    for task, (script, filenames) in TASKS.items():
        task_output = output / task
        with (output / f"{task}.log").open("xb") as log:
            subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(root / "scripts" / script),
                    "--quality",
                    str(root / "quality"),
                    "--output",
                    str(task_output),
                ],
                cwd=root,
                check=True,
                timeout=120,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        for name in filenames:
            expected = root / "expected" / task / name
            generated = task_output / name
            if generated.read_bytes() != expected.read_bytes():
                raise ValueError(f"Frozen result byte mismatch: {task}/{name}")
            matches[f"{task}/{name}"] = digest(generated)

    provenance = output / "feature_weight_witness/source_hashes.json"
    expected_provenance = root / "expected/feature_weight_witness/projected_source_hashes.json"
    if json.loads(provenance.read_bytes()) != json.loads(expected_provenance.read_bytes()):
        raise ValueError("Replayed feature provenance differs from the projected inputs.")
    receipt = {
        "status": "PASS_MINIMIZED_S10_SAVED_RESULT_REPLAY",
        "verified_bundle_members": verified,
        "original_outputs_matched_byte_for_byte": matches,
        "projected_feature_input_provenance_matched": True,
        "projected_feature_input_provenance_sha256": digest(provenance),
    }
    (output / "replay_receipt.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Verified {len(matches)} original outputs and the new projected provenance table.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(Path(__file__).resolve().parent, args.output)
