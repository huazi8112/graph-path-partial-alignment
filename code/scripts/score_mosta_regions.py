"""Recompute mosta supplement readouts from identity-bound numerical inputs; no fits."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PACKAGE / "code/scripts"), str(PACKAGE / "code/src")]

from project_runtime import new_artifact_directory, prepare_runtime, sha256  # noqa: E402


def main() -> int:
    """Run the fixed saved-result analysis in a fresh output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, default=PACKAGE)
    parser.add_argument("--output-root", type=Path, default=PACKAGE)
    parser.add_argument("--mosta-run", default="runs/research/mosta_path_diagnostic_001")
    args = parser.parse_args()
    prepare_runtime(args.output_root.resolve())
    from paper2_alignment.mosta_supplement_readouts import run_regions
    from paper2_alignment.supplement_readouts import write_json
    from workflow_initialization import seal_directory

    output = new_artifact_directory(
        args.output_root.resolve(), "research", "mosta_supplement_readouts"
    )
    logging.basicConfig(
        level=logging.INFO,
        handlers=[
            logging.FileHandler(output / "analysis.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    source_names = [
        "code/scripts/score_mosta_regions.py",
        "code/src/paper2_alignment/mosta_supplement_readouts.py",
        "code/src/paper2_alignment/supplement_readouts.py",
    ]
    if "mosta_supplement_readouts" == "xenium_supplement_readouts":
        source_names += [
            "code/src/paper2_alignment/anatomical_path_exposure.py",
            "code/src/paper2_alignment/xenium_coverage_inputs.py",
            "code/src/paper2_alignment/xenium_roi_inputs.py",
        ]
    source_hashes = {name: sha256(PACKAGE / name) for name in source_names}
    write_json(output / "source_sha256.json", source_hashes)
    try:
        run_regions(args.resource_root.resolve(), output, args.mosta_run)
        if source_hashes != {name: sha256(PACKAGE / name) for name in source_names}:
            raise RuntimeError("Readout sources changed during execution.")
        logging.info("Saved-result computation completed: %s", output)
        logging.shutdown()
        seal_directory(output)
        print(output)
        return 0
    except Exception as error:
        logging.exception("Saved-result computation failed; no automatic retry")
        write_json(output / "failure.json", {"error": str(error), "new_fits": 0})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
