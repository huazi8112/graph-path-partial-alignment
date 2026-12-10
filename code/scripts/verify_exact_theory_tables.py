"""Compute complete finite verification records and CSV/JSON for Tables S4/S5."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import platform
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime, sha256

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
sys.path.insert(0, str(ROOT / "code/src"))

from paper2_alignment.exact_theory_tables import compute_tables, validate_spec  # noqa: E402


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write ordered rows, preserving rational strings and empty inapplicable fields."""
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: Any) -> None:
    """Write one new UTF-8 scientific record without replacing an existing file."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def main() -> int:
    """Execute every declared finite case and retain source/input/output identities."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "code/configs/exact_theory_tables.json"
    )
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    config_path = args.config.resolve()
    config_bytes = config_path.read_bytes()
    spec = json.loads(config_bytes)
    validate_spec(spec)
    run = new_artifact_directory(args.output_root.resolve(), "quality", "exact_theory_tables")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(run / "run.log", encoding="utf-8")],
    )
    started = time.perf_counter()
    (run / "config.json").write_bytes(config_bytes)
    sources = [
        Path(__file__),
        ROOT / "code/scripts/project_runtime.py",
        config_path,
        *(
            ROOT / "code/src/paper2_alignment" / name
            for name in (
                "exact_complete_rejection.py",
                "exact_sparse_shortcut.py",
                "exact_support_transition.py",
                "exact_theory_tables.py",
            )
        ),
    ]
    source_records = [
        {
            "path": (
                p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else "external_config.json"
            ),
            "sha256": sha256(p),
            "bytes": p.stat().st_size,
        }
        for p in sources
    ]
    write_json(run / "source_manifest.json", source_records)
    with zipfile.ZipFile(run / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for source, record in zip(sources, source_records):
            info = zipfile.ZipInfo(str(record["path"]), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, source.read_bytes())
    write_json(
        run / "environment.json",
        {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "third_party_runtime_dependencies": [],
            "optimized_python": not __debug__,
        },
    )
    case_events: list[dict[str, Any]] = []

    def progress(family: str, k: int, power: int) -> None:
        elapsed = time.perf_counter() - started
        case_events.append(
            {"family": family, "k": k, "power": power, "started_elapsed_seconds": elapsed}
        )
        logging.info("Exact check %s/%s: %s k=%s p=%s", len(case_events), 20, family, k, power)

    try:
        result = compute_tables(spec, progress)
        write_json(run / "verification.json", result)
        write_json(run / "table_s4.json", result["table_s4"])
        write_rows(run / "table_s4.csv", result["table_s4"])
        write_json(run / "table_s5.json", result["table_s5"])
        write_rows(run / "table_s5.csv", result["table_s5"])
        for family, records in result["case_results"].items():
            write_json(run / f"{family}_cases.json", records)
            write_rows(run / f"{family}_cases.csv", records)
        elapsed = time.perf_counter() - started
        for index, event in enumerate(case_events):
            following = (
                case_events[index + 1]["started_elapsed_seconds"]
                if index + 1 < len(case_events)
                else elapsed
            )
            event["elapsed_seconds"] = following - event["started_elapsed_seconds"]
        write_json(run / "case_timings.json", case_events)
        outputs = [
            {"path": p.name, "sha256": sha256(p), "bytes": p.stat().st_size}
            for p in sorted(run.iterdir())
            if p.is_file() and p.name != "run.log"
        ]
        write_json(
            run / "status.json",
            {
                "status": "PASS",
                "case_count": len(case_events),
                "elapsed_seconds": elapsed,
                "new_model_fits": 0,
                "saved_result_inputs": False,
                "outputs": outputs,
            },
        )
        logging.info("All %s exact cases passed in %.3f seconds", len(case_events), elapsed)
        print(json.dumps({"run": str(run), "status": "PASS", "case_count": len(case_events)}))
        return 0
    except Exception as error:
        write_json(
            run / "status.json",
            {
                "status": "FAIL",
                "started_cases": case_events,
                "elapsed_seconds": time.perf_counter() - started,
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        logging.exception("Exact verification failed; this run is retained.")
        raise


if __name__ == "__main__":
    raise SystemExit(main())
