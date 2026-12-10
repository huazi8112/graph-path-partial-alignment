"""Generate D1–D23 CSVs and a portable index from completed scientific outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import sys
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime

PACKAGE = Path(__file__).resolve().parents[2]
prepare_runtime(PACKAGE)
sys.path.insert(0, str(PACKAGE / "code/src"))

from paper2_alignment.supplement_data_tables import RUNS, build_natural_tables  # noqa: E402

TECHNICAL_ALIASES = {"technical_scores", "technical_fixed", "endpoint_scale", "endpoint_baselines"}


def digest(path: Path) -> str:
    """Hash the selected scientific file without loading large arrays."""
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def export_tables(
    resources: Path, output_root: Path, selected: set[int], overrides: dict[str, str] | None = None
) -> Path:
    """Export requested tables, retain full-precision source identities and units."""
    if not selected or not selected <= set(range(1, 24)):
        raise ValueError("Select table numbers from 1 through 23.")
    catalog_path = PACKAGE / "code/configs/supplement_data_tables.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    definitions = {row["number"]: row for row in catalog["tables"]}
    mapping = overrides or {}
    if set(mapping) - set(RUNS) - TECHNICAL_ALIASES:
        raise ValueError("Unknown supplementary-table run alias.")
    values, sources = build_natural_tables(
        resources,
        selected,
        {key: value for key, value in mapping.items() if key in RUNS},
        columns={key: value["columns"] for key, value in definitions.items()},
    )
    if selected & set(range(1, 7)):
        from paper2_alignment.technical_data_tables import build_technical_tables

        technical, technical_sources = build_technical_tables(
            resources,
            {key: value for key, value in mapping.items() if key in TECHNICAL_ALIASES},
            selected & set(range(1, 7)),
        )
        for number, rows in technical.items():
            if number in selected:
                if rows[0] != definitions[number]["columns"]:
                    raise ValueError(
                        "Technical data-table schema differs from the declared catalog."
                    )
                values[number] = rows[1:]
        sources.extend(technical_sources)
    if set(values) != selected:
        raise ValueError("A requested data table has no numerical producer.")
    run = new_artifact_directory(output_root.resolve(), "quality", "supplement_data_tables")
    index = []
    entries = []
    for number in sorted(selected):
        definition = definitions[number]
        header, rows = definition["columns"], values[number]
        if any(len(row) != len(header) for row in rows):
            raise ValueError(f"Data Table D{number} has an inconsistent row width.")
        name = definition["submission_filename"]
        path = run / name
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerows([header, *rows])
        entries.append({**definition, "rows": len(rows), "sha256": digest(path)})
        index.append(
            f'<li><a href="{html.escape(name)}">D{number}: '
            f'{html.escape(definition["title"])}</a> ({len(rows)} rows)</li>'
        )
    input_records = [
        {"path": path.resolve().relative_to(resources.resolve()).as_posix(), "sha256": digest(path)}
        for path in dict.fromkeys(sources)
    ]
    receipt: dict[str, Any] = {
        "status": "PASS",
        "scope": "Scientific-result table export; not new model fits",
        "new_fits": 0,
        "manuscript_inputs": [],
        "tables": entries,
        "scientific_inputs": input_records,
        "run_map": overrides or {},
        "catalog_sha256": digest(catalog_path),
        "source_sha256": {
            path.relative_to(PACKAGE).as_posix(): digest(path)
            for path in (
                Path(__file__),
                PACKAGE / "code/src/paper2_alignment/supplement_data_tables.py",
                PACKAGE / "code/src/paper2_alignment/technical_data_tables.py",
            )
            if path.exists()
        },
        "measurement_note": (
            "Timing and sampled RSS are retained machine observations, "
            "not expected replay constants."
        ),
        "missing_values": {
            "--": "Not calculated for this method/population",
            "---": "Undefined or empty population",
        },
    }
    (run / "table_index.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (run / "index.html").write_text(
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Supplementary data</title>'
        "<h1>Supplementary data tables</h1><p>Generated from scientific stage outputs. "
        "Units are in column headers and the table catalog. Missing values are defined "
        "in table_index.json; timing and RSS describe the recorded machine.</p><ol>"
        + "".join(index)
        + '</ol><p><a href="table_index.json">Sources and checksums</a></p></html>',
        encoding="utf-8",
    )
    return run


def main() -> int:
    """Expose one local export command; no downloading or implicit scientific runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--tables", nargs="+", type=int, default=list(range(1, 24)))
    parser.add_argument("--run-map", type=Path, help="Optional alias-to-relative-run JSON")
    args = parser.parse_args()
    mapping = None if args.run_map is None else json.loads(args.run_map.read_text(encoding="utf-8"))
    if mapping is not None and (
        not isinstance(mapping, dict)
        or not all(isinstance(k, str) and isinstance(v, str) for k, v in mapping.items())
    ):
        raise ValueError("Run map must contain string aliases and relative run paths.")
    run = export_tables(
        args.resource_root.resolve(), args.output_root.resolve(), set(args.tables), mapping
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "output": str(run),
                "tables": sorted(set(args.tables)),
                "new_fits": 0,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
