"""Recompute all 32 source-domain curve soft certificates from fresh graphs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from project_runtime import new_artifact_directory, prepare_runtime

PACKAGE = Path(__file__).resolve().parents[2]
prepare_runtime(PACKAGE)
sys.path.insert(0, str(PACKAGE / "code/src"))

import numpy as np  # noqa: E402
from scipy.sparse import csr_matrix  # type: ignore[import-untyped]  # noqa: E402

from paper2_alignment.bilateral_soft_certificates import certify_domain  # noqa: E402
from paper2_alignment.workflow_certificate_primitives import (  # noqa: E402
    graph_distances,
    independent_vertices,
)


def digest(path: Path) -> str:
    """Identify one selected scientific input without copying it."""
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> int:
    """Certify the full fixed eight-window design; never read old score tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resource-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.resource_root.resolve()
    phase = root / "runs/quality/bioinformatics_phase1_001"
    exposure = root / "runs/quality/bioinformatics_phase2_exposure_001"
    input_seal = json.loads((exposure / "input_seal.json").read_text("utf-8"))
    inputs = exposure / "inputs.json"
    if digest(inputs) != input_seal["inputs.json"]:
        raise ValueError("Fresh technical input declaration seal differs.")
    cases = [r for r in json.loads(inputs.read_text("utf-8")) if r["kind"] == "curve"]
    if len(cases) != 8:
        raise ValueError("Expected the complete eight-window bilateral design.")
    graph_seal = dict(
        line.strip().split(maxsplit=1)[::-1]
        for line in (phase / "SHA256_manifest.txt").read_text("utf-8-sig").splitlines()
        if line.strip()
    )
    run = new_artifact_directory(
        args.output_root.resolve(), "quality", "bilateral_soft_certificates"
    )
    sources = [inputs, exposure / "input_seal.json", phase / "SHA256_manifest.txt"]
    vertices = independent_vertices()
    records: list[dict[str, Any]] = []
    for case in sorted(cases, key=lambda row: row["case"]):
        name, scale = case["case"], case["scale"]
        section = name.removesuffix("_curve")
        graph_path = phase / f"sealed_graphs/{section}.npz"
        if digest(graph_path) != graph_seal[f"sealed_graphs/{section}.npz"]:
            raise ValueError("Fresh graph seal differs: " + section)
        reference_path = exposure / f"reference/{name}.json"
        input_path = exposure / f"case_inputs/{name}.npz"
        for path in (reference_path, input_path):
            if digest(path) != input_seal[path.relative_to(exposure).as_posix()]:
                raise ValueError("Prepared technical case seal differs: " + name)
        reference = json.loads(reference_path.read_text("utf-8"))
        with np.load(graph_path, allow_pickle=False) as stored:
            xy = stored["xy"]
            graph = csr_matrix(
                (stored["weights"], stored["indices"], stored["indptr"]), shape=(len(xy), len(xy))
            )
        restricted = np.flatnonzero(xy[:, 0] <= np.quantile(xy[:, 0], 0.5, method="linear"))
        sy = graph_distances(graph, restricted, reference["target_graph_rows"], scale)
        with np.load(input_path, allow_pickle=False) as stored:
            np.testing.assert_array_equal(stored["target"], sy)
            curves = {}
            for quantile in (0.5, 0.625, 0.75, 1.0):
                domain = np.flatnonzero(
                    xy[:, 0] <= np.quantile(xy[:, 0], quantile, method="linear")
                )
                left = graph_distances(graph, domain, reference["source_graph_rows"], scale)
                np.testing.assert_array_equal(stored[f"curve_{quantile}"], left)
                curves[quantile] = left
        chosen = sorted(8 * i + j for i, j in reference["reference"])
        for quantile, left in curves.items():
            result = certify_domain(left, sy, vertices, chosen)
            records.append({"case": name, "source_quantile": quantile, **result})
            print(
                json.dumps({"case": name, "source_quantile": quantile, "status": result["status"]}),
                flush=True,
            )
            (run / "records.json").write_text(
                json.dumps(records, indent=2) + "\n", encoding="utf-8"
            )
        sources.extend((graph_path, reference_path, input_path))
    counts = Counter(row["status"] for row in records)
    valid = {
        "certified_unique_soft",
        "certified_nonunique_soft",
        "disproven_hard",
        "disproven_soft",
    }
    result = {
        "status": "PASS" if len(records) == 32 and set(counts) <= valid else "LIMITED",
        "design": "Eight windows; source q=0.5,0.625,0.75,1.0; target q=0.5",
        "counts": dict(counts),
        "records": records,
        "new_model_fits": 0,
        "inputs": [
            {"path": p.relative_to(root).as_posix(), "sha256": digest(p)}
            for p in dict.fromkeys(sources)
        ],
        "source_sha256": {
            p.relative_to(PACKAGE).as_posix(): digest(p)
            for p in (
                Path(__file__),
                PACKAGE / "code/src/paper2_alignment/bilateral_soft_certificates.py",
                PACKAGE / "code/src/paper2_alignment/workflow_certificate_primitives.py",
            )
        },
    }
    (run / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    fields = [
        "case",
        "source_quantile",
        "status",
        "reference_exact",
        "hard_reference_ties",
        "proof",
    ]
    with (run / "certificates.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)
    return int(result["status"] != "PASS")


if __name__ == "__main__":
    raise SystemExit(main())
