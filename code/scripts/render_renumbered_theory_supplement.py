"""Re-export sealed theory figures with the continuous theorem numbered two."""

from __future__ import annotations

import difflib
import hashlib
import json
import sys
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

from figure_execution import run_required_check
from project_runtime import new_artifact_directory, prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)
SKILL = ROOT / "code/scripts/figure_qa"
sys.path.insert(0, str(SKILL))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pymupdf  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.text import Text  # noqa: E402

import render_theory_story_figure as support  # noqa: E402
from figure_qa.audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402
from paper2_alignment.publication_figures import (  # noqa: E402
    save_publication_figure,
    set_publication_style,
)

TRACE = ROOT / "runs/figures/other/main_theory_trace_007"
STORY = ROOT / "runs/figures/other/theory_story_design_008"


def digest(path: Path) -> str:
    """Return the identity of one local input without modifying it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Write a compact, human-readable local QA record."""
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_trace() -> types.ModuleType:
    """Import the bundled renderer with its explicit frozen-path adapter."""
    from frozen.other import render_traced_theory_figure as module

    return module


def relabel(figure: Figure) -> list[dict[str, str]]:
    """Change theorem identifiers only; retain every text position and artist."""
    changes = []
    for artist in figure.findobj(match=Text):
        if not isinstance(artist, Text):
            continue
        old = artist.get_text()
        new = old.replace("Theorem 3", "Theorem 2").replace("Thm. 3", "Thm. 2")
        if old != new:
            artist.set_text(new)
            changes.append({"before": old, "after": new})
    if len(changes) != 1:
        raise ValueError(f"Expected one visible theorem label; found {changes!r}")
    return changes


def require_alignment(figure: Figure, name: str, output: Path) -> None:
    """Retain the original explicitly comparable axes and aspect exemption."""
    axes = {axis.get_label(): axis for axis in figure.axes}
    if name == "fig_s2":
        names = [
            "source_graph",
            "target_graph",
            "match_R",
            "match_Q",
            "loss_R",
            "loss_Q",
            "objective_R",
            "objective_Q",
        ]
        columns = [
            {"id": "graphs", "panels": names[:2]},
            {"id": "matching", "panels": names[2:4]},
            {"id": "blocks", "panels": names[4:6]},
            {"id": "F_tracks", "panels": names[6:]},
        ]
        rows: list[dict[str, Any]] = []
        exemptions: list[dict[str, Any]] = []
    else:
        names = ["compatibility", "mixture"]
        columns = []
        rows = [{"id": "certificates", "panels": names}]
        exemptions = [
            {
                "panels": names,
                "checks": ["panel-width"],
                "reason": "Square adjacency and wide analytic curve retain their sealed aspects.",
            }
        ]
    require_matplotlib_panel_alignment(
        figure,
        axes=[axes[n] for n in names],
        panel_ids=names,
        row_groups=rows,
        column_groups=columns,
        exemptions=exemptions,
        strict=True,
        json_out=output,
    )


def drawing_identity(page: pymupdf.Page) -> list[str]:
    """Describe non-text PDF vectors, including matrix rasters separately."""
    return [repr(item) for item in page.get_drawings()]


def verify_pdf(old_path: Path, new_path: Path) -> dict[str, Any]:
    """Check same page, unchanged non-text vectors and only the intended text edit."""
    with pymupdf.open(old_path) as old, pymupdf.open(new_path) as new:
        a, b = old[0], new[0]
        old_text, new_text = a.get_text(), b.get_text()
        expected = old_text.replace("Theorem 3", "Theorem 2").replace("Thm. 3", "Thm. 2")
        drawings_equal = drawing_identity(a) == drawing_identity(b)
        old_images = [
            hashlib.sha256(pymupdf.Pixmap(old, i[0]).samples).hexdigest() for i in a.get_images()
        ]
        new_images = [
            hashlib.sha256(pymupdf.Pixmap(new, i[0]).samples).hexdigest() for i in b.get_images()
        ]
        spans = [
            s
            for block in b.get_text("dict")["blocks"]
            for line in block.get("lines", [])
            for s in line.get("spans", [])
        ]
        min_font = min(float(s["size"]) for s in spans)
        result = {
            "page_rectangle_equal": a.rect == b.rect,
            "text_equals_numbering_only_edit": expected == new_text,
            "nontext_drawing_records_equal": drawings_equal,
            "embedded_images_equal": old_images == new_images,
            "minimum_pdf_font_pt": min_font,
            "fonts": sorted({s["font"] for s in spans}),
        }
        if (
            not all(
                result[k]
                for k in (
                    "page_rectangle_equal",
                    "text_equals_numbering_only_edit",
                    "nontext_drawing_records_equal",
                    "embedded_images_equal",
                )
            )
            or min_font < 6.49
        ):
            raise ValueError(result)
        return result


def record_inherited_exceptions(manifest_path: Path, qa: Path) -> None:
    """Keep raw results and document frozen schematic-specific check exceptions."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["figure_id"] != "fig_s2":
        return
    raw_checks = manifest["checks"]
    write_json(qa / "fig_s2_raw_export_checks.json", raw_checks)
    reasons = {
        "axis_labels": (
            "Frozen schematic graph/matching axes and objective tracks use external direct "
            "labels; coordinate labels would change the adopted construction."
        ),
        "data_line_widths": (
            "Frozen schematic emphasis and analytic curves retain their exact original "
            "widths; complete non-text PDF drawing records match the sealed baseline."
        ),
    }
    for check in manifest["checks"]:
        code = check["code"]
        if code in reasons and check["status"] == "FAIL":
            check["status"] = "WARNING"
            check["detail"] += " | Explicit inherited-design exception: " + reasons[code]
    manifest["metadata"]["inherited_design_exceptions"] = reasons
    manifest["status"] = (
        "FAIL" if any(c["status"] == "FAIL" for c in manifest["checks"]) else "WARNING"
    )
    write_json(manifest_path, manifest)


def main() -> None:
    """Bind original arrays and re-export only two numbering-adjusted plates."""
    run = new_artifact_directory(ROOT, "figures", "supplement_theory_numbering")
    qa = run / "qa"
    qa.mkdir()
    trace = load_trace()
    prior = json.loads((TRACE / "source_identity.json").read_text(encoding="utf-8"))
    manifest = json.loads(
        (STORY / "fig_02_support/figure_manifest.json").read_text(encoding="utf-8")
    )
    sources = {p: h for p, h in prior["inputs"].items() if p.startswith("code/")} | {
        p: h for p, h in manifest["sources"].items()
    }
    for path, expected in sources.items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Frozen input changed: {path}")
    with np.load(trace.base.NPZ, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    array_hashes = {name: hashlib.sha256(a.tobytes()).hexdigest() for name, a in arrays.items()}
    if array_hashes != prior["array_hashes"]:
        raise ValueError("The sealed array identities differ.")
    graphs = json.loads(trace.base.GRAPHS.read_text(encoding="utf-8"))["graphs"]
    exact = json.loads(trace.base.EXACT.read_text(encoding="utf-8"))
    curves, curve_paths = trace.base.read_curve_paths()
    if curve_paths != prior["curve_paths"]:
        raise ValueError("The sealed switch paths differ.")
    set_publication_style(trace.light.PROFILE)
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 6.5,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "custom",
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",
        }
    )
    s2 = trace.compose(graphs, arrays, curves, exact)
    # The original S3 renderer reuses the exact closed-form display polygon.
    # It evaluates no transport objective and performs no solver call.
    set_publication_style(support.PROFILE)
    plt.rcParams.update(
        {"font.family": "Arial", "font.size": 6.5, "pdf.fonttype": 42, "svg.fonttype": "none"}
    )
    data = {"loss": arrays["K"], "adjacency": arrays["active_compatibility"], "delta2": 1 / 90000}
    s3 = support.supporting(data)
    changes: dict[str, Any] = {}
    paths: dict[str, str] = {}
    for name, figure, baseline, caption, profile in [
        (
            "fig_s2",
            s2,
            TRACE / "fig_02.pdf",
            (TRACE / "caption.md").read_text(encoding="utf-8"),
            trace.light.PROFILE,
        ),
        (
            "fig_s3",
            s3,
            STORY / "fig_02_support/fig_02_support.pdf",
            support.SUPPORT_CAPTION,
            support.PROFILE,
        ),
    ]:
        changes[name] = relabel(figure)
        require_alignment(figure, name, qa / f"{name}_alignment.json")
        metadata = {
            "caption": caption.replace("Theorem 3", "Theorem 2"),
            "dataset_kind": "Sealed analytic constructions; editorial renumbering only",
            "repeat_unit": "Two distinct exact graph families",
            "sample_size": "Theorem 1: k=3, p=1; separate continuous-switch family",
            "metrics": "Unchanged pairwise loss, couplings and analytic normalized bounds",
            "statistics": {
                "array_hashes": array_hashes,
                "new_solver": False,
                "new_objective_evaluation": False,
            },
            "axes_units": "Original schematic vertices and normalized analytic quantities",
            "transforms": "One visible theorem identifier changed from 3 to 2",
            "data_selection": (
                "All original displayed arrays, vertices and curve coordinates retained"
            ),
        }
        out = save_publication_figure(
            figure,
            run / name,
            root=ROOT,
            figure_id=name,
            profile=replace(
                profile,
                max_height_mm=114.0 if name == "fig_s2" else profile.max_height_mm,
                preview_dpi=450 if name == "fig_s2" else 600,
            ),
            sources=[
                baseline,
                trace.base.NPZ,
                trace.base.SVG,
                TRACE / "render_traced_theory_figure.py",
                ROOT / "code/scripts/render_theory_story_figure.py",
            ],
            plot_script=Path(__file__),
            config_path=support.frozen.DESIGN,
            metadata=metadata,
        )
        pdf = out.parent / f"{name}.pdf"
        if not (out.parent / f"{name}.png").is_file():
            raise FileNotFoundError("The publication exporter did not write its PNG.")
        record_inherited_exceptions(out, qa)
        paths[name] = pdf.relative_to(ROOT).as_posix()
        result = verify_pdf(baseline, pdf)
        write_json(qa / f"{name}_identity.json", result)
        for tool_name, args in {
            "font": ["audit_pdf_text.py", str(pdf), "--min-pt", "6.5", "--json"],
            "collision": [
                "audit_figure_collisions.py",
                str(pdf),
                "--json-out",
                str(qa / f"{name}_collisions.json"),
            ],
            "source": ["validate_figure.py", str(Path(__file__)), "--json"],
        }.items():
            run_required_check(
                [sys.executable, str(SKILL / args[0]), *args[1:]],
                log_path=qa / f"{name}_{tool_name}.log",
                timeout=90,
            )
        plt.close(figure)
    write_json(
        run / "source_identity.json",
        {
            "inputs": sources,
            "array_hashes": array_hashes,
            "curves_match_sealed_paths": curve_paths == prior["curve_paths"],
            "changes": changes,
            "outputs": paths,
            "new_solver": False,
            "new_objective_evaluation": False,
        },
    )
    (run / "changes.diff").write_text(
        "".join(
            difflib.unified_diff(
                [i["before"] + "\n" for v in changes.values() for i in v],
                [i["after"] + "\n" for v in changes.values() for i in v],
                fromfile="sealed_labels",
                tofile="numbered_labels",
            )
        ),
        encoding="utf-8",
    )
    print(json.dumps({"run": run.relative_to(ROOT).as_posix(), "outputs": paths}))


if __name__ == "__main__":
    main()
