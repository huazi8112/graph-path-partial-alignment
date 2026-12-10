"""Score observed features on archived Xenium plans. No fitting occurs here."""

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))
from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402
from frozen_runtime import optional_input as _frozen_optional  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import csv  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402

OUT = _FROZEN.run_directory()
QUALITY = OUT.parent
SRC = QUALITY.parent / "research/xenium_serial_external_validation_001"
RAW = QUALITY / "xenium_serial_input_intake_001"
ARMS = ("ambient", "nominal", "inset", "euclidean")
FEATURES = ("nucleus_area_um2", "transcripts_per_um2")


def _checked(name: str, directory: Path, manifest: dict[str, str]) -> Path:
    path = directory / name
    if hashlib.sha256(_frozen_input(path).read_bytes()).hexdigest() != manifest[name]:
        raise ValueError(f"Unexpected source file {name}")
    return path


def bind() -> None:
    """Bind raw native cell identities and both observed features to the sealed plan order."""
    manifest = json.loads((_frozen_input(SRC / "sha256_manifest.json")).read_text())
    raw_manifest = json.loads((_frozen_input(RAW / "sha256_manifest.json")).read_text())
    bundle = {}
    diag = json.loads(
        _frozen_input(_checked("roi_fit_diagnostics.json", SRC, manifest)).read_text()
    )
    with np.load(_frozen_input(_checked("roi_sealed_plans.npz", SRC, manifest))) as plans:
        for side in (1, 2):
            raw_name = f"original/Xenium_FFPE_Human_Breast_Cancer_Rep{side}_cells.csv.gz"
            with gzip.open(_frozen_input(_checked(raw_name, RAW, raw_manifest)), "rt") as stream:
                table = {}
                for row in csv.DictReader(stream):
                    cell = int(row["cell_id"])
                    if cell in table:
                        raise ValueError(f"Duplicate cell ID {cell} in section {side}")
                    table[cell] = tuple(
                        float(row[k])
                        for k in (
                            "x_centroid",
                            "y_centroid",
                            "cell_area",
                            "nucleus_area",
                            "transcript_counts",
                        )
                    )
            for roi in range(4):
                key = f"r{roi}_s{side}"
                with np.load(
                    _frozen_input(_checked(f"rep{side}_roi_{roi}_paths.npz", SRC, manifest))
                ) as paths:
                    ids = paths["native_cell_ids"]
                    frame = np.array([table[i] for i in ids])
                    xy = frame[:, :2]
                    np.testing.assert_array_equal(xy, paths["native_xys_um"])
                    np.testing.assert_array_equal(xy, plans[f"r{roi}_rep{side}_xy_um"])
                    full = paths["ambient_um"]
                    tolerance = diag["config"]["path_change_tolerance"]
                    delta = paths["nominal_um"] - full
                    exposed = delta > tolerance * np.median(full[np.triu_indices(len(full), 1)])
                area, nuclei, counts = frame[:, 2:].T
                if min(area) <= 0 or min(nuclei) < 0 or min(counts) < 0:
                    raise ValueError(f"Invalid recorded area/count at {key}")
                obs = np.column_stack([nuclei, counts / area])
                assert np.isfinite(obs).all() and len(np.unique(ids)) == 192
                bundle[key + "_features"] = obs
                bundle[key + "_ids"] = ids
                bundle[key + "_exposed"] = exposed.any(axis=1)
                bundle[key + "_cell_area"] = area
                bundle[key + "_transcript_counts"] = counts
                if side == 1:
                    for arm in ARMS:
                        bundle[f"r{roi}_{arm}"] = plans[f"r{roi}_{arm}"]
                    chosen = diag["results"][str(roi)]["chosen_start"]
                    bundle[f"r{roi}_chosen"] = np.array([chosen[a] for a in ARMS])
    np.savez_compressed(OUT / "panel_inputs.npz", **bundle)
    sources = {
        f: v
        for f, v in manifest.items()
        if f in ("roi_fit_diagnostics.json", "roi_sealed_plans.npz")
        or ("_roi_" in f and f.endswith("_paths.npz"))
    }
    sources.update({f: v for f, v in raw_manifest.items() if f.endswith("cells.csv.gz")})
    (OUT / "source_sha256.json").write_text(json.dumps(sources, indent=2), encoding="utf8")


def _save(name: str, rows: list[dict[str, Any]]) -> None:
    with (OUT / name).open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def score() -> None:
    """Predict both features and retain abstentions and conditional paired MAEs."""
    details: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    with np.load(_frozen_input(OUT / "panel_inputs.npz")) as data:
        for roi in range(4):
            for side in (1, 2):
                key = f"r{roi}_s{side}"
                obs = data[key + "_features"]
                donor = data[f"r{roi}_s{3-side}_features"]
                exposed = data[key + "_exposed"]
                ids = data[key + "_ids"]
                for setting in ("0", "1", "2", "selected"):
                    pred = {"donor_median": np.tile(np.median(donor, axis=0), (192, 1))}
                    masses = {}
                    for j, arm in enumerate(ARMS):
                        s = data[f"r{roi}_chosen"][j] if setting == "selected" else int(setting)
                        t = data[f"r{roi}_{arm}"][s]
                        p = t if side == 1 else t.T
                        m = p.sum(axis=1)
                        assert np.isclose(m.sum(), 0.75, rtol=0, atol=1e-8)
                        assert (
                            p.min() >= -1e-10
                            and max(m.max(), p.sum(axis=0).max()) <= 1 / 192 + 1e-8
                        )
                        val = np.full_like(obs, np.nan)
                        valid = m > 1e-12
                        val[valid] = (p[valid] @ donor) / m[valid, None]
                        np.testing.assert_allclose(
                            val[valid],
                            np.stack([np.average(donor, weights=row, axis=0) for row in p[valid]]),
                        )
                        pred[arm] = val
                        masses[arm] = m
                    common = np.logical_and.reduce([m > 1e-12 for m in masses.values()])
                    for f, feature in enumerate(FEATURES):
                        index = dict(roi=roi, query_section=side, start=setting, feature=feature)
                        errors = {k: np.abs(v[:, f] - obs[:, f]) for k, v in pred.items()}
                        for i, cell in enumerate(ids):
                            details.append(
                                dict(
                                    **index,
                                    cell_id=cell,
                                    exposed=int(exposed[i]),
                                    common=int(common[i]),
                                    observed=obs[i, f],
                                    **{k + "_mass": v[i] for k, v in masses.items()},
                                    **{k + "_pred": v[i, f] for k, v in pred.items()},
                                    **{k + "_ae": v[i] for k, v in errors.items()},
                                )
                            )
                        for label, mask in (("exposed", exposed), ("unexposed", ~exposed)):
                            select = common & mask
                            maes = {
                                k + "_mae": float(v[select].mean()) if select.any() else None
                                for k, v in errors.items()
                            }
                            diff = errors["nominal"][select] - errors["ambient"][select]
                            groups.append(
                                dict(
                                    **index,
                                    stratum=label,
                                    eligible=int(mask.sum()),
                                    common=int(select.sum()),
                                    **{
                                        k + "_covered": int(sum(mask & (v > 1e-12)))
                                        for k, v in masses.items()
                                    },
                                    **maes,
                                    nominal_minus_ambient=float(diff.mean()) if len(diff) else None,
                                )
                            )
    assert len(details) == 12288 and len(groups) == 128
    _save("endpoint_scores.csv", details)
    _save("paired_mae.csv", groups)


if __name__ == "__main__":
    if not (_frozen_optional(OUT / "panel_inputs.npz")).exists():
        bind()
    score()
