"""Offline fixtures only: no live request and no project data read."""

import gzip
import hashlib
import io
import json
import sys
import urllib.error
from pathlib import Path
from typing import Any

import pytest

import acquire_merfish_expression as acquisition
from acquire_merfish_expression import (
    ScopedRedirectHandler,
    download_resource,
    inspect_header,
    validate_bytes,
    validate_resource,
)


def resource(payload: bytes) -> dict[str, Any]:
    return {
        "name": "STalign_S2R2.csv.gz",
        "side": "target",
        "url": "https://zenodo.org/api/records/8384019/files/STalign_S2R2.csv.gz/content",
        "expected_bytes": len(payload),
        "published_md5": hashlib.md5(payload).hexdigest(),
    }


class Response(io.BytesIO):
    def geturl(self) -> str:
        return "https://zenodo.org/api/records/8384019/files/STalign_S2R2.csv.gz/content"


class Opener:
    def __init__(self, payload: bytes, failures: int = 0) -> None:
        self.payload = payload
        self.failures = failures
        self.calls = 0

    def open(self, request: Any, timeout: int) -> Response:
        self.calls += 1
        assert timeout == 45
        assert request.get_method() == "GET"
        if self.calls <= self.failures:
            raise urllib.error.URLError("offline fixture transient failure")
        return Response(self.payload)


def config() -> dict[str, Any]:
    return {"maximum_attempts_per_resource": 2, "read_timeout_seconds": 45, "chunk_bytes": 7}


def test_scope_rejects_unapproved_file_or_destination() -> None:
    r = resource(b"a")
    validate_resource(r)
    with pytest.raises(ValueError):
        validate_resource({**r, "url": "https://example.com/file"})
    with pytest.raises(ValueError):
        validate_resource({**r, "name": "other.csv.gz"})


def test_original_checksum_and_sha_are_distinct(tmp_path: Path) -> None:
    data = b"public test bytes"
    p = tmp_path / "fixture"
    p.write_bytes(data)
    result = validate_bytes(p, resource(data))
    assert result["sha256"] == hashlib.sha256(data).hexdigest()
    with pytest.raises(ValueError):
        validate_bytes(p, {**resource(data), "published_md5": "0" * 32})


def test_header_preserves_cell_id_name_without_parsing_rows(tmp_path: Path) -> None:
    p = tmp_path / "fixture.gz"
    p.write_bytes(
        gzip.compress(b"cell_id,center_x,center_y,GeneA,affine_x\n001,1,2,3,999\n", mtime=0)
    )
    assert inspect_header(p) == ["cell_id", "center_x", "center_y", "GeneA", "affine_x"]


def test_duplicate_header_is_rejected(tmp_path: Path) -> None:
    p = tmp_path / "fixture.gz"
    p.write_bytes(gzip.compress(b"cell_id,x,x\n", mtime=0))
    with pytest.raises(ValueError):
        inspect_header(p)


def test_download_streams_inert_bytes_and_keeps_quarantine_roles(tmp_path: Path) -> None:
    payload = gzip.compress(b"cell_id,x,y,GeneA\n001,1,2,3\n", mtime=0)
    opener = Opener(payload)
    result = download_resource(resource(payload), tmp_path, config(), opener)
    assert opener.calls == 1 and result["role"].startswith("quarantine")
    assert (tmp_path / result["name"]).read_bytes() == payload
    assert not list(tmp_path.glob("*.part"))
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_retry_is_bounded_and_first_failure_is_retained(tmp_path: Path) -> None:
    payload = gzip.compress(b"cell_id,x,y\n001,1,2\n", mtime=0)
    opener = Opener(payload, failures=1)
    download_resource(resource(payload), tmp_path, config(), opener)
    assert opener.calls == 2
    first = json.loads(next(tmp_path.glob("*attempt_001.json")).read_text(encoding="utf-8"))
    assert first["status"] == "FAIL"


def test_two_failed_requests_stop_without_final_file(tmp_path: Path) -> None:
    payload = gzip.compress(b"id,x\n", mtime=0)
    opener = Opener(payload, failures=99)
    with pytest.raises(urllib.error.URLError):
        download_resource(resource(payload), tmp_path, config(), opener)
    assert opener.calls == 2 and not (tmp_path / "STalign_S2R2.csv.gz").exists()


def test_integrity_failure_does_not_retry_or_erase_partial(tmp_path: Path) -> None:
    payload = gzip.compress(b"id,x\n", mtime=0)
    opener = Opener(payload)
    with pytest.raises(ValueError):
        download_resource(
            {**resource(payload), "published_md5": "0" * 32}, tmp_path, config(), opener
        )
    assert opener.calls == 1 and len(list(tmp_path.glob("*.part"))) == 1


def test_existing_final_file_is_never_overwritten(tmp_path: Path) -> None:
    payload = b"unchanged"
    (tmp_path / "STalign_S2R2.csv.gz").write_bytes(payload)
    opener = Opener(payload)
    with pytest.raises(FileExistsError):
        download_resource(resource(payload), tmp_path, config(), opener)
    assert opener.calls == 0 and (tmp_path / "STalign_S2R2.csv.gz").read_bytes() == payload


def test_excessive_retry_config_rejected_before_open(tmp_path: Path) -> None:
    payload = b"fixture"
    opener = Opener(payload)
    with pytest.raises(ValueError):
        download_resource(
            resource(payload), tmp_path, {**config(), "maximum_attempts_per_resource": 3}, opener
        )
    assert opener.calls == 0


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/file",
        "http://zenodo.org/file",
        "https://zenodo.org:8443/file",
        "https://user:pass@zenodo.org/file",
    ],
)
def test_redirect_cannot_expand_authorized_destination(url: str) -> None:
    with pytest.raises(urllib.error.URLError):
        ScopedRedirectHandler().redirect_request(None, None, 302, "fixture", {}, url)


def test_default_prepare_never_constructs_network_opener(tmp_path: Path, monkeypatch: Any) -> None:
    fake_run = tmp_path / "runs/quality/fixture_001"
    fake_run.mkdir(parents=True)
    (fake_run / "run_metadata.json").write_text("{}", encoding="utf-8")
    fake_config = tmp_path / "config.json"
    r = resource(b"fixture")
    fake_config.write_text(
        json.dumps({"resources": [r], "total_expected_bytes": r["expected_bytes"]}),
        encoding="utf-8",
    )

    def forbidden(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("The default plan must never construct any network opener")

    monkeypatch.setattr(acquisition, "ROOT", tmp_path)
    monkeypatch.setattr(acquisition, "CONFIG", fake_config)
    monkeypatch.setattr(acquisition.urllib.request, "build_opener", forbidden)
    monkeypatch.setattr(sys, "argv", ["fixture", "--run-directory", str(fake_run)])
    assert acquisition.main() == 0
    assert (
        json.loads((fake_run / "prepared_acquisition.json").read_text())["status"]
        == "PREPARED, NO NETWORK"
    )
