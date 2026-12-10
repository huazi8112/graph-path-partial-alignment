"""Prepare or explicitly execute two scoped public MERFISH container downloads."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from project_runtime import prepare_runtime, project_root, sha256

ROOT = project_root()
prepare_runtime(ROOT)
CONFIG = ROOT / "code/configs/merfish_expression_acquisition_v1.json"


def write_json(path: Path, value: Any) -> None:
    """Create a UTF8 record exclusively, preserving any existing failed attempt."""
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def validate_resource(resource: dict[str, Any]) -> None:
    """Restrict public URL/name/checksum metadata before any request is built."""
    name = resource["name"]
    if name not in ("STalign_S2R2.csv.gz", "STalign_S2R3_to_S2R2.csv.gz"):
        raise ValueError("Resource is outside the two-file acquisition scope.")
    expected = f"https://zenodo.org/api/records/8384019/files/{name}/content"
    if resource["url"] != expected or resource["expected_bytes"] <= 0:
        raise ValueError("Unexpected resource URL or size.")
    if re.fullmatch(r"[a-f0-9]{32}", resource["published_md5"]) is None:
        raise ValueError("Require the provider's fixed MD5 identity.")


class ScopedRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Allow only HTTPS redirects on the explicitly approved public host."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Any:
        parsed = urllib.parse.urlsplit(newurl)
        if (
            parsed.scheme != "https"
            or parsed.hostname != "zenodo.org"
            or parsed.username is not None
            or parsed.password is not None
            or parsed.port not in (None, 443)
        ):
            raise urllib.error.URLError("Redirect outside approved HTTPS zenodo.org scope.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def validate_bytes(path: Path, resource: dict[str, Any]) -> dict[str, Any]:
    """Check original compressed bytes; MD5 follows provider identity, SHA256 is recorded."""
    md5, strong = hashlib.md5(), hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            size += len(block)
            md5.update(block)
            strong.update(block)
    if size != resource["expected_bytes"] or md5.hexdigest() != resource["published_md5"]:
        raise ValueError("Compressed file size/MD5 differs from the cached provider identity.")
    return {"bytes": size, "md5": md5.hexdigest(), "sha256": strong.hexdigest()}


def inspect_header(path: Path) -> list[str]:
    """Read one bounded UTF8 CSV header; never coerce cell IDs or inspect row values."""
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as stream:
        line = stream.readline(1024 * 1024)
    if not line.endswith("\n") or not line.strip():
        raise ValueError("CSV header absent or exceeds the fixed one-MiB limit.")
    columns = next(csv.reader([line]))
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("CSV columns must be nonempty and unique before role admission.")
    return columns


def download_resource(
    resource: dict[str, Any], directory: Path, config: dict[str, Any], opener: Any
) -> dict[str, Any]:
    """Stream one exact public file with bounded retries; retain every failed partial.

    The caller must enforce user authorization. The opener is an I/O boundary and
    is injected for local byte-fixture tests. This function sends only a public
    resource URL and a static User-Agent, never project content or credentials.
    """
    validate_resource(resource)
    if config["maximum_attempts_per_resource"] not in (1, 2):
        raise ValueError("At most one retry is allowed.")
    final = directory / resource["name"]
    if final.exists():
        raise FileExistsError("Refuse to overwrite an existing provider container.")
    for attempt in range(1, config["maximum_attempts_per_resource"] + 1):
        part = directory / f"{resource['name']}.attempt_{attempt:03d}.part"
        event: dict[str, Any] = {"url": resource["url"], "attempt": attempt}
        started = time.perf_counter()
        try:
            request = urllib.request.Request(
                resource["url"], headers={"User-Agent": "Local-Research-Acquisition/1.0"}
            )
            with (
                opener.open(request, timeout=config["read_timeout_seconds"]) as response,
                part.open("xb") as stream,
            ):
                actual = urllib.parse.urlsplit(response.geturl())
                if actual.scheme != "https" or actual.hostname != "zenodo.org":
                    raise ValueError("Response escaped the approved public host.")
                total = 0
                while block := response.read(config["chunk_bytes"]):
                    total += len(block)
                    if total > resource["expected_bytes"]:
                        raise ValueError("Response exceeds the frozen expected byte count.")
                    stream.write(block)
            identity = validate_bytes(part, resource)
            columns = inspect_header(part)
            part.rename(final)
            event.update(status="PASS", seconds=time.perf_counter() - started, **identity)
            write_json(directory / f"{resource['name']}.attempt_{attempt:03d}.json", event)
            return {
                "name": final.name,
                "side": resource["side"],
                "url": resource["url"],
                **identity,
                "columns": columns,
                "role": "quarantine; column roles not admitted",
            }
        except (OSError, ValueError, urllib.error.URLError) as error:
            event.update(
                status="FAIL",
                error_type=type(error).__name__,
                error=str(error),
                seconds=time.perf_counter() - started,
            )
            write_json(directory / f"{resource['name']}.attempt_{attempt:03d}.json", event)
            logging.error("Scoped request failed: %s", event)
            terminal = (
                isinstance(error, ValueError)
                or isinstance(error, urllib.error.HTTPError)
                and error.code < 500
            )
            if terminal or attempt == config["maximum_attempts_per_resource"]:
                raise
    raise RuntimeError("Unreachable retry state.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-directory", type=Path, required=True)
    parser.add_argument("--execute-authorized", action="store_true")
    args = parser.parse_args()
    run = args.run_directory.resolve()
    if not run.is_relative_to(ROOT / "runs/quality") or not (run / "run_metadata.json").is_file():
        raise ValueError("Use a project-runtime allocated quality run.")
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    for resource in config["resources"]:
        validate_resource(resource)
    if sum(r["expected_bytes"] for r in config["resources"]) != config["total_expected_bytes"]:
        raise ValueError("Prepared total size does not equal the fixed resources.")
    if not args.execute_authorized:
        write_json(
            run / "prepared_acquisition.json",
            {
                "status": "PREPARED, NO NETWORK",
                "resources": config["resources"],
                "total_expected_bytes": config["total_expected_bytes"],
                "config_sha256": sha256(CONFIG),
                "requires_specific_user_authorization": True,
            },
        )
        print(
            json.dumps({"status": "PREPARED, NO NETWORK", "bytes": config["total_expected_bytes"]})
        )
        return 0
    if (run / "effective_config.json").exists():
        raise ValueError("This acquisition was already attempted; preserve evidence and stop.")
    logging.basicConfig(
        filename=run / "acquisition.log",
        encoding="utf-8",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        write_json(run / "effective_config.json", config)
        files = [
            Path(__file__),
            CONFIG,
            run / "acquisition_protocol.md",
            ROOT / "code/tests/test_merfish_expression_acquisition.py",
        ]
        write_json(
            run / "source_binding.json", {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}
        )
        with zipfile.ZipFile(run / "source_snapshot.zip", "x", zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, path.relative_to(ROOT).as_posix())
        quarantine = run / "quarantine"
        quarantine.mkdir()
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), ScopedRedirectHandler()
        )
        results = [
            download_resource(resource, quarantine, config, opener)
            for resource in config["resources"]
        ]
        write_json(run / "schema_inventory.json", results)
        write_json(
            run / "status.json",
            {
                "acquisition": "PASS",
                "input_admission": "PENDING explicit original-column allowlist",
                "algorithm_run": False,
                "raw_data_registry_updated": False,
            },
        )
    except Exception as error:
        logging.exception("Acquisition stopped; no network evasion or scientific fallback")
        write_json(
            run / "status.json",
            {"acquisition": "FAIL", "error_type": type(error).__name__, "error": str(error)},
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
