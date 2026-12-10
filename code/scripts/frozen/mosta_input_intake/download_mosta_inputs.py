"""Download the two approved MOSTA files with bounded resume and hash verification."""

from __future__ import annotations

import sys as _frozen_sys  # noqa: E402
from pathlib import Path as _FrozenPath  # noqa: E402

_frozen_sys.path.insert(0, str(_FrozenPath(__file__).resolve().parents[2]))

from frozen_runtime import bootstrap as _frozen_bootstrap  # noqa: E402
from frozen_runtime import input_path as _frozen_input  # noqa: E402
from frozen_runtime import optional_input as _frozen_optional  # noqa: E402

_FROZEN = _frozen_bootstrap(__file__)
if __name__ == "__main__":
    _FROZEN.prepare_output()


import concurrent.futures  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402
from urllib.error import HTTPError, URLError  # noqa: E402
from urllib.parse import urlsplit  # noqa: E402
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener  # noqa: E402


class RejectRedirect(HTTPRedirectHandler):
    def redirect_request(
        self, req: Request, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Request | None:
        raise ValueError(f"Redirect rejected outside pinned endpoints: {newurl}")


ROOT = _FROZEN.output_root
RUN = _FROZEN.run_directory()
DEST = (ROOT / "data/raw/mosta/embryo_e9_5_e10_5").resolve()
HDF5 = b"\x89HDF\r\n\x1a\n"
CHUNK = 4 * 1024 * 1024


def verify_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with _frozen_input(path).open("rb") as f:
        while block := f.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def fetch_file(record: dict[str, str]) -> dict:
    name, url = record["name"], record["url"]
    target = DEST / name
    staging = RUN / "checks/acquisition" / (name + ".part")
    if _frozen_optional(target).exists() or _frozen_optional(staging).exists():
        raise FileExistsError(f"Existing output associated with {name}")
    params = urlsplit(url)
    path = "/pub/SciRAID/stomics/STDS0000058/stomics/" + name
    allowed = ("E9.5_E1S1.MOSTA.h5ad", "E10.5_E1S1.MOSTA.h5ad")
    if (params.scheme, params.netloc, params.path, params.query) != (
        "https",
        "ftp.cngb.org",
        path,
        "",
    ) or name not in allowed:
        raise ValueError(f"URL outside the approved file scope: {url}")
    etag, length = record["ETag"], int(record["Content-Length"])
    if not etag or etag.startswith("W/") or length <= 0:
        raise ValueError(f"No strong ETag or byte length for {name}")
    digest = hashlib.sha256()
    attempt_log = []
    last_progress = 0.0
    complete = False
    for attempt in (1, 2):
        offset = _frozen_input(staging).stat().st_size if _frozen_optional(staging).exists() else 0
        headers = {
            "Accept-Encoding": "identity",
            "User-Agent": "MOSTA input verification",
            "If-Match": etag,
        }
        if offset:
            headers.update({"Range": f"bytes={offset}-", "If-Range": etag})
        start = time.monotonic()
        try:
            with _frozen_input(build_opener(ProxyHandler({}), RejectRedirect())).open(
                Request(url, headers=headers), timeout=38
            ) as response:
                valid_range = (
                    response.status == 206
                    and response.headers.get("Content-Range")
                    == f"bytes {offset}-{length-1}/{length}"
                )
                if (not offset and response.status != 200) or (offset and not valid_range):
                    raise ValueError(f"Unexpected response status or range for {name}")
                if (
                    response.headers.get("ETag") != etag
                    or int(response.headers["Content-Length"]) != length - offset
                ):
                    raise ValueError(f"Transfer identity mismatch against preflight: {name}")
                if response.headers.get("Content-Encoding") not in (None, "identity"):
                    raise ValueError(f"Unexpected content encoding for {name}")
                with _frozen_input(staging).open("ab" if offset else "xb") as stream:
                    while block := response.read(CHUNK):
                        stream.write(block)
                        digest.update(block)
                        offset += len(block)
                        now = time.monotonic()
                        if now - last_progress >= 18 or offset == length:
                            print(f"{name} {offset}/{length} bytes", flush=True)
                            last_progress = now
                if offset != length:
                    raise EOFError(f"Received {offset}, expected {length}: {name}")
            attempt_log.append(
                {"attempt": attempt, "seconds": time.monotonic() - start, "status": "complete"}
            )
            complete = True
            break
        except (OSError, EOFError, ValueError) as error:
            attempt_log.append(
                {"attempt": attempt, "seconds": time.monotonic() - start, "error": repr(error)}
            )
            print(f"{name}: {error!r}", flush=True)
            if isinstance(error, (ValueError, HTTPError)) or (
                isinstance(error, OSError)
                and not isinstance(error, (TimeoutError, ConnectionError, URLError))
            ):
                break
    entry = {
        "file_name": name,
        "url": url,
        "server_etag": etag,
        "server_content_length": length,
        "attempts": attempt_log,
    }
    if not complete:
        return {
            **entry,
            "status": "failed",
            "partial_bytes": (
                _frozen_input(staging).stat().st_size if _frozen_optional(staging).exists() else 0
            ),
        }
    with _frozen_input(staging).open("rb") as f:
        signature = f.read(8)
    if signature != HDF5:
        return {**entry, "status": "failed", "error": "Invalid HDF5 signature"}
    if _frozen_optional(target).exists():
        raise FileExistsError(str(target))
    staging.rename(target)
    actual = verify_sha(target)
    if actual != digest.hexdigest() or _frozen_input(target).stat().st_size != length:
        return {**entry, "status": "failed", "error": "Independent reread hash or length mismatch"}
    return {
        **entry,
        "status": "passed",
        "path": target.relative_to(ROOT).as_posix(),
        "bytes": length,
        "sha256": actual,
    }


def main() -> None:
    if not DEST.is_relative_to(ROOT.resolve()):
        raise ValueError("Data path is outside the project.")
    DEST.mkdir(parents=True, exist_ok=True)
    (RUN / "checks/acquisition").mkdir(parents=True, exist_ok=True)
    records = json.loads((_frozen_input(RUN / "server_headers.json")).read_text(encoding="utf-8"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(fetch_file, records))
    with (RUN / "download_receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")
    if not all(row["status"] == "passed" for row in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
