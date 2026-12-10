"""Acquire the four approved spatialLIBD high-resolution H&E images."""

import hashlib
import json
import logging
import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from project_runtime import new_artifact_directory, prepare_runtime

ROOT = Path(__file__).resolve().parents[2]
prepare_runtime(ROOT)

HOST = "https://spatial-dlpfc.s3.us-east-2.amazonaws.com"
SAMPLE_PAIRS = {
    "151673": "151673_151674",
    "151674": "151673_151674",
    "151669": "151669_151670",
    "151670": "151669_151670",
}
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def write_json(path: Path, payload: object) -> None:
    """Write one audit record at an unused path."""
    with path.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def acquire(sample: str, folder: Path, first_attempt: int) -> dict[str, Any]:
    """Stream one approved PNG and verify size, checksum and pixel decoding."""
    from PIL import Image

    name = f"{sample}_tissue_hires_image.png"
    url = f"{HOST}/images/{name}"
    final = ROOT / "data/raw/dlpfc" / f"pair_{SAMPLE_PAIRS[sample]}" / name
    attempts: list[dict[str, object]] = []
    opener = build_opener(ProxyHandler({}))
    for index in range(first_attempt, 3):
        part = folder / f"{sample}_attempt_{index}.part"
        attempt: dict[str, object] = {"attempt": index}
        attempts.append(attempt)
        try:
            request = Request(url, headers={"Accept-Encoding": "identity"})
            digest = hashlib.sha256()
            md5 = hashlib.md5(usedforsecurity=False)
            deadline = monotonic() + 75
            with opener.open(request, timeout=20) as response:
                attempt.update({"http": response.status, "headers": dict(response.headers.items())})
                write_json(folder / f"{sample}_attempt_{index}_headers.json", attempt)
                if response.geturl() != url or response.status != 200:
                    raise ValueError(f"Unexpected response at {response.geturl()}")
                count = 0
                with part.open("xb") as stream:
                    while chunk := response.read1(1024 * 1024):
                        stream.write(chunk)
                        digest.update(chunk)
                        md5.update(chunk)
                        count += len(chunk)
                        if monotonic() > deadline:
                            raise TimeoutError(f"75-second body deadline after {count} bytes")
                etag = response.headers.get("ETag", "").strip('"')
                declared = response.headers.get("Content-Length")
            if declared is None or count != int(declared):
                raise ValueError(f"Length mismatch: read {count}, published {declared}")
            etag_md5 = len(etag) == 32 and all(char in "0123456789abcdef" for char in etag)
            if etag_md5 and md5.hexdigest() != etag:
                raise ValueError("MD5 differs from single-part S3 ETag")
            with part.open("rb") as stream:
                header = stream.read(33)
            if header[:8] != PNG_SIGNATURE or header[12:16] != b"IHDR":
                raise ValueError("Response is missing the PNG signature or IHDR")
            width, height = struct.unpack(">II", header[16:24])
            with Image.open(part) as image:
                if image.format != "PNG" or image.size != (width, height):
                    raise ValueError("PNG dimensions differ from the decoded image")
                image.verify()
            with Image.open(part) as image:
                image.load()
                mode = image.mode
            if final.exists():
                raise FileExistsError(f"Refusing to overwrite {final.name}")
            part.rename(final)
            return {
                "sample": sample,
                "url": url,
                "status": "PASS",
                "attempts": attempts,
                "path": final.relative_to(ROOT).as_posix(),
                "bytes": count,
                "sha256": digest.hexdigest(),
                "md5": md5.hexdigest(),
                "md5_matches_s3_etag": etag_md5,
                "etag": etag,
                "image_size": [width, height],
                "mode": mode,
            }
        except HTTPError as error:
            attempt.update({"http": error.code, "error": str(error)})
            if error.code < 500:
                break
        except (OSError, ValueError) as error:
            reason = error.reason if isinstance(error, URLError) else error
            attempt.update({"error_type": type(reason).__name__, "error": str(reason)})
            if isinstance(error, FileExistsError):
                break
        logging.warning("%s attempt %d failed: %s", sample, index, attempt)
    return {"sample": sample, "url": url, "status": "FAIL", "attempts": attempts}


def main() -> int:
    """Acquire only the authorized object list and retain failed attempts."""
    run = new_artifact_directory(ROOT, "research", "dlpfc_histology_acquisition")
    folder = run / "checks" / "acquisition"
    folder.mkdir(parents=True)
    logging.basicConfig(filename=run / "run.log", encoding="utf8", level=logging.INFO)
    write_json(
        run / "effective_config.json", {"host": HOST, "samples": SAMPLE_PAIRS, "direct": True}
    )
    retry_samples = set(sys.argv[1:])
    if not retry_samples.issubset(SAMPLE_PAIRS):
        raise ValueError("Retry IDs must be on the approved sample list")
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [
            pool.submit(acquire, sample, folder, 2 if sample in retry_samples else 1)
            for sample in SAMPLE_PAIRS
        ]
        results = [future.result() for future in futures]
    passed = all(result["status"] == "PASS" for result in results)
    write_json(run / "acquisition_manifest.json", results)
    write_json(
        run / "status.json", {"execution": "PASS" if passed else "FAIL", "scope": "png_acquisition"}
    )
    logging.info("Completed with %d accepted images", sum(r["status"] == "PASS" for r in results))
    print(run.relative_to(ROOT).as_posix())
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
