"""Bounded deterministic ROI decoding for the pinned public Xenium Zarr archive."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import TypeAlias
from zipfile import ZipFile

import numpy as np
from numpy.typing import NDArray

Array: TypeAlias = NDArray[np.float64]


def decode_lz4(data: bytes, size: int) -> bytes:
    """Decode a bounded raw LZ4 block from the known original archive."""
    pos = 0
    result = bytearray()

    def length(initial: int) -> int:
        nonlocal pos
        if initial != 15:
            return initial
        while pos < len(data):
            increment = data[pos]
            pos += 1
            initial += increment
            if increment != 255:
                return initial
        raise ValueError("Truncated LZ4 length.")

    while pos < len(data):
        token = data[pos]
        pos += 1
        literals = length(token >> 4)
        if pos + literals > len(data) or len(result) + literals > size:
            raise ValueError("LZ4 literal block exceeds the expected bounds.")
        result.extend(data[pos : pos + literals])
        pos += literals
        if pos == len(data):
            break
        if pos + 2 > len(data):
            raise ValueError("Truncated LZ4 offset.")
        offset = struct.unpack_from("<H", data, pos)[0]
        pos += 2
        count = length(token & 15) + 4
        if not 1 <= offset <= len(result) or len(result) + count > size:
            raise ValueError("LZ4 match extends outside the expected bounds.")
        for _ in range(count):
            result.append(result[-offset])
    if len(result) != size:
        raise ValueError("Raw LZ4 block decoded to the wrong size.")
    return bytes(result)


def read_rois(path: Path, expected_sha256: str) -> list[tuple[int, Array]]:
    """Decode the four exterior rings from the sealed Zarr v2 ZIP."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("The public ROI archive changed.")
    with ZipFile(path) as archive:
        prefix = "sandbox.zarr/shapes/rois"
        values = {}
        for key in ("Index", "offset0", "offset1"):
            payload = archive.read(f"{prefix}/{key}/0")
            values[key] = np.frombuffer(payload[16:], dtype="<i8")
        meta = json.loads(archive.read(f"{prefix}/coords/.zarray"))
        payload = archive.read(f"{prefix}/coords/0/0")
    dims = tuple(meta["shape"])
    if (
        meta["chunks"] != list(dims)
        or meta["dtype"] != "<f8"
        or meta["filters"] is not None
        or meta["compressor"]["cname"] != "lz4"
        or meta["compressor"]["shuffle"] != 1
    ):
        raise ValueError("This audit expects the registered split/shuffled ROI chunk.")
    _, _, flags, width, nbytes, block, packed = struct.unpack_from("<BBBBIII", payload)
    offset = struct.unpack_from("<I", payload, 16)[0]
    if flags != 33 or width != 8 or nbytes != block or packed != len(payload) or offset != 20:
        raise ValueError("Unexpected Blosc chunk wrapper.")
    streams = []
    for _ in range(width):
        count = struct.unpack_from("<I", payload, offset)[0]
        offset += 4
        stream = payload[offset : offset + count]
        offset += count
        if len(stream) != count:
            raise ValueError("Truncated split stream.")
        streams.append(stream if count == nbytes // width else decode_lz4(stream, nbytes // width))
    if offset != len(payload):
        raise ValueError("Unexpected trailing ROI bytes.")
    transposed = np.frombuffer(b"".join(streams), dtype=np.uint8).reshape(width, -1)
    xy = np.frombuffer(transposed.T.copy().tobytes(), dtype="<f8").reshape(dims)
    if (
        not np.array_equal(values["Index"], np.arange(4))
        or not np.array_equal(values["offset1"], np.arange(5))
        or values["offset0"][-1] != len(xy)
        or not np.isfinite(xy).all()
    ):
        raise ValueError("Archive no longer contains four single-ring polygons.")
    result = []
    for idx, (begin, end) in enumerate(
        zip(values["offset0"][:-1], values["offset0"][1:], strict=True)
    ):
        poly = xy[begin:end]
        if len(poly) < 4 or not np.array_equal(poly[0], poly[-1]):
            raise ValueError(f"ROI {idx} is not a closed exterior ring.")
        result.append((idx, poly[:-1]))
    return result
