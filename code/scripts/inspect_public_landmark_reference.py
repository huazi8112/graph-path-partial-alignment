"""Inspect the narrow public landmark NPY schema without unpickling or code execution.

Only NPY v1 object scalars containing group-to-point-list dictionaries are accepted.
Pickle opcodes construct inert Python metadata nodes; GLOBAL never imports a module,
REDUCE never calls anything, and BUILD never invokes a state restoration method.
Coordinates are checked for finite float64 representation and excluded from output.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import pickletools
import re
import struct
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

MAX_BYTES = 64 * 1024
MAX_OPERATIONS = 4096
MAX_FRAME_BYTES = 128 * 1024 * 1024
MAX_AXIS_LENGTH = 4096
GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}
Record = dict[str, Any]


@dataclass(frozen=True)
class Symbol:
    """An allowed name, never resolved into a Python function or class."""

    module: str
    name: str


@dataclass
class InertCall:
    """Unevaluated REDUCE constructor arguments and uninterpreted BUILD state."""

    symbol: Symbol
    arguments: tuple[Any, ...]
    state: Any = None


def _inert_parse(payload: bytes) -> tuple[Any, dict[str, int]]:
    stack: list[Any] = []
    memo: dict[int, Any] = {}
    mark = object()
    counts: Counter[str] = Counter()
    finished = False

    def pop() -> Any:
        if not stack:
            raise ValueError("Malformed pickle stack underflow.")
        return stack.pop()

    def marked() -> list[Any]:
        values: list[Any] = []
        while stack:
            value = pop()
            if value is mark:
                return values[::-1]
            values.append(value)
        raise ValueError("Malformed pickle MARK nesting.")

    try:
        operations = pickletools.genops(payload)
        for number, (opcode, argument, position) in enumerate(operations, 1):
            if number > MAX_OPERATIONS:
                raise ValueError("Pickle operation limit exceeded.")
            name = opcode.name
            counts[name] += 1
            if number == 1 and (name != "PROTO" or argument != 3):
                raise ValueError("Only the observed protocol-3 landmark schema is supported.")
            if name == "PROTO":
                if number != 1 or argument != 3:
                    raise ValueError("Unexpected pickle protocol marker.")
            elif name == "GLOBAL":
                parts = str(argument).split(" ")
                if len(parts) != 2 or tuple(parts) not in GLOBALS:
                    raise ValueError("Unsupported GLOBAL; no symbol was imported or executed.")
                stack.append(Symbol(parts[0], parts[1]))
            elif name in ("BININT", "BININT1", "INT"):
                if not isinstance(argument, int) or abs(argument) > MAX_OPERATIONS:
                    raise ValueError("Unsupported integer metadata.")
                stack.append(argument)
            elif name == "BINUNICODE":
                if not isinstance(argument, str) or len(argument) > 128:
                    raise ValueError("Unsupported string metadata.")
                stack.append(argument)
            elif name == "SHORT_BINBYTES":
                if not isinstance(argument, bytes) or len(argument) > 8:
                    raise ValueError("Only fixed-width scalar/tag bytes are supported.")
                stack.append(argument)
            elif name in ("NEWTRUE", "NEWFALSE", "NONE"):
                stack.append(True if name == "NEWTRUE" else False if name == "NEWFALSE" else None)
            elif name == "MARK":
                stack.append(mark)
            elif name == "EMPTY_TUPLE":
                stack.append(())
            elif name == "EMPTY_LIST":
                stack.append([])
            elif name == "EMPTY_DICT":
                stack.append({})
            elif name in ("TUPLE1", "TUPLE2", "TUPLE3"):
                amount = int(name[-1])
                stack.append(tuple(pop() for _ in range(amount))[::-1])
            elif name == "TUPLE":
                stack.append(tuple(marked()))
            elif name in ("BINPUT", "BINGET"):
                if not isinstance(argument, int) or not 0 <= argument < MAX_OPERATIONS:
                    raise ValueError("Unsupported pickle memo index.")
                if name == "BINPUT":
                    if not stack:
                        raise ValueError("Memo assignment has no value.")
                    memo[argument] = stack[-1]
                else:
                    if argument not in memo:
                        raise ValueError("Missing pickle memo entry.")
                    stack.append(memo[argument])
            elif name == "REDUCE":
                arguments, symbol = pop(), pop()
                if not isinstance(arguments, tuple) or not isinstance(symbol, Symbol):
                    raise ValueError("Only inert named constructor tuples are supported.")
                if symbol == Symbol("numpy", "ndarray"):
                    raise ValueError("Direct ndarray constructor calls are unsupported.")
                stack.append(InertCall(symbol, arguments))
            elif name == "BUILD":
                state, node = pop(), pop()
                if (
                    not isinstance(node, InertCall)
                    or node.state is not None
                    or node.symbol
                    not in (
                        Symbol("numpy", "dtype"),
                        Symbol("numpy.core.multiarray", "_reconstruct"),
                    )
                ):
                    raise ValueError("Unsupported inert BUILD target.")
                node.state = state
                stack.append(node)
            elif name in ("APPEND", "APPENDS"):
                values = [pop()] if name == "APPEND" else marked()
                if not stack or not isinstance(stack[-1], list):
                    raise ValueError("List opcode has no inert list target.")
                stack[-1].extend(values)
            elif name == "SETITEM":
                value, key = pop(), pop()
                if not stack or not isinstance(stack[-1], dict) or not isinstance(key, str):
                    raise ValueError("Only string-keyed group dictionaries are supported.")
                if key in stack[-1]:
                    raise ValueError("Duplicate group dictionary key.")
                stack[-1][key] = value
            elif name == "STOP":
                if len(stack) != 1 or position is None or position + 1 != len(payload):
                    raise ValueError("Malformed pickle termination or trailing data.")
                finished = True
            else:
                raise ValueError("Unsupported pickle opcode: " + name)
            if len(stack) > MAX_OPERATIONS:
                raise ValueError("Pickle stack limit exceeded.")
    except (OverflowError, IndexError, KeyError, UnicodeError) as exc:
        raise ValueError("Malformed bounded pickle metadata.") from exc
    if not finished or len(stack) != 1:
        raise ValueError("Missing complete pickle STOP.")
    return stack[0], dict(counts)


def _dtype(node: Any, descriptor: str) -> str:
    if (
        not isinstance(node, InertCall)
        or node.symbol != Symbol("numpy", "dtype")
        or node.arguments != (descriptor, False, True)
    ):
        raise ValueError("Unexpected inert scalar/array dtype.")
    state = node.state
    if (
        not isinstance(state, tuple)
        or len(state) != 8
        or state[0] != 3
        or state[2:7] != (None, None, None, -1, -1)
    ):
        raise ValueError("Unsupported dtype state metadata.")
    if descriptor == "O8":
        if state[1] != "|" or state[7] != 63:
            raise ValueError("Unsupported object dtype state.")
    elif descriptor == "f8":
        if state[1] not in ("<", ">") or state[7] != 0:
            raise ValueError("Unsupported float64 byte order or flags.")
    else:
        raise ValueError("Unsupported dtype descriptor.")
    return str(state[1])


def _finite_scalar(node: Any) -> float:
    if (
        not isinstance(node, InertCall)
        or node.symbol != Symbol("numpy.core.multiarray", "scalar")
        or len(node.arguments) != 2
        or node.state is not None
    ):
        raise ValueError("Each coordinate must be an inert NumPy float64 scalar.")
    dtype, payload = node.arguments
    byte_order = _dtype(dtype, "f8")
    if not isinstance(payload, bytes) or len(payload) != 8:
        raise ValueError("A float64 coordinate has invalid byte length.")
    value = float(struct.unpack(byte_order + "d", payload)[0])
    if not math.isfinite(value):
        raise ValueError("A coordinate is nonfinite; coordinates are never reported.")
    return value


def _reference_details(path: Path) -> tuple[Record, list[tuple[float, float]]]:
    """Validate inert structure; numeric points stay private and only in memory."""
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("Public reference exceeds the 64 KiB inspection limit.")
    if len(data) < 10 or data[:6] != b"\x93NUMPY" or data[6:8] != b"\x01\x00":
        raise ValueError("Only NPY version 1.0 is supported.")
    length = struct.unpack("<H", data[8:10])[0]
    if not 1 <= length <= 8192 or 10 + length >= len(data):
        raise ValueError("Invalid bounded NPY header length.")
    try:
        header = ast.literal_eval(data[10 : 10 + length].decode("latin1").strip())
    except (SyntaxError, ValueError) as exc:
        raise ValueError("Malformed literal NPY header.") from exc
    if (
        not isinstance(header, dict)
        or set(header) != {"descr", "fortran_order", "shape"}
        or header["descr"] != "|O"
        or header["fortran_order"] is not False
        or not isinstance(header["shape"], tuple)
        or header["shape"] != ()
    ):
        raise ValueError("Only the scalar object-array NPY header schema is supported.")
    root, counts = _inert_parse(data[10 + length :])
    if (
        not isinstance(root, InertCall)
        or root.symbol != Symbol("numpy.core.multiarray", "_reconstruct")
        or root.arguments != (Symbol("numpy", "ndarray"), (0,), b"b")
    ):
        raise ValueError("Unsupported inert root array reconstruction.")
    state = root.state
    if (
        not isinstance(state, tuple)
        or len(state) != 5
        or state[:2] != (1, ())
        or state[3] is not False
        or not isinstance(state[4], list)
        or len(state[4]) != 1
    ):
        raise ValueError("Unsupported scalar object-array state.")
    _dtype(state[2], "O8")
    groups = state[4][0]
    if not isinstance(groups, dict) or not 1 <= len(groups) <= 32:
        raise ValueError("Expected a nonempty bounded group dictionary.")
    group_counts = {}
    coordinates: list[tuple[float, float]] = []
    for name, points in groups.items():
        if (
            not isinstance(name, str)
            or not 1 <= len(name) <= 64
            or not isinstance(points, (list, tuple))
        ):
            raise ValueError("Unsupported group name or point-list representation.")
        for point in points:
            if not isinstance(point, tuple) or len(point) != 2:
                raise ValueError("Each structural point must be exactly a two-scalar tuple.")
            coordinates.append((_finite_scalar(point[0]), _finite_scalar(point[1])))
        group_counts[name] = len(points)
    metadata = dict(
        bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        header=dict(version=[1, 0], descriptor="|O", shape=[], fortran_order=False),
        groups=group_counts,
        group_names=sorted(group_counts),
        point_count=sum(group_counts.values()),
        opcode_count=sum(counts.values()),
        opcode_counts=counts,
        coordinates_reported=False,
    )
    return metadata, coordinates


def inspect_reference(path: Path) -> Record:
    """Validate one <=64 KiB object-scalar NPY and return coordinate-free metadata."""
    return _reference_details(path)[0]


class BinaryReader(Protocol):
    """Minimal structural interface for reading a bounded ZIP member."""

    def read(self, size: int = -1) -> bytes:
        """Read bytes without object deserialization."""
        ...

    def tell(self) -> int:
        """Return the uncompressed position."""
        ...


def _numeric_header(stream: BinaryReader, size: int) -> Record:
    prefix = stream.read(8)
    if prefix[:6] != b"\x93NUMPY" or prefix[6:] not in (b"\x01\x00", b"\x02\x00"):
        raise ValueError("Numeric frame members require NPY version 1.0 or 2.0.")
    width = 2 if prefix[6:] == b"\x01\x00" else 4
    encoded_length = stream.read(width)
    if len(encoded_length) != width:
        raise ValueError("Truncated numeric NPY header length.")
    length = struct.unpack("<H" if width == 2 else "<I", encoded_length)[0]
    if not 1 <= length <= 8192:
        raise ValueError("Numeric NPY header exceeds its bounded size.")
    encoded_header = stream.read(length)
    if len(encoded_header) != length:
        raise ValueError("Truncated numeric NPY header.")
    try:
        header = ast.literal_eval(encoded_header.decode("latin1").strip())
    except (SyntaxError, ValueError) as exc:
        raise ValueError("Malformed literal numeric NPY header.") from exc
    if not isinstance(header, dict) or set(header) != {"descr", "shape", "fortran_order"}:
        raise ValueError("Unsupported numeric frame header fields.")
    descriptor, shape = header["descr"], header["shape"]
    if not isinstance(descriptor, str):
        raise ValueError("Object or structured frame dtype is forbidden.")
    match = re.fullmatch(r"([<>=|])([fiu])([1248])", descriptor)
    if match is None:
        raise ValueError("Object or non-real-numeric frame dtype is forbidden.")
    order, kind, itemsize_text = match.groups()
    itemsize = int(itemsize_text)
    codes = {
        ("f", 2): "e",
        ("f", 4): "f",
        ("f", 8): "d",
        ("i", 1): "b",
        ("i", 2): "h",
        ("i", 4): "i",
        ("i", 8): "q",
        ("u", 1): "B",
        ("u", 2): "H",
        ("u", 4): "I",
        ("u", 8): "Q",
    }
    if (kind, itemsize) not in codes:
        raise ValueError("Unsupported real-numeric frame width.")
    if (
        not isinstance(shape, tuple)
        or not 1 <= len(shape) <= 3
        or any(type(value) is not int or value < 1 for value in shape)
        or type(header["fortran_order"]) is not bool
    ):
        raise ValueError("Numeric frame shape must have one to three positive dimensions.")
    if math.prod(shape) * itemsize != size - stream.tell():
        raise ValueError("Numeric frame member size does not match its header.")
    endian = order if order in ("<", ">") else "<" if sys.byteorder == "little" else ">"
    return dict(
        descriptor=descriptor,
        shape=shape,
        fortran_order=header["fortran_order"],
        itemsize=itemsize,
        endian=endian,
        code=codes[kind, itemsize],
    )


def _axis(stream: BinaryReader, header: Record) -> tuple[Record, tuple[float, float]]:
    shape = header["shape"]
    if len(shape) != 1 or not 2 <= shape[0] <= MAX_AXIS_LENGTH:
        raise ValueError("Frame axes must be 1D with 2..4096 entries.")
    expected = shape[0] * header["itemsize"]
    data = stream.read(expected)
    if len(data) != expected:
        raise ValueError("Truncated numeric axis payload.")
    values = tuple(
        float(value) for value in struct.unpack(header["endian"] + header["code"] * shape[0], data)
    )
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Frame axes must be finite.")
    increments = [right - left for left, right in zip(values, values[1:])]
    if not (all(value > 0 for value in increments) or all(value < 0 for value in increments)):
        raise ValueError("Frame axes must be strictly monotone.")
    step = (values[-1] - values[0]) / (len(values) - 1)
    deviation = max(abs(value - step) for value in increments)
    uniform = deviation <= max(1e-9, abs(step) * 1e-7)
    low = min(values[0] - increments[0] / 2, values[-1] + increments[-1] / 2)
    high = max(values[0] - increments[0] / 2, values[-1] + increments[-1] / 2)
    return (
        dict(
            length=len(values),
            step=step,
            minimum=min(values),
            maximum=max(values),
            monotone="increasing" if step > 0 else "decreasing",
            uniform=uniform,
            maximum_step_deviation=deviation,
            extent=[low, high],
            descriptor=header["descriptor"],
        ),
        (low, high),
    )


def inspect_frame(reference_path: Path, frame_path: Path) -> Record:
    """Check landmark containment in its corresponding numeric density raster frame.

    ZIP members must be exactly x.npy/y.npy/I.npy, real numeric, with at most
    128 MiB total uncompressed data. Axes have <=4096 entries. Only axes and the
    I header are read; raster values are not loaded. I uses [...,y,x] ordering.
    Landmark values are decoded with struct only in memory and never returned.
    No coordinate transformation, registration, TRE or physical-unit inference occurs.
    """
    metadata, coordinates = _reference_details(reference_path)
    with zipfile.ZipFile(frame_path) as archive:
        members = archive.infolist()
        if len(members) != 3 or {info.filename for info in members} != {"x.npy", "y.npy", "I.npy"}:
            raise ValueError("Frame packet must contain exactly x.npy, y.npy and I.npy once.")
        if sum(info.file_size for info in members) > MAX_FRAME_BYTES or any(
            info.flag_bits & 1 for info in members
        ):
            raise ValueError("Frame exceeds 128 MiB uncompressed limit or is encrypted.")
        axes = {}
        extents = {}
        for name in ("x", "y"):
            info = archive.getinfo(name + ".npy")
            with archive.open(info) as stream:
                header = _numeric_header(stream, info.file_size)
                axes[name], extents[name] = _axis(stream, header)
        info = archive.getinfo("I.npy")
        with archive.open(info) as stream:
            image = _numeric_header(stream, info.file_size)
        if len(image["shape"]) not in (2, 3) or image["shape"][-2:] != (
            axes["y"]["length"],
            axes["x"]["length"],
        ):
            raise ValueError(
                "I shape must match [...,y,x] axis lengths; no row/column swap is inferred."
            )
    inside = sum(
        extents["x"][0] <= x <= extents["x"][1] and extents["y"][0] <= y <= extents["y"][1]
        for x, y in coordinates
    )
    digest = hashlib.sha256()
    with frame_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return dict(
        status=(
            "PASS"
            if inside == len(coordinates) and all(v["uniform"] for v in axes.values())
            else "WARNING"
        ),
        reference_sha256=metadata["sha256"],
        frame_sha256=digest.hexdigest(),
        axes=axes,
        image_shape=list(image["shape"]),
        image_descriptor=image["descriptor"],
        image_axis_order="[...,y,x]",
        image_values_loaded=False,
        landmarks_total=len(coordinates),
        landmarks_inside_extent=inside,
        landmarks_outside_extent=len(coordinates) - inside,
        coordinates_reported=False,
        actual_unit="pending_from_provider",
        semantic_correspondence="NOT_VERIFIED_BY_FRAME_CHECK",
    )


def inspect_pair(source: Path, target: Path) -> Record:
    """Inspect both immutable files; count agreement does not certify biological pairing."""
    first, second = inspect_reference(source), inspect_reference(target)
    aligned = first["groups"] == second["groups"] and first["point_count"] > 0
    return dict(
        status="PASS" if aligned else "WARNING",
        source=first,
        target=second,
        group_count_alignment=aligned,
        point_count_alignment=first["point_count"] == second["point_count"],
        semantic_correspondence="NOT_VERIFIED_BY_STRUCTURE",
        safety=(
            "Inert opcode metadata only; no unpickling, imports from GLOBAL, "
            "REDUCE calls or BUILD execution."
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-file", required=True, type=Path)
    parser.add_argument("--target-file", required=True, type=Path)
    parser.add_argument("--output-file", required=True, type=Path)
    parser.add_argument("--source-frame", type=Path)
    parser.add_argument("--target-frame", type=Path)
    args = parser.parse_args()
    from project_runtime import prepare_runtime, project_root

    root = project_root().resolve()
    prepare_runtime(root)
    paths = [
        (root / path).resolve() for path in (args.source_file, args.target_file, args.output_file)
    ]
    if any(not path.is_relative_to(root) for path in paths):
        raise ValueError("Inspection is restricted to the selected local paper project.")
    source, target, output = paths
    if output.exists() or not output.parent.is_dir():
        raise ValueError("Output must be a new file in an existing project directory.")
    report = inspect_pair(source, target)
    report["source"]["file"] = source.relative_to(root).as_posix()
    report["target"]["file"] = target.relative_to(root).as_posix()
    if (args.source_frame is None) != (args.target_frame is None):
        raise ValueError("Both source and target frame packets are required together.")
    if args.source_frame is not None:
        frames = [(root / path).resolve() for path in (args.source_frame, args.target_frame)]
        if any(not path.is_relative_to(root) for path in frames):
            raise ValueError("Frame paths must remain in the selected project.")
        report["frame_checks"] = dict(
            source=inspect_frame(source, frames[0]), target=inspect_frame(target, frames[1])
        )
        for role, path in zip(("source", "target"), frames):
            report["frame_checks"][role]["file"] = path.relative_to(root).as_posix()
        if any(value["status"] != "PASS" for value in report["frame_checks"].values()):
            report["status"] = "WARNING"
    report["inspector_binding"] = dict(
        path=Path(__file__).relative_to(root).as_posix(),
        sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(
        json.dumps(
            dict(
                status=report["status"],
                source_groups=report["source"]["groups"],
                target_groups=report["target"]["groups"],
                group_count_alignment=report["group_count_alignment"],
                coordinates_reported=False,
            )
        )
    )


if __name__ == "__main__":
    main()
