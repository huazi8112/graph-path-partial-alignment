"""项目入口共用的进程环境；导入模块本身不创建文件或修改环境。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path


def project_root() -> Path:
    """根据入口位置确定项目根目录，不依赖终端当前目录。"""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file() and (parent / "code/src").is_dir():
            return parent
    raise FileNotFoundError("Project root markers were not found.")


def code_root(root: Path) -> Path:
    """Locate the code group; isolated legacy test fixtures may use a flat tree."""
    candidate = root / "code"
    return candidate if candidate.is_dir() else root


def cache_root_from_arguments(arguments: Sequence[str], base: Path) -> Path | None:
    """Locate caches beside explicitly selected outputs before importing libraries.

    ``base`` is the child process working directory. An output root can contain
    ``.local``; an unused output directory must remain absent until its producer
    creates it, so its cache belongs to a sibling ``.local/<output-name>``.
    """
    for flag in ("--output-root", "--work-dir", "--output", "--run-directory"):
        for index, argument in enumerate(arguments):
            if argument == flag:
                if index + 1 >= len(arguments) or arguments[index + 1].startswith("--"):
                    raise ValueError(f"A path is required after {flag}.")
                value = arguments[index + 1]
            elif argument.startswith(flag + "="):
                value = argument[len(flag) + 1 :]
            else:
                continue
            if not value:
                raise ValueError(f"A nonempty path is required for {flag}.")
            path = Path(value)
            output = (path if path.is_absolute() else base / path).resolve()
            if flag == "--output-root":
                return output / ".local"
            if flag == "--work-dir":
                return output / "runtime"
            return output.parent / ".local" / output.name
    return None


def runtime_cache_root(root: Path) -> Path:
    """Resolve process-local caches without changing the scientific source root.

    An absolute ``PAPER2_CACHE_ROOT`` takes precedence and is inherited by child
    processes. Otherwise explicit output options select an external cache; the
    historical ``root/.local`` default remains for ordinary working-project use.
    """
    configured = os.environ.get("PAPER2_CACHE_ROOT")
    if configured is not None:
        path = Path(configured)
        if not configured.strip() or not path.is_absolute():
            raise ValueError("PAPER2_CACHE_ROOT must be a nonempty absolute path.")
        return path.resolve()
    selected = cache_root_from_arguments(sys.argv[1:], Path.cwd())
    if selected is None and os.environ.get("PAPER_OUTPUT_ROOT"):
        output_root = Path(os.environ["PAPER_OUTPUT_ROOT"])
        if not output_root.is_absolute():
            raise ValueError("PAPER_OUTPUT_ROOT must be absolute when selecting runtime caches.")
        selected = output_root.resolve() / ".local"
    if selected is not None:
        os.environ["PAPER2_CACHE_ROOT"] = str(selected)
        return selected
    return (root / ".local").resolve()


def prepare_runtime(root: Path) -> None:
    """Set process-local caches before numerical imports, preserving solver settings.

    Repeated calls from imported scripts retain the explicit cache root. Output
    selection never changes source/import roots or system environment settings.
    """
    local = runtime_cache_root(root)
    paths = {
        "TEMP": local / "tmp",
        "TMP": local / "tmp",
        "TMPDIR": local / "tmp",
        "MPLCONFIGDIR": local / "matplotlib",
        "BLACK_CACHE_DIR": local / "cache" / "black",
        "MYPY_CACHE_DIR": local / "cache" / "mypy",
        "XDG_CACHE_HOME": local / "cache",
    }
    for name, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[name] = "2"
    for backend in ["PYTORCH", "JAX", "CUPY", "TENSORFLOW"]:
        os.environ["POT_BACKEND_DISABLE_" + backend] = "1"
    source = str(code_root(root) / "src") + os.pathsep + str(code_root(root) / "scripts")
    previous = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = source + (os.pathsep + previous if previous else "")


def _ordinary_windows_path(value: str) -> str:
    """规范化等价的Windows扩展长度前缀；未知设备路径保持原样。"""
    slash = chr(92)
    prefix = slash * 2 + "?" + slash
    if not value.startswith(prefix):
        return value
    rest = value[len(prefix) :]
    if rest[:4].upper() == "UNC" + slash:
        return slash * 2 + rest[4:]
    if len(rest) >= 3 and rest[0].isascii() and rest[0].isalpha() and rest[1:3] == ":" + slash:
        return rest
    return value


def _resolved_path(path: Path) -> Path:
    """保留resolve的符号链接解析，Windows等价前缀统一后再比较。"""
    resolved = str(path.resolve())
    return Path(_ordinary_windows_path(resolved) if os.name == "nt" else resolved)


def _figure_group(label: str) -> str:
    """Group figure versions by experiment stage while keeping the full version ID."""
    match = re.match(r"^(e\d{2}|p\d{2})", label)
    return match.group(1) if match else "other"


def next_artifact_path(root: Path, category: str, label: str) -> Path:
    """Suggest a purpose-and-sequence path; callers must create it exclusively.

    Legacy timestamp names do not participate in the sequence. The figure
    exporter uses exclusive mkdir itself; other callers use new_artifact_directory.
    A proposed path is not a reservation.
    """
    for name in (category, label):
        if re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", name) is None:
            raise ValueError("Artifact names must use lowercase ASCII snake_case.")
    root = _resolved_path(root)
    base = _resolved_path(root / "runs" / category)
    parent = _resolved_path(base / _figure_group(label)) if category == "figures" else base
    if not base.is_relative_to(root) or not parent.is_relative_to(base):
        raise ValueError("Artifact directory escapes the selected project.")
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except PermissionError as error:
        # Windows may temporarily report access denied while a peer creates
        # the same directory. Ignore only after that directory is observable.
        if os.name != "nt" or error.winerror != 5:
            raise
        for _ in range(5):
            if parent.is_dir():
                break
            time.sleep(0.01)
        else:
            raise
    pattern = re.compile(re.escape(label) + r"_(\d{3,})")
    numbers = [
        int(match.group(1))
        for directory in ({base, parent} if category == "figures" else {parent})
        for path in directory.iterdir()
        if (match := pattern.fullmatch(path.name)) is not None
    ]
    return parent / f"{label}_{max(numbers, default=0) + 1:03d}"


def write_artifact_metadata(root: Path, output: Path) -> None:
    """Record identity and local time without placing dates in a new folder name.

    The output must be a new runs/category/label_sequence directory. Existing
    metadata is never overwritten. This describes allocation, not completion.
    """
    root, output = _resolved_path(root), _resolved_path(output)
    parts = output.relative_to(root / "runs").parts
    if len(parts) not in (2, 3) or not output.is_dir():
        raise ValueError("Expected an allocated project run directory.")
    match = re.fullmatch(r"([a-z][a-z0-9]*(?:_[a-z0-9]+)*)_(\d{3,})", output.name)
    if match is None:
        raise ValueError("Run directory does not follow label_sequence naming.")
    category = parts[0]
    if len(parts) == 3 and (category != "figures" or parts[1] != _figure_group(match.group(1))):
        raise ValueError("Unexpected figure grouping.")
    metadata = {
        "schema_version": 1,
        "run_id": output.name,
        "category": category,
        "label": match.group(1),
        "sequence": int(match.group(2)),
        "created_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "directory": output.relative_to(root).as_posix(),
    }
    with (output / "run_metadata.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def new_artifact_directory(root: Path, category: str, label: str) -> Path:
    """Atomically allocate label_001, label_002, ... without reusing old output.

    Concurrent creators retry only name collisions. Other errors propagate and
    leave reserved files intact; this never overwrites an existing run.
    """
    while True:
        output = next_artifact_path(root, category, label)
        try:
            output.mkdir(exist_ok=False)
        except FileExistsError:
            continue
        write_artifact_metadata(root, output)
        return output


def sha256(path: Path) -> str:
    """返回文件SHA256；缺失文件不自动跳过。"""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
