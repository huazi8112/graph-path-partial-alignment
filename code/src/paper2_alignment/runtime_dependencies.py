"""Pinned dependency and vendored-source checks for portable offline execution.

The caller selects the interpreter. These checks never discover another virtual
environment, alter sys.path, install dependencies or make network requests.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import sys
from pathlib import Path

PASTE2_COMMIT = "8d34bb4a49e9370493749345f45d3d20e80e35bb"
PASTE2_SOURCE_URL = "https://github.com/raphael-group/paste2"
_PASTE2_HASHES = {
    "PASTE2.py": "09408273db996d617ed5c91baa46b2fa978092c9d10e2b9f3a5611051294235c",
    "__init__.py": "4b2f4b5b373a067792ac94efe6ca12371313cbbd0216423b45c7fc5b1ab5dc60",
    "glmpca.py": "5bd4568ac5a7c91da1d270c0585e815d08fd38f2c8afe638b338959e38d66631",
    "helper.py": "edd18cab09a55ba2a28c11951f4652ed9e547aa1785d4c8ddbbce6f8decfc532",
    "model_selection.py": "504b0a78018e0c573ae9036eb08a6d681d60bbb986a089718202fa1c788f3e62",
    "projection.py": "322f50d0db19a509517aec9e7edf5c50b7499dabdbb5b2d78226edfbc6edd47f",
    "LICENSE": "774daf0736a404f4fca624bb29da586e2a2fdcab548ce042a08fd60c886403c2",
}
_PACKAGES = {
    "numpy": ("numpy", "1.26.4"),
    "scipy": ("scipy", "1.13.1"),
    "ot": ("POT", "0.9.6.post1"),
    "h5py": ("h5py", "3.11.0"),
    "anndata": ("anndata", "0.9.2"),
    "scanpy": ("scanpy", "1.9.8"),
    "statsmodels": ("statsmodels", "0.14.2"),
}
_PROFILES = {
    "inputs": ("numpy", "scipy", "h5py"),
    "pot": ("numpy", "scipy", "ot"),
    "paste2": ("numpy", "scipy", "ot", "h5py", "anndata", "scanpy", "statsmodels"),
}


def require_runtime(profile: str) -> dict[str, dict[str, str]]:
    """Check the selected Python 3.10 process against the recorded exact versions.

    Parameters
    ----------
    profile : str
        ``inputs`` for HDF5 extraction, ``pot`` for transport, or ``paste2`` for
        the unchanged official source and its native feature representation.

    Returns
    -------
    dict
        Dependency versions and module-source hashes without personal paths.

    Raises
    ------
    ValueError
        If the profile is unknown.
    RuntimeError
        If the explicitly selected interpreter lacks a dependency, has a version
        mismatch, or imports code inconsistent with its distribution metadata.
    """
    if profile not in _PROFILES:
        raise ValueError("Unknown runtime dependency profile: " + profile)
    errors = []
    if sys.version_info[:2] != (3, 10):
        errors.append("Python 3.10 is required")
    for name in _PROFILES[profile]:
        distribution, expected = _PACKAGES[name]
        try:
            actual = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"{distribution}=={expected} is missing")
        else:
            if actual != expected:
                errors.append(f"{distribution}=={expected} required; found {actual}")
    if errors:
        raise RuntimeError(
            "Selected interpreter does not satisfy the "
            + profile
            + " runtime: "
            + "; ".join(errors)
            + ". Invoke the entrypoint explicitly with a matching Python interpreter. "
            "No cached environment is searched and no dependency is installed."
        )
    identities = {}
    for name in _PROFILES[profile]:
        distribution, expected = _PACKAGES[name]
        module = importlib.import_module(name)
        if getattr(module, "__version__", None) != expected:
            raise RuntimeError("Imported module differs from pinned distribution: " + name)
        filename = getattr(module, "__file__", None)
        if filename is None:
            raise RuntimeError("Dependency has no inspectable source: " + name)
        path = Path(filename)
        identities[name] = {
            "distribution": distribution,
            "version": expected,
            "module_filename": path.name,
            "module_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    return identities


def paste2_source_directory() -> Path:
    """Locate the fixed vendored package beside the installed implementation.

    This works in both ``code/src`` and ``site-packages``. No search of private
    caches or other environments is performed.
    """
    return Path(__file__).resolve().parents[1] / "third_party/paste2"


def paste2_source_identity(root: Path) -> dict[str, str]:
    """Verify all seven fixed vendored files, including the original BSD license.

    ``root`` supplies relative provenance labels; it does not determine code
    location. Installed packages outside that root use stable package-relative
    labels. Missing files, escaping links and changed bytes fail explicitly;
    neither a cached package nor an installed same-name package is substituted.
    """
    root = root.resolve()
    folder = paste2_source_directory()
    identities = {}
    for name, expected in _PASTE2_HASHES.items():
        path = folder / name
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ValueError("Vendored source escapes its installed package directory.")
        if path.is_symlink():
            raise ValueError("Vendored source must be a regular file: " + name)
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("Frozen PASTE2 source differs: " + name)
        relative = (
            path.relative_to(root).as_posix()
            if path.is_relative_to(root)
            else "third_party/paste2/" + name
        )
        identities[relative] = actual
    return identities
