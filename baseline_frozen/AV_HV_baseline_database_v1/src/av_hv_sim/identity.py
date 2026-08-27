"""Stable SHA-256 identities for configuration, source, and generated files."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Sequence


_TEXT_SUFFIXES = {
    ".csv",
    ".json",
    ".md",
    ".py",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
_IGNORED_PARTS = {"__pycache__", ".pytest_cache", ".venv"}


def sha256_bytes(payload: bytes) -> str:
    """Return the lowercase SHA-256 hex digest of bytes."""

    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash a file without loading it entirely into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _normalised_source_bytes(path: Path) -> bytes:
    payload = path.read_bytes()
    if path.suffix.lower() in _TEXT_SUFFIXES:
        if payload.startswith(b"\xef\xbb\xbf"):
            payload = payload[3:]
        payload = payload.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return payload


def _included_files(root: Path, include: Sequence[Path]) -> Iterable[Path]:
    discovered: dict[str, Path] = {}
    for item in include:
        path = root / item
        if path.is_dir():
            candidates = (candidate for candidate in path.rglob("*") if candidate.is_file())
        elif path.is_file():
            candidates = iter((path,))
        else:
            continue
        for candidate in candidates:
            relative = candidate.relative_to(root)
            if any(part in _IGNORED_PARTS for part in relative.parts):
                continue
            if candidate.suffix.lower() in {".pyc", ".pyo"}:
                continue
            discovered[relative.as_posix()] = candidate
    for relative in sorted(discovered):
        yield discovered[relative]


def source_tree_sha256(root: Path, include: Sequence[Path]) -> str:
    """Hash sorted relative paths and normalised file bytes."""

    root = Path(root).resolve()
    digest = hashlib.sha256()
    for path in _included_files(root, include):
        relative = path.relative_to(root).as_posix().encode("utf-8")
        payload = _normalised_source_bytes(path)
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    return digest.hexdigest()

