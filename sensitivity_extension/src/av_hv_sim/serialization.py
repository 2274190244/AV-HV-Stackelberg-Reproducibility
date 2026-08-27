"""Canonical JSON, CSV, and deterministic gzip serialization."""

from __future__ import annotations

import csv
import gzip
import json
import lzma
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence, TextIO

import pandas as pd


@contextmanager
def open_text_auto(path: Path, *, encoding: str = "utf-8") -> Iterator[TextIO]:
    """Open plain, gzip, or xz text using the filename suffix."""

    path = Path(path)
    if path.suffix == ".gz":
        stream = gzip.open(path, "rt", encoding=encoding, newline="")
    elif path.suffix == ".xz":
        stream = lzma.open(path, "rt", encoding=encoding, newline="")
    else:
        stream = path.open("r", encoding=encoding, newline="")
    try:
        yield stream
    finally:
        stream.close()


def resolve_csv_path(path: Path) -> Path:
    """Resolve one plain/gzip/xz representation of an expected CSV path."""

    path = Path(path)
    name = path.name
    if name.endswith(".csv.gz") or name.endswith(".csv.xz"):
        base = name[:-3]
        candidates = [path.parent / base, path.parent / f"{base}.gz", path.parent / f"{base}.xz"]
    elif name.endswith(".csv"):
        candidates = [path, path.parent / f"{name}.gz", path.parent / f"{name}.xz"]
    else:
        raise ValueError(f"Not a CSV path: {path}")
    existing = list(dict.fromkeys(candidate for candidate in candidates if candidate.is_file()))
    if len(existing) != 1:
        raise FileNotFoundError(f"Expected exactly one CSV representation for {path}; found {existing}")
    return existing[0]


def _resolve_or_self(path: Path) -> Path:
    """Prefer an explicitly existing path; otherwise resolve its unique representation."""

    path = Path(path)
    if path.is_file():
        return path
    return resolve_csv_path(path)


def read_csv_auto(path: Path, **kwargs: Any) -> pd.DataFrame:
    """Read a plain, gzip, or xz CSV, resolving the representation when needed."""

    with open_text_auto(_resolve_or_self(path)) as stream:
        return pd.read_csv(stream, **kwargs)


def csv_data_row_count(path: Path) -> int:
    """Count logical CSV data records without counting compressed bytes/newlines."""

    with open_text_auto(_resolve_or_self(path)) as stream:
        return sum(1 for _ in csv.reader(stream)) - 1


def canonical_json_bytes(value: Any) -> bytes:
    """Serialize compact canonical JSON for identity hashing."""

    text = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return text.encode("utf-8")


def canonical_pretty_json_bytes(value: Any, indent: int) -> bytes:
    """Serialize stable human-readable JSON with an LF terminator."""

    text = json.dumps(
        value,
        sort_keys=True,
        indent=indent,
        ensure_ascii=False,
        allow_nan=False,
    )
    return (text + "\n").encode("utf-8")


def canonical_csv_bytes(
    frame: pd.DataFrame,
    columns: Sequence[str],
    sort_by: Sequence[str],
    *,
    float_format: str = ".12g",
    missing_value: str = "",
) -> bytes:
    """Return a stable UTF-8/LF CSV payload with explicit order and formatting."""

    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing declared CSV columns: {missing}")
    unknown_sort = [column for column in sort_by if column not in columns]
    if unknown_sort:
        raise ValueError(f"CSV sort keys are not declared columns: {unknown_sort}")

    output = frame.loc[:, list(columns)].copy()
    for column in output.columns:
        if isinstance(output[column].dtype, pd.BooleanDtype) or output[column].dtype == bool:
            output[column] = output[column].astype("Int64")
    if sort_by:
        output = output.sort_values(list(sort_by), kind="mergesort", na_position="last")

    formatter = lambda value: format(value, float_format)
    text = output.to_csv(
        index=False,
        columns=list(columns),
        sep=",",
        na_rep=missing_value,
        float_format=formatter,
        lineterminator="\n",
        quoting=csv.QUOTE_MINIMAL,
    )
    return text.encode("utf-8")


def write_deterministic_gzip(
    payload: bytes,
    path: Path,
    *,
    compresslevel: int,
    mtime: int,
) -> None:
    """Write one gzip stream with no filename and a fixed timestamp."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw,
            compresslevel=compresslevel,
            mtime=mtime,
        ) as stream:
            stream.write(payload)

