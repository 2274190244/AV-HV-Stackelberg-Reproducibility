"""Canonical JSON, CSV, and deterministic gzip serialization."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd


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

