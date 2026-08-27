#!/usr/bin/env python3
"""Create a byte-stable ZIP of the compact executable release."""
from __future__ import annotations

import sys
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
EXCLUDED_PARTS = {"__pycache__", ".pytest_cache"}
FIXED_DATE = (2026, 1, 1, 0, 0, 0)


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python build_deterministic_zip.py OUTPUT.zip")
    output = Path(sys.argv[1]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    paths = sorted(
        (
            path
            for path in ROOT.rglob("*")
            if path.is_file()
            and path.suffix != ".pyc"
            and not (set(path.relative_to(ROOT).parts) & EXCLUDED_PARTS)
        ),
        key=lambda path: path.relative_to(ROOT).as_posix(),
    )

    with zipfile.ZipFile(
        output,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
    ) as archive:
        for path in paths:
            relative = path.relative_to(ROOT).as_posix()
            info = zipfile.ZipInfo(relative, date_time=FIXED_DATE)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes(), compresslevel=9)

    print(f"Wrote {len(paths)} files to {output} ({output.stat().st_size} bytes).")


if __name__ == "__main__":
    main()
