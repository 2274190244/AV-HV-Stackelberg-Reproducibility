#!/usr/bin/env python3
"""Authoritative baseline frozen-file SHA-256 inventory and comparison.

The set of "baseline files" is defined as the file entries present in the
original AV_HV_baseline_database_v1_results_enhanced_submission.zip (top-level
directory stripped). This script hashes exactly those files in their extracted
location so that added sensitivity content (config/sensitivity, data/sensitivity,
etc.) is never part of the frozen baseline comparison.
"""
from __future__ import annotations
import argparse, hashlib, json, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE_ZIP = Path(r"D:/Google/AV_HV_baseline_database_v1_results_enhanced_submission.zip")
META = ROOT / "metadata"


def baseline_rel_paths() -> list[str]:
    with zipfile.ZipFile(BASELINE_ZIP) as z:
        out = []
        for n in z.namelist():
            if n.endswith("/"):
                continue
            parts = n.split("/")
            if len(parts) <= 1:
                continue
            out.append("/".join(parts[1:]))
        return sorted(out)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_before():
    rels = baseline_rel_paths()
    rows = []
    for rel in rels:
        p = ROOT / rel
        if not p.exists():
            raise SystemExit(f"MISSING baseline file: {rel}")
        rows.append((sha256_file(p), rel, p.stat().st_size))
    META.mkdir(parents=True, exist_ok=True)
    with (META / "baseline_frozen_hashes_before.txt").open("w", encoding="utf-8") as f:
        for h, rel, size in rows:
            f.write(f"{h}  {size:>12}  {rel}\n")
    print(f"wrote baseline_frozen_hashes_before.txt with {len(rows)} files")


def compare():
    before = {}
    with (META / "baseline_frozen_hashes_before.txt").open(encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            # fixed-width layout: {hash(64)}  {size:>12}  {rel}
            # parse by position to avoid the right-justified size field's leading
            # spaces being mistaken for the delimiter.
            h = line[:64]
            size_str = line[66:78].strip()
            rel = line[80:].strip()
            before[rel] = (h, int(size_str) if size_str else 0)
    rels = baseline_rel_paths()
    import csv
    rows = []
    all_identical = True
    for rel in rels:
        p = ROOT / rel
        after_h = sha256_file(p) if p.exists() else None
        after_sz = p.stat().st_size if p.exists() else None
        bh, bsz = before.get(rel, (None, None))
        identical = (after_h == bh) and (after_sz == bsz) and (after_h is not None)
        all_identical = all_identical and identical
        rows.append({
            "relative_path": rel, "sha256_before": bh, "sha256_after": after_h,
            "identical": identical, "file_size_before": bsz, "file_size_after": after_sz,
        })
    META.mkdir(parents=True, exist_ok=True)
    with (META / "baseline_frozen_hashes_after.txt").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(f"{r['sha256_after']}  {r['file_size_after']:>12}  {r['relative_path']}\n")
    with (META / "baseline_hash_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["relative_path", "sha256_before", "sha256_after",
                                          "identical", "file_size_before", "file_size_after"])
        w.writeheader()
        w.writerows(rows)
    n_identical = sum(1 for r in rows if r["identical"])
    print(f"baseline hash comparison: {n_identical}/{len(rows)} identical; ALL_IDENTICAL={all_identical}")
    return all_identical


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["before", "after", "compare"])
    a = ap.parse_args()
    if a.mode == "before":
        write_before()
    else:
        ok = compare()
        sys.exit(0 if ok else 1)
