#!/usr/bin/env python3
"""Produce a smaller (<= ~500 MB) lossless copy of the final deliverable.

The default ZIP cannot shrink the data because the large per-execution tables
are already gzip-compressed (.csv.gz) and ZIP's deflate gains nothing on top of
gzip. This script recompresses those three large tables from gzip to LZMA/xz
(which is ~2-3x smaller on this text data) and stores every other file
unchanged. Content is fully preserved: `lzma.decompress(recompressed)` returns
bytes identical to `gzip.decompress(original)`. The resulting `.csv.xz` files
are readable directly by pandas (`pd.read_csv(..., compression="xz")`).

Output: AV_HV_sensitivity_extension_v1_results_xz.zip  +  final_manifest_xz.*
The original 1.09 GB archive is left untouched.
"""
from __future__ import annotations
import csv, gzip, hashlib, importlib.util, json, lzma, os, zipfile
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "AV_HV_sensitivity_extension_v2_corrected_results_xz.zip"
LARGE_SUFFIX = ("beliefs_bu.csv.gz", "decisions.csv.gz", "game_instances.csv.gz")
SKIP = {"final_manifest.json", "final_manifest.csv"}
PRESET = 6
WORKERS = min(6, os.cpu_count() or 4)


def _load_collect():
    spec = importlib.util.spec_from_file_location("pf", ROOT / "corrected_v2_overlay" / "scripts" / "package_final.py")
    pf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pf)
    return pf.collect_payload_files


def _is_large(rel: str) -> bool:
    return rel.endswith(LARGE_SUFFIX)


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _work(rel: str):
    """Decompress .csv.gz -> raw CSV bytes, recompress as xz. Lossless."""
    raw = gzip.decompress((ROOT / rel).read_bytes())
    xz = lzma.compress(raw, preset=PRESET)
    arc = rel[:-3] + ".xz"  # *.csv.gz -> *.csv.xz
    return arc, xz, len(raw), _sha_bytes(raw)


def main():
    collect_files = _load_collect()
    rels = [p.relative_to(ROOT).as_posix() for p in collect_files()]
    rels = [r for r in rels if r not in SKIP and not r.endswith(".zip")]
    large = sorted(r for r in rels if _is_large(r))
    small = sorted(r for r in rels if not _is_large(r))
    print(f"files={len(rels)}  large_to_recompress={len(large)}  small={len(small)}  workers={WORKERS}", flush=True)

    manifest = []
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for r in small:
            b = (ROOT / r).read_bytes()
            z.writestr(r, b, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
            manifest.append({"path": r, "bytes": len(b), "sha256": _sha_bytes(b)})
        done = 0
        with Pool(processes=WORKERS) as pool:
            for arc, xz, raw_len, raw_sha in pool.imap_unordered(_work, large):
                z.writestr(arc, xz, compress_type=zipfile.ZIP_STORED)
                manifest.append({"path": arc, "bytes": len(xz), "sha256": _sha_bytes(xz),
                                 "raw_csv_bytes": raw_len, "raw_csv_sha256": raw_sha})
                done += 1
                if done % 10 == 0:
                    print(f"  recompressed {done}/{len(large)}", flush=True)
        manifest.sort(key=lambda x: x["path"])
        man = {"generated_utc": datetime.now(timezone.utc).isoformat(),
               "note": "Large per-execution tables recompressed gzip->xz (lossless).",
               "file_count": len(manifest),
               "total_bytes": sum(m["bytes"] for m in manifest),
               "files": manifest}
        z.writestr("final_manifest.json", json.dumps(man, indent=2, sort_keys=True) + "\n")
        csv_buffer = __import__("io").StringIO(newline="")
        csv_writer = csv.DictWriter(csv_buffer, fieldnames=["path", "bytes", "sha256"])
        csv_writer.writeheader()
        for item in manifest:
            csv_writer.writerow({"path": item["path"], "bytes": item["bytes"], "sha256": item["sha256"]})
        z.writestr("final_manifest.csv", csv_buffer.getvalue())

    # standalone manifest copies
    man = json.loads(zipfile.ZipFile(OUT).read("final_manifest.json"))
    (ROOT / "final_manifest_v2_corrected_xz.json").write_text(json.dumps(man, indent=2, sort_keys=True) + "\n")
    with (ROOT / "final_manifest_v2_corrected_xz.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "bytes", "sha256"])
        w.writeheader()
        for m in man["files"]:
            w.writerow({"path": m["path"], "bytes": m["bytes"], "sha256": m["sha256"]})

    # verify zip integrity + spot-check losslessness on a few recompressed tables
    z = zipfile.ZipFile(OUT)
    bad = z.testzip()
    assert bad is None, f"corrupt entry: {bad}"
    names = z.namelist()
    sample = [n for n in names if n.endswith(".csv.xz")][:: max(1, len([n for n in names if n.endswith('.csv.xz')]) // 8)][:8]
    ok = 0
    for n in sample:
        orig = n[:-3] + ".gz"  # back to *.csv.gz
        if (ROOT / orig).exists():
            a = lzma.decompress(z.read(n))
            b = gzip.decompress((ROOT / orig).read_bytes())
            assert a == b, f"content mismatch: {n}"
            ok += 1
    size = OUT.stat().st_size
    print(f"VERIFY spot-check lossless: {ok}/{len(sample)} entries identical to source", flush=True)
    print(f"NEW ZIP {OUT.name}: {size/1e6:.1f} MB ({size/1e9:.3f} GB), entries={len(names)}", flush=True)
    print(f"under_500mb={size < 500*1e6}", flush=True)


if __name__ == "__main__":
    main()
