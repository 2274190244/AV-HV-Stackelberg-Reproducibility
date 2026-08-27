#!/usr/bin/env python3
"""Split the lossless xz deliverable into two independent, balanced ZIP archives.

Each part is a normal ZIP and can be extracted independently. Extract both into
the same destination directory to reconstruct the complete deliverable tree.
No scientific content is omitted or modified.
"""
from __future__ import annotations
import hashlib, json, zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "AV_HV_sensitivity_extension_v2_corrected_results_xz.zip"
OUTS = [ROOT / "AV_HV_sensitivity_extension_v2_corrected_results_xz_part1.zip",
        ROOT / "AV_HV_sensitivity_extension_v2_corrected_results_xz_part2.zip"]
README = """AV-HV sensitivity-extension lossless split archive

This delivery is split into two ordinary ZIP files to keep each file below 500 MB.
1. Extract part1 and part2 into the SAME destination directory.
2. Allow the directories to merge. The two archives contain disjoint scientific
   payload files; only SPLIT_README.txt and split_manifest.json occur in both.
3. Large CSV tables use .csv.xz instead of .csv.gz. This is lossless LZMA/xz
   compression. Read directly with pandas: pd.read_csv(path, compression='xz').

No scientific content was removed. The union of both payload lists is identical
to the complete xz archive. See split_manifest.json for paths, sizes and SHA-256.
"""


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main():
    with zipfile.ZipFile(SRC) as src:
        infos = [i for i in src.infolist() if not i.is_dir()]
        # Greedy largest-first balancing by actual stored payload size.
        groups = [[], []]
        totals = [0, 0]
        for i in sorted(infos, key=lambda x: x.file_size, reverse=True):
            k = 0 if totals[0] <= totals[1] else 1
            groups[k].append(i.filename)
            totals[k] += i.file_size

        entries = []
        for part, names in enumerate(groups, 1):
            for n in sorted(names):
                info = src.getinfo(n)
                b = src.read(n)
                entries.append({"part": part, "path": n, "bytes": len(b), "sha256": sha(b)})
        entries.sort(key=lambda x: x["path"])
        manifest = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "source_archive": SRC.name,
            "instructions": "Extract both ZIP parts into the same directory.",
            "payload_file_count": len(entries),
            "payload_bytes": sum(x["bytes"] for x in entries),
            "parts": [{"part": k + 1, "payload_files": len(groups[k]), "payload_bytes": totals[k]}
                      for k in range(2)],
            "files": entries,
        }
        man_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()

        for k, out in enumerate(OUTS):
            with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as dst:
                dst.writestr("SPLIT_README.txt", README.encode())
                dst.writestr("split_manifest.json", man_bytes)
                for n in sorted(groups[k]):
                    dst.writestr(n, src.read(n), compress_type=zipfile.ZIP_STORED)

    # Verify each ZIP and exact union of payload names/bytes.
    union = {}
    for k, out in enumerate(OUTS, 1):
        with zipfile.ZipFile(out) as z:
            assert z.testzip() is None
            for n in z.namelist():
                if n in {"SPLIT_README.txt", "split_manifest.json"}:
                    continue
                assert n not in union, f"duplicate payload: {n}"
                union[n] = z.read(n)
            print(f"part{k}: {out.stat().st_size/1e6:.1f} MB, entries={len(z.namelist())}")
    with zipfile.ZipFile(SRC) as src:
        src_names = {i.filename for i in src.infolist() if not i.is_dir()}
        assert set(union) == src_names
        for n, b in union.items():
            assert b == src.read(n), f"byte mismatch: {n}"
    print(f"VERIFY union exact: {len(union)}/{len(src_names)} payload entries byte-identical")
    print("BOTH_UNDER_500MB:", all(p.stat().st_size < 500_000_000 for p in OUTS))


if __name__ == "__main__":
    main()
