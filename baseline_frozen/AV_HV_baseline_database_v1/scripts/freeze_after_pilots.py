from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from av_hv_sim.config import load_config, validate_config
from av_hv_sim.metadata import write_json
from av_hv_sim.serialization import canonical_pretty_json_bytes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two pilot manifests and freeze the unchanged baseline configuration."
    )
    parser.add_argument(
        "--pilot-one",
        type=Path,
        default=ROOT / "artifacts" / "pilot_run_1",
    )
    parser.add_argument(
        "--pilot-two",
        type=Path,
        default=ROOT / "artifacts" / "pilot_run_2",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config" / "config.json",
    )
    return parser.parse_args()


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compare_manifests(
    first: Mapping[str, Any], second: Mapping[str, Any]
) -> dict[str, Any]:
    keys = sorted(set(first["stable_files"]) | set(second["stable_files"]))
    comparisons = []
    for relative in keys:
        left = first["stable_files"].get(relative)
        right = second["stable_files"].get(relative)
        comparisons.append(
            {
                "path": relative,
                "present_in_both": left is not None and right is not None,
                "content_sha256_equal": (
                    left is not None
                    and right is not None
                    and left.get("content_sha256") == right.get("content_sha256")
                ),
                "file_sha256_equal": (
                    left is not None
                    and right is not None
                    and left.get("file_sha256") == right.get("file_sha256")
                ),
                "first_file_sha256": None if left is None else left.get("file_sha256"),
                "second_file_sha256": None if right is None else right.get("file_sha256"),
            }
        )
    config_equal = first["config_sha256"] == second["config_sha256"]
    source_equal = first["source_tree_sha256"] == second["source_tree_sha256"]
    stable_equal = all(
        row["present_in_both"]
        and row["content_sha256_equal"]
        and row["file_sha256_equal"]
        for row in comparisons
    )
    return {
        "status": "PASS" if config_equal and source_equal and stable_equal else "FAIL",
        "config_sha256_equal": config_equal,
        "source_tree_sha256_equal": source_equal,
        "all_stable_files_equal": stable_equal,
        "stable_file_comparisons": comparisons,
    }


def _write_markdown(path: Path, report: Mapping[str, Any]) -> None:
    lines = [
        "# Pilot Reproducibility Report",
        "",
        f"**Overall status:** {report['status']}",
        "",
        f"- Configuration identity: {'MATCH' if report['config_sha256_equal'] else 'MISMATCH'}",
        f"- Source-tree identity: {'MATCH' if report['source_tree_sha256_equal'] else 'MISMATCH'}",
        f"- All stable artifacts: {'MATCH' if report['all_stable_files_equal'] else 'MISMATCH'}",
        "",
        "| Stable artifact | Content hash | File hash |",
        "|---|---|---|",
    ]
    for row in report["stable_file_comparisons"]:
        content = "MATCH" if row["content_sha256_equal"] else "MISMATCH"
        file_status = "MATCH" if row["file_sha256_equal"] else "MISMATCH"
        lines.append(f"| {row['path']} | {content} | {file_status} |")
    lines.extend(
        [
            "",
            "Only stable scientific artifacts are compared. Timestamps, elapsed time, "
            "interpreter paths, and run logs are intentionally classified as volatile.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


def _write_config(path: Path, config: Mapping[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(canonical_pretty_json_bytes(config, indent=2))
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    first = _read_json(args.pilot_one / "metadata" / "manifest.json")
    second = _read_json(args.pilot_two / "metadata" / "manifest.json")
    report = compare_manifests(first, second)
    report_root = ROOT / "artifacts" / "pilot_reproducibility"
    write_json(report_root / "pilot_reproducibility_report.json", report)
    _write_markdown(report_root / "pilot_reproducibility_report.md", report)
    if report["status"] != "PASS":
        print("Pilot reproducibility comparison failed; configuration was not frozen.")
        return 1

    config_path = args.config.resolve()
    config = load_config(config_path)
    config["config_status"] = "frozen"
    validate_config(config, config_path.with_name("config.schema.json"))
    _write_config(config_path, config)
    _write_config(config_path.with_name("frozen_config.json"), config)
    print("Pilot reproducibility comparison passed; baseline configuration frozen.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
