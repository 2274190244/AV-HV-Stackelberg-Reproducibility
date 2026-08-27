#!/usr/bin/env python3
"""Orchestrate the post-execution deliverables pipeline in correct order.

Run this ONLY after all 71 sensitivity executions have completed
(data/sensitivity/<variant>/seed_<NNNN>/complete.json present). It produces:
  1. 12 analysis tables  (build_sensitivity_tables + validate_sensitivity)
  2. 6 figures S1-S6     (analyze_sensitivity)
  3. frozen-baseline hash comparison
  4. execution + aggregate validation reports
  5. Supporting-Materials DOCX and release report
  6. frozen sensitivity/final manifests
  7. final ZIP from the frozen payload
"""
from __future__ import annotations
import json, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = Path(sys.executable)
ENV = {"CODEBUDDY_SAFE_DELETE_SANDBOX": "0"}


def run(script: str, *args):
    cmd = [str(VENV), str(ROOT / "scripts" / script), *args]
    print(f"\n=== {script} {' '.join(args)} ===", flush=True)
    r = subprocess.run(cmd, cwd=str(ROOT), env={**__import__("os").environ, **ENV},
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = r.stdout or ""
    # persist per-step output so it survives even if the parent log swallows it
    try:
        (ROOT / "logs" / "sensitivity" / "steps").mkdir(parents=True, exist_ok=True)
        (ROOT / "logs" / "sensitivity" / "steps" / f"{script}.log").write_text(
            out + f"\n[rc={r.returncode}]\n", encoding="utf-8")
    except Exception:
        pass
    if out.strip():
        sys.stdout.write(out.rstrip("\n") + "\n")
    print(f"[rc={r.returncode}] {script}", flush=True)
    return r.returncode == 0


def main():
    # Fail fast: no downstream document, manifest or ZIP may be produced after a failed gate.
    steps = [
        ("build_sensitivity_tables.py", ()),
        ("validate_sensitivity.py", ()),
        ("analyze_sensitivity.py", ()),
        ("hash_baseline.py", ("compare",)),
        ("build_execution_report.py", ()),
        ("validate_sensitivity_aggregate.py", ()),
    ]
    for script, args in steps:
        if not run(script, *args):
            return _finish(False)

    _finalize_executions()
    sm = ROOT / "docs" / "AV_HV_sensitivity_supporting_materials.docx"
    if not run("build_supporting_materials.py", "--output", str(sm)):
        return _finish(False)
    if not run("build_sensitivity_manifest.py"):
        return _finish(False)
    if not run("package_final.py"):
        return _finish(False)
    return _finish(True)


def _finish(ok: bool) -> int:
    stamp = datetime.now(timezone.utc).isoformat()
    print(f"\n=== TAIL PIPELINE {'PASSED' if ok else 'FAILED'} @ {stamp} ===")
    (ROOT / "metadata" / "tail_pipeline_status.json").write_text(
        json.dumps({"status": "PASS" if ok else "FAIL", "generated_utc": stamp}, indent=2) + "\n",
        encoding="utf-8",
    )
    return 0 if ok else 1


def _finalize_executions():
    """Touch execution_complete.flag and copy complete.json -> run_metadata.json
    for every completed sensitivity execution (Definition-of-Done artifacts)."""
    import shutil
    count = 0
    for cj in sorted((ROOT / "data" / "sensitivity").rglob("complete.json")):
        d = cj.parent
        payload = json.loads(cj.read_text(encoding="utf-8"))
        validation = d / "validation_report.json"
        if payload.get("status") != "PASS" or not validation.is_file():
            continue
        validation_payload = json.loads(validation.read_text(encoding="utf-8"))
        if validation_payload.get("status") != "PASS":
            continue
        (d / "execution_complete.flag").write_text("execution complete\n", encoding="utf-8")
        shutil.copyfile(cj, d / "run_metadata.json")
        count += 1
    print(f"[finalize] marked {count} completed executions")


if __name__ == "__main__":
    raise SystemExit(main())
