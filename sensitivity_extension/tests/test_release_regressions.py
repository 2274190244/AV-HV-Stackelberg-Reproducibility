from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import lzma
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from av_hv_sim.serialization import csv_data_row_count, read_csv_auto
from av_hv_sim.sensitivity_analysis import learning_summary

ROOT = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = ROOT / "scripts" / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_fixed_width_frozen_hash_parser_preserves_spaces():
    module = load_script("build_execution_report.py")
    digest = "a" * 64
    line = f"{digest}  {123:>12}  folder/file with spaces.csv"
    assert module.parse_frozen_hash_line(line) == (digest, 123, "folder/file with spaces.csv")
    with pytest.raises(ValueError):
        module.parse_frozen_hash_line(f"{digest}  folder/file.csv")


def test_plain_gzip_xz_readers_and_logical_row_count(tmp_path):
    payload = b'a,b\n1,"two\nlines"\n3,4\n'
    paths = [tmp_path / "table.csv", tmp_path / "table.csv.gz", tmp_path / "table.csv.xz"]
    paths[0].write_bytes(payload)
    with gzip.open(paths[1], "wb") as stream:
        stream.write(payload)
    with lzma.open(paths[2], "wb") as stream:
        stream.write(payload)
    for path in paths:
        frame = read_csv_auto(path)
        assert len(frame) == 2
        assert csv_data_row_count(path) == 2


def test_continuous_summary_has_quartiles_and_true_tail_quantiles():
    module = load_script("build_sensitivity_tables.py")
    summary = module.cont_summary(pd.Series(range(1, 101)))
    assert summary["median"] == pytest.approx(50.5)
    assert summary["q1"] == pytest.approx(25.75)
    assert summary["q3"] == pytest.approx(75.25)
    assert summary["q05"] == pytest.approx(5.95)
    assert summary["q95"] == pytest.approx(95.05)


def test_learning_entropy_is_computed_per_run():
    games = pd.DataFrame({
        "run_id": ["r1", "r2"],
        "information_condition": ["BU", "BU"],
        "true_hv_profile": ["p1", "p1"],
        "true_delay_nominal_s": [1.0, 1.0],
        "terminal_entropy_nats": [0.4, 0.1],
        "update_opportunities": [1, 1],
        "terminal_true_state_probability": [0.8, 0.9],
    })
    beliefs = pd.DataFrame([
        {"run_id": "r1", "decision_epoch": 0, "latent_state_id": "s1", "hv_profile": "p1", "delay_nominal_s": 1.0, "prior_probability": 0.5, "posterior_probability": 0.5, "true_state": 1},
        {"run_id": "r1", "decision_epoch": 0, "latent_state_id": "s2", "hv_profile": "p2", "delay_nominal_s": 2.0, "prior_probability": 0.5, "posterior_probability": 0.5, "true_state": 0},
        {"run_id": "r1", "decision_epoch": 1, "latent_state_id": "s1", "hv_profile": "p1", "delay_nominal_s": 1.0, "prior_probability": 0.5, "posterior_probability": 0.8, "true_state": 1},
        {"run_id": "r1", "decision_epoch": 1, "latent_state_id": "s2", "hv_profile": "p2", "delay_nominal_s": 2.0, "prior_probability": 0.5, "posterior_probability": 0.2, "true_state": 0},
        {"run_id": "r2", "decision_epoch": 0, "latent_state_id": "s1", "hv_profile": "p1", "delay_nominal_s": 1.0, "prior_probability": 0.9, "posterior_probability": 0.9, "true_state": 1},
        {"run_id": "r2", "decision_epoch": 0, "latent_state_id": "s2", "hv_profile": "p2", "delay_nominal_s": 2.0, "prior_probability": 0.1, "posterior_probability": 0.1, "true_state": 0},
        {"run_id": "r2", "decision_epoch": 1, "latent_state_id": "s1", "hv_profile": "p1", "delay_nominal_s": 1.0, "prior_probability": 0.9, "posterior_probability": 0.9, "true_state": 1},
        {"run_id": "r2", "decision_epoch": 1, "latent_state_id": "s2", "hv_profile": "p2", "delay_nominal_s": 2.0, "prior_probability": 0.1, "posterior_probability": 0.1, "true_state": 0},
    ])
    result = learning_summary(games, beliefs, "v", 1)
    expected = np.median([-(0.5 * np.log(0.5) + 0.5 * np.log(0.5)), -(0.9 * np.log(0.9) + 0.1 * np.log(0.1))])
    assert result.loc[result.reporting_set == "all_BU_runs", "prior_entropy_nats"].iloc[0] == pytest.approx(expected)
    assert result.loc[result.reporting_set == "all_BU_runs", "numbers_at_risk"].iloc[0] == 2


def test_sensitivity_manifest_excludes_manifest_zip_and_cache(tmp_path, monkeypatch):
    module = load_script("build_sensitivity_manifest.py")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "payload.py").write_text("pass\n")
    (tmp_path / "scripts" / "old.zip").write_bytes(b"zip")
    (tmp_path / "scripts" / "manifest.json").write_text("{}")
    (tmp_path / "scripts" / "__pycache__").mkdir()
    (tmp_path / "scripts" / "__pycache__" / "x.pyc").write_bytes(b"cache")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "OUTPUT", tmp_path / "metadata/sensitivity_manifest.json")
    monkeypatch.setattr(module, "PAYLOAD_ROOTS", ("scripts",))
    relative = [path.relative_to(tmp_path).as_posix() for path in module.collect_payload_files()]
    assert relative == ["scripts/payload.py"]


def test_package_payload_excludes_all_manifests_zip_and_cache(tmp_path, monkeypatch):
    module = load_script("package_final.py")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "payload.py").write_text("pass\n")
    (tmp_path / "final_manifest.json").write_text("{}")
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata" / "submission_manifest.json").write_text("{}")
    (tmp_path / "old.zip").write_bytes(b"zip")
    (tmp_path / ".pytest_cache").mkdir()
    (tmp_path / ".pytest_cache" / "state").write_text("cache")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    relative = [path.relative_to(tmp_path).as_posix() for path in module.collect_payload_files()]
    assert relative == ["scripts/payload.py"]


def test_clean_room_archive_validator_rejects_manifest_self_reference(tmp_path):
    module = load_script("validate_release_archive.py")
    payload = b"payload\n"
    digest = __import__("hashlib").sha256(payload).hexdigest()
    archive_path = tmp_path / "bad.zip"
    rows = [
        {"path": "payload.txt", "bytes": len(payload), "sha256": digest},
        {"path": "final_manifest.json", "bytes": 2, "sha256": "0" * 64},
    ]
    manifest = {"files": rows}
    csv_text = "path,bytes,sha256\n" + "\n".join(
        f"{row['path']},{row['bytes']},{row['sha256']}" for row in rows
    ) + "\n"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("payload.txt", payload)
        archive.writestr("final_manifest.json", json.dumps(manifest))
        archive.writestr("final_manifest.csv", csv_text)
    with pytest.raises(RuntimeError, match="self-reference"):
        module.validate_archive(archive_path)
