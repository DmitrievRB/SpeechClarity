"""Tests for runtime path resolution and legacy results migration."""

from __future__ import annotations

from pathlib import Path

from speechclarity.config import (
    DATASET_DIR,
    DEFAULT_HEADPHONES_MODEL,
    PROJECT_ROOT,
    RESULTS_DIR,
    migrate_legacy_results,
    resolve_runtime_paths,
)


def test_source_runtime_paths_match_repo_layout() -> None:
    root, dataset_dir, results_dir = resolve_runtime_paths(frozen=False)
    assert root == PROJECT_ROOT
    assert dataset_dir == DATASET_DIR
    assert results_dir == RESULTS_DIR
    assert (dataset_dir / "manifest.json").exists()
    assert DEFAULT_HEADPHONES_MODEL


def test_frozen_runtime_paths_use_meipass_dataset_and_localappdata_results(
    tmp_path: Path,
) -> None:
    dist_dir = tmp_path / "SpeechClarity"
    internal_dir = dist_dir / "_internal"
    bundled_dataset = internal_dir / "dataset"
    bundled_dataset.mkdir(parents=True)
    (bundled_dataset / "manifest.json").write_text("{}", encoding="utf-8")
    exe_path = dist_dir / "SpeechClarity.exe"
    local_app_data = tmp_path / "LocalAppData"

    root, dataset_dir, results_dir = resolve_runtime_paths(
        frozen=True,
        executable=exe_path,
        meipass=internal_dir,
        localappdata=local_app_data,
    )
    assert root == dist_dir.resolve()
    assert dataset_dir == bundled_dataset.resolve()
    assert results_dir == (local_app_data / "SpeechClarity").resolve()


def test_frozen_runtime_paths_prefer_adjacent_dataset_if_present(tmp_path: Path) -> None:
    dist_dir = tmp_path / "SpeechClarity"
    internal_dir = dist_dir / "_internal"
    adjacent_dataset = dist_dir / "dataset"
    bundled_dataset = internal_dir / "dataset"
    adjacent_dataset.mkdir(parents=True)
    bundled_dataset.mkdir(parents=True)
    exe_path = dist_dir / "SpeechClarity.exe"
    local_app_data = tmp_path / "LocalAppData"

    root, dataset_dir, results_dir = resolve_runtime_paths(
        frozen=True,
        executable=exe_path,
        meipass=internal_dir,
        localappdata=local_app_data,
    )
    assert root == dist_dir.resolve()
    assert dataset_dir == adjacent_dataset.resolve()
    assert results_dir == (local_app_data / "SpeechClarity").resolve()


def test_migrate_legacy_results_copies_missing_without_overwriting(tmp_path: Path) -> None:
    legacy = tmp_path / "legacy_results"
    target = tmp_path / "local_app"
    legacy.mkdir()
    target.mkdir()
    (legacy / "active_enhancer.json").write_text('{"enabled": true}', encoding="utf-8")
    (legacy / "call_auto_level.json").write_text('{"bias_db": 1.0}', encoding="utf-8")
    logs = legacy / "call_logs"
    logs.mkdir()
    (logs / "session.jsonl").write_text("{}\n", encoding="utf-8")

    # Existing file in target must NOT be overwritten.
    (target / "active_enhancer.json").write_text('{"enabled": false}', encoding="utf-8")

    migrated = migrate_legacy_results(legacy, target)
    assert set(migrated) == {"call_auto_level.json", "call_logs"}
    assert (target / "active_enhancer.json").read_text(encoding="utf-8") == '{"enabled": false}'
    assert (target / "call_auto_level.json").read_text(encoding="utf-8") == '{"bias_db": 1.0}'
    assert (target / "call_logs" / "session.jsonl").exists()


def test_migrate_legacy_results_noop_when_same_or_missing(tmp_path: Path) -> None:
    assert migrate_legacy_results(tmp_path / "missing", tmp_path / "target") == []
    assert migrate_legacy_results(tmp_path, tmp_path) == []
