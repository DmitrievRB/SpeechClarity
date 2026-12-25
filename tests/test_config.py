"""Tests for runtime path resolution in source and PyInstaller frozen modes."""

from __future__ import annotations

from pathlib import Path

from speechclarity.config import DATASET_DIR, PROJECT_ROOT, RESULTS_DIR, resolve_runtime_paths


def test_source_runtime_paths_match_repo_layout() -> None:
    root, dataset_dir, results_dir = resolve_runtime_paths(frozen=False)
    assert root == PROJECT_ROOT
    assert dataset_dir == DATASET_DIR
    assert results_dir == RESULTS_DIR
    assert (dataset_dir / "manifest.json").exists()


def test_frozen_runtime_paths_use_meipass_dataset_and_exe_results(tmp_path: Path) -> None:
    dist_dir = tmp_path / "SpeechClarity"
    internal_dir = dist_dir / "_internal"
    bundled_dataset = internal_dir / "dataset"
    bundled_dataset.mkdir(parents=True)
    (bundled_dataset / "manifest.json").write_text("{}", encoding="utf-8")
    exe_path = dist_dir / "SpeechClarity.exe"

    root, dataset_dir, results_dir = resolve_runtime_paths(
        frozen=True,
        executable=exe_path,
        meipass=internal_dir,
    )
    assert root == dist_dir.resolve()
    assert dataset_dir == bundled_dataset.resolve()
    assert results_dir == (dist_dir / "results").resolve()


def test_frozen_runtime_paths_prefer_adjacent_dataset_if_present(tmp_path: Path) -> None:
    dist_dir = tmp_path / "SpeechClarity"
    internal_dir = dist_dir / "_internal"
    adjacent_dataset = dist_dir / "dataset"
    bundled_dataset = internal_dir / "dataset"
    adjacent_dataset.mkdir(parents=True)
    bundled_dataset.mkdir(parents=True)
    exe_path = dist_dir / "SpeechClarity.exe"

    root, dataset_dir, results_dir = resolve_runtime_paths(
        frozen=True,
        executable=exe_path,
        meipass=internal_dir,
    )
    assert root == dist_dir.resolve()
    assert dataset_dir == adjacent_dataset.resolve()
    assert results_dir == (dist_dir / "results").resolve()
