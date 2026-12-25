"""Offscreen UI smoke tests for simplified CalibrationView, TestView, ReportView, MainWindow."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.config import DATASET_DIR
from speechclarity.core.stimuli import StimulusRepository
from speechclarity.core.tone_session import ToneSweepConfig
from speechclarity.domain.models import (
    ACTIVE_ENHANCER_FILENAME,
    BandResult,
    HearingProfile,
    ProfileExportSettings,
    ProfileMetrics,
    SessionSettings,
    SoundEnhancerSettings,
)
from speechclarity.ui.calibration_view import CalibrationView
from speechclarity.ui.main import MainWindow, create_application, run_smoke_cycle
from speechclarity.ui.report_view import ReportView
from speechclarity.ui.test_view import TestView


@pytest.fixture(scope="module")
def qapp():
    return create_application([])


@pytest.fixture(scope="module")
def repo() -> StimulusRepository:
    return StimulusRepository.from_dataset_dir(DATASET_DIR)


def _sample_profile() -> HearingProfile:
    return HearingProfile(
        timestamp=datetime(2026, 12, 24, 12, 0, tzinfo=UTC),
        headphones_model="Walker WBT-83",
        settings=ProfileExportSettings(telephone_filter_300_3400hz=False, ear_mode="separate"),
        metrics=ProfileMetrics(din_srt_db_snr=None, confidence_score=1.0, false_alarm_rate=None),
        bands=[
            BandResult(
                band_hz=500,
                ear="left",
                voice_gender="combined",
                threshold_db=0.0,
                recommended_gain_db=-3.2,
            ),
            BandResult(
                band_hz=4000,
                ear="left",
                voice_gender="combined",
                threshold_db=22.0,
                recommended_gain_db=5.5,
            ),
            BandResult(
                band_hz=500,
                ear="right",
                voice_gender="combined",
                threshold_db=0.0,
                recommended_gain_db=-2.8,
            ),
            BandResult(
                band_hz=4000,
                ear="right",
                voice_gender="combined",
                threshold_db=16.0,
                recommended_gain_db=3.0,
            ),
        ],
    )


def test_calibration_view_simple_channel_check_and_settings(
    qapp, repo: StimulusRepository
) -> None:
    backend = FakeAudioBackend()
    view = CalibrationView(repo, backend)
    assert len(view.checklist_boxes) == 3

    view.test_left_button.click()
    assert len(backend.played) == 1
    assert backend.played[-1].peak_left > 0.0
    assert backend.played[-1].peak_right == 0.0
    assert float(np.max(np.abs(backend.played[-1].audio))) <= 1.0

    view.test_right_button.click()
    assert len(backend.played) == 2
    assert backend.played[-1].peak_right > 0.0
    assert backend.played[-1].peak_left == 0.0

    view.headphones_edit.setText("Sony WH-1000XM5")
    settings = view.build_settings()
    assert settings.headphones_model == "Sony WH-1000XM5"
    assert settings.ear_mode == "separate"


def test_test_view_tone_flow_signal_indicator_and_auto_step(qapp) -> None:
    backend = FakeAudioBackend()
    view = TestView(backend)
    completed: list[HearingProfile] = []
    view.test_completed.connect(completed.append)

    settings = SessionSettings(ear_mode="binaural", headphones_model="Walker WBT-83")
    cfg = ToneSweepConfig(bands_hz=(1000, 4000), start_dbfs=-48.0, coarse_step_db=8.0)
    view.start_tone_session(settings, config=cfg)

    assert "1000 Гц" in view.progress_label.text()
    assert "идёт звук" in view.signal_indicator.text()
    assert view.level_bar.value() == -48

    # Clicking "Не слышу" immediately boosts level by +8 dB
    view.not_heard_button.click()
    assert view.level_bar.value() == -40
    assert len(backend.played) == 2

    # Replay keeps level unchanged
    view.replay_button.click()
    assert view.level_bar.value() == -40
    assert len(backend.played) == 3

    # Auto-step checkbox triggers ascending tick cleanly
    view.auto_step_checkbox.setChecked(True)
    view._on_auto_step_tick()
    assert view.level_bar.value() == -32
    view.auto_step_checkbox.setChecked(False)

    while not completed:
        assert view.tone_session is not None and view.tone_session.current_prompt is not None
        if view.tone_session.current_prompt.level_dbfs >= -24.0:
            view.heard_button.click()
        else:
            view.not_heard_button.click()

    assert len(completed) == 1
    assert len(completed[0].bands) == 4  # binaural -> left & right for 2 bands


def test_report_view_defaults_to_gain_and_exports_all(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    backend = FakeAudioBackend()
    view = ReportView(repo, backend, results_dir=tmp_path)
    profile = _sample_profile()
    view.set_profile(profile)

    assert view.metric_combo.currentData() == "gain"
    assert "DIN SRT" not in view.summary_label.text()
    assert view.plot_widget.getPlotItem().ctrl.logXCheck.isChecked()
    assert len(view.plot_widget.listDataItems()) == 2
    assert view.fxsound_table.rowCount() == 2

    assert view.before_radio.isChecked()
    assert view.play_preview(blocking=False) is True
    assert len(backend.played) == 1
    before_audio = backend.played[-1].audio

    view.after_radio.setChecked(True)
    assert len(backend.played) == 2
    after_audio = backend.played[-1].audio
    assert before_audio.shape == after_audio.shape
    assert not np.allclose(before_audio, after_audio)
    assert float(np.max(np.abs(after_audio))) <= 1.0

    view.export_all_btn.click()
    created_files = {p.name for p in tmp_path.iterdir()}
    assert "hearing_profile_2026-12-24.json" in created_files
    assert "hearing_profile_2026-12-24.csv" in created_files
    assert "equalizer_apo_Walker_WBT-83.txt" in created_files
    assert "fxsound_Walker_WBT-83.txt" in created_files


def test_main_window_transitions_and_abort(
    qapp, repo: StimulusRepository, tmp_path: Path
) -> None:
    backend = FakeAudioBackend()
    window = MainWindow(repository=repo, audio_backend=backend, results_dir=tmp_path)

    assert window.stack.currentWidget() is window.calibration_view
    assert window.dataset_load_error is None

    window.calibration_view.start_button.click()
    assert window.stack.currentWidget() is window.test_view
    assert window.test_view.tone_session is not None

    window.test_view.abort_button.click()
    assert window.stack.currentWidget() is window.calibration_view
    assert window.test_view.tone_session is None

    window._on_test_completed(_sample_profile())
    assert window.stack.currentWidget() is window.report_view
    window.report_view.new_test_button.click()
    assert window.stack.currentWidget() is window.calibration_view


def test_run_smoke_cycle_exports_all_formats(qapp, tmp_path: Path) -> None:
    exported = run_smoke_cycle(dataset_dir=DATASET_DIR, results_dir=tmp_path)
    assert len(exported) == 4
    assert all(p.exists() for p in exported)
    json_path = next(p for p in exported if p.suffix == ".json")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["metrics"]["confidence_score"] == 1.0
    assert len(data["bands"]) == 12
    names = {p.name for p in exported}
    assert any(n.startswith("hearing_profile_") and n.endswith(".json") for n in names)
    assert any(n.startswith("hearing_profile_") and n.endswith(".csv") for n in names)
    assert any(n.startswith("equalizer_apo_") and n.endswith(".txt") for n in names)
    assert any(n.startswith("fxsound_") and n.endswith(".txt") for n in names)

    enhancer_path = tmp_path / ACTIVE_ENHANCER_FILENAME
    assert enhancer_path.exists()
    enhancer = SoundEnhancerSettings.load_json(enhancer_path)
    assert enhancer.enabled is True
    assert enhancer.eq_left_db != enhancer.eq_right_db
    assert enhancer.measured_eq_db is not None
    assert enhancer.measured_clarity == pytest.approx(2.0)
    assert enhancer.measured_dynamic_boost == pytest.approx(2.0)
    assert enhancer.measured_volume_db == pytest.approx(-2.0)
