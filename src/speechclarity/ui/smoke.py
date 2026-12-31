"""Offline GUI smoke cycle verifying SoundControlView, 4-step wizard, and call mode."""

from __future__ import annotations

from pathlib import Path

from speechclarity.audio.fake_backend import FakeAudioBackend
from speechclarity.audio.live_stream import FakeLiveStream
from speechclarity.config import DATASET_DIR, RESULTS_DIR
from speechclarity.domain.call_level import CALL_AUTO_LEVEL_FILENAME
from speechclarity.domain.models import ACTIVE_ENHANCER_FILENAME, SoundEnhancerSettings


def run_smoke_cycle(
    *,
    dataset_dir: Path = DATASET_DIR,
    results_dir: Path = RESULTS_DIR,
) -> list[Path]:
    """Run an offline GUI smoke cycle and return paths of persisted artifacts."""
    from speechclarity.ui.main import MainWindow, create_application

    create_application([])
    backend = FakeAudioBackend()
    live_stream = FakeLiveStream()
    target_results = Path(results_dir)
    window = MainWindow(
        audio_backend=backend,
        live_stream=live_stream,
        dataset_dir=dataset_dir,
        results_dir=target_results,
    )
    if window.dataset_load_error is not None or window.repository is None:
        raise RuntimeError(window.dataset_load_error or "Dataset failed to load")

    if window.stack.currentWidget() is not window.sound_control_view:
        raise RuntimeError("MainWindow did not start on SoundControlView")

    window.sound_control_view.wizard_button.click()
    if window.stack.currentWidget() is not window.wizard_view:
        raise RuntimeError("Failed to open TuningWizardView from SoundControlView")
    if not live_stream.is_bypassed:
        raise RuntimeError("Wizard did not enable live_stream bypass on open")

    # Step 1: minimalist 7-band Tone L/R sweep with catch trials & 1 kHz retest
    while window.wizard_view.current_step() == 0:
        t_session = window.wizard_view.eq_step.test_view.tone_session
        if t_session is None or t_session.current_prompt is None:
            raise RuntimeError("Wizard Step 1 ended unexpectedly during smoke cycle")
        t_prompt = t_session.current_prompt
        if t_prompt.is_catch_trial:
            window.wizard_view.eq_step.test_view.not_heard_button.click()
            continue
        target = -18.0 if (t_prompt.ear == "left" and t_prompt.band_hz >= 4000) else -32.0
        if t_prompt.level_dbfs >= target:
            window.wizard_view.eq_step.test_view.heard_button.click()
        else:
            window.wizard_view.eq_step.test_view.not_heard_button.click()

    # Step 2: clean-speech 4-AFC syllables
    if window.wizard_view.current_step() != 1:
        raise RuntimeError("Wizard did not auto-advance to Step 2")
    while window.wizard_view.current_step() == 1:
        st_session = window.wizard_view.speech_tuning_step.session
        if st_session is None or st_session.current_prompt is None:
            raise RuntimeError("Wizard Step 2 ended unexpectedly during smoke cycle")
        st_prompt = st_session.current_prompt
        if st_prompt.ear == "left":
            window.wizard_view.speech_tuning_step.unheard_button.click()
        else:
            window.wizard_view.speech_tuning_step.submit_response(st_prompt.target_text)

    # Step 3: combined Clarity + Dynamic blind A/B
    if window.wizard_view.current_step() != 2:
        raise RuntimeError("Wizard did not auto-advance to Step 3")
    c_session = window.wizard_view.clarity_dynamic_step.session
    if c_session is None or c_session.current_prompt is None:
        raise RuntimeError("Wizard Step 3 failed to start")
    higher = c_session.current_prompt.higher_side
    (
        window.wizard_view.clarity_dynamic_step.choice_a_button
        if higher == "A"
        else window.wizard_view.clarity_dynamic_step.choice_b_button
    ).click()
    window.wizard_view.clarity_dynamic_step.choice_same_button.click()

    # Step 4: Volume comfort
    if window.wizard_view.current_step() != 3:
        raise RuntimeError("Wizard did not auto-advance to Step 4")
    window.wizard_view.volume_step.louder_button.click()
    window.wizard_view.volume_step.comfortable_button.click()

    # Done screen: toggle Before/After and Apply
    if window.wizard_view.current_step() != 4:
        raise RuntimeError("Wizard did not auto-advance to Done screen")
    window.wizard_view.done_step.before_button.click()
    window.wizard_view.done_step.after_button.click()
    window.wizard_view.done_step.apply_button.click()

    if live_stream.is_bypassed:
        raise RuntimeError("Wizard did not disable live_stream bypass after Apply")
    if window.stack.currentWidget() is not window.sound_control_view:
        raise RuntimeError("Applying wizard settings did not return to SoundControlView")

    enhancer_path = target_results / ACTIVE_ENHANCER_FILENAME
    if not enhancer_path.exists():
        raise RuntimeError("Smoke cycle did not save active_enhancer.json")
    saved_enhancer = SoundEnhancerSettings.load_json(enhancer_path)
    if not saved_enhancer.enabled or saved_enhancer.eq_left_db == saved_enhancer.eq_right_db:
        raise RuntimeError("Smoke cycle did not persist enabled asymmetric L/R profile")

    # Exercise CallModeController overlay/metering lifecycle without altering active_enhancer.json.
    before_bytes = enhancer_path.read_bytes()
    window.call_controller.logger.set_enabled(False)
    window.call_controller.start_call()
    if not window.call_controller.is_active or window.call_controller.overlay.isHidden():
        raise RuntimeError("CallModeController failed to activate overlay during smoke cycle")
    for idx in range(120):
        is_loud = (idx % 6) < 3
        pre_e = 10.0 ** (-18.0 / 10.0) if is_loud else 10.0 ** (-62.0 / 10.0)
        post_e = 10.0 ** (-16.0 / 10.0) if is_loud else 10.0 ** (-62.0 / 10.0)
        peak = 0.25 if is_loud else 0.001
        live_stream.inject_feature(pre_e, pre_e * 0.6, post_e, peak, 0.05)
    update = window.call_controller.poll_now()
    if update is None or update.phase not in ("provisional", "locked"):
        raise RuntimeError("CallModeController did not advance phase on synthetic speech")
    window.call_controller.overlay.louder_button.click()
    if window.call_controller.session.phase != "locked":
        raise RuntimeError("Manual overlay adjustment did not lock call session")
    window.call_controller.end_call(immediate=True)
    if not window.call_controller.overlay.isHidden():
        raise RuntimeError("Call overlay did not hide on end_call")
    call_profile_path = target_results / CALL_AUTO_LEVEL_FILENAME
    if not call_profile_path.exists():
        raise RuntimeError("Smoke cycle did not save call_auto_level.json")
    if enhancer_path.read_bytes() != before_bytes:
        raise RuntimeError("Call mode unexpectedly modified active_enhancer.json")

    window.close()
    return [enhancer_path, call_profile_path]
