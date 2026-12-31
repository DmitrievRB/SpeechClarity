"""Exit guard preventing Windows silence when CABLE Input is still the default output."""

from __future__ import annotations

import os

from PySide6 import QtWidgets as qw

from speechclarity.audio.devices import is_excluded_output_name
from speechclarity.audio.windows_audio import WindowsAudioRouter


def _is_headless_environment() -> bool:
    platform = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    return platform == "offscreen" or bool(os.environ.get("PYTEST_CURRENT_TEST"))


def confirm_safe_exit(
    parent: qw.QWidget | None,
    audio_router: WindowsAudioRouter,
    preferred_output_name: str | None = None,
    *,
    interactive: bool | None = None,
) -> bool:
    """Warn or restore physical output if CABLE Input is Windows default playback device.

    Returns True if the application may proceed with quitting, False if quit was cancelled.
    """
    if not audio_router.is_vbcable_default_output():
        return True

    is_interactive = (not _is_headless_environment()) if interactive is None else interactive
    if not is_interactive:
        return True

    physical = [
        ep
        for ep in audio_router.list_active_output_endpoints()
        if not is_excluded_output_name(ep.name)
    ]
    candidate_name = preferred_output_name or (physical[0].name if physical else None)

    box = qw.QMessageBox(parent)
    box.setIcon(qw.QMessageBox.Icon.Warning)
    box.setWindowTitle("Защита от тишины при выходе")
    if candidate_name:
        box.setText(
            "Сейчас основным устройством звука в Windows выбрано «CABLE Input».\n"
            "После закрытия SpeechClarity звук в системе пропадёт, пока вывод не будет "
            "переключён обратно на физические наушники.\n\n"
            f"Переключить звук напрямую на «{candidate_name}»?"
        )
    else:
        box.setText(
            "Сейчас основным устройством звука в Windows выбрано «CABLE Input».\n"
            "После закрытия SpeechClarity звук в системе пропадёт.\n"
            "Откройте параметры звука Windows и выберите ваши наушники или динамики."
        )

    restore_btn = (
        box.addButton("Вернуть звук и выйти", qw.QMessageBox.ButtonRole.AcceptRole)
        if physical
        else None
    )
    settings_btn = box.addButton(
        "Открыть параметры звука", qw.QMessageBox.ButtonRole.ActionRole
    )
    quit_anyway_btn = box.addButton(
        "Выйти без переключения", qw.QMessageBox.ButtonRole.DestructiveRole
    )
    cancel_btn = box.addButton("Отмена", qw.QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(restore_btn or settings_btn)
    box.exec()

    clicked = box.clickedButton()
    if clicked is cancel_btn or clicked is None:
        return False
    if clicked is quit_anyway_btn:
        return True
    if clicked is settings_btn:
        audio_router.open_sound_settings()
        return False
    if restore_btn is not None and clicked is restore_btn:
        ok, _name = audio_router.restore_direct_output(preferred_output_name)
        if ok:
            return True
        audio_router.open_sound_settings()
        return False
    return False
