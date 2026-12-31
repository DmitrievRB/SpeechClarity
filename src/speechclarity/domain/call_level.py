"""Pydantic v2 contracts and JSON persistence for call auto-leveling."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from speechclarity.config import RESULTS_DIR

CALL_AUTO_LEVEL_FILENAME = "call_auto_level.json"
MAX_CALL_HISTORY = 30

TriggerFlow = Literal["capture", "any"]


_GENERIC_APP_DIRS = frozenset(
    {
        "windows",
        "system32",
        "syswow64",
        "program files",
        "program files (x86)",
    }
)


def _normalize_dir(value: str) -> str:
    return value.strip().replace("/", "\\").rstrip("\\").lower()


def _extract_safe_app_dir(path_str: str) -> str | None:
    cleaned = path_str.strip().replace("/", "\\")
    if "\\" not in cleaned:
        return None
    parent = cleaned.rsplit("\\", 1)[0].rstrip("\\")
    if not parent or parent.endswith(":"):
        return None
    norm = parent.lower()
    leaf = norm.rsplit("\\", 1)[-1]
    if leaf in _GENERIC_APP_DIRS:
        return None
    return norm


class WatchedCallApp(BaseModel):
    """User-selected application tracked for call auto-leveling via WASAPI audio sessions."""

    process_name: str
    display_name: str = ""
    trigger_flow: TriggerFlow = "capture"
    app_dir: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _derive_app_dir(cls, data: object) -> object:
        if isinstance(data, dict) and not data.get("app_dir"):
            raw_proc = data.get("process_name")
            if isinstance(raw_proc, str):
                derived = _extract_safe_app_dir(raw_proc)
                if derived is not None:
                    updated = dict(data)
                    updated["app_dir"] = derived
                    return updated
        return data

    @field_validator("process_name")
    @classmethod
    def _normalize_process_name(cls, value: str) -> str:
        name = Path(value.strip().replace("\\", "/")).name.lower()
        if not name:
            raise ValueError("process_name must not be empty")
        return name

    @field_validator("app_dir")
    @classmethod
    def _normalize_app_dir(cls, value: str | None) -> str | None:
        if value is None:
            return None
        norm = _normalize_dir(value)
        if not norm or norm.endswith(":"):
            return None
        leaf = norm.rsplit("\\", 1)[-1]
        if leaf in _GENERIC_APP_DIRS:
            return None
        return norm

    @model_validator(mode="after")
    def _default_display_name(self) -> WatchedCallApp:
        cleaned = self.display_name.strip()
        self.display_name = cleaned or Path(self.process_name).stem or self.process_name
        return self


class HotkeySpec(BaseModel):
    """Layout-independent global hotkey specification for toggling call mode."""

    modifiers: tuple[str, ...] = ("win",)
    scancode: int = 0x29
    left_alt_only: bool = False
    mask_key: bool = False
    label: str = "Win + ~/ё"


class CallRecord(BaseModel):
    """Compact summary entry for one completed call in ring history."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    active_level_db: float
    auto_trim_db: float
    final_trim_db: float
    active_sec: float = Field(ge=0.0)


class CallAutoLevelProfile(BaseModel):
    """Persisted calibration and learning profile for call volume auto-leveling."""

    schema_version: int = 1
    bias_db: float = Field(default=0.0, ge=-10.0, le=10.0)
    learned_calls: int = Field(default=0, ge=0)
    k: float = Field(default=1.0, ge=0.5, le=1.0)
    enhancer_fingerprint: str | None = None
    ref_pre_db: float | None = None
    hotkey: HotkeySpec = Field(default_factory=HotkeySpec)
    provisional_fraction: float = Field(default=0.7, ge=0.0, le=1.0)
    provisional_active_sec: float = Field(default=1.5, gt=0.0)
    lock_active_sec: float = Field(default=4.5, gt=0.0)
    max_wall_sec: float = Field(default=10.0, gt=0.0)
    max_wait_for_speech_sec: float = Field(default=60.0, gt=0.0)
    history: list[CallRecord] = Field(default_factory=list)
    overlay_pos: tuple[int, int] | None = None
    diagnostics_logging_enabled: bool = True
    auto_detect_calls: bool = True
    watched_apps: list[WatchedCallApp] = Field(default_factory=list)

    @field_validator("watched_apps")
    @classmethod
    def _dedup_watched_apps(cls, value: list[WatchedCallApp]) -> list[WatchedCallApp]:
        seen: set[str] = set()
        result: list[WatchedCallApp] = []
        for app in value:
            if app.process_name in seen:
                continue
            seen.add(app.process_name)
            result.append(app)
        return result

    @field_validator("history")
    @classmethod
    def _cap_history(cls, value: list[CallRecord]) -> list[CallRecord]:
        if len(value) > MAX_CALL_HISTORY:
            return value[-MAX_CALL_HISTORY:]
        return value

    def append_record(self, record: CallRecord) -> None:
        """Append a call record while capping history to the last 30 entries."""
        self.history.append(record)
        if len(self.history) > MAX_CALL_HISTORY:
            del self.history[:-MAX_CALL_HISTORY]

    def save_json(self, path: Path | str | None = None) -> Path:
        """Persist profile as UTF-8 JSON (default: results/call_auto_level.json)."""
        target = Path(path) if path is not None else RESULTS_DIR / CALL_AUTO_LEVEL_FILENAME
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return target


def load_call_level_profile(
    path: Path | str | None = None,
) -> tuple[CallAutoLevelProfile, bool, str | None]:
    """Load call auto-level profile safely.

    Returns ``(profile, loaded_from_disk, warning)``. On missing file returns defaults
    with no warning; on corrupt JSON or validation error returns defaults plus a warning.
    """
    target = Path(path) if path is not None else RESULTS_DIR / CALL_AUTO_LEVEL_FILENAME
    if not target.exists():
        return CallAutoLevelProfile(), False, None
    try:
        raw = target.read_text(encoding="utf-8")
        profile = CallAutoLevelProfile.model_validate_json(raw)
        return profile, True, None
    except (OSError, ValueError, ValidationError) as exc:
        warning = (
            f"Не удалось прочитать профиль авторегулировки звонка ({target.name}): {exc}. "
            "Загружены значения по умолчанию."
        )
        return CallAutoLevelProfile(), False, warning
