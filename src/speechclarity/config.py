"""Project paths and DSP/session constants for SpeechClarity."""

from __future__ import annotations

import sys
from pathlib import Path


def resolve_runtime_paths(
    *,
    frozen: bool | None = None,
    executable: str | Path | None = None,
    meipass: str | Path | None = None,
) -> tuple[Path, Path, Path]:
    """Return (PROJECT_ROOT, DATASET_DIR, RESULTS_DIR) for source or frozen runs."""
    is_frozen = bool(getattr(sys, "frozen", False)) if frozen is None else frozen
    if not is_frozen:
        project_root = Path(__file__).resolve().parents[2]
        return project_root, project_root / "dataset", project_root / "results"

    exe_path = Path(sys.executable if executable is None else executable).resolve()
    exe_dir = exe_path.parent
    raw_meipass = getattr(sys, "_MEIPASS", None) if meipass is None else meipass
    bundle_dir = Path(raw_meipass).resolve() if raw_meipass is not None else exe_dir

    dataset_dir = exe_dir / "dataset"
    if not dataset_dir.exists():
        dataset_dir = bundle_dir / "dataset"

    return exe_dir, dataset_dir, exe_dir / "results"


PROJECT_ROOT, DATASET_DIR, RESULTS_DIR = resolve_runtime_paths()

SAMPLE_RATE_HZ = 48000
TARGET_LUFS = -16.0
LUFS_TOLERANCE_DB = 0.5
FADE_MS = 15.0
AX_GAP_SEC = 0.5
HEADROOM_DBFS = -18.0
DEFAULT_BANDS_HZ = (500, 1000, 2000, 3000, 4000, 6000)
TELEPHONE_LOWCUT_HZ = 300.0
TELEPHONE_HIGHCUT_HZ = 3400.0
CATCH_TRIAL_RATIO = 0.25
MAX_REPLAYS_PER_TRIAL = 1
