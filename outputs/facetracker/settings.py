"""Paths shared by the two trackers, single-format exporter and comparison tools.

Explicit CLI or constructor arguments override MH_AB_* variables. File defaults
are relative to outputs/, so a copied project does not depend on the current cwd.
"""

import os
from configparser import ConfigParser
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
OUTPUTS = PACKAGE.parent
WORKSPACE = OUTPUTS.parent
LOCAL_CONFIG = OUTPUTS / "paths.local.ini"
_config = ConfigParser(interpolation=None)
_config.read(LOCAL_CONFIG, encoding="utf-8-sig")


def _location(key, default):
    value = os.environ.get("MH_AB_" + key.upper()) or _config.get("paths", key, fallback="")
    path = Path(value.strip().strip('"')).expanduser() if value.strip() else default
    if path is None:
        return None
    return (path if path.is_absolute() else OUTPUTS / path).resolve()


WORK = _location("work", WORKSPACE / "work")
REPO = _location(
    "repo", WORKSPACE if (OUTPUTS / "EpicMonoLive").is_dir() else WORKSPACE / "arkit_tracker"
)
ENGINE = _location(
    "engine", Path(os.getenv("ProgramFiles", "C:/Program Files")) / "Epic Games/UE_5.8/Engine"
)
SAMPLES = _location("samples", None)
LANDMARKS = Path(
    "Plugins/MetaHuman/MetaHumanCharacter/Content/Face/IdentityTemplate/face_landmarks.json"
)
RECORDINGS = OUTPUTS / "recordings"
MODES = ("original", "subtract", "rescale")


def epic_directory(repo):
    """Accept either the tracker checkout or EpicMonoLive itself."""
    folder = Path(repo).expanduser().resolve()
    if (folder / "solver.py").is_file() or folder.name.casefold() == "epicmonolive":
        return folder
    return folder / "outputs/EpicMonoLive"


def configure_process():
    """Run only from a CLI, before NumPy, SciPy or Numba are imported."""
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("NUMBA_CACHE_DIR", str(WORK / "numba"))


def add_common_arguments(parser):
    parser.add_argument(
        "--repo", type=Path, default=REPO, help="EpicMonoLive 目录或其 arkit_tracker 根目录"
    )
    parser.add_argument(
        "--engine", type=Path, default=ENGINE, help="UE 5.8 的 Engine 目录，B 和白模预览使用"
    )
    parser.add_argument("--legacy", action="store_true", help="关闭 ARKit 收嘴和视线修正")
