"""Read-only, package-relative model assets. Also used by the standard-library preflight."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
NATIVE = ROOT / "native"
LFS_FILES = ("FaceDetector.onnx", "HeadPoseTracker.onnx", "GenericRigSolver.onnx")


def read_asset(name: str) -> bytes:
    """Validate exactly the bytes passed to inference, including the non-LFS state files."""
    manifest = json.loads((MODELS / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != 1 or name not in manifest.get("files", {}):
        raise ValueError(f"模型清单缺少有效条目 {name}")
    path = MODELS / name
    expected = manifest["files"][name]
    hint = "请在仓库根目录运行 git lfs pull。" if name in LFS_FILES else "请检查仓库文件是否完整。"
    try:
        data = path.read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"缺少 {path}。{hint}") from exc
    if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
        raise ValueError(f"{name} 仍是 Git LFS 指针。{hint}")
    if len(data) != expected["bytes"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
        raise ValueError(f"{name} 的大小或 SHA-256 与 manifest.json 不一致。{hint}")
    return data
