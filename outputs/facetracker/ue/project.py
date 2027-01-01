"""Shared FaceBench build, command line and offline evaluation."""

import shutil
import subprocess
from pathlib import Path

from ..settings import LANDMARKS, PACKAGE, WORK

HEADLESS_FLAGS = (
    "-nullrhi",
    "-NoShaderCompile",
    "-unattended",
    "-nosplash",
    "-nosound",
    "-NoP4",
    "-NoLiveCoding",
    "-NoAssetRegistryCache",
)


def ensure_project(engine: Path, *, force_build=False) -> Path:
    """Copy only the source template into work/. Build only if the plugin changed."""
    for required in ("Binaries/Win64/UnrealEditor-Cmd.exe", LANDMARKS):
        if not (engine / required).is_file():
            raise FileNotFoundError(
                f"缺少 {engine / required}。请将 --engine 指向 UE 5.8 的 Engine 目录。"
            )
    template = PACKAGE / "RigBench"
    target = WORK / "RigBench"
    project = target / "RigBench.uproject"
    binary = target / "Plugins/FaceBench/Binaries/Win64/UnrealEditor-FaceBench.dll"
    rebuild = force_build or not binary.is_file()
    for source in template.rglob("*"):
        if not source.is_file():
            continue
        copy = target / source.relative_to(template)
        if not copy.exists() or copy.read_bytes() != source.read_bytes():
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, copy)
            rebuild = True
        if not rebuild and copy.stat().st_mtime > binary.stat().st_mtime:
            rebuild = True
    for name in ("Content", "Config"):
        (target / name).mkdir(parents=True, exist_ok=True)
    if rebuild:
        print("Building FaceBench...", flush=True)
        subprocess.run(
            [
                str(engine / "Build/BatchFiles/Build.bat"),
                "UnrealEditor",
                "Win64",
                "Development",
                f"-Project={project}",
                "-WaitMutex",
                "-NoHotReloadFromIDE",
                "-MaxParallelActions=6",
            ],
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    return project


def commandlet(engine, project, source, prefix, log, *extra):
    return [
        str(engine / "Binaries/Win64/UnrealEditor-Cmd.exe"),
        str(project),
        "-run=FaceBench",
        f"-Input={source}",
        f"-Output={prefix}",
        *extra,
        f"-abslog={log}",
        *HEADLESS_FLAGS,
    ]


def evaluate_batch(engine, project, root, name, output):
    """Run one offline request file and preserve UE diagnostics if it fails."""
    print("UE 5.8 / SKM_Face:", name, flush=True)
    log = root / f"{name}.log"
    cmd = commandlet(engine, project, root / f"{name}.csv", root / name, log)
    # Engine children can inherit stdout long enough to lock scratch files.
    # UE already writes its own full log via -abslog.
    status = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=False)
    if status.returncode or not (root / f"{name}.xyz").is_file() or not log.exists():
        failure = output / "failure.log"
        if log.exists():
            shutil.copy2(log, failure)
        else:
            failure.write_text(
                f"{name} exited with code {status.returncode} before UE created its log.\n",
                encoding="utf8",
            )
        raise RuntimeError(f"{name} failed, see {failure}")
    for line in log.read_text(errors="ignore").splitlines():
        if " samples in " in line and "FACEBENCH" in line:
            print(line.split("FACEBENCH")[-1], flush=True)
