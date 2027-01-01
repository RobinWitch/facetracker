@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "VENV_PYTHON=%CD%\.venv\Scripts\python.exe"
if exist "%VENV_PYTHON%" goto assets
set "BASE_PYTHON=%~1"
if not defined BASE_PYTHON set "BASE_PYTHON=python.exe"
"%BASE_PYTHON%" -m venv "%CD%\.venv" || exit /b 1

:assets
if not exist ".git" goto verify
for %%f in (FaceDetector HeadPoseTracker GenericRigSolver) do (
    if not exist "outputs\facetracker\inference\models\%%f.onnx" goto pull
    for %%s in ("outputs\facetracker\inference\models\%%f.onnx") do if %%~zs LSS 1024 goto pull
)
goto verify

:pull
echo Fetching the three ONNX models with Git LFS...
git lfs pull --include="outputs/facetracker/inference/models/*.onnx" || exit /b 1

:verify
"%VENV_PYTHON%" -B -S -X utf8 "outputs\facetracker\check_env.py" --target assets || exit /b 1
"%VENV_PYTHON%" -m pip install --only-binary=:all: -r "outputs\requirements.txt" || exit /b 1
"%VENV_PYTHON%" -m pip check || exit /b 1
"%VENV_PYTHON%" -B -X utf8 "outputs\facetracker\check_env.py" --target trackers || exit /b 1
echo Ready. See outputs\README.md for video export and optional UE setup.
