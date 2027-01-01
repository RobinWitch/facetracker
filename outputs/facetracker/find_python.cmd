@echo off
rem All launchers call this inside setlocal. Keep project paths private in paths.local.ini.
if defined MH_AB_PYTHON goto validate
if not exist "%~dp0..\paths.local.ini" goto fallback
for /f "tokens=2 delims=:" %%a in ('chcp') do set "_AB_CP=%%a"
chcp 65001 >nul
for /f "usebackq tokens=1,* delims== " %%k in ("%~dp0..\paths.local.ini") do if /i "%%k"=="python" set "MH_AB_PYTHON=%%~l"
chcp %_AB_CP% >nul
if defined MH_AB_PYTHON goto validate
:fallback
for %%p in ("%~dp0..\.venv\Scripts\python.exe" "%~dp0..\..\.venv\Scripts\python.exe") do if not defined MH_AB_PYTHON if exist "%%~p" set "MH_AB_PYTHON=%%~fp"
if not defined MH_AB_PYTHON for %%p in (python.exe) do set "MH_AB_PYTHON=%%~$PATH:p"
:validate
if not defined MH_AB_PYTHON goto missing
if not exist "%MH_AB_PYTHON%" goto missing
for %%i in ("%MH_AB_PYTHON%") do set "MH_AB_PYTHONW=%%~dpipythonw.exe"
if not exist "%MH_AB_PYTHONW%" set "MH_AB_PYTHONW=%MH_AB_PYTHON%"
exit /b 0
:missing
echo Python not found. Set MH_AB_PYTHON to python.exe or edit outputs\paths.local.ini.
echo See outputs\paths.example.ini and outputs\README.md.
if not defined AB_BATCH pause
exit /b 1
