@echo off
setlocal
if not defined UE_ENGINE_ROOT set "UE_ENGINE_ROOT=%ProgramFiles%\Epic Games\UE_5.8\Engine"
for /f "usebackq delims=" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "visualStudio=%%I"
if not defined visualStudio exit /b 1
call "%visualStudio%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "buildDir=%TEMP%\FaceTrackerGpu-%RANDOM%-%RANDOM%"
mkdir "%buildDir%" || exit /b 1
pushd "%buildDir%" || exit /b 1
fxc /nologo /T cs_5_0 /E main /O3 /Gis /Fh crop_shader.h /Vn compiled_crop "%~dp0face_crop.hlsl" || exit /b 1
cl /nologo /O2 /EHsc /std:c++17 /utf-8 /MD /LD /I. /I"%UE_ENGINE_ROOT%\Plugins\NNE\NNERuntimeORT\Source\ThirdParty\Onnxruntime\Internal" "%~dp0gpu_tracker.cpp" d3d12.lib /link /OUT:gpu_tracker.dll || exit /b 1
copy /y gpu_tracker.dll "%~dp0gpu_tracker.dll" >nul
exit /b %ERRORLEVEL%
