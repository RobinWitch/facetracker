@echo off
setlocal
if not defined UE_ENGINE_ROOT set "UE_ENGINE_ROOT=%ProgramFiles%\Epic Games\UE_5.8\Engine"
for /f "usebackq delims=" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "visualStudio=%%I"
if not defined visualStudio exit /b 1
call "%visualStudio%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set "buildDir=%TEMP%\FaceTrackerSampler-%RANDOM%-%RANDOM%"
mkdir "%buildDir%" || exit /b 1
pushd "%buildDir%" || exit /b 1
cl /nologo /utf-8 /O2 /EHsc /std:c++17 /arch:AVX2 /fp:strict /c "%~dp0warp_avx2.cpp"
if errorlevel 1 exit /b 1
cl /nologo /utf-8 /O2 /openmp /EHsc /std:c++17 /DNDEBUG /LD /I"%UE_ENGINE_ROOT%\Source\ThirdParty\Eigen" "%~dp0sampling.cpp" warp_avx2.obj /link /OUT:sampling.dll
if errorlevel 1 exit /b 1
copy /y sampling.dll "%~dp0sampling.dll" >nul
exit /b %ERRORLEVEL%
