@echo off
setlocal
pushd "%~dp0"
set "runner=%~dp0scripts\rafer-rdna4.ps1"
if "%~1"=="" (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%runner%" chat
) else if /I "%~1"=="--help" (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%runner%" help
) else (
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%runner%" %*
)
set "result=%ERRORLEVEL%"
popd
if not "%result%"=="0" if "%~1"=="" pause
exit /b %result%
