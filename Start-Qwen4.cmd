@echo off
setlocal
pushd "%~dp0"
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0engine\serve-qwen4-35b.ps1" %*
set "result=%ERRORLEVEL%"
popd
if not "%result%"=="0" pause
exit /b %result%
