@echo off
setlocal
"%~dp0xvi.exe" --muse %*
exit /b %ERRORLEVEL%
