@echo off
setlocal
"%~dp0xvi.exe" --muse --show-console %*
exit /b %ERRORLEVEL%
