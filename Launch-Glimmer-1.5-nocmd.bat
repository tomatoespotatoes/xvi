@echo off
setlocal
"%~dp0xvi.exe" --muse --no-console %*
exit /b %ERRORLEVEL%
