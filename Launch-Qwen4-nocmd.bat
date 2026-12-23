@echo off
setlocal
"%~dp0xvi.exe" --qwen --no-console %*
exit /b %ERRORLEVEL%
