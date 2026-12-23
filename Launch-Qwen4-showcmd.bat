@echo off
setlocal
"%~dp0xvi.exe" --qwen --show-console %*
exit /b %ERRORLEVEL%
