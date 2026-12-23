@echo off
setlocal
"%~dp0xvi.exe" --qwen %*
exit /b %ERRORLEVEL%
