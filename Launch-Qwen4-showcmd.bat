@echo off
setlocal
"%~dp0rafer-rdna4.exe" --qwen --show-console %*
exit /b %ERRORLEVEL%
