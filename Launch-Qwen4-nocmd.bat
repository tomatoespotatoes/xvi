@echo off
setlocal
"%~dp0rafer-rdna4.exe" --qwen --no-console %*
exit /b %ERRORLEVEL%
